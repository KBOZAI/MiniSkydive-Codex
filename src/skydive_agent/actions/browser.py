"""Verified navigation and find-in-page in an existing macOS Chromium window."""
from __future__ import annotations

import asyncio
import re
from urllib.parse import urlsplit

from .executor import MacOSExecutor

_BROWSERS = {
    "edge": "com.microsoft.edgemac", "microsoft edge": "com.microsoft.edgemac",
    "chrome": "com.google.Chrome", "google chrome": "com.google.Chrome",
}
_BLANK = {"edge://newtab", "chrome://newtab", "chrome://new-tab-page", "about:blank"}


def _public_url(url: str) -> bool:
    """Accept ordinary public DNS names, never local hostnames, numeric IPs or credentials."""
    try:
        parsed = urlsplit(url)
        host = (parsed.hostname or "").lower()
        return (parsed.scheme in {"http", "https"} and parsed.username is None
                and parsed.port in {None, 80, 443} and url.isprintable()
                and not re.search(r"[\s\\]", url)
                and bool(re.fullmatch(r"(?:[a-z0-9-]+\.)+[a-z]{2,63}", host))
                and not host.endswith((".local", ".localhost", ".internal", ".lan", ".home.arpa")))
    except ValueError:
        return False


def _attr(element, name):
    import ApplicationServices as ax

    if element is None:
        return None
    error, value = ax.AXUIElementCopyAttributeValue(element, name, None)
    return None if error else value


def _blank(window) -> bool:
    location = _attr(window, "AXDocument") or _attr(window, "AXURL")
    return str(location).rstrip("/") in _BLANK


def _field(app, window, find):
    field = _attr(app, "AXFocusedUIElement")
    if (window is None or _attr(field, "AXRole") not in ("AXTextField", "AXComboBox", "AXSearchField", "AXTextArea")
            or (not find and _attr(field, "AXWindow") != window)):
        return None
    # The native Find popup can have its own AXWindow even while
    # AXFocusedWindow still refers to the document.
    if find:
        label = " ".join(str(_attr(field, k) or "") for k in
                         ("AXTitle", "AXDescription", "AXPlaceholderValue", "AXIdentifier", "AXHelp"))
        if not re.search(r"find|查找|搜寻|尋找", label, re.I):
            return None
    parent = field
    for _ in range(10):
        parent = _attr(parent, "AXParent")
        role = _attr(parent, "AXRole")
        if not role or role == "AXWebArea":
            return None  # Never pass a URL or search text to an input in a web page.
        if not find and role == "AXToolbar":
            return field
        if role == "AXWindow":
            return field if find else None
    return None


async def _submit(text: str, bundle: str | None):
    import ApplicationServices as ax
    from AppKit import NSRunningApplication, NSWorkspace

    if not ax.AXIsProcessTrusted():
        raise RuntimeError("Browser navigation needs macOS Accessibility permission.")
    workspace = NSWorkspace.sharedWorkspace()
    find = bundle is None
    if not find:
        if not NSRunningApplication.runningApplicationsWithBundleIdentifier_(bundle):
            raise RuntimeError("Open the requested browser with a blank tab first.")
        proc = await asyncio.create_subprocess_exec("/usr/bin/open", "-b", bundle,
                                                    stdout=asyncio.subprocess.DEVNULL,
                                                    stderr=asyncio.subprocess.DEVNULL)
        if await proc.wait():
            raise RuntimeError("Browser could not be activated.")
    for _ in range(25):
        front = workspace.frontmostApplication()
        if front and (front.bundleIdentifier() in _BROWSERS.values() if find else front.bundleIdentifier() == bundle):
            break
        if find:
            raise RuntimeError("Bring Edge or Chrome to the front before finding text.")
        await asyncio.sleep(0.04)
    else:
        raise RuntimeError("The requested browser is not in front.")

    pid = front.processIdentifier()
    app = ax.AXUIElementCreateApplication(pid)
    window = _attr(app, "AXFocusedWindow")
    if window is None or (not find and not _blank(window)):
        raise RuntimeError("No verified blank tab in the requested browser. Leave existing tabs alone.")

    def same_window():
        current = workspace.frontmostApplication()
        return current and current.processIdentifier() == pid and _attr(app, "AXFocusedWindow") == window

    press = MacOSExecutor()._press_keys_sync
    field = None if find else _field(app, window, False)
    if field is None:
        await asyncio.to_thread(press, ["cmd", "f" if find else "l"], pid=pid)
        for _ in range(20):
            await asyncio.sleep(0.035)
            if find:
                # Edge on macOS opens Find in a separate native popup window.
                window = _attr(app, "AXFocusedWindow")
            field = _field(app, window, find)
            if field is not None:
                break
    if field is None or not same_window() or _attr(app, "AXFocusedUIElement") != field:
        raise RuntimeError("Could not confirm the browser's native input field.")
    if not find and (not _blank(window) or _attr(field, "AXValue") != ""):
        raise RuntimeError("Tab or address field is not empty. No URL was entered.")
    if find:
        # Setting AXValue updates the popup visually but doesn't start a PDF search.
        if _attr(field, "AXValue"):
            await asyncio.to_thread(press, ["cmd", "a"], pid=pid)
            if not same_window() or _attr(app, "AXFocusedUIElement") != field:
                raise RuntimeError("Find field lost focus. No text was entered.")
        await asyncio.to_thread(MacOSExecutor._type_unicode, pid, text)
    elif ax.AXUIElementSetAttributeValue(field, "AXValue", text):
        raise RuntimeError("Browser rejected the field edit. Recheck the screen.")
    await asyncio.sleep(0.25 if find else 0.06)
    if (not same_window() or _attr(app, "AXFocusedUIElement") != field
            or _attr(field, "AXValue") != text or (not find and not _blank(window))):
        raise RuntimeError("Browser focus or input did not match. Nothing was submitted.")
    if not find:
        await asyncio.to_thread(press, ["return"], pid=pid)


async def navigate_browser(app_name: str, url: str) -> None:
    """Activate the browser and submit a URL exactly once. The caller verifies page load."""
    bundle = _BROWSERS.get(app_name.strip().lower())
    if not bundle or not _public_url(url):
        raise ValueError("Use Edge or Chrome and a public HTTP(S) URL without credentials.")
    await _submit(url, bundle)


async def find_in_browser(text: str) -> None:
    """Find in the foreground browser. Leave the first match in view for verification."""
    if not text.strip() or not text.isprintable():
        raise ValueError("Find requires a single nonempty line.")
    await _submit(text, None)
