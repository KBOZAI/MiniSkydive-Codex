"""Exercise browser targeting without sending any input to macOS."""
import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from skydive_agent.actions import browser


@pytest.fixture
def ui(monkeypatch):
    app = {"AXFocusedWindow": "window", "AXFocusedUIElement": "address"}
    window = {"AXRole": "AXWindow", "AXDocument": "edge://newtab/"}
    address = {"AXRole": "AXTextField", "AXWindow": "window", "AXParent": "bar", "AXValue": ""}
    find = {"AXRole": "AXTextField", "AXWindow": "window", "AXParent": "window", "AXTitle": "Find in page"}
    elements = {"app": app, "window": window, "address": address, "find": find,
                "bar": {"AXRole": "AXToolbar", "AXParent": "window"}}
    front = Mock()
    front.bundleIdentifier.return_value = "com.microsoft.edgemac"
    front.processIdentifier.return_value = 123
    kit = Mock()
    kit.NSWorkspace.sharedWorkspace.return_value.frontmostApplication.return_value = front
    ax = Mock()
    ax.AXUIElementCreateApplication.return_value = "app"
    ax.AXUIElementCopyAttributeValue.side_effect = lambda el, key, _: (0, elements[el].get(key))
    ax.AXUIElementSetAttributeValue.side_effect = lambda el, key, value: elements[el].__setitem__(key, value) or 0
    monkeypatch.setitem(sys.modules, "AppKit", kit)
    monkeypatch.setitem(sys.modules, "ApplicationServices", ax)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=SimpleNamespace(wait=AsyncMock(return_value=0))))
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    press = Mock()
    monkeypatch.setattr(browser.MacOSExecutor, "_press_keys_sync", press)
    typed = Mock(side_effect=lambda pid, text: find.update(AXValue=text))
    monkeypatch.setattr(browser.MacOSExecutor, "_type_unicode", typed)
    return SimpleNamespace(typed=typed, app=app, window=window, address=address, find=find, elements=elements,
                           edit=ax.AXUIElementSetAttributeValue, press=press)


@pytest.mark.parametrize("url", ["file:///local", "https://user:secret@example.org/", "https://127.0.0.1/",
                                 "http://localhost", "https://page.local/", "https://example.org/\n"])
def test_not_a_public_url(url):
    with pytest.raises(ValueError):
        asyncio.run(browser.navigate_browser("Edge", url))


def test_navigate_once(ui):
    url = "https://example.org/paper.pdf#page=2"
    asyncio.run(browser.navigate_browser("Microsoft Edge", url))
    ui.edit.assert_called_once_with("address", "AXValue", url)
    ui.press.assert_called_once_with(["return"], pid=123)


def test_existing_page_or_draft_is_left_alone(ui):
    ui.window["AXDocument"] = "https://example.org/in-use"
    with pytest.raises(RuntimeError):
        asyncio.run(browser.navigate_browser("Edge", "https://example.org/"))
    ui.window["AXDocument"] = "edge://newtab/"
    ui.address["AXValue"] = "half written"
    with pytest.raises(RuntimeError):
        asyncio.run(browser.navigate_browser("Edge", "https://example.org/"))
    ui.edit.assert_not_called()
    ui.press.assert_not_called()


def test_failed_readback_never_resends_or_submits(ui):
    ui.edit.side_effect = lambda *args: 0  # OS acknowledged the edit, browser ignored it.
    with pytest.raises(RuntimeError, match="did not match"):
        asyncio.run(browser.navigate_browser("Edge", "https://example.org/"))
    ui.edit.assert_called_once()
    ui.press.assert_not_called()


def test_find_uses_the_native_find_field(ui):
    ui.window["AXDocument"] = "https://example.org/paper.pdf"
    ui.press.side_effect = lambda keys, pid: ui.app.update(AXFocusedUIElement="find")
    asyncio.run(browser.find_in_browser("正文"))
    ui.typed.assert_called_once_with(123, "正文")
    assert [call.args[0] for call in ui.press.call_args_list] == [["cmd", "f"]]


def test_find_popup_is_independent_from_the_browser_window(ui):
    ui.elements["popup"] = {"AXRole": "AXWindow"}
    ui.find.update(AXWindow="popup", AXParent="popup", AXTitle="Find on page", AXValue="old query")
    ui.press.side_effect = lambda keys, pid: ui.app.update(AXFocusedUIElement="find")
    asyncio.run(browser.find_in_browser("Section"))
    ui.typed.assert_called_once_with(123, "Section")
    ui.press.assert_called_with(["cmd", "a"], pid=123)


def test_find_rejects_matching_label_in_web_content(ui):
    ui.elements["page"] = {"AXRole": "AXWebArea", "AXParent": "window"}
    ui.find.update(AXParent="page")
    ui.app.update(AXFocusedUIElement="find")
    with pytest.raises(RuntimeError, match="native input"):
        asyncio.run(browser.find_in_browser("Section"))
    ui.edit.assert_not_called()
    ui.typed.assert_not_called()


def test_browser_command_preserves_quoted_query():
    from skydive_agent.actions.parser import parse_action_line

    cmd = parse_action_line('browser_search "Microsoft Edge" "eye & ear"')
    assert cmd.args == {"app": "Microsoft Edge", "text": "eye & ear"}
    assert parse_action_line('browser_find "Section 2"').args == {"text": "Section 2"}
    assert parse_action_line('browser_url Edge') is None
