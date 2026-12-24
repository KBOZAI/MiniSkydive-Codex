"""Coalesce browser loading frames before requesting another Codex decision."""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from io import BytesIO

import numpy as np
from PIL import Image

from ..types import ScreenFrame


def _detail(frame: ScreenFrame) -> np.ndarray:
    # Normalize to a fixed grid. Two-axis contrast ignores flat backgrounds
    # and straight edges such as a progress bar or a blank page border.
    with Image.open(BytesIO(frame.jpeg_bytes)) as image:
        gray = image.convert("L").resize((640, 360))
    tiles = np.asarray(gray, dtype=np.float32).reshape(18, 20, 32, 20)
    vertical = np.abs(np.diff(tiles, axis=1)).mean(axis=(1, 3))
    horizontal = np.abs(np.diff(tiles, axis=3)).mean(axis=(1, 3))
    return np.minimum(vertical, horizontal)


async def wait_for_browser_content(
    initial: ScreenFrame | None,
    latest: Callable[[], ScreenFrame | None],
    interrupted: Callable[[], bool],
) -> bool:
    """Handle one wait locally. False delegates to the normal wait path."""
    if initial is None:
        return False
    try:
        async with asyncio.timeout(10):
            before = await asyncio.to_thread(_detail, initial)
            seen = initial.ts
            while not interrupted():
                frame = latest()
                if frame and frame.ts > seen:
                    seen = frame.ts
                    after = await asyncio.to_thread(_detail, frame)
                    # Exclude small updates and single-row toolbar changes.
                    added = (after > 4) & (after - before > 3)
                    if added.mean() >= 0.02 and (added.sum(axis=1) >= 2).sum() >= 2:
                        return True
                    # The previous page may still be visible in the initial frame.
                    before = np.minimum(before, after)
                await asyncio.sleep(0.1)
    except TimeoutError:
        pass  # Recheck the latest frame even if no content appeared.
    except OSError:
        return False
    return True
