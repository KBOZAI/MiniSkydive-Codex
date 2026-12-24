import asyncio
from io import BytesIO
from unittest.mock import AsyncMock, Mock

from PIL import Image, ImageDraw

from skydive_agent.actions.browser_load import wait_for_browser_content
from skydive_agent.types import ScreenFrame


def _frame(ts, rows=0):
    image = Image.new("L", (640, 360), 255 if rows else 200)
    draw = ImageDraw.Draw(image)
    for row in range(rows):
        draw.text((25, row * 20), "Browser content " * 6, fill=0)
    data = BytesIO()
    image.save(data, format="JPEG")
    return ScreenFrame(data.getvalue(), *image.size, ts=ts)


def test_wait_ignores_old_frames_blank_page_and_toolbar(monkeypatch):
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    latest = Mock(side_effect=[_frame(1, 12), _frame(3), _frame(4, 1), _frame(5, 8)])
    assert asyncio.run(wait_for_browser_content(_frame(2, 6), latest, lambda: False))
    assert latest.call_count == 4


def test_wait_stops_on_interruption(monkeypatch):
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    latest = Mock(return_value=None)
    assert asyncio.run(wait_for_browser_content(_frame(1), latest, Mock(side_effect=[False, True])))
    latest.assert_called_once()
