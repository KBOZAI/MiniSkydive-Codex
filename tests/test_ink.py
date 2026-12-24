from io import BytesIO

from PIL import Image, ImageDraw

from skydive_agent.actions.parser import parse_action_line
from skydive_agent.agent.ink import closed_ink, pad_text_ellipse
from skydive_agent.types import ScreenFrame


def capture(bounds=None, *, gap=False):
    page = Image.new("RGB", (320, 180), "white")
    draw = ImageDraw.Draw(page)
    draw.text((124, 84), "a + b = c", fill="black")
    if bounds:
        draw.arc(bounds, 18 if gap else 0, 342 if gap else 360, fill="black", width=2)
    buf = BytesIO()
    page.save(buf, "JPEG", quality=55)
    return ScreenFrame(buf.getvalue(), *page.size)


def test_check_real_document_ink():
    before = capture()
    ellipse = parse_action_line("ellipse 160 90 84 18")
    bounds = (76, 72, 244, 108)
    assert closed_ink(before, capture(bounds), ellipse) is True
    assert closed_ink(before, capture(bounds, gap=True), ellipse) is False
    assert closed_ink(before, capture(), ellipse) is False
    circle = capture((132, 62, 188, 118))
    assert closed_ink(before, circle, ellipse) is False
    assert closed_ink(before, circle, parse_action_line("circle 160 90 28")) is True


def test_unsupported_or_stale_ink_checks():
    before, after = capture(), capture()
    assert closed_ink(before, after, parse_action_line("ellipse 160 90 84 18 45")) is None
    assert closed_ink(before, after, parse_action_line("circle 10 10 20")) is None
    assert closed_ink(after, before, parse_action_line("circle 160 90 28")) is None


def test_pad_text_ellipse_clears_superscript_without_touching_adjacent_line():
    cmd = parse_action_line("ellipse 160 90 80 15")
    page = Image.new("L", (320, 180), 255)
    draw = ImageDraw.Draw(page)
    draw.rectangle((218, 80, 220, 83), fill=0)
    draw.line((60, 110, 260, 110), fill=0)
    buf = BytesIO()
    page.save(buf, "PNG")
    padded = pad_text_ellipse(ScreenFrame(buf.getvalue(), *page.size), cmd)
    assert 15 < padded.args["ry"] < 20
    assert (60 / padded.args["rx"]) ** 2 + (10 / padded.args["ry"]) ** 2 < 1
