"""Check a document's actual ink in two unmodified pixel-coordinate captures."""
from __future__ import annotations

from dataclasses import replace
from io import BytesIO

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from ..types import ActionCommand, ScreenFrame


def pad_text_ellipse(frame: ScreenFrame, cmd: ActionCommand) -> ActionCommand:
    """Clear the corners of a text line without crossing into the next line."""
    a = cmd.args
    if cmd.verb != "ellipse" or a.get("angle", 0) or a["rx"] < 2 * a["ry"]:
        return cmd
    cx, cy, rx, ry = (a[k] for k in ("cx", "cy", "rx", "ry"))
    w, h = rx + 6, ry + 6
    if cx < w or cy < h or cx + w >= frame.width or cy + h >= frame.height:
        return cmd
    with Image.open(BytesIO(frame.jpeg_bytes)) as image:
        gray = np.asarray(image.crop((cx-w, cy-h, cx+w+1, cy+h+1)).convert("L"))
    y, x = np.where(gray < 195)
    x, y = abs(x - w), abs(y - h)
    text = (x <= rx) & (y <= ry)
    if not text.any() or gray.mean() < 220:
        return cmd
    # The smaller radius times the normalized gap is a lower bound in pixels.
    for pad in range(5):
        gap = (np.hypot(x / (rx + pad), y / (ry + pad)) - 1) * (ry + pad)
        if (gap[~text] < 1).any():
            break
        if (gap[text] <= -1.25).all():
            if pad:
                return replace(cmd, args={**a, "rx": rx + pad, "ry": ry + pad},
                               raw=f"ellipse {cx} {cy} {rx + pad} {ry + pad}")
            break
    return cmd


def closed_ink(before: ScreenFrame, after: ScreenFrame, cmd: ActionCommand) -> bool | None:
    """Check whether new ink encloses the requested area. None means the frames cannot be compared."""
    args = cmd.args
    if cmd.verb not in ("ellipse", "circle") or args.get("angle", 0):
        return None
    size = (before.width, before.height)
    if (after.width, after.height) != size or after.ts <= before.ts:
        return None
    cx, cy = args["cx"], args["cy"]
    rx, ry = (args["r"], args["r"]) if cmd.verb == "circle" else (args["rx"], args["ry"])
    pad = 10
    box = (cx - rx - pad, cy - ry - pad, cx + rx + pad + 1, cy + ry + pad + 1)
    if min(rx, ry) < 4 or min(box[:2]) < 0 or box[2] > size[0] or box[3] > size[1]:
        return None
    try:
        with Image.open(BytesIO(before.jpeg_bytes)) as src, Image.open(BytesIO(after.jpeg_bytes)) as dst:
            if src.size != size or dst.size != size:
                return None
            delta = ImageChops.difference(src.crop(box).convert("RGB"), dst.crop(box).convert("RGB"))
    except OSError:
        return None

    # Allow one pixel of antialiasing on either side of each stroke.
    mask = delta.convert("L").point(lambda p: 255 if p > 55 else 0).filter(ImageFilter.MaxFilter(3))
    center = (rx + pad, ry + pad)
    if mask.getpixel(center):
        return False
    ImageDraw.floodfill(mask, center, 127)
    # A gap lets the center flood out to the crop boundary. A small stray loop
    # can trap the flood too, so check all four bounds of the enclosed region.
    left, top, right, bottom = mask.point(lambda p: 255 if p == 127 else 0).getbbox()
    margins = (left, top, mask.width - right, mask.height - bottom)
    return all(0 < margin and abs(margin - pad) <= 5 for margin in margins)
