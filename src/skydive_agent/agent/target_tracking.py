"""Bounded tracking of solid targets that move after a user-requested click."""
from __future__ import annotations

import io
import re

import numpy as np
from PIL import Image, ImageChops

from ..types import ActionCommand, ScreenFrame


def changed_at_click(before: ScreenFrame, after: ScreenFrame, click: ActionCommand) -> bool:
    """Require a substantial local color transition, not a cursor or animation elsewhere."""
    if before.ts >= after.ts or (before.width, before.height) != (after.width, after.height):
        return False
    x, y = click.args["x"], click.args["y"]
    box = (x - 10, y - 10, x + 10, y + 10)
    with Image.open(io.BytesIO(before.jpeg_bytes)) as a, Image.open(io.BytesIO(after.jpeg_bytes)) as b:
        delta = ImageChops.difference(a.crop(box).convert("RGB"), b.crop(box).convert("RGB"))
        return np.median(np.asarray(delta).max(axis=2)) > 55


def repeat_limit(goal: str) -> int:
    """Require an explicit count and a request to click each newly appearing shape."""
    counts = re.findall(r"(?<![\d.])(\d+)\s*(?:次|times?\b|hits?\b|clicks?\b)", goal, re.I)
    if len(counts) != 1 or len(counts[0]) > 3:
        return 0
    # Never take over decisions that depend on reading a warning, label or other condition.
    if re.search(r"不要(?:再)?点|别点(?:击)?每|如果|除非|跳过|(?:看到|出现)(?!完成)[^，。]{0,10}停"
                 r"|\b(?:if|unless|except|skip|never|not|until|when|while|don't)\b", goal, re.I):
        return 0
    if not re.search(
        r"(?:点击|单击|点按)\s*每(?:次|个|一个)\s*(?:新出现|出现|移动|重新出现)[^，。；]{0,12}"
        r"(?:目标|图形|方块|色块|圆点|圆圈|矩形|圆形|方形)[，,\s]*(?:连续|共|总共)?(?:点击|命中)?\s*\d+\s*次"
        r"|\bclick (?:each|every) (?:new|moving|reappearing) [\w -]{0,24}"
        r"(?:target|shape|square|dot|circle|rectangle|block)\s+(?:for\s+)?\d+\s+(?:times?|hits?|clicks?)\b",
        goal, re.I,
    ):
        return 0
    return int(counts[0])


def _relocation(before: ScreenFrame, after: ScreenFrame, x: int, y: int) -> tuple[int, int] | None:
    """Find one disappearing and one appearing copy. Ignore unchanged, similar background colors."""
    if (before.width, before.height) != (after.width, after.height) or before.ts >= after.ts:
        return None
    if not (3 <= x < before.width - 3 and 3 <= y < before.height - 3):
        return None
    with Image.open(io.BytesIO(before.jpeg_bytes)) as src, Image.open(io.BytesIO(after.jpeg_bytes)) as dst:
        old, new = src.convert("RGB"), dst.convert("RGB")
    if old.size != new.size or old.size != (before.width, before.height):
        return None
    r, g, b = ImageChops.difference(old, new).split()
    changed = np.asarray(ImageChops.lighter(ImageChops.lighter(r, g), b)) > 40
    if not changed[y, x] or changed.mean() > 0.05:
        return None
    ys, xs = np.nonzero(changed)
    color = np.median(np.asarray(old.crop((x-3, y-3, x+4, y+4))), axis=(0, 1))
    boxes = []
    matched = 0
    for image in (old, new):
        pixels = np.asarray(image)[ys, xs]
        match = np.max(np.abs(pixels - color), axis=1) < 32
        if not match.any():
            return None
        xx, yy = xs[match], ys[match]
        w, h = int(np.ptp(xx)) + 1, int(np.ptp(yy)) + 1
        if min(w, h) < 10 or len(xx) < 0.68 * w * h:
            return None
        cx, cy = int(xx.min()) + w // 2, int(yy.min()) + h // 2
        # Reject holes, labels and controls whose center is not solid.
        center = np.asarray(image.crop((cx-w//4, cy-h//4, cx+w//4, cy+h//4)))
        if np.max(np.abs(center - color)) >= 32:
            return None
        boxes.append((cx, cy, w, h))
        matched += len(xx)
    (ox, oy, w, h), (nx, ny, nw, nh) = boxes
    if (matched < 0.75 * len(xs) or abs(w-nw) > 2 or abs(h-nh) > 2
            or abs(x-ox) > w/4 or abs(y-oy) > h/4
            or (abs(nx-ox) < w and abs(ny-oy) < h)):
        return None
    return nx, ny


class TargetTracker:
    """Require two consecutive model confirmations before following a moving shape."""

    def __init__(self, limit: int):
        self.remaining = limit
        self.expected: tuple[int, int] | None = None

    def follow(self, before: ScreenFrame, after: ScreenFrame, cmd: ActionCommand) -> ActionCommand | None:
        x, y = int(cmd.args["x"]), int(cmd.args["y"])
        prior = self.expected
        # Even a setup click or an unconfirmed transition consumes the local budget.
        self.remaining -= 1
        self.expected = _relocation(before, after, x, y)
        if self.expected is None or prior is None or self.remaining <= 0:
            return None
        if max(abs(x - prior[0]), abs(y - prior[1])) > 4:
            self.remaining = 0
            return None
        nx, ny = self.expected
        return ActionCommand("click", {"x": nx, "y": ny}, f"click {nx} {ny}")
