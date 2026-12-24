"""Track a single, horizontally translating bright card by its exposed top edge."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image

from ..types import ScreenFrame


def _runs(mask: np.ndarray):
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return zip(edges[::2], edges[1::2])


def _strip(image: Image.Image, top: int, height: int) -> np.ndarray:
    band = image.crop((0, top, image.width, top + height))
    return np.asarray(band.convert("RGB")).mean(axis=0)


@dataclass(frozen=True)
class HorizontalTarget:
    size: tuple[int, int]
    y: int
    top: int
    depth: int
    width: int
    threshold: float
    color: np.ndarray

    @classmethod
    def acquire(cls, frame: ScreenFrame, x: int, y: int) -> HorizontalTarget | None:
        # A cross section around the point smooths out text and small decorations.
        with Image.open(BytesIO(frame.jpeg_bytes)) as image:
            if image.size != (frame.width, frame.height) or not (0 <= x < image.width and 0 <= y < image.height):
                return None
            radius = max(8, image.width // 50)
            column = image.crop((max(0, x - radius), 0, min(image.width, x + radius), image.height))
            profile = np.asarray(column.convert("RGB")).mean(axis=(1, 2))
            reach = max(3 * radius, image.height // 6)
            window = profile[max(0, y - reach):y + reach]
            low, high = np.percentile(window, [15, 85])
            if high - low < 60:
                return None
            threshold = float(low + 0.35 * (high - low))
            for top, bottom in _runs(profile > threshold):
                height = bottom - top
                if not top < y < bottom or height < 14 or top == 0 or bottom == image.height:
                    continue
                # Stick to the upper rim. The center may be hidden by a dragged overlay.
                depth = max(3, height // 6)
                strip = _strip(image, top, depth)
                for left, right in _runs(strip.mean(axis=1) > threshold):
                    width = right - left
                    if width < height or abs(x - (left + right) // 2) > width / 3:
                        continue
                    color = strip[left:right].mean(axis=0)
                    target = cls(image.size, y, int(top), int(depth), int(width), threshold, color)
                    return target if target._match(strip) is not None else None
        return None

    def _match(self, strip: np.ndarray) -> tuple[int, int] | None:
        center = None
        for left, right in _runs(strip.mean(axis=1) > self.threshold):
            if left == 0 or right == len(strip) or abs(right - left - self.width) > max(3, self.width // 16):
                continue
            if np.max(np.abs(strip[left:right].mean(axis=0) - self.color)) > 26:
                continue
            if center is not None:
                return None
            center = int((left + right) // 2)
        return None if center is None else (center, self.y)

    def locate(self, frame: ScreenFrame) -> tuple[int, int] | None:
        if (frame.width, frame.height) != self.size:
            return None
        with Image.open(BytesIO(frame.jpeg_bytes)) as image:
            if image.size != self.size:
                return None
            return self._match(_strip(image, self.top, self.depth))
