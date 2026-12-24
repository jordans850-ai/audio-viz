"""Cinematic title cards, drawn over the lens effects so type stays crisp, with their own soft glow."""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_FONTS = Path(__file__).resolve().parent.parent / "assets" / "fonts"
DISPLAY, TEXT = _FONTS / "BebasNeue-Regular.ttf", _FONTS / "SpaceGrotesk-Medium.ttf"


@lru_cache(maxsize=32)
def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def _pick(path: Path, text: str, size: int) -> ImageFont.FreeTypeFont:
    """Bundled fonts are Latin-only; fall back to DejaVu when a glyph is missing."""
    font = _font(str(path), size)
    missing = bytes(font.getmask("\uffff"))
    if any(not c.isspace() and bytes(font.getmask(c)) == missing for c in text):
        try:
            from matplotlib import font_manager
            return _font(font_manager.findfont("DejaVu Sans"), int(size * .82))
        except Exception:
            pass
    return font


def _line(text: str, path: Path, size: int, tracking: float) -> np.ndarray:
    """Render one tracked line to a float mask."""
    font = _pick(path, text, size)
    adv = [font.getlength(c) + tracking * size for c in text]
    w = int(sum(adv) + size)
    im = Image.new("L", (max(w, 1), int(size * 1.5)), 0)
    d = ImageDraw.Draw(im)
    x = size * .5
    for c, a in zip(text, adv):
        d.text((x, size * 1.15), c, font=font, fill=255, anchor="ls")
        x += a
    m = np.asarray(im, np.float32) / 255
    cols, rows = np.where(m.any(axis=0))[0], np.where(m.any(axis=1))[0]
    return m[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1] if len(cols) else m


class TitleCard:
    """Main title with a hairline and artist credit. Tracking opens slowly while it holds."""

    HOLD = 4.6

    def __init__(self, title: str, artist: str, w: int, h: int, centered: bool, start: float):
        self.title, self.artist = (title or "").strip().upper()[:60], (artist or "").strip().upper()[:60]
        self.w, self.h, self.centered, self.start = w, h, centered, start

    def draw(self, hdr: np.ndarray, light: np.ndarray, t: float, color: np.ndarray, kick: float) -> None:
        """Draw onto `hdr`; `light` is the quarter-resolution scattered-light layer."""
        u = t - self.start
        if not (self.title or self.artist) or u < 0 or u > self.HOLD:
            return
        a = min(1.0, u / .9) * min(1.0, (self.HOLD - u) / .8)
        a = a * a * (3 - 2 * a)
        ref = min(self.h, self.w * .62)
        grow = .05 + .012 * u
        lines, gap = [], ref * .045
        if self.title:
            size = ref * (.17 if self.centered else .12)
            m = _line(self.title, DISPLAY, int(size), grow)
            if m.shape[1] > self.w * .84:
                m = _line(self.title, DISPLAY, max(8, int(size * self.w * .84 / m.shape[1])), grow)
            lines.append((m, 1.5 + .8 * kick))
        if self.artist:
            size = ref * .030
            m = _line(self.artist, TEXT, max(8, int(size)), .42 + .03 * u)
            if m.shape[1] > self.w * .84:
                m = _line(self.artist, TEXT, max(8, int(size * self.w * .84 / m.shape[1])), .42 + .03 * u)
            lines.append((m, 1.0))
        total = sum(m.shape[0] for m, _ in lines) + gap * (len(lines) - 1)
        y = (self.h - total) / 2 if self.centered else self.h * .90 - total
        lh, lw = light.shape[:2]
        ink = np.zeros((lh, lw), np.float32)
        wide = max(m.shape[1] for m, _ in lines)
        # Hold back the picture and its flares behind the type
        yy = (np.arange(self.h) - (y + total / 2)) / (total * .5 + ref * .09)
        xc = self.w / 2 if self.centered else self.w * .06 + wide / 2
        xx = (np.arange(self.w) - xc) / (wide * .5 + ref * .16)
        hold = 1 - (.62 * a * np.exp(-yy ** 4)[:, None] * np.exp(-xx ** 4)[None]).astype(np.float32)
        hdr *= hold[..., None]
        light *= cv2.resize(hold, (lw, lh), interpolation=cv2.INTER_AREA)[..., None]
        for k, (m, amp) in enumerate(lines):
            x = (self.w - m.shape[1]) / 2 if self.centered else self.w * .06
            self._blend(hdr, m, int(x), int(y), a, amp, color)
            sm = cv2.resize(m, (max(1, m.shape[1] // 4), max(1, m.shape[0] // 4)), interpolation=cv2.INTER_AREA)
            sx, sy = max(0, int(x) // 4), max(0, int(y) // 4)
            sm = sm[:max(0, lh - sy), :max(0, lw - sx)]
            ink[sy:sy + sm.shape[0], sx:sx + sm.shape[1]] += sm * amp
            y += m.shape[0] + gap
            if k == 0 and len(lines) > 1:
                ln = int(ref * .16 * math.sqrt(min(1.0, u / 1.6)))
                th = max(1, self.h // 540)
                yy = int(y - gap * .55)
                x0 = self.w // 2 - ln if self.centered else int(self.w * .06)
                hdr[yy:yy + th, max(0, x0):x0 + 2 * ln] += color * (1.3 * a)
        s = max(self.h / 1080, .3)
        glow = cv2.GaussianBlur(ink, (0, 0), 3.5 * s) * .16 + cv2.GaussianBlur(ink, (0, 0), 16 * s) * .30
        light += glow[..., None] * (color * .8 + .2) * (a * (.8 + .6 * kick))

    @staticmethod
    def _blend(hdr, m, x, y, a, amp, color):
        H, W = hdr.shape[:2]
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + m.shape[1], W), min(y + m.shape[0], H)
        if x0 >= x1 or y0 >= y1:
            return
        k = (m[y0 - y:y1 - y, x0 - x:x1 - x] * a)[..., None]
        reg = hdr[y0:y1, x0:x1]
        reg *= 1 - k
        reg += k * (np.array([1, 1, 1], np.float32) * .85 + color * .15) * amp
