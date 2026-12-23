"""
Full-frame flash limiter.

Kicks, cuts, LED pulses and white flashes are each rate-limited where they are created, but
they can still stack up. This watches the finished frames and holds back brightness whenever
one more rise would make a fourth flash inside a second. A flash is counted the way WCAG 2.3.1
does: a pair of opposing changes of 10% or more in relative luminance, darker side below 0.8.

It measures the frame as a whole. Small bright areas can still flicker faster, so this is not
a replacement for a broadcast photosensitivity (PSE) test.
"""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np

DELTA = .10
_v = np.arange(256) / 255.0
_LINEAR = np.where(_v <= .04045, _v / 12.92, ((_v + .055) / 1.055) ** 2.4).astype(np.float32)
_WEIGHTS = np.array([.2126, .7152, .0722], np.float32)


def luminance(rgb: np.ndarray) -> float:
    """Mean relative luminance of a uint8 RGB frame."""
    small = cv2.resize(rgb, (96, 54), interpolation=cv2.INTER_AREA) if rgb.shape[0] > 54 else rgb
    return float((_LINEAR[small] @ _WEIGHTS).mean())


class FlashCounter:
    """Tracks luminance swings. `events` holds the times of recent rises and falls."""

    def __init__(self, delta: float = DELTA):
        self.delta, self.way, self.last = delta, 0, None
        self.events: deque[float] = deque()

    def in_last_second(self, t: float) -> int:
        while self.events and self.events[0] <= t - 1.0 - 1e-6:
            self.events.popleft()
        return len(self.events)

    def would_rise(self, lum: float) -> bool:
        return self.last is not None and self.way <= 0 and lum - self.last >= self.delta and self.last < .8

    def add(self, t: float, lum: float) -> None:
        if self.last is None:
            self.last = lum
            return
        if self.would_rise(lum):
            self.events.append(t)
            self.way, self.last = 1, lum
        elif self.way >= 0 and self.last - lum >= self.delta and lum < .8:
            self.events.append(t)
            self.way, self.last = -1, lum
        elif (self.way >= 0 and lum > self.last) or (self.way <= 0 and lum < self.last):
            self.last = lum


class FlashGuard:
    def __init__(self, max_per_second: int = 3):
        # Counting slightly small swings leaves a margin for the encoder
        self.counter = FlashCounter(DELTA * .9)
        self.limit = max_per_second * 2 - 1          # each flash is a rise and a fall; keep room for the fall

    def __call__(self, frame: np.ndarray, t: float) -> np.ndarray:
        c = self.counter
        lum = luminance(frame)
        for _ in range(3):
            if not (c.in_last_second(t) >= self.limit and c.would_rise(lum)):
                break
            gain = ((c.last + c.delta * .8) / lum) ** (1 / 2.2)
            frame = cv2.convertScaleAbs(frame, alpha=gain)
            lum = luminance(frame)
        c.add(t, lum)
        return frame
