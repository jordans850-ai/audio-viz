"""
Feature timeline: audio analysis resampled onto the video's frame clock.

Everything the renderer reads per frame lives here as plain arrays, so frame N can be
rendered without having rendered frame N-1 (no hidden state, fully deterministic).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .audio_analysis import N_BANDS


@dataclass
class Frame:
    """Audio-reactive state for a single video frame."""
    i: int
    t: float
    dt: float
    kick: float
    snare: float
    hat: float
    bass: float
    mid: float
    high: float
    energy: float
    tension: float       # 0 → 1 ramp through a build-up
    impact: float        # 1 at a drop, decaying over ~1.5 s
    speed: float         # camera speed multiplier
    travel: float        # integral of speed: the distance flown so far
    beat: float          # continuous beat counter; int() is the beat index
    bar: float           # continuous bar counter
    spectrum: np.ndarray = field(repr=False)


def _hits_to_env(hits, t: np.ndarray, decay: float) -> np.ndarray:
    env = np.zeros(len(t))
    for h in hits:
        time, s = (h[0], h[1]) if not np.isscalar(h) else (h, 1.0)
        i0 = int(np.searchsorted(t, time - 1e-6))
        i1 = int(np.searchsorted(t, time + decay * 6))
        if i0 < len(t):
            env[i0:i1] = np.maximum(env[i0:i1], s * np.exp(-(t[i0:i1] - time) / decay))
    return env


def _follow(x: np.ndarray, fps: float, attack: float, release: float) -> np.ndarray:
    ka, kr = 1 - np.exp(-1 / (fps * attack)), 1 - np.exp(-1 / (fps * release))
    out, v = np.empty_like(x), float(x[0]) if len(x) else 0.0
    for i, s in enumerate(x):
        v += (s - v) * (ka if s > v else kr)
        out[i] = v
    return out


class Timeline:
    def __init__(self, fps: float, duration: float, tempo: float, beats, downbeats, sections,
                 kicks, snares, hats, bands: dict, spectrum, feature_rate: float, start: float = 0.0):
        self.fps, self.duration, self.start = fps, duration, start
        self.tempo = tempo
        self.n = max(1, int(round(duration * fps)))
        t = start + np.arange(self.n) / fps
        self.t = t
        self.beats = np.asarray(beats, float)
        self.downbeats = np.asarray(downbeats, float)
        self.sections = sections

        ft = np.arange(len(bands["energy"])) / feature_rate

        def res(x):
            return np.interp(t, ft, x) if len(x) else np.zeros(self.n)

        self.bass = _follow(res(bands["low"]), fps, .012, .16)
        self.mid = _follow(res(bands["mid"]), fps, .02, .20)
        self.high = _follow(res(bands["high"]), fps, .01, .12)
        self.energy = _follow(res(bands["energy"]), fps, .08, .45)
        self.kick = _hits_to_env(kicks, t, .13)
        self.snare = _hits_to_env(snares, t, .10)
        self.hat = _hits_to_env(hats, t, .05)
        spectrum = np.asarray(spectrum, np.float32)
        self.spectrum = np.stack(
            [_follow(np.interp(t, ft, spectrum[:, k]), fps, .012, .14) for k in range(N_BANDS)],
            axis=1).astype(np.float32)

        self.beat = self._counter(self.beats, t)
        self.bar = self._counter(self.downbeats, t)
        self.tension, self.impact = np.zeros(self.n), np.zeros(self.n)
        level = np.zeros(self.n)
        for k, s in enumerate(sections):
            m = (t >= s["start"]) & (t < s["end"])
            level[m] = s["level"]
            if s["kind"] == "build":
                self.tension[m] = ((t[m] - s["start"]) / max(s["end"] - s["start"], 1e-3)) ** 1.6
            if s["kind"] == "drop" and (k == 0 or sections[k - 1]["kind"] != "drop"):
                a = t >= s["start"]
                self.impact[a] = np.maximum(self.impact[a], np.exp(-(t[a] - s["start"]) / .55))

        # Speed ramps: ease back during the build, slam forward on the drop.
        speed = .35 + .75 * level + .35 * self.energy
        speed *= 1 - .45 * self.tension
        speed = _follow(speed, fps, .10, .9) + 1.6 * self.impact + .30 * self.kick * level
        self.speed = speed
        self.travel = np.concatenate([[0.0], np.cumsum(speed)[:-1]]) / fps

    @staticmethod
    def _counter(marks: np.ndarray, t: np.ndarray) -> np.ndarray:
        if len(marks) < 2:
            return t * 2.0
        idx = np.arange(len(marks), dtype=float)
        step0, step1 = marks[1] - marks[0], marks[-1] - marks[-2]
        out = np.interp(t, marks, idx)
        out = np.where(t < marks[0], (t - marks[0]) / step0, out)
        out = np.where(t > marks[-1], idx[-1] + (t - marks[-1]) / step1, out)
        return out - np.floor(min(out[0], 0))

    @classmethod
    def from_analysis(cls, a: dict, fps: float, start: float = 0.0, length: float | None = None) -> "Timeline":
        total = a["duration"]
        start = float(np.clip(start, 0, max(0.0, total - .5)))
        dur = total - start if not length else min(length, total - start)
        return cls(fps, dur, a["tempo"], a["beats"], a["downbeats"], a["sections"],
                   a["kicks"], a["snares"], a["hats"],
                   {"low": a["low_band"], "mid": a["mid_band"], "high": a["high_band"], "energy": a["energy"]},
                   a["spectrum"], a["feature_rate"], start)

    @classmethod
    def from_bpm(cls, bpm: float, bars: int, fps: float) -> "Timeline":
        """
        A synthetic four-on-the-floor timeline for audio-free background loops. The
        loop as a whole is rounded to whole frames, which keeps the tempo within a hair of
        what was asked for and still repeats exactly in a VJ tool.
        """
        dur = round(60.0 / bpm * 4 * bars * fps) / fps
        beat = dur / (4 * bars)
        # Extra material past the end feeds the loop's crossfade.
        total = dur + 2 * beat
        beats = np.arange(-1, 4 * bars + 4) * beat
        rate = 100.0
        ft = np.arange(int((total + beat) * rate)) / rate
        ph = (ft / beat) % 1.0
        half = (ft / beat + .5) % 1.0
        bands = {"low": np.exp(-ph * 3.2), "mid": .45 + .25 * np.sin(ft / beat * np.pi / 2) ** 2,
                 "high": .75 * np.exp(-half * 4), "energy": .62 + .2 * np.exp(-ph * 3)}
        k = np.arange(N_BANDS) / N_BANDS
        wob = .5 + .5 * np.sin(2 * np.pi * (ft[:, None] / (beat * 4) + k[None] * 2.0))
        spec = (np.exp(-k * 5)[None] * bands["low"][:, None] + .6 * wob * (1 - .4 * k[None])
                + np.exp(-(1 - k) * 5)[None] * bands["high"][:, None])
        tl = cls(fps, total, 60 / beat, beats, beats[1::4],
                 [{"start": -1.0, "end": total + 1, "kind": "verse", "level": .8}],
                 [[b, .9] for b in beats], [[b, .7] for b in beats[2::2]], [[b + beat / 2, .7] for b in beats],
                 bands, np.clip(spec, 0, 1), rate)
        tl.loop_frames = int(round(dur * fps))
        return tl

    def frame(self, i: int) -> Frame:
        i = int(np.clip(i, 0, self.n - 1))
        g = lambda a: float(a[i])  # noqa: E731
        return Frame(i, g(self.t), 1 / self.fps, g(self.kick), g(self.snare), g(self.hat), g(self.bass),
                     g(self.mid), g(self.high), g(self.energy), g(self.tension), g(self.impact),
                     g(self.speed), g(self.travel), g(self.beat), g(self.bar), self.spectrum[i])
