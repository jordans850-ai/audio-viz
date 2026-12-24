"""
Built-in demo track.

Synthesises a short EDM arrangement (intro → build → drop → break → build → drop)
so the full pipeline can be tried, tested and benchmarked without any copyrighted
audio or network access.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

SR = 44100


def _env(n: int, attack: float, decay: float) -> np.ndarray:
    t = np.arange(n) / SR
    return np.minimum(t / max(attack, 1e-4), 1.0) * np.exp(-t / decay)


def _add(buf: np.ndarray, start: float, clip: np.ndarray, gain: float) -> None:
    i = int(start * SR)
    if i >= len(buf):
        return
    n = min(len(clip), len(buf) - i)
    buf[i:i + n] += clip[:n] * gain


def _saw(freq: float, n: int, detune: float = 0.0) -> np.ndarray:
    t = np.arange(n) / SR
    out = np.zeros(n)
    for d in (-detune, 0.0, detune):
        out += 2.0 * ((t * freq * (1 + d)) % 1.0) - 1.0
    return out / 3.0


def _lowpass(x: np.ndarray, cutoff: float) -> np.ndarray:
    from scipy.signal import butter, sosfilt
    return sosfilt(butter(4, cutoff, fs=SR, output="sos"), x)


# (section, bars)
ARRANGEMENT = [("intro", 4), ("build", 4), ("drop", 8), ("break", 4), ("build", 4), ("drop", 8)]


def synth_demo_track(bpm: float = 128.0, arrangement=None, seed: int = 7) -> np.ndarray:
    """Return a mono float32 signal at 44.1 kHz."""
    rng = np.random.default_rng(seed)
    arrangement = arrangement or ARRANGEMENT
    beat = 60.0 / bpm
    bar = 4 * beat
    total = sum(b for _, b in arrangement) * bar
    out = np.zeros(int(total * SR) + 1)

    n = int(0.32 * SR)
    t = np.arange(n) / SR
    kick = np.sin(2 * np.pi * (48 * t + 26 * (1 - np.exp(-t * 34)) / 3.4)) * _env(n, .001, .11)
    n = int(0.22 * SR)
    noise = rng.standard_normal(n)
    clap = (noise - _lowpass(noise, 900)) * _env(n, .001, .055)
    n = int(0.06 * SR)
    noise = rng.standard_normal(n)
    hat = (noise - _lowpass(noise, 7000)) * _env(n, .0005, .016)

    roots = [55.0, 43.65, 65.41, 49.0]          # Am F C G
    chords = [(220.0, 261.6, 329.6), (174.6, 220.0, 261.6), (261.6, 329.6, 392.0), (196.0, 246.9, 293.7)]

    t0 = 0.0
    for name, bars in arrangement:
        for b in range(bars):
            s = t0 + b * bar
            root, chord = roots[b % 4], chords[b % 4]
            nb = int(bar * SR)
            tb = np.arange(nb) / SR
            if name in ("intro", "break"):
                pad = sum(_saw(f, nb, .004) for f in chord) / 3
                _add(out, s, _lowpass(pad, 900) * np.minimum(1, tb / .4), .22)
                if name == "intro" and b >= 2:
                    for q in range(8):
                        _add(out, s + q * beat / 2, hat, .10)
            elif name == "build":
                prog = (b + tb / bar) / bars
                pad = sum(_saw(f, nb, .006) for f in chord) / 3
                _add(out, s, pad * (.10 + .20 * prog), .7)
                riser = rng.standard_normal(nb) * prog ** 2
                _add(out, s, riser - _lowpass(riser, 2500), .10)
                div = 1 if b < bars // 2 else (2 if b < bars - 1 else 4)
                for q in range(4 * div):
                    _add(out, s + q * beat / div, clap, .16 + .25 * (b / bars))
            elif name == "drop":
                for q in range(4):
                    _add(out, s + q * beat, kick, .95)
                    _add(out, s + (q + .5) * beat, hat, .28)
                    if q % 2:
                        _add(out, s + q * beat, clap, .45)
                duck = 1 - .85 * np.exp(-((tb % beat) / .11))
                bass = _lowpass(_saw(root, nb, .004), 420) * duck
                gate = ((tb / (beat / 4)).astype(int) % 4 != 0)
                lead = sum(_saw(f * 2, nb, .008) for f in chord) / 3 * duck * (.5 + .5 * gate)
                _add(out, s, bass, .55)
                _add(out, s, lead, .24)
        t0 += bars * bar

    out = np.tanh(out * 1.1)
    return (out / (np.abs(out).max() + 1e-9) * .92).astype(np.float32)


def write_demo_track(path: str | Path, bpm: float = 128.0, arrangement=None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (synth_demo_track(bpm, arrangement) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return path
