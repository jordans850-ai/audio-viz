"""
Audio Analysis Module

Extracts everything the director and renderer need from a track:

  * tempo, beats and bar positions (downbeats)
  * separate kick / snare / hat onsets, so each can drive a different effect
  * energy, spectral flux, brightness and low/mid/high band envelopes
  * a 32-band spectrogram for LED walls and equaliser geometry
  * song structure — intro / verse / build / drop / break / outro — which is what
    lets the edit breathe in the quiet parts and cut hard on the drop

Analysis runs at 22.05 kHz mono: every feature used here lives below 11 kHz, and it
keeps a 10-minute track inside a small container's memory.
"""

from __future__ import annotations

import json

import librosa
import numpy as np
from numba import njit

ANALYSIS_SR = 22050
N_BANDS = 32
# Spectral flux peaks this long after a transient actually starts (measured on known audio)
ONSET_LAG = .035


def _normalize(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        return arr
    lo, hi = np.percentile(arr, 2), np.percentile(arr, 99.5)
    if hi - lo < 1e-9:
        return np.zeros_like(arr)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def _smooth(x: np.ndarray, n: int) -> np.ndarray:
    n = max(1, int(n))
    if n == 1 or len(x) < 2:
        return x
    k = np.hanning(n + 2)[1:-1]
    pad = np.pad(x, (n // 2, n - 1 - n // 2), mode="edge")
    return np.convolve(pad, k / k.sum(), mode="valid")


@njit(cache=True)
def _best_grid(env, rate, cand):
    """(bpm, phase) of the evenly spaced grid with the highest mean onset strength."""
    best, out = -1.0, (cand[0], 0.0)
    n = len(env)
    for bpm in cand:
        step = 60.0 / bpm * rate
        ph = 0.0
        while ph < step:
            tot, cnt, x = 0.0, 0, ph
            while x < n - 1:
                k = int(x)
                tot += env[k] + (env[k + 1] - env[k]) * (x - k)
                cnt += 1
                x += step
            if tot / cnt > best:
                best, out = tot / cnt, (bpm, ph / rate)
            ph += .5
    return out


class AudioAnalyzer:
    """Analyze an audio file and extract visual-reactive features."""

    def __init__(self, audio_path: str, hop_length: int = 512, n_fft: int = 2048):
        self.audio_path = str(audio_path)
        self.hop_length = hop_length
        self.n_fft = n_fft
        self._y = None
        self._sr = None

    def load(self):
        if self._y is None:
            self._y, self._sr = librosa.load(self.audio_path, sr=ANALYSIS_SR, mono=True)
        return self._y, self._sr

    def analyze(self) -> dict:
        y, sr = self.load()
        if len(y) < sr // 2:
            raise ValueError("Audio is too short to analyse (need at least half a second).")
        hop = self.hop_length
        duration = len(y) / sr

        S = np.abs(librosa.stft(y, n_fft=self.n_fft, hop_length=hop)).astype(np.float32)
        freqs = librosa.fft_frequencies(sr=sr, n_fft=self.n_fft)
        times = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=hop)
        fps = sr / hop

        def band(lo, hi):
            m = (freqs >= lo) & (freqs < hi)
            return S[m].mean(axis=0) if m.any() else np.zeros(S.shape[1])

        rms = librosa.feature.rms(S=S, frame_length=self.n_fft)[0]
        low, mid, high = band(20, 250), band(250, 2000), band(2000, 11000)
        centroid = librosa.feature.spectral_centroid(S=S, sr=sr)[0]

        # ── Beats ─────────────────────────────────────────────────────
        onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
        tempo, beat_frames = librosa.beat.beat_track(
            onset_envelope=onset_env, sr=sr, hop_length=hop, trim=False)
        tempo = float(np.atleast_1d(tempo)[0])
        beats = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop)
        if not np.isfinite(tempo) or tempo < 30 or len(beats) < 4:
            # Beatless material: fall back to a steady grid so cuts still have a pulse.
            tempo = 120.0
            beats = np.arange(0.0, duration, 0.5)
        beats, tempo = self._steady_grid(np.asarray(beats, float), tempo, onset_env, times[:len(onset_env)])
        beats = np.maximum(self._extend_beats(beats, duration, tempo) - ONSET_LAG, 0.0)

        # ── Drum-ish onsets ───────────────────────────────────────────
        kicks = self._band_hits(S, freqs, 30, 130, fps, times)
        snares = self._band_hits(S, freqs, 1200, 5000, fps, times)
        hats = self._band_hits(S, freqs, 6500, 11000, fps, times, min_gap=.07)

        beats, downbeats = self._downbeats(beats, tempo, low, times)
        spectrum = self._log_spectrum(S, freqs)

        energy = _normalize(_smooth(rms, fps * .10))
        sections = self._sections(downbeats, duration, times, rms, low, high, S)

        onset_frames = librosa.onset.onset_detect(
            onset_envelope=onset_env, sr=sr, hop_length=hop, backtrack=False)
        onset_n = _normalize(onset_env)

        return {
            "sample_rate": int(sr),
            "duration": float(duration),
            "tempo": tempo,
            "beats": [float(b) for b in beats],
            "beat_frames": [int(b) for b in np.atleast_1d(beat_frames)],
            "downbeats": [float(b) for b in downbeats],
            "onsets": librosa.frames_to_time(onset_frames, sr=sr, hop_length=hop).tolist(),
            "onset_strengths": onset_n[onset_frames].tolist(),
            "kicks": kicks, "snares": snares, "hats": hats,
            "feature_rate": float(fps),
            "energy": energy.tolist(),
            "energy_times": times.tolist(),
            "spectral_centroid": _normalize(centroid).tolist(),
            "spectral_flux": onset_n.tolist(),
            "low_band": _normalize(low).tolist(),
            "mid_band": _normalize(mid).tolist(),
            "high_band": _normalize(high).tolist(),
            "spectrum": spectrum,                 # (n_frames, N_BANDS) float32 array
            "sections": sections,
            "drops": [s["start"] for s in sections if s["kind"] == "drop"],
        }

    # ── helpers ────────────────────────────────────────────────────────────

    @staticmethod
    def _steady_grid(beats: np.ndarray, tempo: float, env: np.ndarray, times: np.ndarray) -> tuple[np.ndarray, float]:
        """
        The tracker quantises beats to 23 ms hops, which skews the tempo and makes cuts jitter.
        Programmed music has one constant tempo, so search tempo and phase together for the
        straight grid that collects the most onset energy. It must hold up in every stretch
        of the song; live or tempo-changing material fails that and keeps the tracked beats.
        """
        if len(beats) < 16:
            return beats, tempo
        rate, span = 1.0 / (times[1] - times[0]), float(times[-1])
        base = 60.0 / float(np.median(np.diff(beats)))
        cand = np.arange(base * .96, base * 1.04, base * .012 / span)     # ≤12 ms drift between steps
        bpm, phase = _best_grid(env.astype(np.float64), rate, cand)
        grid = np.arange(phase, span, 60.0 / bpm)
        peak = np.maximum(env, np.maximum(np.roll(env, 1), np.roll(env, -1)))
        want, got = np.interp(beats, times, peak), np.interp(grid, times, peak)
        cuts = np.linspace(0, span, 7)
        for a, b in zip(cuts[:-1], cuts[1:]):
            w, g = want[(beats >= a) & (beats < b)], got[(grid >= a) & (grid < b)]
            if len(w) and len(g) and w.mean() > .25 * want.mean() and g.mean() < .75 * w.mean():
                return beats, tempo
        return grid, bpm

    @staticmethod
    def _extend_beats(beats: np.ndarray, duration: float, tempo: float) -> np.ndarray:
        """Continue the beat grid to both ends of the track."""
        beats = np.asarray(beats, dtype=float)
        step = float(np.median(np.diff(beats))) if len(beats) > 2 else 60.0 / tempo
        head = np.arange(beats[0] - step, 0, -step)[::-1]
        tail = np.arange(beats[-1] + step, duration, step)
        return np.concatenate([head, beats, tail])

    @staticmethod
    def _band_hits(S, freqs, lo, hi, fps, times, min_gap: float = .14) -> list:
        """Peak-pick positive flux in one band → [[time, strength 0..1], …]."""
        m = (freqs >= lo) & (freqs < hi)
        if not m.any():
            return []
        # Compress relative to the loudest moments, so quiet pads can't pass for drum hits
        lg = np.log1p(S[m] * (6.0 / (np.percentile(S[m].max(axis=0), 99) + 1e-9)))
        flux = np.maximum(0, np.diff(lg, axis=1, prepend=lg[:, :1])).mean(axis=0)
        peak = np.percentile(flux, 99.5)
        if peak < 1e-4:
            return []
        flux = np.clip(flux / peak, 0, 1)
        local = _smooth(flux, fps * .6)
        gap = max(1, int(min_gap * fps))
        idx = librosa.util.peak_pick(flux, pre_max=gap // 2 + 1, post_max=gap // 2 + 1,
                                     pre_avg=gap, post_avg=gap, delta=.08, wait=gap)
        return [[max(0.0, float(times[i]) - ONSET_LAG), float(flux[i])] for i in idx if flux[i] > max(.22, local[i] * 1.5)]

    @staticmethod
    def _downbeats(beats, tempo, low, times) -> tuple[np.ndarray, np.ndarray]:
        """
        Assume 4/4 and choose the phase with the strongest low-end change: large jumps in
        bass nearly always land on a bar line. Fast genres are often tracked at half tempo
        with the grid sitting on the snare, so slow tempos also try the half-beat positions.
        Returns (beats, downbeats), with beats moved onto the winning positions.
        """
        beats = np.asarray(beats)
        if len(beats) < 8:
            return beats, beats[::4]
        step = float(np.median(np.diff(beats)))
        area = np.concatenate([[0.0], np.cumsum(low)]) * (times[1] - times[0])
        at = np.append(times, 2 * times[-1] - times[-2]) + ONSET_LAG * .3

        def best(b):
            # Mean bass over the beat after, minus the beat before: peaks exactly at a change
            lo, hi = np.maximum(b - step, 0), np.minimum(b + step, times[-1])
            jump = np.abs(np.interp(hi, at, area) - 2 * np.interp(b, at, area) + np.interp(lo, at, area)) / step
            score = [np.sum(jump[p::4] ** 2) / len(jump[p::4]) for p in range(4)]
            return max(score), int(np.argmax(score))

        top, phase = best(beats)
        if tempo < 100:
            half = np.append(beats[:-1] + np.diff(beats) / 2, beats[-1])
            if beats[0] > step * .45:
                half = np.insert(half, 0, max(0.0, beats[0] - step / 2))
            alt, alt_phase = best(half)
            if alt > top * 1.1:
                beats, phase = half, alt_phase
        return beats, beats[phase::4]

    @staticmethod
    def _log_spectrum(S, freqs) -> np.ndarray:
        edges = np.geomspace(35, 10500, N_BANDS + 1)
        out = np.zeros((S.shape[1], N_BANDS), dtype=np.float32)
        for k in range(N_BANDS):
            m = (freqs >= edges[k]) & (freqs < edges[k + 1])
            if not m.any():
                m = np.zeros_like(freqs, bool)
                m[np.argmin(np.abs(freqs - edges[k]))] = True
            v = np.log1p(S[m].max(axis=0) * 4.0)
            out[:, k] = v / (np.percentile(v, 99) + 1e-6)
        return np.clip(out, 0, 1.15)

    @staticmethod
    def _sections(downbeats, duration, times, rms, low, high, S) -> list[dict]:
        """
        Bar-level structure detection. Bars are described by loudness, bass, treble and
        coarse timbre; boundaries come from a checkerboard novelty curve, and labels from
        each block's level relative to the rest of the song and to its neighbours.
        """
        edges = [0.0] + [float(d) for d in downbeats if .4 < d < duration - .4] + [float(duration)]
        n = len(edges) - 1
        if n < 4:
            return [{"start": 0.0, "end": float(duration), "kind": "verse", "level": .6}]

        def per_bar(x):
            return np.array([x[(times >= a) & (times < b)].mean() if ((times >= a) & (times < b)).any() else 0
                             for a, b in zip(edges[:-1], edges[1:])])

        r, l, h = (_normalize(per_bar(v)) for v in (rms, low, high))
        nb = 12
        chunks = np.array_split(np.log1p(S), nb, axis=0)
        timbre = np.stack([_normalize(per_bar(c.mean(axis=0))) for c in chunks], axis=1)
        F = np.concatenate([np.stack([r * 1.5, l * 2.5, h], axis=1), timbre * .6], axis=1)

        w = 4 if n >= 24 else 2
        nov = np.zeros(n)
        for i in range(1, n):
            a, b = F[max(0, i - w):i].mean(axis=0), F[i:min(n, i + w)].mean(axis=0)
            nov[i] = np.linalg.norm(a - b)
        thr = max(.45, nov.mean() + .5 * nov.std())
        bounds = [0]
        for i in range(1, n):
            lo_, hi_ = max(1, i - 1), min(n, i + 2)
            if nov[i] >= thr and nov[i] == nov[lo_:hi_].max() and i - bounds[-1] >= 2:
                bounds.append(i)
        bounds.append(n)
        if len(bounds) > 2 and bounds[-1] - bounds[-2] < 2:
            bounds.pop(-2)

        # Very long uniform stretches still deserve a change of scenery.
        split = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            while b - a > 24:
                split.append(a)
                a += 16
            split.append(a)
        bounds = split + [n]

        blocks = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            blocks.append({"a": a, "b": b, "r": r[a:b].mean(), "l": l[a:b].mean(), "h": h[a:b].mean(),
                           "slope": float(np.polyfit(np.arange(b - a), r[a:b] + h[a:b], 1)[0]) if b - a > 1 else 0.})
        loud = np.median([k["l"] + k["r"] for k in blocks])
        top = max(k["l"] + k["r"] for k in blocks)

        for i, k in enumerate(blocks):
            lev = k["l"] + k["r"]
            prev = blocks[i - 1]["l"] + blocks[i - 1]["r"] if i else 0.
            nxt = blocks[i + 1]["l"] + blocks[i + 1]["r"] if i + 1 < len(blocks) else 0.
            if lev > .72 * top and lev > prev + .35:
                k["kind"] = "drop"
            elif lev > .72 * top and i and blocks[i - 1].get("kind") == "drop":
                k["kind"] = "drop"
            elif nxt > lev + .35 and nxt > .72 * top and (k["b"] - k["a"]) <= 8 and i:
                k["kind"] = "build"
            elif i == 0 and lev < loud + .1:
                k["kind"] = "intro"
            elif i == len(blocks) - 1 and lev < loud:
                k["kind"] = "outro"
            elif lev < .45 * top:
                k["kind"] = "break"
            else:
                k["kind"] = "verse"

        # A quiet block that runs straight into a drop is only a "build" near its end.
        out = []
        for i, k in enumerate(blocks):
            nxt_drop = i + 1 < len(blocks) and blocks[i + 1]["kind"] == "drop"
            n_bars = k["b"] - k["a"]
            long_build = k["kind"] == "build" and n_bars >= 7
            if nxt_drop and (long_build or (k["kind"] in ("break", "verse", "intro") and n_bars >= 4)):
                m = k["b"] - (4 if n_bars >= 7 else 2)
                out.append({**k, "b": m, "kind": "break" if long_build else k["kind"]})
                out.append({**k, "a": m, "kind": "build"})
            else:
                out.append(k)

        return [{"start": edges[k["a"]], "end": edges[k["b"]], "kind": k["kind"],
                 "level": float(np.clip((k["l"] + k["r"]) / max(top, 1e-6), 0, 1))} for k in out]

    def save_analysis(self, out_path: str):
        data = self.analyze()
        serialisable = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in data.items()}
        with open(out_path, "w") as f:
            json.dump(serialisable, f, indent=2)
        return data
