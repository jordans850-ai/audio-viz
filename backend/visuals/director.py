"""
The director: turns song structure into an edit.

It reads the section map (intro / build / drop / break …) and produces a shot list: which
scene, for how many bars, with what camera move and how to get into it. Cuts always land
on the beat grid. The same track, theme and seed always give the same edit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .scenes import SCENES, Move

MODES = {
    "music-video": "Edited like a film: story shots, letterbox, transitions on the bar",
    "rave": "Full-frame club visuals: lasers, tunnels, LED walls, kaleidoscopes",
    "race": "Continuous night racing with nitro on the drop",
    "loop": "One seamless loop from a BPM, no audio needed",
}

RAVE_POOL = ["stage", "tunnel_panels", "kaleido", "tunnel_rails", "stage", "tunnel_rings"]
RACE_POOL = ["circuit", "circuit_low", "street_low", "circuit"]

# Bars per shot, by mode then section
PACE = {
    "music-video": {"intro": 4, "verse": 4, "break": 4, "build": 2, "drop": 2, "outro": 8},
    "rave": {"intro": 8, "verse": 8, "break": 8, "build": 4, "drop": 4, "outro": 8},
    "race": {"intro": 8, "verse": 6, "break": 8, "build": 4, "drop": 4, "outro": 8},
}
MOVES = {
    "intro": ["push", "crane_down", "pan_r"], "verse": ["push", "pan_l", "pan_r", "orbit", "handheld"],
    "break": ["pull", "crane_up", "pan_l", "orbit"], "build": ["push", "push_hard", "dutch"],
    "drop": ["push_hard", "handheld", "roll", "pull", "dutch"], "outro": ["pull", "crane_up"],
}
TRANSITIONS = {
    "intro": ["dissolve"], "verse": ["cut", "cut", "whip", "dissolve"], "break": ["dissolve", "leak"],
    "build": ["cut", "zoom"], "drop": ["cut", "flash", "whip", "glitch", "zoom"], "outro": ["dissolve", "leak"],
}


@dataclass
class Shot:
    start: float
    end: float
    scene: str
    section: str
    move: str
    transition: str = "cut"           # how we enter this shot
    trans_len: float = 0.0
    seed: int = 0
    level: float = .5
    plate: int | None = None          # index into supplied stills, when scene == "plate"

    def as_dict(self) -> dict:
        return {"start": round(self.start, 3), "end": round(self.end, 3), "scene": self.scene, "section": self.section,
                "move": self.move, "transition": self.transition}


@dataclass
class Edit:
    shots: list[Shot]
    flashes: list[tuple[float, float]] = field(default_factory=list)     # (time, strength)
    shocks: list[tuple[float, float]] = field(default_factory=list)      # shockwave bursts

    def at(self, t: float) -> int:
        lo, hi = 0, len(self.shots) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.shots[mid].start <= t + 1e-6:
                lo = mid
            else:
                hi = mid - 1
        return lo


def limit_rate(events: list, min_gap: float) -> list:
    """Thin time-ordered (time, strength) events to at most one per min_gap, keeping the strongest."""
    out: list = []
    for e in sorted(events, key=lambda e: e[0]):
        if out and e[0] - out[-1][0] < min_gap:
            if e[1] > out[-1][1] and (len(out) < 2 or e[0] - out[-2][0] >= min_gap):
                out[-1] = e
        else:
            out.append(e)
    return out


def plan(timeline, theme: dict, mode: str, seed: int = 0, strobe: str = "safe", scene: str | None = None,
         n_plates: int = 0) -> Edit:
    """Build the edit for `timeline` (an analysis.timeline.Timeline)."""
    rng = np.random.default_rng([seed, 77])
    t0, t1 = timeline.start, timeline.start + timeline.duration
    if mode == "loop":
        name = scene or theme["scenes"][0]
        return Edit([Shot(t0, t1, name, "verse", "breathe", "cut", seed=int(rng.integers(1 << 30)), level=.8)])

    pool = {"rave": RAVE_POOL, "race": RACE_POOL}.get(mode) or list(theme["scenes"])
    if mode == "rave":
        # Fold the theme's own worlds in between the club staples
        own = [s for s in theme["scenes"] if s not in RAVE_POOL]
        pool = [x for i, s in enumerate(RAVE_POOL) for x in ([s, own[i // 2]] if i % 2 and i // 2 < len(own) else [s])]
    if scene:
        pool = [scene]

    # Quarter-bar grid, so even the fastest cuts stay on a beat
    bars = timeline.downbeats
    if len(bars) < 2:
        bars = np.arange(t0, t1 + 2, 2.0)
    pace = PACE.get(mode, PACE["music-video"])

    shots: list[Shot] = []
    drop_count, pick = 0, 0
    last = None
    for sec in timeline.sections:
        a, b = max(sec["start"], t0), min(sec["end"], t1)
        if b - a < .05:
            continue
        kind = sec["kind"]
        inner = [float(x) for x in bars if a + .3 < x < b - .3]
        edges = [a]
        if kind == "build" and mode == "music-video" and len(inner) >= 3:
            # Accelerate into the drop: long, shorter, one bar, half bar
            step, k = max(2, (len(inner) + 1) // 2), 0
            while k + step <= len(inner):
                k += step
                edges.append(inner[k - 1])
                step = max(1, step // 2)
            if b - edges[-1] > 1.6:
                edges.append((edges[-1] + b) / 2)
        else:
            n = pace[kind]
            edges += inner[n - 1::n]
        if len(edges) > 1 and b - edges[-1] < .8 * (float(np.median(np.diff(bars))) if kind != "build" else .5):
            edges.pop()
        edges.append(b)

        if kind == "drop":
            drop_count += 1
            # Each drop alternates between two worlds so it reads as one set piece
            ab = [pool[(drop_count - 1) % len(pool)], pool[drop_count % len(pool)]]
            if ab[0] == last:
                # The biggest cut in the song must go somewhere new
                ab[0] = next((x for x in pool[drop_count % len(pool):] + pool if x != last), ab[0])
                if ab[1] == ab[0]:
                    ab[1] = last
        for i, (s, e) in enumerate(zip(edges[:-1], edges[1:])):
            if kind == "drop":
                name = ab[i % 2] if i % 6 != 5 else pool[(drop_count + 1) % len(pool)]
            else:
                name = pool[pick % len(pool)]
                pick += 1
                if name == last and len(pool) > 1:
                    name = pool[pick % len(pool)]
                    pick += 1
            last = name
            first = not shots
            if first:
                tr = "fade"
            elif kind == "drop" and i == 0:
                tr = "flash"
            else:
                tr = str(rng.choice(TRANSITIONS[kind]))
            if mode == "race" and tr in ("glitch", "leak"):
                tr = "whip"
            tl = {"cut": 0, "flash": 0, "fade": 1.2, "whip": .26, "zoom": .34, "glitch": .22, "leak": .7,
                  "dissolve": min(1.0, .35 * (e - s))}[tr]
            if tr == "dissolve":
                tl = min(tl, .4 * (shots[-1].end - shots[-1].start))
            shots.append(Shot(s, e, name, kind, str(rng.choice(MOVES[kind])), tr, float(tl),
                              int(rng.integers(1 << 30)), sec["level"]))
    if not shots:
        shots = [Shot(t0, t1, pool[0], "verse", "push", "fade", 1.0, seed, .6)]
    shots[0].start, shots[-1].end = t0, t1

    # Supplied stills: open each drop's second shot, then spread through the rest of the edit
    if n_plates:
        slots = [i for i, s in enumerate(shots) if s.section == "drop" and i and shots[i - 1].section == "drop"][::3]
        slots += [i for i in range(1, len(shots), 4) if i not in slots]
        slots = slots or [len(shots) - 1]
        want = max(n_plates, len(shots) // 5)
        for n, i in enumerate(sorted(slots[:want])):
            shots[i].scene, shots[i].plate = "plate", n % n_plates

    drops = [s["start"] for i, s in enumerate(timeline.sections)
             if s["kind"] == "drop" and (not i or timeline.sections[i - 1]["kind"] != "drop") and t0 <= s["start"] < t1]
    shocks = [(d, 1.0) for d in drops]
    flashes = [(d, 1.0) for d in drops] + [(s.start, .55) for s in shots if s.transition == "flash" and s.start not in drops]
    if mode in ("rave", "music-video"):
        for s in timeline.sections:
            if s["kind"] == "drop":
                b = [x for x in timeline.downbeats if s["start"] + 1 < x < s["end"]]
                shocks += [(x, .45) for x in b[1::2]]
                if mode == "rave":
                    flashes += [(x, .35) for x in b[::2]]
    if strobe == "full":
        # Classic strobe: eighth notes through the last bar of a build and the first of a drop
        beat = 60.0 / timeline.tempo
        for d in drops:
            flashes += [(d + k * beat / 2, .7) for k in range(-8, 8)]
    elif strobe == "off":
        flashes = []
    if strobe != "full":
        flashes = limit_rate([(t, v * .55) for t, v in flashes], SAFE_GAP)
    return Edit(shots, [f for f in flashes if t0 <= f[0] < t1], [s for s in shocks if t0 <= s[0] < t1])


# Broadcast and WCAG guidance: no more than three general flashes in any one second.
SAFE_GAP = .36


# ─── camera moves ────────────────────────────────────────────────────────────

def _ease(u: float) -> float:
    return u * u * (3 - 2 * u)


def camera(shot: Shot, t: float, loop_len: float | None = None) -> Move:
    """Evaluate a shot's camera move at time t."""
    dur = max(shot.end - shot.start, 1e-3)
    u = max((t - shot.start) / dur, 0.0)
    # Past the end (while dissolving out) keep drifting at the exit speed instead of freezing
    e = .5 * u + .5 * _ease(u) if u <= 1 else 1 + .5 * (u - 1)
    amt = min(1.0, .45 + dur / 9)                  # longer shots travel further
    s = 1 if shot.seed & 1 else -1
    c = 2 * e - 1                                  # -1 → 1
    k = shot.move
    if k == "push":
        return Move(zoom=1.0 + .16 * amt * e, roll=.012 * s * c)
    if k == "push_hard":
        return Move(zoom=1.0 + .34 * amt * e * e, roll=.02 * s * c)
    if k == "pull":
        return Move(zoom=1.22 - .22 * amt * e, lift=.3 * c)
    if k in ("pan_l", "pan_r"):
        d = 1 if k == "pan_r" else -1
        return Move(zoom=1.05, yaw=.11 * amt * c * d, side=.5 * c * d)
    if k == "crane_up":
        return Move(zoom=1.03, lift=c * amt, pitch=-.03 * c * amt)
    if k == "crane_down":
        return Move(zoom=1.03, lift=-c * amt, pitch=.03 * c * amt)
    if k == "orbit":
        return Move(zoom=1.06, yaw=.07 * amt * c * s, side=-1.0 * c * s, roll=.02 * c * s)
    if k == "roll":
        return Move(zoom=1.10, roll=.16 * amt * c * s)
    if k == "dutch":
        return Move(zoom=1.10 + .08 * e, roll=(.09 + .03 * c) * s)
    if k == "breathe":
        w = 2 * math.pi * (t - shot.start) / (loop_len or dur)
        return Move(zoom=1.03 + .03 * math.sin(w), side=.35 * math.sin(w), lift=.25 * math.cos(w))
    # handheld: slow, irregular drift
    a, b = t * 1.3 + shot.seed % 50, t * 1.7 + shot.seed % 31
    return Move(zoom=1.08, yaw=.014 * math.sin(a) + .008 * math.sin(a * 2.3), pitch=.010 * math.sin(b),
                roll=.012 * math.sin(a * .7), side=.3 * math.sin(b * .6))


def scene_names() -> list[str]:
    return list(SCENES)
