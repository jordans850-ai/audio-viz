"""
Visual engine: renders the director's edit, one frame at a time.

Per frame: scene shader → particles → lens → optics → title → develop. Light stays in
linear HDR float until the final step. Frames are yielded, never collected, so memory use
is flat regardless of track length or resolution.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Iterator, Optional

import cv2
import numpy as np

from ..analysis.timeline import Timeline
from . import post
from .flash_guard import FlashGuard
from .director import Edit, camera, limit_rate, plan, SAFE_GAP
from .noise import fractal_noise
from .scenes import SCENES, Particles, Plate
from .themes import THEME_PRESETS, infer_theme, linear_palette
from .titles import TitleCard

__all__ = ["VisualEngine", "RenderSettings", "infer_theme", "THEME_PRESETS", "QUALITY"]

# Shader resolution relative to output, and maximum motion-blur samples
QUALITY = {"draft": (.5, 5), "standard": (.667, 8), "master": (1.0, 14)}

ANAMORPHIC = 2.39


@dataclass
class RenderSettings:
    width: int = 1920
    height: int = 1080
    fps: float = 24
    theme: str = "cosmic-space"
    mode: str = "music-video"          # music-video | rave | race | loop
    look: str = "auto"
    quality: str = "standard"
    intensity: float = 1.0             # 0 calm … 1.5 extreme; scales every reactive effect
    strobe: str = "safe"               # safe (≤3 full-frame flashes/s) | off | full
    letterbox: Optional[bool] = None   # None: on for landscape music videos
    title: str = ""
    artist: str = ""
    scene: Optional[str] = None        # force one scene
    seed: int = 1
    fade_ends: bool = True


class VisualEngine:
    def __init__(self, settings: RenderSettings, timeline: Timeline, plates: Optional[list] = None):
        s = self.s = settings
        self.tl = timeline
        self.theme = infer_theme(s.theme)
        self.pal = linear_palette(self.theme)
        self.T = fractal_noise()
        self.look = post.LOOKS.get(s.look) or post.LOOKS[self.theme["look"]]
        self.lut = post.build_lut(self.look)

        if s.strobe != "full":
            # Whole-frame brightness follows kicks and snares, so rate-limit those as well.
            from ..analysis.timeline import _hits_to_env
            self._limit_hits(_hits_to_env)

        bars = s.letterbox if s.letterbox is not None else s.mode == "music-video"
        active = s.height
        if bars and s.width / s.height < ANAMORPHIC - .02 and s.width > s.height:
            active = int(round(s.width / ANAMORPHIC / 2)) * 2
        self.active_h = active
        self.y_off = (s.height - active) // 2

        scale, self.max_taps = QUALITY.get(s.quality, QUALITY["standard"])
        self.sw = max(64, int(round(s.width * scale / 2)) * 2)
        self.sh = max(36, int(round(active * scale / 2)) * 2)

        self.plates = plates or []
        self.edit: Edit = plan(timeline, self.theme, s.mode, s.seed, s.strobe, s.scene, len(self.plates))
        self.particles = Particles(self.theme["particles"], self.sw, self.sh, self.pal, s.seed)
        self._scenes: OrderedDict[int, object] = OrderedDict()
        self._full = np.zeros((active, s.width, 3), np.float32)
        t0 = timeline.start
        self.card = TitleCard(s.title, s.artist, s.width, active, s.mode == "music-video", t0 + 1.0) \
            if s.mode != "loop" and timeline.duration > 6 else None

    def _limit_hits(self, to_env):
        tl = self.tl
        for name, decay in (("kick", .13), ("snare", .10)):
            env = getattr(tl, name)
            rising = np.where((env[1:] > env[:-1] + .05))[0] + 1
            ev = limit_rate([(float(tl.t[i]), float(env[i])) for i in rising], SAFE_GAP)
            setattr(tl, name, to_env(ev, tl.t, decay))

    # ── sequencing ─────────────────────────────────────────────────────────

    @property
    def n_frames(self) -> int:
        return getattr(self.tl, "loop_frames", self.tl.n) if self.s.mode == "loop" else self.tl.n

    def frames(self) -> Iterator[np.ndarray]:
        """Yield uint8 RGB frames in order. The returned array is reused between iterations."""
        n = self.n_frames
        cross = 0
        if self.s.mode == "loop":
            cross = min(self.tl.n - n, n // 2, int(round(60 / self.tl.tempo * self.s.fps)))
        guard = FlashGuard() if self.s.strobe != "full" else None
        for i in range(n):
            img = self.render_frame(i)
            if i < cross:
                # Frame n+i continues straight on from the loop's last frame. Dissolving from it
                # into frame i makes the wrap-around invisible.
                a = i / cross
                a = a * a * (3 - 2 * a)
                img = cv2.addWeighted(self.render_frame(n + i), 1 - a, img, a, 0)
            yield guard(img, i / self.s.fps) if guard else img

    def storyboard(self, limit: int = 24) -> list[dict]:
        """The shot list, with the frame index that best represents each shot."""
        out = []
        for s in self.edit.shots[:limit]:
            t = s.start + min(.62 * (s.end - s.start), 2.5)
            out.append({**s.as_dict(), "frame": int(np.clip((t - self.tl.start) * self.s.fps, 0, self.tl.n - 1))})
        return out

    # ── one frame ──────────────────────────────────────────────────────────

    def _scene(self, idx: int):
        if idx in self._scenes:
            self._scenes.move_to_end(idx)
            return self._scenes[idx]
        shot = self.edit.shots[idx]
        rng = np.random.default_rng(shot.seed)
        cls = Plate if shot.scene == "plate" else SCENES[shot.scene]
        sc = cls(self.sw, self.sh, self.T, self.pal, rng, self.s.fps)
        if shot.scene == "plate":
            sc.set_image(self.plates[shot.plate])
        self._scenes[idx] = sc
        while len(self._scenes) > 2:
            self._scenes.popitem(last=False)
        return sc

    def _shoot(self, idx: int, f, t: float):
        shot = self.edit.shots[idx]
        buf = np.zeros((self.sh, self.sw, 3), np.float32)
        loop = self.n_frames / self.s.fps if self.s.mode == "loop" else None
        scene = self._scene(idx)
        li = scene.render(buf, f, camera(shot, t, loop))
        if scene.particles:
            self.particles.draw(buf, f)
        return buf, li

    def render_frame(self, i: int) -> np.ndarray:
        s, tl, fx = self.s, self.tl, self.s.intensity
        f = tl.frame(i)
        t = float(tl.t[min(i, tl.n - 1)])
        shots = self.edit.shots
        idx = self.edit.at(t)
        shot = shots[idx]
        lvl = .35 + .65 * f.energy

        hdr, li = self._shoot(idx, f, t)
        since = t - shot.start
        if shot.transition == "dissolve" and idx and since < shot.trans_len:
            prev, _ = self._shoot(idx - 1, f, t)
            a = since / shot.trans_len
            a = a * a * (3 - 2 * a)
            hdr = cv2.addWeighted(prev, 1 - a, hdr, a, 0)

        # ── lens ──
        L = post.LensState(t=t, seed=(i * 7919 + s.seed) & 0x7FFFFFFF, vhs=self.look.vhs, heat=li.heat * (.5 + .5 * fx))
        punch = fx * (.020 * f.kick * lvl + .055 * f.impact)
        L.zoom = 1.03 + punch
        amp = fx * (.0028 * f.kick * lvl + .013 * f.impact + .0045 * f.tension ** 3)
        L.dx = amp * (math.sin(t * 57) + .6 * math.sin(t * 91 + 1)) + .0010 * math.sin(t * 1.9)
        L.dy = amp * (math.sin(t * 63 + 2) + .6 * math.sin(t * 83)) + .0010 * math.sin(t * 2.3 + 1)
        L.roll = amp * .5 * math.sin(t * 49 + 1)
        L.ca = .0022 + fx * (.0030 * f.kick * lvl + .0085 * f.impact)
        L.blur = .010 * max(f.speed - .5, 0) + .12 * fx * f.impact
        if li.rays:
            L.cx, L.cy = (float(np.clip(v, -.4, .4)) for v in li.rays[0][:2])
        for ts, st in self.edit.shocks:
            a = t - ts
            if 0 <= a < .75:
                L.shock_r, L.shock = .03 + 1.9 * a, st * fx * .042 * (1 - a / .75) ** 1.4

        fade, leak = 1.0, 0.0
        for k, sgn in ((idx, 1), (idx + 1, -1)):
            if k >= len(shots) or k == 0:
                continue
            tr, n = shots[k].transition, shots[k].trans_len
            d = abs(t - shots[k].start)
            if tr in ("whip", "zoom", "glitch", "leak") and d < n / 2:
                w = 1 - d / (n / 2)
                if tr == "whip":
                    side = 1 if shots[k].seed & 2 else -1
                    L.whip += side * .42 * w * w
                    L.dx += -sgn * side * .16 * w * w
                    L.zoom *= 1 + .16 * w * w
                elif tr == "zoom":
                    L.blur += .42 * w * w
                    L.zoom *= 1 + (.55 if sgn < 0 else .30) * w * w
                elif tr == "glitch":
                    L.glitch = max(L.glitch, w * min(1.0, .5 + .5 * fx))
                else:
                    leak = max(leak, w)
            if tr == "flash" and shots[k].section == "drop" and sgn < 0 and d < .13 and fx > 0:
                fade = min(fade, .06 + .94 * (d / .13))        # breath of black before the hit
        # Tension closes the frame down so the drop has somewhere to go
        fade *= 1 - .30 * min(fx, 1) * f.tension ** 2
        if s.mode != "loop" and s.fade_ends:
            t0, t1 = tl.start, tl.start + tl.duration
            fade *= min(1.0, (t - t0 + 1 / s.fps) / 1.0) * min(1.0, max(0.0, (t1 - t) / min(1.6, tl.duration * .1)))

        full = self._full
        post.apply_lens(full, hdr, self.T, L, self.max_taps)

        # ── optics & develop ──
        lit = post.optics(full, li.rays, self.pal[1], self.look, bloom=.9 + .25 * fx * f.kick, flare=(.85 + .4 * fx * f.kick) * li.flare,
                          godrays=1.0)
        if leak > 0:
            lit += post.light_leak(lit.shape, t, leak, self.T, self.pal[1]).astype(np.float32)
        if self.card:
            self.card.draw(full, lit, t, self.pal[1], f.kick)
        fl = 0.0
        for ts, st in self.edit.flashes:
            if 0 <= t - ts < .4:
                fl = max(fl, st * math.exp(-(t - ts) / .075))
        flash = self.pal[3] * (1.5 * min(fx, 1.2) * fl)

        canvas = np.zeros((s.height, s.width, 3), np.uint8)
        view = canvas[self.y_off:self.y_off + self.active_h]
        post.develop(view, full, lit, self.lut, self.look, .55, 1.0, L.seed, max(fade, 0.0), flash)
        return canvas
