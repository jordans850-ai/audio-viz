"""
Scenes: each one stages a shader (or several) with a camera, lights and particles.

A scene is a function of the audio Frame and shot progress only. Nothing accumulates
between frames, so any frame of any shot can be rendered in isolation, which is what
makes previews, storyboards and loops exact.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..analysis.timeline import Frame
from .shaders import city, cosmos, interiors, lights, nature

TAU = 2 * math.pi


@dataclass
class Move:
    """Camera offsets for one frame, produced by the director's camera move."""
    zoom: float = 1.0
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    lift: float = 0.0        # -1..1, scaled to each scene's height range
    side: float = 0.0        # -1..1, lateral


@dataclass
class Lights:
    """Where a scene's bright sources sit on screen, used for god rays."""
    rays: list = field(default_factory=list)       # (x, y, strength), screen units
    heat: float = 0.0                              # heat-haze refraction amount
    flare: float = 1.0                             # lens flare multiplier for this scene


def _noise1(t: float, seed: float) -> float:
    return (math.sin(t * 1.0 + seed) + math.sin(t * 2.17 + seed * 1.7) * .5 + math.sin(t * .43 + seed * 2.9) * .8) / 2.3


class Scene:
    speed = 1.0              # world units per unit of travel
    particles = True

    def __init__(self, w: int, h: int, tex: np.ndarray, pal: np.ndarray, rng: np.random.Generator, fps: float):
        self.w, self.h, self.T, self.P, self.rng, self.fps = w, h, tex, pal, rng, fps
        self.z0 = float(rng.uniform(0, 4000))
        self.k = rng.random(12)
        self.setup()

    def setup(self):
        pass

    def render(self, out: np.ndarray, f: Frame, m: Move) -> Lights:
        raise NotImplementedError

    # helpers
    def blurz(self, f: Frame) -> float:
        """World distance covered while a 180° shutter is open."""
        return f.speed * self.speed * .5 / self.fps

    def cam(self, x, y, z, pitch, focal, m: Move, curve=0.0) -> np.ndarray:
        return np.array([x, y, z, m.yaw, pitch + m.pitch, m.roll, focal * m.zoom, curve], np.float64)

    def pix(self, x, y):
        return self.w * .5 + x * self.h, self.h * .5 - y * self.h

    def ground(self, style: int, z0: float, x: float) -> float:
        """Highest terrain under and just ahead of the camera, smoothed, so we never fly into a hill."""
        A = np.array([0, 0, 0, 1.0, 5.0], np.float64)
        zs = z0 + np.linspace(-14, 22, 25)
        h = np.array([nature._height(self.T, x + o, float(z), style, A) for z in zs for o in (-1.5, 1.5)])
        return float(np.log(np.exp(np.minimum(h, 60) * .6).mean()) / .6)

    def project(self, cam, X, Y, Z):
        """World point (Z relative to camera) → screen units."""
        dx = (X - cam[0] + cam[7] * Z * Z) / Z - math.tan(cam[3])
        dy = (Y - cam[1]) / Z - math.tan(cam[4])
        x, y = dx * cam[6], dy * cam[6]
        c, s = math.cos(cam[5]), math.sin(cam[5])
        return x * c + y * s, y * c - x * s


# ─── roads ───────────────────────────────────────────────────────────────────

class Street(Scene):
    speed = 26.0
    lanes, race, height, focal, wet, fog = 3, 0, 2.6, .85, 1.0, .0085
    cars = 5

    def render(self, out, f, m):
        P = self.P
        t = f.t
        curve = .0011 * math.sin(f.travel * .38 + self.k[0] * 6) * (1.4 if self.race else .6)
        bz = self.blurz(f)
        z0 = self.z0 + f.travel * self.speed
        hero = self.hero_x(f)
        cam = self.cam(hero * .72 + m.side * 1.4, self.height * (1 + .45 * m.lift), z0, self.pitch0, self.focal, m, curve)
        S = np.array([self.k[1] * .6 - .3, .30, .085, .9 if self.k[2] > .5 else 0, 0, .8, .5, t, 1.0])
        A = np.array([t, f.kick, f.high, bz, .55 + .5 * f.energy + .35 * f.kick, z0 + (f.beat % 1.0) * 46.0])
        city.city(out, self.T, P, S, cam, A, self.fog, self.wet, self.lanes, self.race)
        half = self.lanes * 3.4 * .5 + .8
        self._gantries(out, cam, z0, half, f, bz)
        self._traffic(out, cam, f, hero, half)
        vx, vy = self.project(cam, 0, cam[1], 400.0)
        return Lights(rays=[(vx, vy, .30 + .35 * f.kick)])

    pitch0 = -.05

    def hero_x(self, f):
        return 0.0

    def _gantries(self, out, cam, z0, half, f, bz):
        sp = 38.0
        rows = []
        x, top = half + 1.5, 7.2
        for n in range(9):
            zi = (math.floor(z0 / sp) + 1 + n) * sp
            z = zi - z0
            if z < 1.6:
                continue
            idx = int(zi / sp)
            near = min(1.0, z / 6.0) * math.exp(-z * .010)
            c = self.P[1 if idx % 2 else 2]
            amp = (.5 + 2.8 * math.exp(-((idx / 6 - f.beat * .5) % 1.0) * 5)) * near * 1.7
            true_w = .055 * cam[6] / z * self.h
            w = max(true_w, .7)
            amp *= min(1.0, true_w / w * 1.4)          # thinner than a pixel: dim it instead
            pts = [(-x, 0), (-x, top - 1.6), (-x + 1.6, top), (x - 1.6, top), (x, top - 1.6), (x, 0)]
            for mir, g in ((1, 1.0), (-1, .10)):
                scr = [self.pix(*self.project(cam, X, Y * mir, z)) for X, Y in pts]
                for a, b in zip(scr[:-1], scr[1:]):
                    rows.append((*a, *b, w, *(c * amp * g + amp * g * .06)))
            # Sodium lamps between gantries smear into streaks
            for sgn in (-1, 1):
                zl = z + sp * .5
                a = self.pix(*self.project(cam, sgn * (x + 1.4), 5.6, zl))
                b = self.pix(*self.project(cam, sgn * (x + 1.4), 5.6, max(zl - bz * 3 - .3, .9)))
                e = 2.4 * math.exp(-zl * .010) / (1 + bz)
                lw = .10 * cam[6] / zl * self.h
                e *= min(1.0, lw / .8 * 1.4)
                rows.append((*a, *b, max(lw, .8), e, e * .62, e * .28))
        lights.segments(out, np.array(rows, np.float64))

    def _traffic(self, out, cam, f, hero, half):
        rows = []
        for i in range(self.cars):
            # Slower cars ahead: we reel them in and pass.
            span = 110.0
            z = span - ((f.travel * self.speed * (.42 + .1 * self.k[i]) + i * span / self.cars + self.k[i] * 9) % span) + 2.2
            lane = (i % self.lanes - (self.lanes - 1) / 2) * 3.4
            if self.race and abs(lane - hero) < 2.2 and z < 16:
                lane += math.copysign(2.4 * min(1, (16 - z) / 8), lane - hero or 1)
            # Pull aside before reaching the camera, so nothing drives through the lens
            gap = lane - cam[0]
            if abs(gap) < 2.9 and z < 22:
                u = min(1.0, (22 - z) / 13)
                u = u * u * (3 - 2 * u)
                lane = cam[0] + math.copysign(abs(gap) * (1 - u) + 2.9 * u, gap or 1)
            rows.append((z, lane, i))
        for z, lane, i in sorted(rows, reverse=True):
            sx, sy = self.project(cam, lane, 0.0, z)
            fade = math.exp(-z * .006)
            if fade > .05 and z > 2.6:
                city.car(out, self.T, self.P, sx, sy, cam[6] / z, cam[5], .15 + .4 * f.snare, 0.0, float(self.k[i]), 1 + i % 2)


class Circuit(Street):
    speed = 38.0
    lanes, race, height, focal, wet, fog = 4, 1, 1.75, .80, .85, .0072
    cars = 4
    pitch0 = -.045
    hero_z = 6.4

    def hero_x(self, f):
        return 2.6 * _noise1(f.travel * .55, self.k[5] * 9)

    def render(self, out, f, m):
        li = super().render(out, f, m)
        hero = self.hero_x(f)
        z0 = self.z0 + f.travel * self.speed
        curve = .0011 * math.sin(f.travel * .38 + self.k[0] * 6) * 1.4
        cam = self.cam(hero * .72 + m.side * 1.4, self.height * (1 + .45 * m.lift), z0, self.pitch0, self.focal, m, curve)
        # Nitro: the car pulls away on the drop
        z = self.hero_z + 2.6 * f.impact - .8 * f.tension
        sx, sy = self.project(cam, hero, 0.0, z)
        eps = .05
        lean = (_noise1((f.travel + eps) * .55, self.k[5] * 9) - _noise1((f.travel - eps) * .55, self.k[5] * 9)) * .55
        boost = min(1.0, f.impact * 1.4 + .25 * f.kick * (f.energy > .55))
        city.car(out, self.T, self.P, sx, sy + .002 * math.sin(f.t * 31), cam[6] / z, cam[5] + lean,
                 .8 * f.tension, boost, .37, 1)
        return li


class CircuitLow(Circuit):
    height, focal, pitch0, hero_z = .82, .66, -.005, 5.2


class StreetLow(Street):
    height, focal, pitch0 = .75, .72, .05


# ─── tunnels, corridors, stage ───────────────────────────────────────────────

class Tunnel(Scene):
    speed = 5.0
    style, squarish = 0, 0.0

    def render(self, out, f, m):
        ox, oy = .16 * _noise1(f.travel * .5, self.k[0] * 9), .10 * _noise1(f.travel * .43, self.k[1] * 9)
        A = np.array([f.t, self.z0 % 97 + f.travel * self.speed, (.5 - self.k[2]) * 6, self.squarish, f.kick, f.bass,
                      f.high, int(self.k[3] * 999), (32, 24, 48)[self.style], .30 + .28 * f.energy, self.style,
                      self.blurz(f), ox - m.yaw, oy - m.pitch, m.roll + f.travel * .10, f.beat, m.zoom], np.float64)
        interiors.tunnel(out, self.T, self.P, A, f.spectrum)
        return Lights(rays=[(ox, oy, .5 + .8 * f.kick)])


class TunnelRings(Tunnel):
    style, squarish = 1, 0.0


class TunnelRails(Tunnel):
    style, squarish = 2, .65


class TunnelPanels(Tunnel):
    style, squarish = 0, .9


class Gates(Scene):
    speed = 9.0
    kind, fog, wet, height, focal, spacing, ripple = 0, .020, .55, 1.9, .82, 6.5, 0.0

    def render(self, out, f, m):
        z0 = self.z0 + f.travel * self.speed
        cam = self.cam(m.side * 1.1, self.height * (1 + .4 * m.lift), z0, .035, self.focal, m)
        S = np.array([.02 + (self.k[1] - .5) * .2, .30, .165, 1.15, 0, .7, .7, f.t, .8])
        A = np.array([f.t, f.kick, f.bass, f.high, f.beat * .25, self.spacing, .75 + .7 * f.energy, self.ripple])
        interiors.gates(out, self.T, self.P, S, cam, A, self.kind, self.fog, self.wet)
        if self.kind >= 2:
            sx, sy = self.project(cam, S[0] * 300, cam[1] + S[1] * 300, 300.0)
            return Lights(rays=[(sx, sy, .5)])
        vx, vy = self.project(cam, 0, cam[1], 400.0)
        return Lights(rays=[(vx, vy, .9 + .8 * f.bass)])


class Bulkhead(Gates):
    particles = False
    kind, fog, wet, height, spacing, speed = 1, .022, .5, 2.7, 5.0, 11.0


class Portals(Gates):
    kind, fog, wet, height, spacing, ripple = 2, .010, .9, 2.0, 9.0, .5


class Torii(Gates):
    kind, fog, wet, height, spacing, ripple, speed, focal = 3, .010, .95, 1.5, 7.5, .8, 6.0, .80


class Kaleido(Scene):
    speed = 1.0

    def render(self, out, f, m):
        A = np.array([f.travel * .9 + self.k[0] * 50, .98 + .05 * math.sin(f.travel * .22 + self.k[1] * 6) + .03 * f.bass,
                      (6, 8, 10, 12)[int(self.k[2] * 4)], m.roll + f.travel * .11, f.kick, f.bass, f.high,
                      4, .0105 + .003 * f.energy], np.float64)
        interiors.kaleido(out, self.P, A)
        if m.zoom != 1:
            c = (self.w / 2, self.h / 2)
            out[:] = cv2.warpAffine(out, cv2.getRotationMatrix2D(c, 0, m.zoom), (self.w, self.h), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REFLECT)
        return Lights(rays=[(0, 0, .5 + 1.2 * f.kick)])


class Stage(Scene):
    speed = 1.0
    N_HEADS, N_LASERS = 12, 14

    def setup(self):
        self.lo = np.zeros((self.h // 2, self.w // 2, 3), np.float32)

    def render(self, out, f, m):
        phrase = int(f.bar // 2)
        rng = np.random.default_rng([phrase, int(self.k[0] * 1e6)])
        pattern = int(rng.integers(0, 4))
        ox, oy = m.side * .08 - m.yaw * .5, .015 - m.pitch * .5
        z = 1.06 * m.zoom
        A = np.array([f.t, f.kick, f.bass, f.high, pattern, f.beat, z, ox, oy])
        interiors.stage(out, self.T, self.P, f.spectrum, A)

        def scr(x, y):
            return (x + ox) * z, (y + oy) * z

        amp = .25 + .55 * f.energy + .9 * f.kick
        B = []
        mode = int(rng.integers(0, 4))
        sweep = f.beat * math.pi / 4
        for i in range(self.N_HEADS):
            q = i / (self.N_HEADS - 1) * 2 - 1
            if mode == 0:
                a = -math.pi / 2 + q * .75 * math.sin(sweep)
            elif mode == 1:
                a = -math.pi / 2 + .7 * math.sin(sweep + i * .55)
            elif mode == 2:
                a = -math.pi / 2 - q * (.35 + .55 * (.5 + .5 * math.sin(sweep * 2)))
            else:
                a = -math.pi / 2 + (.62 if i % 2 else -.62) * math.cos(sweep)
            on = 1.0 if mode != 3 or (int(f.beat * 2) + i) % 2 == 0 else .15
            c = self.P[1 + i % 2] * .85 + .12
            x, y = scr(q * .98, .335)
            B.append((x, y, math.cos(a), math.sin(a), .0055, .085, 1.5, *(c * amp * on * 1.7), .62))
        # Upward blades from the stage floor on snares
        for i in range(6):
            q = i / 5 * 2 - 1
            a = math.pi / 2 + q * -.42
            x, y = scr(q * .78, -.13)
            B.append((x, y, math.cos(a), math.sin(a), .006, .045, 2.4, *(self.P[3] * (1.6 * f.snare)), .6))
        lights.beams(self.lo, self.T, np.array(B, np.float64), f.t, .9)
        out += cv2.resize(self.lo, (self.w, self.h), interpolation=cv2.INTER_LINEAR)

        # Laser fan: crisp lines at full resolution
        rows = []
        fan = int(rng.integers(0, 3))
        open_ = .35 + .65 * abs(math.sin(f.beat * math.pi / 8 + self.k[1]))
        lamp = (.35 + f.energy + 1.3 * f.snare) * (f.energy > .3)
        if lamp > 0:
            for i in range(self.N_LASERS):
                q = i / (self.N_LASERS - 1) * 2 - 1
                if fan == 0:
                    src, a = (0, -.02), math.pi / 2 + q * 1.5 * open_
                elif fan == 1:
                    sgn = 1 if i % 2 else -1
                    src, a = (sgn * .84, .02), math.pi / 2 + sgn * (.25 + abs(q) * 1.25 * open_)
                else:
                    src, a = (q * .8, -.10), math.pi / 2 + .8 * math.sin(f.beat * math.pi / 4 + q * 2)
                x, y = scr(*src)
                c = self.P[1 if (i + phrase) % 3 else 2] * lamp * 1.5 + .05 * lamp
                x1, y1 = self.pix(x + 2.2 * math.cos(a), y + 2.2 * math.sin(a))
                x0, y0 = self.pix(x, y)
                wd = max(self.h / 900, .75)
                rows.append((x0, y0, x1, y1, wd, *c))
                rows.append((x0, y0, x1, y1, wd * 6, *(c * .05)))
            lights.segments(out, np.array(rows, np.float64))
        rim = (self.P[1] * (1 - (phrase % 2)) + self.P[2] * (phrase % 2)) * .9 + self.P[4] * .3
        interiors.crowd(out, np.array([f.kick, .35 + f.energy, f.beat, m.lift * .03 - .01, *rim], np.float64))
        return Lights(rays=[(*scr(0, .10), .35 + .7 * f.kick)])


# ─── landscapes ──────────────────────────────────────────────────────────────

class Sea(Scene):
    speed = 7.0
    height, pitch, focal, sun, stripes, chop, biolum = 3.6, .02, .80, (.0, .24, .075, 2.2), 0, 1.0, 1.0
    stars, clouds = .9, .9

    def render(self, out, f, m):
        z0 = self.z0 + f.travel * self.speed
        cam = self.cam(m.side * 3, self.height * (1 + .5 * m.lift), z0, self.pitch, self.focal, m)
        sx, sy, sr, sp = self.sun
        sx += (self.k[1] - .5) * .5
        S = np.array([sx, sy, sr, sp * (1 + .25 * f.bass), self.stripes, self.clouds, self.stars, f.t, .55 + .35 * f.energy])
        A = np.array([f.t * 1.2 + self.k[2] * 50, f.bass, f.kick, self.chop, self.biolum])
        nature.water(out, self.T, self.P, S, cam, A)
        x, y = self.project(cam, sx * 300 + cam[0], cam[1] + sy * 300, 300.0)
        return Lights(rays=[(x, y, .55)])


class SeaLow(Sea):
    height, pitch, focal, chop, biolum = 1.1, .05, .62, 1.7, 1.6


class SeaSunset(Sea):
    height, pitch, sun, stripes, chop, biolum, stars = 2.4, .06, (.0, .20, .24, .95), 1, .75, 0, .4


class Synthwave(Scene):
    speed = 15.0

    def render(self, out, f, m):
        z0 = self.z0 + f.travel * self.speed
        cam = self.cam(m.side * 1.4, 2.1 * (1 + .5 * m.lift), z0, .055, .80, m)
        cam[5] = 0
        S = np.array([.0, .26, .25, .95 + .30 * f.bass, 1, 0, 1, f.t, .75 + .3 * f.energy])
        A = np.array([f.t, f.bass, f.energy, 1.0, 5.0, f.kick, (f.beat % 1.0) * 90, self.blurz(f)])
        nature.terrain(out, self.T, self.P, S, cam, A, 0, .011)
        x, y = self.project(cam, cam[0], cam[1] + S[1] * 300, 300.0)
        return Lights(rays=[(x, y, .35 + .3 * f.kick)])


class Lava(Scene):
    speed = 9.0

    def render(self, out, f, m):
        z0 = self.z0 + f.travel * self.speed
        ground = self.ground(1, z0, m.side * 2.5)
        cam = self.cam(m.side * 2.5, ground + 3.0 * (1 + .4 * m.lift), z0, -.02, .80, m)
        cam[5] = 0
        S = np.array([.25, .16, .05, 0, 0, 1.0, 0, f.t, 1.0 + .7 * f.bass])
        A = np.array([f.t, f.bass, f.energy, 1.0, 5.0, f.kick, 0.0, 0.0])
        nature.terrain(out, self.T, self.P, S, cam, A, 1, .013)
        vx, vy = self.project(cam, 0, cam[1], 400.0)
        return Lights(rays=[(vx, vy, .5 + .5 * f.kick)], heat=.0016 + .0012 * f.bass)


class Ridges(Scene):
    speed = 11.0

    def render(self, out, f, m):
        z0 = self.z0 + f.travel * self.speed
        ground = self.ground(2, z0, m.side * 4)
        cam = self.cam(m.side * 4, ground + 6.5 * (1 + .35 * m.lift), z0, .015, .85, m)
        cam[5] = 0
        S = np.array([(self.k[1] - .5) * .9, .20, .055, 5.0 + 2 * f.bass, 0, 1.0, 0, f.t, .9])
        A = np.array([f.t, f.bass, f.energy, 1.0, 5.0, f.kick, 0.0, 0.0])
        nature.terrain(out, self.T, self.P, S, cam, A, 2, .0085)
        x, y = self.project(cam, S[0] * 300 + cam[0], cam[1] + S[1] * 300, 300.0)
        return Lights(rays=[(x, y, .9 + .4 * f.kick)])


class CloudSea(Scene):
    speed = 4.5

    def render(self, out, f, m):
        z0 = self.z0 + f.travel * self.speed
        cam = self.cam(m.side * 2, 1.9 * (1 + .4 * m.lift), z0, -.02, .80, m)
        S = np.array([(self.k[1] - .5) * .7, .15, .06, 5.5 + 2 * f.bass, 0, .8, .25, f.t, .8])
        A = np.array([f.t, .8 * f.kick * (f.energy > .4), f.bass, .47])
        nature.clouds(out, self.T, self.P, S, cam, A)
        x, y = self.project(cam, S[0] * 300 + cam[0], cam[1] + S[1] * 300, 300.0)
        return Lights(rays=[(x, y, 1.0 + .5 * f.kick)])


class Fire(Scene):
    ring = 0

    def render(self, out, f, m):
        A = np.array([f.t * .8 + f.travel * .45 + self.k[0] * 40, f.bass, f.kick, .95 + .25 * m.lift, self.ring])
        nature.fire(out, self.T, self.P, A)
        return Lights(rays=[(0, -.35 if not self.ring else 0, .35 + .5 * f.kick)], heat=.0024)


class FireRing(Fire):
    ring = 1


class Forest(Scene):
    speed = 1.0

    def render(self, out, f, m):
        lx, ly = (self.k[1] - .5) * .5 - m.yaw, .07 - m.pitch
        A = np.array([f.t, self.k[0] * 90 + f.travel * .9, f.bass, f.kick, lx, ly])
        nature.forest(out, self.T, self.P, A)
        return Lights(rays=[(lx, ly, 1.3 + .7 * f.kick)])


# ─── space ───────────────────────────────────────────────────────────────────

class Nebula(Scene):
    def render(self, out, f, m):
        A = np.array([f.t, self.k[0] * 90 + f.travel * 1.3, f.bass, f.kick, m.roll + f.t * .02, .95 + .6 * f.energy,
                      self.k[1] * 3 + m.yaw, self.k[2] * 3 + m.pitch])
        cosmos.nebula(out, self.T, self.P, A)
        return Lights(rays=[(0, 0, .2 + .5 * f.kick)])


class Planet(Scene):
    def render(self, out, f, m):
        A = np.array([f.t, self.k[0] * 90 + f.travel * .35, f.bass, f.kick, .3, .55 + .3 * f.energy, self.k[1] * 3, self.k[2] * 3])
        cosmos.nebula(out, self.T, self.P, A)
        side = 1 if self.k[3] > .5 else -1
        # A sun just past the limb: rim light, flare and rays all come from here.
        rad = .30 * m.zoom ** 2
        cx, cy = side * .26 - m.yaw * 1.5, -.05 - m.pitch * 1.5 + .04 * m.lift
        lx, ly, lz = -side * .72, .42, .34
        n = math.sqrt(lx * lx + ly * ly + lz * lz)
        sx, sy = cx - side * .80 * (rad / .30) ** .5, cy + .36
        cosmos.planet(out, self.T, self.P, cx, cy, rad, f.t * .006 + self.k[4], lx / n, ly / n, lz / n,
                      1.0 if self.k[5] > .3 else 0.0, f.kick)
        x, y = self.pix(sx, sy)
        c = self.P[3]
        r = self.h * .010 * (1 + .3 * f.bass)
        lights.segments(out, np.array([(x, y, x + .1, y, r, *(c * 26)), (x, y, x + .1, y, r * 7, *(c * .5))], np.float64))
        return Lights(rays=[(sx, sy, .6 + .5 * f.kick)])


class BlackHole(Scene):
    particles = False

    def setup(self):
        self.M = np.zeros((self.h, self.w, 8), np.float32)
        cosmos.trace_geodesics(self.M, 1.15, 17.0, .10 + .13 * self.k[0], (self.k[1] - .5) * .5)

    def render(self, out, f, m):
        A = np.array([f.t, f.bass, f.kick, f.travel * .55 + self.k[2] * 6])
        cosmos.black_hole(out, self.T, self.P, self.M, A)
        z = m.zoom * (1.0 + .02 * f.kick)
        M = cv2.getRotationMatrix2D((self.w / 2, self.h / 2), math.degrees(m.roll), z)
        M[0, 2] -= m.yaw * self.h
        M[1, 2] += m.pitch * self.h
        out[:] = cv2.warpAffine(out, M, (self.w, self.h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return Lights(rays=[(-m.yaw, -m.pitch, .10 + .22 * f.kick)], flare=.25)


class Plate(Scene):
    """A supplied still (cover art, artist photo, AI keyframe) shot with a moving camera."""
    particles = True
    image: np.ndarray | None = None

    def set_image(self, bgr: np.ndarray) -> "Plate":
        h, w = bgr.shape[:2]
        s = max(self.w * 1.12 / w, self.h * 1.12 / h)
        img = cv2.resize(bgr, (max(1, round(w * s)), max(1, round(h * s))),
                         interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        img = np.clip(img[:, :, 2::-1].astype(np.float32) / 255.0, 0, 1)
        lin = np.where(img <= .04045, img / 12.92, ((img + .055) / 1.055) ** 2.4)
        # Expand highlights so practical lights bloom, and pull shadows toward the palette.
        lum = lin @ np.array([.2126, .7152, .0722], np.float32)
        lin *= (1 + 2.2 * lum ** 3)[..., None]
        lin += (self.P[0] * .6 + self.P[4] * .05) * (1 - np.clip(lum * 3, 0, 1))[..., None]
        self.image = lin.astype(np.float32)
        return self

    def render(self, out, f, m):
        ih, iw = self.image.shape[:2]
        z = 1.0 / (m.zoom * (1 + .015 * f.kick))
        cx = iw / 2 + (m.side * .04 + m.yaw * .5) * self.h
        cy = ih / 2 - (m.lift * .04 + m.pitch * .5) * self.h
        c, s = math.cos(m.roll) * z, math.sin(m.roll) * z
        M = np.array([[c, -s, cx - c * self.w / 2 + s * self.h / 2], [s, c, cy - s * self.w / 2 - c * self.h / 2]])
        out[:] = cv2.warpAffine(self.image, M, (self.w, self.h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_REFLECT)
        out *= .85 + .35 * f.kick
        return Lights(rays=[(0, .1, .25 + .3 * f.kick)])


SCENES: dict[str, type[Scene]] = {
    "street": Street, "street_low": StreetLow, "circuit": Circuit, "circuit_low": CircuitLow,
    "tunnel_panels": TunnelPanels, "tunnel_rings": TunnelRings, "tunnel_rails": TunnelRails,
    "cathedral": Gates, "bulkhead": Bulkhead, "portals": Portals, "torii": Torii,
    "kaleido": Kaleido, "stage": Stage, "sea": Sea, "sea_low": SeaLow, "sea_sunset": SeaSunset,
    "synthwave": Synthwave, "lava": Lava, "ridges": Ridges, "cloudsea": CloudSea, "fire": Fire,
    "firering": FireRing, "forest": Forest, "nebula": Nebula, "planet": Planet, "blackhole": BlackHole,
}


# ─── particles ───────────────────────────────────────────────────────────────

class Particles:
    """Stateless particle fields: positions are closed-form functions of time and travel."""

    def __init__(self, kind: str, w: int, h: int, pal: np.ndarray, seed: int, amount: float = 1.0):
        self.kind, self.w, self.h, self.P = kind, w, h, pal
        self.asp = w / h
        n = {"stars": 420, "rain": 260, "embers": 230, "sparks": 90, "petals": 70, "fireflies": 60, "dust": 46}.get(kind, 0)
        self.n = int(n * amount)
        self.R = np.random.default_rng(seed).random((max(self.n, 1), 8))

    def draw(self, out: np.ndarray, f: Frame) -> None:
        if self.n:
            getattr(self, "_" + self.kind)(out, f)

    def _seg(self, out, x0, y0, x1, y1, w, col):
        H = self.h
        lights.segments(out, np.column_stack([self.w * .5 + x0 * H, H * .5 - y0 * H, self.w * .5 + x1 * H, H * .5 - y1 * H,
                                              np.maximum(w * H, .6), col]).astype(np.float64))

    def _stars(self, out, f):
        """Hyperspace: streak length follows camera speed, so drops become a warp jump."""
        R = self.R
        z = (R[:, 2] - f.travel * .16) % 1.0 * 9 + .12
        x, y = (R[:, 0] - .5) * 9 * self.asp, (R[:, 1] - .5) * 9
        ln = .012 + .05 * max(f.speed - .6, 0) ** 1.5 + .35 * f.impact
        z1 = z + ln * 2
        a = np.clip((9 - z) / 4, 0, 1) * np.clip(z / .5, 0, 1) * (.25 + .9 * R[:, 3] ** 3) * (1 + .6 * f.kick)
        a = a / (1 + ln * 3)
        c = 1.0 * (1 - R[:, 4:5]) + self.P[1][None] * R[:, 4:5]
        self._seg(out, x / z * .5, y / z * .5, x / z1 * .5, y / z1 * .5, .0011 / np.sqrt(z), c * a[:, None] * 1.4)

    def _rain(self, out, f):
        R = self.R
        d = .35 + R[:, 2] * 1.3
        v = 2.6 * d
        y = .7 - (R[:, 1] * 1.4 + f.t * v) % 1.4
        x = (R[:, 0] - .5) * (self.asp + .4) + .06 * (y + .5)
        ln = .055 * d
        a = .055 * d * (1 + 1.2 * f.kick)
        c = (self.P[4] * .6 + self.P[1] * .4 + .35)[None] * a[:, None]
        self._seg(out, x, y, x + ln * .06, y + ln, .0008 * d, c)

    def _embers(self, out, f):
        R = self.R
        life = (R[:, 1] + (f.t * .55 + f.travel * .30) * (.18 + .34 * R[:, 2])) % 1.0
        y = -.6 + life * 1.3
        sway = np.sin(f.t * (1 + 2 * R[:, 3]) + R[:, 4] * 9) * .035 + np.sin(life * 9 + R[:, 5] * 9) * .05
        x = (R[:, 0] - .5) * (self.asp + .2) + sway
        ln = .006 + .022 * f.speed * R[:, 2]
        a = np.sin(math.pi * life) ** .7 * (.4 + 1.6 * R[:, 6] ** 2) * (1 + 1.2 * f.kick)
        c = (self.P[1][None] * (1 - R[:, 6:7]) + self.P[3][None] * R[:, 6:7]) * a[:, None] * 2.4
        self._seg(out, x, y, x - sway * .12, y - ln, .0011 + .0016 * R[:, 7] ** 2, c)

    def _sparks(self, out, f):
        """Grinding sparks thrown past the lens on impacts."""
        k = max(f.impact, f.snare * .5) * (f.energy > .4)
        if k < .04:
            return
        R = self.R
        ph = (R[:, 1] + f.t * (1.3 + R[:, 2])) % 1.0
        side = np.where(R[:, 0] > .5, 1.0, -1.0)
        x = side * (.10 + ph * (.5 + .8 * R[:, 3]) * self.asp * .6)
        y = -.17 + ph * (.35 * R[:, 4] - .05) - .55 * ph * ph
        dx, dy = side * .045, (.35 * R[:, 4] - .05 - 1.1 * ph) * .045
        a = (1 - ph) * k * 3
        self._seg(out, x, y, x - dx, y - dy, .0010 + 0 * ph, np.array([[1.0, .55, .18]]) * a[:, None])

    def _petals(self, out, f):
        R = self.R
        d = .5 + 1.6 * R[:, 2] ** 2
        y = .62 - (R[:, 1] * 1.3 + f.t * .075 * d + f.travel * .06 * d) % 1.3
        x = ((R[:, 0] + f.t * .025 * d + .05 * np.sin(f.t * .9 + R[:, 3] * 9)) % 1.0 - .5) * (self.asp + .3)
        turn = f.t * (1 + 2 * R[:, 4]) + R[:, 5] * 9
        ln = .0085 * d
        w = .0042 * d * (.35 + .65 * np.abs(np.sin(turn * 1.3)))
        c = (self.P[1] * .55 + self.P[3] * .30)[None] * (.35 + .35 * R[:, 6:7])
        self._seg(out, x, y, x + np.cos(turn) * ln, y + np.sin(turn) * ln, w, c)

    def _fireflies(self, out, f):
        R = self.R
        x = (R[:, 0] - .5) * self.asp + .10 * np.sin(f.t * .35 * (1 + R[:, 2]) + R[:, 3] * 9)
        y = -.42 + R[:, 1] * .62 + .06 * np.sin(f.t * .5 * (1 + R[:, 4]) + R[:, 5] * 9)
        a = np.clip(np.sin(f.t * (.8 + R[:, 6]) + R[:, 7] * 9), 0, 1) ** 2 * (1.6 + 2.5 * f.kick)
        d = .4 + R[:, 2]
        c = (self.P[2] * .7 + self.P[3] * .3)[None] * a[:, None]
        self._seg(out, x, y, x + .0005, y, .0024 * d, c * 2.2)
        self._seg(out, x, y, x + .0005, y, .013 * d, c * .10)

    def _dust(self, out, f):
        """Out-of-focus motes drifting close to the lens."""
        R = self.R
        d = .3 + R[:, 2] ** 2
        z = (R[:, 6] - f.travel * .05) % 1.0
        x = ((R[:, 0] + .02 * np.sin(f.t * .4 + R[:, 3] * 9)) - .5) * self.asp * (1.6 - .6 * z)
        y = (R[:, 1] - .5 + .03 * np.sin(f.t * .3 + R[:, 4] * 9)) * (1.6 - .6 * z)
        a = np.sin(math.pi * z) * (.018 + .040 * R[:, 5]) * (1 + 1.4 * f.kick)
        c = (self.P[3] * .5 + self.P[1] * .5)[None] * a[:, None]
        H = self.h
        lights.discs(out, np.column_stack([self.w * .5 + x * H, H * .5 - y * H, H * .022 * d * (1.4 - z), c,
                                           np.full(self.n, .8)]).astype(np.float64))
