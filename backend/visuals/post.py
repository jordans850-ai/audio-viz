"""
Film pipeline: everything between the scene's HDR light and the 8-bit frame.

  lens      – overscan, camera shake, barrel distortion, chromatic aberration, zoom/whip
              motion blur, shockwave and heat-haze refraction, digital glitch
  optics    – bloom with red halation, anamorphic streaks, lens-flare ghosts, god rays
  develop   – exposure, colour matrix, split toning, filmic curve, vignette, grain
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from numba import njit, prange

from .shaders.common import SHADER, clamp, hash2, tex

# ─── looks ───────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Look:
    label: str
    exposure: float = 1.0
    contrast: float = 1.0
    saturation: float = 1.0
    shadows: tuple = (1.0, 1.0, 1.0)        # multiplicative split tone
    highlights: tuple = (1.0, 1.0, 1.0)
    lift: tuple = (0.0, 0.0, 0.0)           # display-referred black level
    grain: float = .020
    halation: float = 1.0
    streak: float = 1.0
    scanlines: float = 0.0
    vhs: float = 0.0


LOOKS = {
    "clean": Look("Clean digital", grain=.010, halation=.5),
    "blockbuster": Look("Blockbuster teal & orange", contrast=1.08, saturation=1.08, shadows=(.78, 1.03, 1.16),
                        highlights=(1.12, 1.0, .86), lift=(.004, .012, .018), streak=1.3),
    "neon-noir": Look("Neon noir", exposure=1.05, contrast=1.14, saturation=1.16, shadows=(.90, .92, 1.18),
                      highlights=(1.04, .98, 1.04), streak=1.4),
    "kodak": Look("Warm film stock", contrast=1.02, saturation=1.02, shadows=(1.04, .98, .92),
                  highlights=(1.10, 1.02, .88), lift=(.020, .014, .010), grain=.029, halation=1.6),
    "cold-steel": Look("Cold steel", contrast=1.06, saturation=.84, shadows=(.86, 1.0, 1.14),
                       highlights=(.95, 1.02, 1.06), lift=(.004, .010, .016)),
    "bleach": Look("Bleach bypass", contrast=1.26, saturation=.60, shadows=(.96, 1.0, 1.05), highlights=(1.03, 1.0, .96),
                   grain=.036),
    "technicolor": Look("Technicolor", exposure=1.04, contrast=1.08, saturation=1.28, shadows=(1.02, .96, 1.04),
                        highlights=(1.05, 1.02, .94), halation=1.3),
    "vhs": Look("VHS 1986", exposure=1.06, contrast=.96, saturation=1.16, shadows=(1.04, .94, 1.12),
                highlights=(1.06, .98, 1.0), lift=(.032, .022, .042), grain=.039, scanlines=.16, vhs=1.0, halation=1.5),
    "noir": Look("Black & white noir", exposure=1.12, contrast=1.24, saturation=0.0, grain=.039, halation=.6),
}


# ─── lens ────────────────────────────────────────────────────────────────────

@dataclass
class LensState:
    zoom: float = 1.0
    roll: float = 0.0
    dx: float = 0.0
    dy: float = 0.0
    barrel: float = .045
    ca: float = .0024              # chromatic aberration at the frame edge
    blur: float = 0.0              # radial (zoom) blur length
    whip: float = 0.0              # horizontal blur length, screen units
    cx: float = 0.0                # centre of radial blur / shockwave
    cy: float = 0.0
    shock_r: float = 0.0
    shock: float = 0.0
    heat: float = 0.0
    glitch: float = 0.0
    vhs: float = 0.0
    t: float = 0.0
    seed: int = 0
    extra: dict = field(default_factory=dict)

    def pack(self, max_taps: int) -> np.ndarray:
        reach = max(abs(self.blur) * .9, abs(self.whip) * .8)
        taps = 1 if reach < .002 else int(np.clip(round(reach * 150), 3, max_taps))
        return np.array([self.zoom, self.roll, self.dx, self.dy, self.barrel, self.ca, self.blur, self.whip, self.cx,
                         self.cy, self.shock_r, self.shock, self.heat, self.glitch, self.vhs, self.t, self.seed, taps],
                        np.float64)


@njit(**SHADER)
def _lens(dst, src, T, L):
    H, W = dst.shape[0], dst.shape[1]
    h, w = src.shape[0], src.shape[1]
    zoom, roll, dx, dy, barrel, ca, blur, whip = L[0], L[1], L[2], L[3], L[4], L[5], L[6], L[7]
    bx, by, sr, sa, heat, glitch, vhs, t = L[8], L[9], L[10], L[11], L[12], L[13], L[14], L[15]
    seed, taps = int(L[16]), int(L[17])
    cr, sn = math.cos(roll), math.sin(roll)
    asp = W / H
    norm = 1.0 / (1 + barrel * (.25 + .25 * asp * asp))     # keep the corners filled
    for i in prange(H):
        y0 = (H * .5 - i - .5) / H
        shift = 0.0
        rowca = 0.0
        if glitch > 0:
            blk = math.floor((y0 + .5) * (9 + 22 * hash2(seed, 3)))
            q = hash2(blk, seed)
            if q < .55 * glitch:
                shift = (hash2(blk + 91, seed) - .5) * .30 * glitch
                rowca = .016 * glitch
        if vhs > 0:
            shift += (hash2(i // 2, seed + 7) - .5) * .0011 * vhs
            band = math.exp(-((y0 - (.55 - (t * .13) % 1.3)) / .018) ** 2)
            shift += band * .016 * vhs * (hash2(i, seed + 9) - .3)
            rowca += .0016 * vhs
        for j in range(W):
            x = (j + .5 - W * .5) / H
            y = y0
            r2 = x * x + y * y
            s = (1 + barrel * r2) * norm / zoom
            x, y = x * s, y * s
            x, y = x * cr - y * sn + dx + shift, x * sn + y * cr + dy
            if sa != 0:
                qx, qy = x - bx, y - by
                d = math.sqrt(qx * qx + qy * qy) + 1e-6
                e = (d - sr) / (.045 + sr * .10)
                k = -sa * math.exp(-e * e) * e / d
                x, y = x + qx * k, y + qy * k
            if heat > 0:
                amt = heat * (1 - clamp((y + .5) * .9, 0, .85)) * 9
                x += (tex(T, x * .9, y * .55 - t * .33) - .5) * amt
                y += (tex(T, x * .8 + .5, y * .5 - t * .29) - .5) * amt
            c = ca * r2 * 1.6
            jit = hash2(i * 1971 + j, seed) if taps > 1 else .5
            ar = ag = ab = 0.0
            for k in range(taps):
                q = (k + jit) / taps - .5
                zx, zy = x - (x - bx) * blur * (q + .5) + whip * q, y - (y - by) * blur * (q + .5)
                for ch in range(3):
                    cs = 1 + c * (1 - ch)
                    u = (zx * cs + rowca * (1 - ch)) * h + w * .5 - .5
                    v = h * .5 - zy * cs * h - .5
                    u = clamp(u, 0.0, w - 1.001)
                    v = clamp(v, 0.0, h - 1.001)
                    iu, iv = int(u), int(v)
                    fu, fv = u - iu, v - iv
                    a = src[iv, iu, ch] * (1 - fu) + src[iv, iu + 1, ch] * fu
                    b = src[iv + 1, iu, ch] * (1 - fu) + src[iv + 1, iu + 1, ch] * fu
                    p = a + (b - a) * fv
                    if ch == 0:
                        ar += p
                    elif ch == 1:
                        ag += p
                    else:
                        ab += p
            dst[i, j, 0], dst[i, j, 1], dst[i, j, 2] = ar / taps, ag / taps, ab / taps


def apply_lens(dst: np.ndarray, src: np.ndarray, T: np.ndarray, L: LensState, max_taps: int = 10) -> None:
    _lens(dst, src, T, L.pack(max_taps))


# ─── optics ──────────────────────────────────────────────────────────────────

def _luma(img):
    return cv2.transform(img, np.array([[.2126, .7152, .0722]], np.float32))


def _bright(img, knee):
    """Soft highlight extraction: suppresses mid-tones without a hard threshold edge."""
    l = _luma(img)
    return img * (l * l / (l * l + knee * knee))[..., None]


def optics(img: np.ndarray, rays, tint: np.ndarray, look: Look, bloom: float, flare: float, godrays: float) -> np.ndarray:
    """Return the scattered-light layer at quarter resolution. `rays` = [(x, y, strength), …]."""
    H, W = img.shape[:2]
    w4, h4 = max(W // 4, 8), max(H // 4, 8)
    q4 = cv2.resize(img, (w4, h4), interpolation=cv2.INTER_AREA)
    np.minimum(q4, 24.0, out=q4)
    b4 = _bright(q4, .55)

    # Bloom pyramid. Tight levels are pushed red: light bouncing off a film base (halation).
    acc = np.zeros_like(b4)
    lvl, weights = b4, (.50, .34, .26, .20)
    hal = look.halation
    tints = ((1.0 + .30 * hal, 1.0 - .10 * hal, 1.0 - .22 * hal), (1.0 + .16 * hal, 1.0, 1.0 - .08 * hal), (1, 1, 1), (1, 1, 1))
    for wgt, tn in zip(weights, tints):
        lvl = cv2.GaussianBlur(lvl, (0, 0), 2.1)
        acc += cv2.resize(lvl, (w4, h4), interpolation=cv2.INTER_LINEAR) * (np.array(tn, np.float32) * wgt * .42 * bloom)
        if min(lvl.shape[:2]) < 12:
            break
        lvl = cv2.resize(lvl, (max(lvl.shape[1] // 2, 4), max(lvl.shape[0] // 2, 4)), interpolation=cv2.INTER_AREA)

    w8, h8 = max(w4 // 2, 8), max(h4 // 2, 8)
    hot = _bright(cv2.resize(q4, (w8, h8), interpolation=cv2.INTER_AREA), 2.2)

    if flare > 0:
        # Anamorphic streaks: very wide horizontal scatter of the hottest points
        cool = np.array([.42, .72, 1.25], np.float32) * .6 + tint * .55
        s1 = cv2.blur(cv2.blur(hot, (max(w8 // 16, 3) | 1, 1)), (max(w8 // 12, 3) | 1, 1))
        s2 = cv2.blur(cv2.blur(s1, (max(w8 // 4, 3) | 1, 1)), (max(w8 // 3, 3) | 1, 1))
        l1, l2 = _luma(s1)[..., None], _luma(s2)[..., None]
        streak = (s1 * .35 + l1 * cool * .65) * .75 + l2 * cool * 1.6
        acc += cv2.resize(streak, (w4, h4), interpolation=cv2.INTER_LINEAR) * (.62 * flare * look.streak)
        # Ghosts: internal reflections, mirrored through the frame centre
        g = cv2.GaussianBlur(hot, (0, 0), 1.6)
        for s, col, k in ((-.42, (.35, .75, 1.0), .055), (-.95, (1.0, .45, .7), .035), (.32, (.5, 1.0, .6), .030), (-1.7, (.6, .5, 1.0), .030)):
            M = np.array([[1 / s, 0, w8 / 2 - w8 / 2 / s], [0, 1 / s, h8 / 2 - h8 / 2 / s]])
            gh = cv2.warpAffine(g, M, (w8, h8), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            acc += cv2.resize(gh, (w4, h4), interpolation=cv2.INTER_LINEAR) * (np.array(col, np.float32) * k * flare)

    if godrays > 0:
        src = cv2.resize(b4, (w8, h8), interpolation=cv2.INTER_AREA)
        np.minimum(src, 5.0, out=src)
        for x, y, strength in rays:
            if abs(x) > W / H * 1.1 or abs(y) > 1.1 or strength <= 0:
                continue
            cx, cy = w8 / 2 + x * h8, h8 / 2 - y * h8
            # Repeated halving gives a 32-tap radial blur in five warps.
            a, s = src, .968
            for _ in range(5):
                M = np.array([[s, 0, cx - cx * s], [0, s, cy - cy * s]])
                a = (a + cv2.warpAffine(a, M, (w8, h8), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                        borderMode=cv2.BORDER_REPLICATE) * .93) / 1.93
                s *= s
            acc += cv2.resize(a, (w4, h4), interpolation=cv2.INTER_LINEAR) * (.62 * strength * godrays)
    return acc


def light_leak(shape, t: float, amount: float, T: np.ndarray, hue: np.ndarray) -> np.ndarray:
    """Warm organic flare creeping in from the frame edge, as from a loose magazine door."""
    h, w = shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    x, y = x / w, y / h
    n = T.shape[0]
    u = ((x * .35 + t * .11) * n).astype(int) % n
    v = ((y * .35 + t * .07) * n).astype(int) % n
    f = np.clip(1.25 * np.abs(x - .5) * 2 + T[v, u] * .9 - 1.25 + amount * .9, 0, 1) ** 2
    col = np.array([1.0, .34, .08], np.float32) * .75 + hue * .25
    return f[..., None] * col * (2.4 * amount)


# ─── develop ─────────────────────────────────────────────────────────────────

_LUT_N = 8192


def build_lut(look: Look) -> np.ndarray:
    """Per-channel table from scene light, indexed by x/(1+x), to display values in 0..255."""
    u = np.linspace(0, 1, _LUT_N, endpoint=False)
    x = u / (1 - u + 1e-9) * look.exposure
    # Filmic curve (Narkowicz ACES fit), then display gamma
    y = np.clip(x * (2.51 * x + .03) / (x * (2.43 * x + .59) + .14), 0, 1)
    d = np.where(y <= .0031308, y * 12.92, 1.055 * y ** (1 / 2.4) - .055)
    piv = .40
    d = np.clip(piv + (d - piv) * look.contrast, 0, 1) if look.contrast <= 1 else \
        np.where(d < piv, piv * (d / piv) ** look.contrast, 1 - (1 - piv) * ((1 - d) / (1 - piv)) ** look.contrast)
    return np.stack([(l + d * (1 - l)) * 255.0 for l in look.lift]).astype(np.float32)


@njit(**SHADER)
def _develop(out, img, light, lut, sh, hi, V):
    """V = [saturation, vignette, grain, scanlines, seed, fade, flash_r, flash_g, flash_b]"""
    H, W = img.shape[0], img.shape[1]
    N = lut.shape[1]
    sat, vig, grain, scan, seed, fade = V[0], V[1], V[2], V[3], int(V[4]), V[5]
    gs = max(1, H // 900)
    for i in prange(H):
        y = (i + .5) / H - .5
        line = 1 - scan * (.5 + .5 * math.cos(math.pi * i * 2 / max(2.0, H / 270.0)))
        for j in range(W):
            x = (j + .5 - W * .5) / H
            r = img[i, j, 0] + light[i, j, 0]
            g = img[i, j, 1] + light[i, j, 1]
            b = img[i, j, 2] + light[i, j, 2]
            d = (x * x * .55 + y * y) * vig
            v = 1 / ((1 + d) * (1 + d)) * line * fade
            r, g, b = r * v + V[6] * fade, g * v + V[7] * fade, b * v + V[8] * fade
            l = .2126 * r + .7152 * g + .0722 * b
            # Bright saturated light washes toward white, as it does on film
            s = sat * (1 - .55 * l / (l + 5.0))
            r, g, b = l + (r - l) * s, l + (g - l) * s, l + (b - l) * s
            m = l / (l + .16)
            r *= sh[0] + (hi[0] - sh[0]) * m
            g *= sh[1] + (hi[1] - sh[1]) * m
            b *= sh[2] + (hi[2] - sh[2]) * m
            n = (hash2(i // gs * 7919 + j // gs, seed) + hash2((i + 1) // 2 * 104729 + (j + 1) // 2, seed + 1) - 1.0) * grain * 255
            for c in range(3):
                p = r if c == 0 else (g if c == 1 else b)
                p = max(p, 0.0)
                q = lut[c, min(int(p / (1 + p) * N), N - 1)]
                w = q / 255.0
                q += n * (.35 + 2.6 * w * (1 - w)) * min(1.0, fade * 1.5) + .5
                out[i, j, c] = int(clamp(q, 0.0, 255.0))


def develop(out, img, light4, lut, look: Look, vignette: float, grain: float, seed: int, fade: float, flash) -> None:
    H, W = img.shape[:2]
    light = cv2.resize(light4, (W, H), interpolation=cv2.INTER_LINEAR)
    V = np.array([look.saturation, vignette, look.grain * grain, look.scanlines, seed, fade, *flash], np.float64)
    _develop(out, img, light, lut, np.array(look.shadows, np.float64), np.array(look.highlights, np.float64), V)
