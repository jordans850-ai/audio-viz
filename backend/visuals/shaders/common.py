"""
Shared shader helpers and the sky model.

Every public shader fills a linear-light HDR buffer `out` (H, W, 3, float32, RGB) in
parallel. They are the CPU equivalent of fragment shaders: compiled by Numba on first
use and cached on disk, so the app needs no GPU or OpenGL driver.

Conventions
  * screen coordinates are in units of frame height, origin at centre, +y up
  * T is a tileable fractal-noise texture (see noise.py)
  * P is a (5, 3) palette in linear RGB: 0 shadow, 1 key, 2 fill, 3 hot, 4 horizon
  * cam = [x, y, z, yaw, pitch, roll, focal, curve]
"""

import math

from numba import njit

FN = dict(fastmath=True, nogil=True, cache=True, error_model="numpy")
SHADER = dict(fastmath=True, nogil=True, cache=True, parallel=True, error_model="numpy")

TAU = 2 * math.pi


@njit(**FN)
def hash2(x, y):
    n = (int(x) * 374761393 + int(y) * 668265263) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    n = ((n ^ (n >> 16)) * 2246822519) & 0xFFFFFFFF
    return ((n ^ (n >> 15)) & 0xFFFFFF) / 16777215.0


@njit(**FN)
def tex(T, u, v):
    """Bilinear fetch, period 1 in both axes."""
    n = T.shape[0]
    x, y = u * n, v * n
    ix, iy = int(math.floor(x)), int(math.floor(y))
    fx, fy = x - ix, y - iy
    x0, y0 = ix & (n - 1), iy & (n - 1)
    x1, y1 = (x0 + 1) & (n - 1), (y0 + 1) & (n - 1)
    a = T[y0, x0] + (T[y0, x1] - T[y0, x0]) * fx
    b = T[y1, x0] + (T[y1, x1] - T[y1, x0]) * fx
    return a + (b - a) * fy


@njit(**FN)
def clamp(x, a, b):
    return a if x < a else (b if x > b else x)


@njit(**FN)
def sstep(a, b, x):
    t = clamp((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


@njit(**FN)
def fract(x):
    return x - math.floor(x)


@njit(**FN)
def boxpulse(x, duty, w):
    """0/1 pulse train of period 1, box-filtered over width w: analytic anti-aliasing and motion blur."""
    w = max(w, 1e-4)
    a, b = x - w * .5, x + w * .5
    ia = math.floor(a) * duty + min(fract(a), duty)
    ib = math.floor(b) * duty + min(fract(b), duty)
    return (ib - ia) / w


@njit(**FN)
def cam_ray(px, py, cam):
    """Screen point → ray slopes (dx/dz, dy/dz)."""
    cr, sr = math.cos(cam[5]), math.sin(cam[5])
    x, y = px * cr - py * sr, px * sr + py * cr
    z = cam[6]
    cp, sp = math.cos(cam[4]), math.sin(cam[4])
    y, z = y * cp + z * sp, z * cp - y * sp
    cy, sy = math.cos(cam[3]), math.sin(cam[3])
    x, z = x * cy + z * sy, z * cy - x * sy
    z = max(z, 1e-3)
    return x / z, y / z


@njit(**FN)
def rbox(x, y, hx, hy, r):
    qx, qy = abs(x) - hx + r, abs(y) - hy + r
    return min(max(qx, qy), 0.0) + math.hypot(max(qx, 0.0), max(qy, 0.0)) - r


@njit(**FN)
def capsule(px, py, ax, ay, bx, by, w):
    dx, dy = bx - ax, by - ay
    h = clamp(((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy + 1e-9), 0, 1)
    return math.hypot(px - ax - dx * h, py - ay - dy * h) - w


@njit(**FN)
def sky(T, P, dx, dy, S):
    """
    S = [sun_x, sun_y, sun_radius, sun_power, stripes, clouds, stars, t, horizon_glow]
    """
    h = max(dy, 0.0)
    g = math.exp(-h * 5.5) * S[8]
    k = math.exp(-h * 1.6) * .10 * S[8]
    r = P[0, 0] * .55 + P[4, 0] * g + P[2, 0] * k
    gg = P[0, 1] * .55 + P[4, 1] * g + P[2, 1] * k
    b = P[0, 2] * .55 + P[4, 2] * g + P[2, 2] * k

    if S[6] > 0 and dy > 0:
        sx, sy = dx * 210, dy * 210
        ix, iy = math.floor(sx), math.floor(sy)
        s = hash2(ix, iy + 991)
        if s > .972:
            cx, cy = sx - ix - .5, sy - iy - .5
            q = math.exp(-(cx * cx + cy * cy) * 22) * (s - .972) * 36
            q *= S[6] * (.65 + .35 * math.sin(S[7] * (2 + s * 5) + s * 900)) * clamp(h * 6, 0, 1)
            r += q
            gg += q
            b += q * 1.1

    if S[3] > 0:
        ddx, ddy = dx - S[0], dy - S[1]
        d = math.sqrt(ddx * ddx + ddy * ddy)
        edge = 1 - sstep(S[2] * .985, S[2] * 1.015, d)
        if S[4] > 0:
            # Retro sun: horizontal slits that widen toward the bottom.
            v = (ddy / S[2] + 1) * .5
            if v < .72:
                edge *= boxpulse(v * 9 - S[7] * .22, clamp(.18 + v, 0, 1), .03)
            m = clamp(v, 0, 1)
            cr = P[2, 0] * (1 - m) + P[3, 0] * m
            cg = P[2, 1] * (1 - m) + P[3, 1] * m
            cb = P[2, 2] * (1 - m) + P[3, 2] * m
        else:
            m = .86 + .28 * tex(T, dx * .55, dy * .55)
            cr, cg, cb = P[3, 0] * m, P[3, 1] * m, P[3, 2] * m
        sun = edge * S[3]
        halo = S[3] * (.10 * math.exp(-d / (S[2] * .9 + .02)) + .035 * math.exp(-d * 1.8))
        r += cr * sun + P[3, 0] * halo
        gg += cg * sun + P[3, 1] * halo
        b += cb * sun + P[3, 2] * halo

    if S[5] > 0 and dy > .004:
        q = 1.0 / (dy + .10)
        u, v = dx * q * .055 + S[7] * .0016, q * .055 + S[7] * .003
        c = tex(T, u, v) * .7 + tex(T, u * 2.7 + .3, v * 2.7) * .3
        a = sstep(.52, .86, c) * S[5] * clamp(dy * 14, 0, 1) * .8
        ddx, ddy = dx - S[0], dy - S[1]
        lit = .10 + 1.1 * math.exp(-math.sqrt(ddx * ddx + ddy * ddy) * 2.0) * min(S[3], 1.6)
        r = r * (1 - a) + a * (P[4, 0] * .5 + P[3, 0] * lit * .7 + P[0, 0]) * .7
        gg = gg * (1 - a) + a * (P[4, 1] * .5 + P[3, 1] * lit * .7 + P[0, 1]) * .7
        b = b * (1 - a) + a * (P[4, 2] * .5 + P[3, 2] * lit * .7 + P[0, 2]) * .7
    return r, gg, b
