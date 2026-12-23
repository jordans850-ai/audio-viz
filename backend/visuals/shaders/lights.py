"""Additive light primitives: volumetric beams, glowing segments, bokeh discs."""

import math

from numba import njit, prange

from .common import SHADER, clamp, tex


@njit(**SHADER)
def beams(out, T, B, t, haze):
    """
    Volumetric light beams through drifting haze. Rows of B:
    ox, oy, dirx, diry, width, spread, falloff, r, g, b, thinning
    """
    H, W = out.shape[0], out.shape[1]
    n = B.shape[0]
    for i in prange(H):
        yy = (H * .5 - i - .5) / H
        for j in range(W):
            xx = (j + .5 - W * .5) / H
            r = g = b = 0.0
            hz = 1 + haze * (tex(T, xx * .32 + t * .010, yy * .32 - t * .016) * 1.5
                             + tex(T, xx * .9 - t * .02, yy * .9 + t * .01) * .9 - 1.25)
            hz = max(hz, .06)
            for k in range(n):
                px, py = xx - B[k, 0], yy - B[k, 1]
                al = px * B[k, 2] + py * B[k, 3]
                if al < 0:
                    continue
                w = B[k, 4] + B[k, 5] * al
                q = (px * B[k, 3] - py * B[k, 2]) / w
                if q * q > 9:
                    continue
                e = math.exp(-q * q - al * B[k, 6]) * (B[k, 4] / w) ** B[k, 10]
                r += B[k, 7] * e
                g += B[k, 8] * e
                b += B[k, 9] * e
            out[i, j, 0] = r * hz
            out[i, j, 1] = g * hz
            out[i, j, 2] = b * hz


@njit(**SHADER)
def segments(out, S):
    """Additive soft lines. Rows: x0, y0, x1, y1 (pixels), width, r, g, b"""
    H, W = out.shape[0], out.shape[1]
    nb = 24
    for band in prange(nb):
        lo, hi = band * H // nb, (band + 1) * H // nb
        for k in range(S.shape[0]):
            ax, ay, bx, by, w = S[k, 0], S[k, 1], S[k, 2], S[k, 3], S[k, 4]
            m = w * 2.6 + 1
            y0, y1 = max(lo, int(min(ay, by) - m)), min(hi, int(max(ay, by) + m) + 1)
            x0, x1 = max(0, int(min(ax, bx) - m)), min(W, int(max(ax, bx) + m) + 1)
            if y0 >= y1 or x0 >= x1:
                continue
            dx, dy = bx - ax, by - ay
            il = 1.0 / (dx * dx + dy * dy + 1e-9)
            iw = 1.0 / (w * w)
            for i in range(y0, y1):
                s0, s1 = x0, x1
                if abs(dy) > 1e-3:                      # restrict the scan to pixels near the line
                    ca, cb = ax + (i - m - ay) / dy * dx, ax + (i + m - ay) / dy * dx
                    s0, s1 = max(x0, int(min(ca, cb) - m)), min(x1, int(max(ca, cb) + m) + 1)
                for j in range(s0, s1):
                    h = clamp(((j - ax) * dx + (i - ay) * dy) * il, 0, 1)
                    ex, ey = j - ax - dx * h, i - ay - dy * h
                    q = (ex * ex + ey * ey) * iw
                    if q < 6:
                        e = math.exp(-q)
                        out[i, j, 0] += S[k, 5] * e
                        out[i, j, 1] += S[k, 6] * e
                        out[i, j, 2] += S[k, 7] * e


@njit(**SHADER)
def discs(out, D):
    """Additive bokeh discs with a bright rim. Rows: x, y, radius (pixels), r, g, b, rim"""
    H, W = out.shape[0], out.shape[1]
    nb = 24
    for band in prange(nb):
        lo, hi = band * H // nb, (band + 1) * H // nb
        for k in range(D.shape[0]):
            cx, cy, rad = D[k, 0], D[k, 1], D[k, 2]
            y0, y1 = max(lo, int(cy - rad - 1)), min(hi, int(cy + rad + 2))
            x0, x1 = max(0, int(cx - rad - 1)), min(W, int(cx + rad + 2))
            soft = 1.0 + rad * .12
            for i in range(y0, y1):
                for j in range(x0, x1):
                    d = math.hypot(j - cx, i - cy)
                    a = clamp((rad - d) / soft + .5, 0, 1)
                    if a > 0:
                        q = d / (rad + 1e-6)
                        a *= .55 + D[k, 6] * q * q * q
                        out[i, j, 0] += D[k, 3] * a
                        out[i, j, 1] += D[k, 4] * a
                        out[i, j, 2] += D[k, 5] * a
