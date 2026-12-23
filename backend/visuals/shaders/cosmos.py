"""Deep space: nebula flight, gas giant, and a ray-traced black hole."""

import math

from numba import njit, prange

from .common import SHADER, TAU, clamp, fract, hash2, sstep, tex


@njit(**SHADER)
def nebula(out, T, P, A):
    """Infinite-zoom layered nebula. A = [t, travel, bass, kick, rot, density, ox, oy]"""
    H, W = out.shape[0], out.shape[1]
    cr, sr = math.cos(A[4]), math.sin(A[4])
    for i in prange(H):
        y0 = (H * .5 - i - .5) / H
        for j in range(W):
            x0 = (j + .5 - W * .5) / H
            x, y = x0 * cr - y0 * sr + A[6], x0 * sr + y0 * cr + A[7]
            r, g, b = P[0, 0] * .35, P[0, 1] * .35, P[0, 2] * .35
            for l in range(3):
                c = A[1] * .05 + l / 3.0
                ph = fract(c)
                sc = .62 * math.exp(-ph * 1.7) * .55
                w = math.sin(math.pi * ph) ** 2 * A[5]
                sd = l * .371 + math.floor(c) * .173
                u, v = x * sc + sd, y * sc + sd * 1.7
                q1 = tex(T, u + A[0] * .0009, v)
                q2 = tex(T, u + .31 + q1 * .14, v + .17 - A[0] * .0007)
                n = tex(T, u * 1.6 + q2 * .22, v * 1.6 + q1 * .22)
                d = sstep(.46, .92, n * .74 + tex(T, u * 5 + q1 * .3, v * 5) * .26)
                fil = max(1 - abs(2 * n - 1), 0.0) ** 14 * sstep(.35, .7, q2)
                e = (d * .85 + fil * .22) * w * (1 - .80 * sstep(.62, .32, q1)) * (.50 + .5 * A[2])
                m = sstep(.35, .65, q2)
                h = d * d * d * d * w * .42
                r += (P[1, 0] * m + P[2, 0] * (1 - m)) * e + P[3, 0] * h
                g += (P[1, 1] * m + P[2, 1] * (1 - m)) * e + P[3, 1] * h
                b += (P[1, 2] * m + P[2, 2] * (1 - m)) * e + P[3, 2] * h
            out[i, j, 0], out[i, j, 1], out[i, j, 2] = r, g, b


@njit(**SHADER)
def planet(out, T, P, cx, cy, rad, spin, lx, ly, lz, ring, kick):
    """Gas giant with atmosphere, terminator and optional ring. l = light direction."""
    H, W = out.shape[0], out.shape[1]
    tilt = .32
    ctl, stl = math.cos(tilt), math.sin(tilt)
    ct, st = math.cos(.42), math.sin(.42)
    llx, lly = lx * ct + ly * st, ly * ct - lx * st     # light in the tilted frame
    aa = 1.5 / (H * rad)
    for i in prange(H):
        y0 = (H * .5 - i - .5) / H - cy
        for j in range(W):
            x0 = (j + .5 - W * .5) / H - cx
            x, y = (x0 * ct + y0 * st) / rad, (y0 * ct - x0 * st) / rad
            d2 = x * x + y * y
            if d2 > 9.5:
                continue
            r, g, b = out[i, j, 0], out[i, j, 1], out[i, j, 2]
            d = math.sqrt(d2)
            if d > 1:                                   # atmosphere halo
                h = math.exp(-(d - 1) * 13) * clamp(.35 + (x * llx + y * lly) / d, 0, 1) * (.9 + .5 * kick)
                r += P[1, 0] * h
                g += P[1, 1] * h
                b += P[1, 2] * h
            cov = clamp(.5 + (1 - d) / aa, 0, 1)
            if cov > 0:
                z = math.sqrt(max(1 - d2, 0.0))
                lat = y * ctl + z * stl
                lon = math.atan2(x, z * ctl - y * stl) / TAU + spin
                wob = tex(T, lon * 2, lat * .35) - .5
                m = tex(T, .13, lat * .52 + wob * .055) * 1.5 - .25
                m = clamp(m + (tex(T, lon * 3 + wob * .1, lat * 1.4) - .5) * .35, 0, 1)
                nl = x * llx + y * lly + z * lz
                lit = sstep(-.10, .85, nl) * .62
                fr = (1 - z) ** 3 * clamp(nl + .35, 0, 1) * 1.5
                pr = (P[2, 0] * .55 * (1 - m) + (P[3, 0] * .75 + .05) * m) * lit + P[1, 0] * fr
                pg = (P[2, 1] * .55 * (1 - m) + (P[3, 1] * .75 + .05) * m) * lit + P[1, 1] * fr
                pb = (P[2, 2] * .55 * (1 - m) + (P[3, 2] * .75 + .05) * m) * lit + P[1, 2] * fr
                r, g, b = r * (1 - cov) + pr * cov, g * (1 - cov) + pg * cov, b * (1 - cov) + pb * cov
            if ring > 0:
                yr = y / tilt * .95
                rr = math.sqrt(x * x + yr * yr)
                if 1.35 < rr < 2.6 and (y < 0 or d > 1):
                    dn = tex(T, rr * .9, .41) * .7 + tex(T, rr * 3.1, .77) * .3
                    k = sstep(1.35, 1.45, rr) * sstep(2.6, 2.35, rr) * sstep(.25, .8, dn) * ring
                    if abs(rr - 2.02) < .045:
                        k *= .25
                    # Planet's shadow across the half of the ring facing away from the light
                    away = sstep(.0, .5, -(x * llx + yr * lly))
                    shd = 1 - .9 * away * sstep(1.10, .80, abs(x * lly - yr * llx))
                    al = k * .7
                    q = k * shd * .55
                    r = r * (1 - al) + (P[3, 0] * .55 + P[1, 0] * .25) * q
                    g = g * (1 - al) + (P[3, 1] * .55 + P[1, 1] * .25) * q
                    b = b * (1 - al) + (P[3, 2] * .55 + P[1, 2] * .25) * q
            out[i, j, 0], out[i, j, 1], out[i, j, 2] = r, g, b


@njit(**SHADER)
def trace_geodesics(M, foc, dist, incl, roll):
    """
    Integrate Schwarzschild null geodesics for every pixel, once per shot.
    M[..., 0:4] = (r1, phi1, r2, phi2) of the first two accretion-disk crossings (r = 0 → none)
    M[..., 4:7] = escape direction, M[..., 7] = 1 if the ray fell through the horizon.
    Units: Schwarzschild radius = 1.
    """
    H, W = M.shape[0], M.shape[1]
    ci, si = math.cos(incl), math.sin(incl)
    cr, sr = math.cos(roll), math.sin(roll)
    for i in prange(H):
        y0 = (H * .5 - i - .5) / H
        for j in range(W):
            x0 = (j + .5 - W * .5) / H
            u, v = x0 * cr - y0 * sr, x0 * sr + y0 * cr
            n = math.sqrt(u * u + v * v + foc * foc)
            dx, ey, ez = u / n, v / n, foc / n
            # Camera on the -z side, raised by `incl` above the disk plane (y = 0)
            x, y, z = 0.0, dist * si, -dist * ci
            dy, dz = ey * ci - ez * si, ez * ci + ey * si
            hx, hy, hz = y * dz - z * dy, z * dx - x * dz, x * dy - y * dx
            h2 = hx * hx + hy * hy + hz * hz
            c, cap = 0, 0.0
            for q in range(8):
                M[i, j, q] = 0
            for s in range(420):
                rr = math.sqrt(x * x + y * y + z * z)
                if rr < 1.02:
                    cap = 1.0
                    break
                if rr > dist * 1.25 and x * dx + y * dy + z * dz > 0:
                    break
                st = clamp(.0225 * rr * rr, .03, .9)
                mx, my, mz = x + dx * st * .5, y + dy * st * .5, z + dz * st * .5
                m2 = mx * mx + my * my + mz * mz
                k = -1.5 * h2 / (m2 * m2 * math.sqrt(m2)) * st
                dx, dy, dz = dx + mx * k, dy + my * k, dz + mz * k
                nx, ny, nz = x + dx * st, y + dy * st, z + dz * st
                if y * ny < 0 and c < 2:
                    w = y / (y - ny)
                    qx, qz = x + (nx - x) * w, z + (nz - z) * w
                    rd = math.hypot(qx, qz)
                    if 2.6 < rd < 13.0:
                        M[i, j, c * 2] = rd
                        M[i, j, c * 2 + 1] = math.atan2(qz, qx)
                        c += 1
                x, y, z = nx, ny, nz
            n = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-9
            M[i, j, 4], M[i, j, 5], M[i, j, 6], M[i, j, 7] = dx / n, dy / n, dz / n, cap


@njit(**SHADER)
def black_hole(out, T, P, M, A):
    """Shade a traced geodesic map. A = [t, bass, kick, spin]"""
    H, W = out.shape[0], out.shape[1]
    for i in prange(H):
        for j in range(W):
            r = g = b = 0.0
            if M[i, j, 7] < .5:
                u, v = math.atan2(M[i, j, 4], M[i, j, 6]) / TAU, M[i, j, 5] * .35
                n = tex(T, u * 1.4 + .1, v * 1.4)
                q = tex(T, u * 2.6 + n * .2, v * 2.6 + .4)
                e = sstep(.5, .95, n * .6 + q * .4) * .24
                r = P[0, 0] * .25 + (P[2, 0] * q + P[4, 0] * (1 - q)) * e
                g = P[0, 1] * .25 + (P[2, 1] * q + P[4, 1] * (1 - q)) * e
                b = P[0, 2] * .25 + (P[2, 2] * q + P[4, 2] * (1 - q)) * e
                sx, sy = u * 900, v * 900
                ix, iy = math.floor(sx), math.floor(sy)
                s = hash2(ix, iy)
                if s > .965:
                    k = math.exp(-((sx - ix - .5) ** 2 + (sy - iy - .5) ** 2) * 14) * (s - .965) * 60
                    r, g, b = r + k, g + k, b + k
            for c in range(1, -1, -1):
                rd = M[i, j, c * 2]
                if rd <= 0:
                    continue
                ph = M[i, j, c * 2 + 1]
                om = 2.4 / (rd * math.sqrt(rd))
                # Differential rotation shears the texture; crossfading two phases keeps it bounded.
                dens = 0.0
                for q in range(2):
                    f = fract(A[0] * .11 + q * .5)
                    a = (ph - om * (f - .5) * 9.0 - A[3]) / TAU
                    dens += (1 - abs(2 * f - 1)) * (tex(T, a + q * .37, rd * .11) * .45
                                                    + tex(T, a * 3.0, rd * .33 + q * .2) * .55)
                edge = sstep(2.65, 3.3, rd) * sstep(13.0, 7.0, rd)
                hot = (3.1 / rd) ** 1.55
                # Relativistic beaming: the approaching side is brighter
                beam = (1 + .42 * math.cos(ph) * min(1.0, 2.0 / math.sqrt(rd))) ** 3
                shock = math.exp(-((rd - 3.0 - fract(A[0] * .5) * 9.0) / .7) ** 2) * A[2] * .9
                e = edge * ((.25 + 1.9 * sstep(.28, .80, dens)) * hot * beam * (1.0 + .9 * A[1]) + shock)
                m = clamp(hot * beam * .55, 0, 1)
                al = 1 - clamp(e * 1.1, 0, .94)
                e *= 1.05
                r = r * al + (P[1, 0] * (1 - m) + P[3, 0] * m) * e
                g = g * al + (P[1, 1] * (1 - m) + P[3, 1] * m) * e
                b = b * al + (P[1, 2] * (1 - m) + P[3, 2] * m) * e
            out[i, j, 0], out[i, j, 1], out[i, j, 2] = r, g, b
