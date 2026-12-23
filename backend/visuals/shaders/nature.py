"""Landscapes and elements: water, terrain, cloud sea, fire and forest."""

import math

from numba import njit, prange

from .common import FN, SHADER, TAU, boxpulse, cam_ray, clamp, fract, hash2, sky, sstep, tex


@njit(**SHADER)
def water(out, T, P, S, cam, A):
    """Moving sea under `sky`. A = [t, bass, kick, chop, biolum]"""
    H, W = out.shape[0], out.shape[1]
    t = A[0]
    for i in prange(H):
        py = (H * .5 - i - .5) / H
        for j in range(W):
            px = (j + .5 - W * .5) / H
            dx, dy = cam_ray(px, py, cam)
            if dy > -.0008:
                r, g, b = sky(T, P, dx, dy, S)
            else:
                z = min(cam[1] / -dy, 2000.0)
                X, Z = cam[0] + dx * z, cam[2] + z
                n1 = tex(T, X * .0075 + t * .004, Z * .0075 - t * .006) - .5
                n2 = tex(T, X * .027 - t * .010, Z * .031 + t * .012 + .21) - .5
                n3 = tex(T, X * .10 + t * .03, Z * .13 - t * .02 + .57) - .5
                att = 1 / (1 + z * .006)
                k = A[3] * (.10 + .10 * A[1]) * att
                sx = (n1 * 1.2 + n2 * .8 + n3 * .45) * k
                sy = (n2 * 1.3 + n1 * .6 - n3 * .5) * k
                er, eg, eb = sky(T, P, dx + sx * 1.4, abs(-dy + sy * 2.2) + .002, S)
                fres = .035 + .965 * (1 - clamp(abs(dy) + sy * 2.0, 0.0, 1.0)) ** 5
                r = P[0, 0] * .5 + er * fres
                g = P[0, 1] * .5 + eg * fres
                b = P[0, 2] * .5 + eb * fres
                # Bioluminescence sweeping through the crests, driven by the bass
                if A[4] > 0:
                    v1 = 1 - abs(2 * tex(T, X * .050 + n1 * .5 - t * .006, Z * .072 + t * .010) - 1)
                    v2 = 1 - abs(2 * tex(T, X * .021 + n2 * .22 + .4, Z * .030 - t * .008) - 1)
                    crest = v1 ** 9 * sstep(-.10, .25, n2) + .8 * v2 ** 16
                    band = math.exp(-((fract(Z * .010 - t * .22 + n1 * .8) - .5) / .18) ** 2)
                    q = crest * (.10 + band * 1.5) * A[4] * (.12 + .9 * A[1] + .8 * A[2]) * math.exp(-z * .008) * att
                    r += P[1, 0] * q
                    g += P[1, 1] * q
                    b += P[1, 2] * q
                f = 1 - math.exp(-z * .0016)
                hr, hg, hb = sky(T, P, dx, 0.0, S)
                r, g, b = r * (1 - f) + hr * f * .8, g * (1 - f) + hg * f * .8, b * (1 - f) + hb * f * .8
            out[i, j, 0], out[i, j, 1], out[i, j, 2] = r, g, b


@njit(**FN)
def _peak(T, ix, iz, A):
    """Mountain height at one vertex of the neon grid."""
    x = (ix - .5) * 2
    n = 1 - abs(2 * tex(T, ix * .031, iz * .031) - 1)
    return sstep(A[4], A[4] + 15.0, abs(x)) * A[3] * (n * n * 11 + 4.5 * hash2(ix, iz) * n + .8) * (1 + .20 * A[1])


@njit(**FN)
def _height(T, x, z, style, A):
    """A = [t, bass, energy, amp, valley, …]"""
    if style == 0:
        # Low-poly: heights live on the 2-unit grid and are split into triangles, so the
        # neon lines run straight along the facets.
        gx, gz = x * .5 + .5, z * .5 + .5
        ix, iz = math.floor(gx), math.floor(gz)
        u, v = gx - ix, gz - iz
        a, b = _peak(T, ix, iz, A), _peak(T, ix + 1, iz + 1, A)
        if u > v:
            c = _peak(T, ix + 1, iz, A)
            return a + (c - a) * u + (b - c) * v
        c = _peak(T, ix, iz + 1, A)
        return a + (c - a) * v + (b - c) * u
    if style == 1:
        n = tex(T, x * .010, z * .010)
        m = tex(T, x * .045 + .3, z * .045)
        v = .05 + .95 * sstep(4.0, 34.0, abs(x))
        return A[3] * (max(n - .40, 0.0) * 30 * v + max(m - .52, 0.0) * 3.2) - .25
    n = 1 - abs(2 * tex(T, x * .0065, z * .0065) - 1)
    return A[3] * (n * n * 30 + tex(T, x * .031, z * .031 + .4) * 3.6) * (.12 + .88 * sstep(4.0, 40.0, abs(x)))


@njit(**SHADER)
def terrain(out, T, P, S, cam, A, style, fog):
    """
    Voxel-space ray casting: march each column front to back, filling newly visible spans.
    Style 0 neon grid · 1 lava field · 2 sunlit ridgelines.
    A = [t, bass, energy, amp, valley, kick, scan, blurz]
    """
    H, W = out.shape[0], out.shape[1]
    foc = cam[6]
    hor = H * .5 + math.tan(cam[4]) * foc * H
    cy, sy = math.cos(cam[3]), math.sin(cam[3])
    pix = 1.0 / (H * foc)
    lx, ly = S[0], max(S[1], .12)
    ln = math.sqrt(lx * lx + ly * ly + 1)
    for j in prange(W):
        px = (j + .5 - W * .5) / H / foc
        rx, rz = px * cy + sy, cy - px * sy
        slope = rx / max(rz, .05)
        for i in range(H):
            dy = (hor - i - .5) / H / foc
            r, g, b = sky(T, P, slope, max(dy, 0.0), S)
            out[i, j, 0], out[i, j, 1], out[i, j, 2] = r, g, b
        ytop = H                                   # first row not yet covered
        z = pz = .8
        ph = _height(T, cam[0] + rx * z, cam[2] + rz * z, style, A)
        pscr = hor - (ph - cam[1]) / z * foc * H
        while z < 260 and ytop > 0:
            z += .05 + z * .013
            x, zz = cam[0] + rx * z, cam[2] + rz * z
            h = _height(T, x, zz, style, A)
            scr = hor - (h - cam[1]) / z * foc * H
            if scr < ytop:
                i0 = max(0, int(math.ceil(scr - .5)))
                e = .4 + z * .01
                hx = (_height(T, x + e, zz, style, A) - h) / e
                hz = (h - ph) / max(z - pz, 1e-3)
                span = max(pscr - scr, 1e-3)
                nl = math.sqrt(hx * hx + hz * hz + 1)
                diff = max(0.0, (-hx * lx + ly - hz) / (nl * ln))
                f = 1 - math.exp(-z * fog)
                for i in range(i0, min(ytop, H)):
                    w = clamp((pscr - i - .5) / span, 0, 1)
                    zp = pz + (z - pz) * w
                    X, Z, h_ = cam[0] + rx * zp, cam[2] + rz * zp, ph + (h - ph) * w
                    if style == 0:
                        cell = 2.0
                        fw = zp * pix
                        fwz = min(fw * zp / max(abs(cam[1] - h_), .3), 3.0) + A[7] * .3
                        gx = clamp(boxpulse(X / cell + .518, .036, fw / cell * 1.6), 0, 1)
                        gz = clamp(boxpulse(Z / cell + .518, .036, fwz / cell * 1.2), 0, 1)
                        up = clamp(h_ / 9.0, 0, 1)
                        scan = math.exp(-((Z - cam[2] - A[6]) / 5.0) ** 2) * 1.6
                        amp = max(gx, gz) * (.85 + 1.6 * A[5] + 4 * scan) + .05 * scan
                        q = diff * .16 * clamp(h_, 0, 1)
                        r = P[0, 0] * .25 + (P[1, 0] * (1 - up) + P[2, 0] * up) * amp + P[4, 0] * q
                        g = P[0, 1] * .25 + (P[1, 1] * (1 - up) + P[2, 1] * up) * amp + P[4, 1] * q
                        b = P[0, 2] * .25 + (P[1, 2] * (1 - up) + P[2, 2] * up) * amp + P[4, 2] * q
                    elif style == 1:
                        n = tex(T, X * .045 + A[0] * .004, Z * .045 - A[0] * .005)
                        v1 = 1 - abs(2 * tex(T, X * .040 + n * .10, Z * .040 + A[0] * .003) - 1)
                        v2 = 1 - abs(2 * tex(T, X * .120 + n * .25, Z * .120) - 1)
                        crack = 1 - abs(2 * tex(T, X * .035, Z * .035 + .2) - 1)
                        hp = max(h_, 0.0)
                        # Cooling crust on the valley floor, split by glowing seams and a few open pools
                        hot = (1 - sstep(-.05, .60, h_)) * (.03 + .85 * sstep(.86, .99, v1) + .40 * sstep(.88, .99, v2)
                                                            + .70 * sstep(.62, .78, n))
                        hot += sstep(.95, .998, crack) * .6 * math.exp(-hp * .35)
                        hot *= .75 + .55 * A[1] + .65 * A[5]
                        rock = .010 + .05 * diff
                        gl = math.exp(-hp * .5) * .10 * (1 + A[1])
                        h2 = hot * hot
                        r = rock + P[2, 0] * hot * 1.7 + P[3, 0] * h2 * .55 + P[1, 0] * gl
                        g = rock * .8 + P[2, 1] * hot * .75 + P[3, 1] * h2 * .42 + P[1, 1] * gl
                        b = rock * .8 + P[2, 2] * hot * .45 + P[3, 2] * h2 * .25 + P[1, 2] * gl
                    else:
                        n = tex(T, X * .09, Z * .09)
                        snow = sstep(.55, .8, 1 / nl) * sstep(4, 11, h_ + n * 5)
                        k = diff * (.8 + .5 * n) * 2.4
                        br = (.055 + .55 * snow) * (.6 + .6 * n)
                        amb = .20 + .20 * n
                        r = br * (P[3, 0] * k + P[4, 0] * amb + P[0, 0])
                        g = br * (P[3, 1] * k + P[4, 1] * amb + P[0, 1])
                        b = br * (P[3, 2] * k + P[4, 2] * amb + P[0, 2])
                    out[i, j, 0] = r * (1 - f) + (P[4, 0] * .55 * S[8] + P[0, 0] * .3) * f
                    out[i, j, 1] = g * (1 - f) + (P[4, 1] * .55 * S[8] + P[0, 1] * .3) * f
                    out[i, j, 2] = b * (1 - f) + (P[4, 2] * .55 * S[8] + P[0, 2] * .3) * f
                ytop = min(ytop, i0)
            ph, pz, pscr = h, z, scr


@njit(**SHADER)
def clouds(out, T, P, S, cam, A):
    """Flight above a volumetric cloud sea. A = [t, kick, bass, cover]"""
    H, W = out.shape[0], out.shape[1]
    N = 14
    for i in prange(H):
        py = (H * .5 - i - .5) / H
        for j in range(W):
            px = (j + .5 - W * .5) / H
            dx, dy = cam_ray(px, py, cam)
            r, g, b = sky(T, P, dx, max(dy, 0.0), S)
            if dy < -.004:
                tr = 1.0
                ar = ag = ab = 0.0
                sdx, sdy = dx - S[0], dy - S[1]
                phase = (.05 + .42 * math.exp(-(sdx * sdx + sdy * sdy) * 2.2)) * S[3] * .55
                for k in range(N):
                    lay = k / (N - 1)
                    z = (cam[1] + .75 * lay) / -dy
                    if z > 160:
                        break
                    X, Z = cam[0] + dx * z, cam[2] + z
                    n = (tex(T, X * .034 + A[0] * .0005, Z * .034) * .62 + tex(T, X * .120, Z * .120 + A[0] * .002) * .26
                         + tex(T, X * .41, Z * .41 + A[0] * .004) * .12)
                    d = sstep(A[3] - .20 * lay, A[3] + .26 - .20 * lay, n)
                    if d <= 0:
                        continue
                    ns = (tex(T, X * .034 + S[0] * .012, Z * .034 + .014) * .62
                          + tex(T, X * .120 + S[0] * .02, Z * .120 + .022) * .26
                          + tex(T, X * .41 + S[0] * .02, Z * .41 + .03) * .12)
                    lit = clamp(.42 + (n - ns) * 9.0, .03, 1.7) * (1 - .75 * lay) * phase
                    a = d * .34
                    f = math.exp(-z * .010)
                    # Lightning-like glow from inside the deck on heavy kicks
                    fl = A[1] * sstep(.62, .85, tex(T, X * .008 + math.floor(A[0] * 2) * .31, Z * .008)) * lay * 1.6
                    ar += tr * a * ((P[3, 0] * lit + P[2, 0] * .10 * (1 - .6 * lay) + P[0, 0] + P[1, 0] * fl) * f + r * (1 - f))
                    ag += tr * a * ((P[3, 1] * lit + P[2, 1] * .10 * (1 - .6 * lay) + P[0, 1] + P[1, 1] * fl) * f + g * (1 - f))
                    ab += tr * a * ((P[3, 2] * lit + P[2, 2] * .10 * (1 - .6 * lay) + P[0, 2] + P[1, 2] * fl) * f + b * (1 - f))
                    tr *= 1 - a
                    if tr < .02:
                        break
                bd = math.exp(-min(cam[1] / -dy, 400.0) * .012)
                r = ar + tr * (r * (1 - bd) + P[0, 0] * .6 * bd)
                g = ag + tr * (g * (1 - bd) + P[0, 1] * .6 * bd)
                b = ab + tr * (b * (1 - bd) + P[0, 2] * .6 * bd)
            out[i, j, 0], out[i, j, 1], out[i, j, 2] = r, g, b


@njit(**SHADER)
def fire(out, T, P, A):
    """A = [t, bass, kick, height, ring]"""
    H, W = out.shape[0], out.shape[1]
    t = A[0]
    ht = A[3] * (.72 + .75 * A[1] + .20 * A[2])
    for i in prange(H):
        yy = (H * .5 - i - .5) / H
        for j in range(W):
            xx = (j + .5 - W * .5) / H
            x, y = xx, yy + .5                      # y = 0 at the bottom edge
            if A[4] > 0:
                # Ring of fire: wrap the flame field around a circle (integer turns keep it seamless)
                rr = math.hypot(xx, yy)
                rad = .235 + .035 * A[2]
                x = math.atan2(xx, yy) / TAU
                y = abs(rr - rad) * (2.0 if rr > rad else 5.5) + .22
                w1 = tex(T, x, y * .28 - t * .105) - .5
                w2 = tex(T, x * 2, y * .55 - t * .21 + .4) - .5
                n = tex(T, x + w2 * .06 + w1 * .05, y * .30 - t * .26)
                fine = tex(T, x * 4 + w2 * .15, y * 1.0 - t * .62)
            else:
                w1 = tex(T, x * .42 + .1, y * .28 - t * .105) - .5
                w2 = tex(T, x * .9 + w1 * .28, y * .55 - t * .21 + .4) - .5
                n = tex(T, x * .55 + w2 * .16 + w1 * .10, y * .30 - t * .26)
                fine = tex(T, x * 2.1 + w2 * .25, y * 1.0 - t * .62)
            f = clamp(n * .78 + fine * .34 + .05 - (y / ht) * .95, 0, 1.25)
            c = f * f
            h = c * c * 2.2
            sm = tex(T, x * .5 + w1 * .3, y * .35 - t * .07) * sstep(0, .8, y) * .06
            out[i, j, 0] = P[1, 0] * f * 1.5 + P[2, 0] * c * 1.6 + P[3, 0] * h + P[4, 0] * sm + P[0, 0] * .3
            out[i, j, 1] = P[1, 1] * f * .8 + P[2, 1] * c * 1.6 + P[3, 1] * h + P[4, 1] * sm + P[0, 1] * .3
            out[i, j, 2] = P[1, 2] * f * .6 + P[2, 2] * c * 1.2 + P[3, 2] * h * .8 + P[4, 2] * sm + P[0, 2] * .3


@njit(**SHADER)
def forest(out, T, P, A):
    """A = [t, travel, bass, kick, light_x, light_y]"""
    H, W = out.shape[0], out.shape[1]
    N = 8
    aa = 1.4 / H
    adv = A[1] * .22
    for i in prange(H):
        yy = (H * .5 - i - .5) / H
        for j in range(W):
            xx = (j + .5 - W * .5) / H
            dl = math.hypot(xx - A[4], yy - A[5])
            m = tex(T, xx * .22 + A[0] * .004, yy * .22 + A[0] * .002)
            gl = (.34 + 2.1 * math.exp(-dl * 2.3) + 3.4 * math.exp(-dl * dl * 80)) * (.75 + .5 * A[2])
            q = gl * (.55 + .8 * m)
            r = P[0, 0] * .5 + (P[4, 0] * .8 + P[3, 0] * .25) * q
            g = P[0, 1] * .5 + (P[4, 1] * .8 + P[3, 1] * .25) * q
            b = P[0, 2] * .5 + (P[4, 2] * .8 + P[3, 2] * .25) * q
            for l in range(N):
                # Layers approach the camera and recycle, giving an endless dolly-in
                ph = (l + fract(adv)) / N
                idx = l - int(math.floor(adv))
                dep = .16 + 2.0 * ph * ph
                vis = sstep(0, .14, ph) * (1 - sstep(.88, 1.0, ph))
                gy = -.04 - .20 * dep                 # where this layer meets the ground
                cell = xx / dep * 2.6 + idx * 7.31
                yd = yy / dep
                cov = 0.0
                for c in range(-1, 2):
                    ic = math.floor(cell) + c
                    h1, h2 = hash2(ic, idx * 3 + 11), hash2(ic, idx * 5 + 29)
                    if h1 < .30:
                        continue
                    wob = (tex(T, ic * .137 + .5, yd * .13) - .5) * .25
                    tx = (ic + .2 + .6 * h2 + wob + (h1 - .5) * .22 * yd - cell) / 2.6 * dep
                    half = dep * (.012 + .030 * h2) * (1 + .55 * math.exp(-(yy - gy) * 5 / dep))
                    cov = max(cov, clamp(.5 + (half - abs(tx)) / (aa * (1 + 2.5 * ph * ph * ph)), 0, 1))
                # Canopy and undergrowth from thresholded noise
                lf = tex(T, xx / dep * .33 + idx * .213, yd * .33 + idx * .37)
                lf2 = tex(T, xx / dep * 1.3 + idx * .1 + A[0] * .001, yd * 1.3)
                can = sstep(.42, .60, sstep(.0, .55, (yy + .02) / dep * .8 + (lf - .5) * 1.3 + (lf2 - .5) * .7 - .26))
                und = sstep(.02, -.02, (yy - gy) / dep - (lf - .35) * .20 - (lf2 - .5) * .12)
                cov = max(cov, max(can * .96, und)) * vis
                k = (1 - ph) ** 1.7
                q = k * gl * .62
                r = r * (1 - cov) + (P[4, 0] * q * .75 + P[2, 0] * q * .10 + P[0, 0] * .05) * cov
                g = g * (1 - cov) + (P[4, 1] * q * .75 + P[2, 1] * q * .10 + P[0, 1] * .05) * cov
                b = b * (1 - cov) + (P[4, 2] * q * .75 + P[2, 2] * q * .10 + P[0, 2] * .05) * cov
                mist = .13 * k * m * math.exp(-abs(yy - gy) * 4) * (1 + A[2])
                r += P[4, 0] * mist
                g += P[4, 1] * mist
                b += P[4, 2] * mist
            out[i, j, 0], out[i, j, 1], out[i, j, 2] = r, g, b
