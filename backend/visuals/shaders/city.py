"""Night city street, race circuit and the hero car."""

import math

from numba import njit, prange

from .common import FN, SHADER, boxpulse, cam_ray, clamp, fract, hash2, rbox, sky, sstep, tex


@njit(**FN)
def _facade(P, k, side, zw, y, dist, height, L, bseed, A, pix):
    """Shade one building face. A = [t, kick, high, blurz, glow, chase]"""
    loc = zw / L - math.floor(zw / L)
    h1, h2 = hash2(bseed, 17 + side), hash2(bseed, 71 + side)
    wx, wy = 2.3 + 1.6 * h1, 3.1
    fx, fy = loc * L / wx, y / wy
    ix, iy = math.floor(fx), math.floor(fy)
    fw = dist * pix
    blur_x = (fw * 1.6 + A[3]) / wx
    occ = .16 + .34 * h2
    on = hash2(ix + bseed * 57, iy + 13 * k) < occ
    m = clamp(boxpulse(fx - .16, .66, blur_x), 0, 1) * clamp(boxpulse(fy - .24, .52, fw / wy), 0, 1)
    fade = sstep(.35, 1.4, blur_x)
    hc = hash2(ix * 3 + bseed, iy * 7)
    lit = (1.0 if on else .025) * (1 - fade) + occ * fade
    w = m * lit * (.20 + .75 * hash2(iy + bseed, ix)) * (.8 + .25 * A[2])
    # Interiors: ceiling light falling off toward the sill, blinds, a central mullion
    u, v = fx - ix, fy - iy
    near = 1 - fade
    w *= 1 - near * (.62 * sstep(.76, .24, v) + .25 * boxpulse(v * 9 + h1, .35, fw / wy * 9))
    w *= 1 - near * .8 * math.exp(-((u - .49) / (.025 + blur_x)) ** 2)
    if hc < .62:
        r, g, b = w * 1.0, w * .60, w * .26
    else:
        c = 1 if hc < .82 else 2
        r, g, b = w * (P[c, 0] + .15), w * (P[c, 1] + .15), w * (P[c, 2] + .15)

    # Full-height LED façades that chase upward on the beat
    if h2 > .74:
        c = 1 if h1 < .5 else 2
        q = boxpulse(y * .16 - A[0] * .9, .20, fw * .16 + .02) * (.45 + 1.6 * A[1])
        r += P[c, 0] * q
        g += P[c, 1] * q
        b += P[c, 2] * q
    # Vertical neon blade signs
    if h1 > .42:
        x = (loc - (.12 + .6 * h2)) * L
        if 5.0 < y < 10 + 12 * h1:
            q = math.exp(-(x * x) / (.10 + A[3] * A[3] * .3 + fw * fw)) / (1 + A[3] * .8)
            q *= (.35 + .65 * (hash2(math.floor(y * .8), bseed) > .3)) * (2.0 + 2.6 * A[1])
            c = 1 + int(hash2(bseed, 5) * 2.999)
            r += P[c, 0] * q
            g += P[c, 1] * q
            b += P[c, 2] * q
    # Street-level shopfronts
    if y < 4.2:
        # Backlit sign fascia over a warm window with shelves and mullions
        s4 = loc * 5
        shop = math.floor(s4)
        bw = (fw + A[3]) * 5 / L
        c = 1 + int(hash2(bseed, 31 + shop) * 2.999)
        gap = clamp(boxpulse(s4 - .06, .88, bw), 0, 1)
        hs = hash2(bseed, shop)
        sign = math.exp(-((y - 3.55) / .30) ** 4) * gap * (.35 + 1.1 * hs) * (.9 + .5 * A[1])
        sign *= .55 + .45 * boxpulse(s4 * (5 + math.floor(hs * 5)), .62, bw * 9)
        win = sstep(3.0, 2.7, y) * sstep(.35, .6, y) * gap * (.10 + .34 * hash2(bseed, shop + 50))
        win *= (.55 + .45 * boxpulse(s4 * 4, .90, bw * 4)) * (.6 + .4 * boxpulse(y * 1.7, .8, fw * 2))
        r += P[c, 0] * (sign + win * .35) + win * .55
        g += P[c, 1] * (sign + win * .35) + win * .36
        b += P[c, 2] * (sign + win * .35) + win * .20
    # Bounce light from the street, and a lit roof edge
    e = math.exp(-y * .14) * A[4] * .22
    r += P[4, 0] * e + P[0, 0] * .25
    g += P[4, 1] * e + P[0, 1] * .25
    b += P[4, 2] * e + P[0, 2] * .25
    if h2 < .35:
        q = math.exp(-((height - y) / (.18 + fw)) ** 2) * 1.6
        r += P[1, 0] * q
        g += P[1, 1] * q
        b += P[1, 2] * q
    return r, g, b


@njit(**FN)
def _wall_hit(W, cx, dx, curve):
    """Nearest positive z with |x| = W along a road that bends by curve·z². Returns (z, side)."""
    best, side = 1e9, 0
    for s in range(2):
        sg = 1.0 if s == 0 else -1.0
        q, d, c = W - sg * cx, sg * dx, sg * curve
        disc = d * d - 4 * c * q
        if disc >= 0:
            den = d + math.sqrt(disc)
            if den > 1e-5:
                z = 2 * q / den
                if 0 < z < best:
                    best, side = z, s
    return best, side


@njit(**FN)
def _street(T, P, S, cx, cy, z0, dx, dy, curve, A, fog, pix):
    """Trace a ray that stays above ground: three rows of buildings, then sky. Returns (r, g, b, hit_sky)."""
    slant = math.sqrt(1 + dx * dx + dy * dy)
    for k in range(3):
        z, side = _wall_hit((13.5, 27.0, 52.0)[k], cx, dx, curve)
        y = cy + dy * z
        if z > 900 or y < 0:
            continue
        L = (17.0, 25.0, 40.0)[k]
        zw = z0 + z
        cell = math.floor(zw / L)
        bseed = int(cell) * 31 + k * 1009 + side * 7717
        hh = hash2(bseed, 3)
        height = (9 + 44 * hh * hh) * (1 + .75 * k)
        if zw / L - cell < .07 + .10 * hash2(bseed, 9) or y > height:
            continue                                   # alley, or over the roof
        dist = z * slant
        r, g, b = _facade(P, k, side, zw, y, dist, height, L, bseed, A, pix)
        f = 1 - math.exp(-dist * fog)
        gl = A[4] * math.exp(-max(dy, 0.0) * 3.0) * .62
        return (r * (1 - f) + (P[4, 0] * gl + P[0, 0] * .3) * f,
                g * (1 - f) + (P[4, 1] * gl + P[0, 1] * .3) * f,
                b * (1 - f) + (P[4, 2] * gl + P[0, 2] * .3) * f, 0.0)
    r, g, b = sky(T, P, dx, max(dy, 0.0), S)
    return r, g, b, 1.0


@njit(**SHADER)
def city(out, T, P, S, cam, A, fog, wet, lanes, race):
    """
    Wet neon street or, with race=1, a night circuit with rumble strips.
    A = [t, kick, high, blurz, glow, chase]; blurz = metres travelled during the shutter.
    """
    H, W = out.shape[0], out.shape[1]
    pix = 1.0 / (H * cam[6])
    cx, ch, z0, curve = cam[0], cam[1], cam[2], cam[7]
    half = lanes * 3.4 * .5 + .8
    SR = S.copy()                       # reflected sky: no hard-edged moon, no stars
    SR[3] = SR[6] = 0.0
    for i in prange(H):
        py = (H * .5 - i - .5) / H
        for j in range(W):
            px = (j + .5 - W * .5) / H
            dx, dy = cam_ray(px, py, cam)
            zg = ch / -dy if dy < -1e-4 else 1e9
            zw, _ = _wall_hit(13.5, cx, dx, curve)
            if zw < zg or zg > 700:
                r, g, b, _ = _street(T, P, S, cx, ch, z0, dx, dy, curve, A, fog, pix)
                out[i, j, 0], out[i, j, 1], out[i, j, 2] = r, g, b
                continue

            X = cx + dx * zg - curve * zg * zg
            Z = z0 + zg
            slant = math.sqrt(1 + dx * dx + dy * dy)
            dist = zg * slant
            fwx = dist * pix
            fwz = fwx / max(ch / dist, .02) + A[3]
            n1 = tex(T, X * .021, Z * .021 / (1 + A[3] * .3))
            n2 = tex(T, X * .19, Z * .19 / (1 + A[3] * 3))
            r = g = b = .008 + .016 * n2 / (1 + dist * .03)
            ax = abs(X)

            # Reflection: Fresnel-weighted mirror of the street, smeared by roughness
            puddle = sstep(.42, .66, n1)
            rough = .030 * (1 - puddle) + .006
            ndx = dx - 2 * curve * zg + (n2 - .5) * rough * 2.2
            ndy = -dy + abs(n2 - .45) * rough * 6 + .004
            cosv = abs(dy) / slant
            mir = wet * ((.05 + .95 * (1 - cosv) ** 5) * (.30 + .70 * puddle) + .03)
            er, eg, eb, open_sky = _street(T, P, SR, X, 0.0, Z, ndx, ndy, 0.0, A, fog, pix)
            if open_sky > 0 and S[3] > 0:
                # On rough wet asphalt the moon becomes a long soft streak, not a mirrored disc
                m = S[3] * .55 * math.exp(-((ndx - S[0]) / (S[2] * .8)) ** 2 - ((ndy - S[1]) / .30) ** 2) * (.3 + n2)
                er += P[3, 0] * m
                eg += P[3, 1] * m
                eb += P[3, 2] * m
            r += er * mir
            g += eg * mir
            b += eb * mir

            # Lane dashes and edge lines
            mark = 0.0
            for l in range(1, int(lanes)):
                lx = (l - lanes * .5) * 3.4
                mark += clamp(.5 + (.075 - abs(X - lx)) / (fwx + .02), 0, 1) * boxpulse(Z / 9.0, .42, fwz / 9.0)
            mark += .8 * clamp(.5 + (.09 - abs(ax - (half - .35))) / (fwx + .02), 0, 1)
            mark *= .26 + .25 * n2
            r += mark
            g += mark
            b += mark * .95

            if race > 0:
                k = clamp(.5 + (.42 - abs(ax - half - .42)) / (fwx + .03), 0, 1)
                if k > 0:
                    q = boxpulse(Z / 4.0, .5, fwz / 4.0)
                    r += k * (q * P[1, 0] * .9 + (1 - q) * .42)
                    g += k * (q * P[1, 1] * .9 + (1 - q) * .42)
                    b += k * (q * P[1, 2] * .9 + (1 - q) * .42)

            # LED barrier strips: a light pulse races away from the camera on every beat
            ex = ax - (half + 1.35)
            pulse = .55 + 3.4 * math.exp(-fract((Z - A[5]) / 46.0) * 7) + 1.2 * A[1]
            q = math.exp(-(ex * ex) / (.012 + fwx * fwx * .7)) * pulse * 1.8
            q += .22 * math.exp(-abs(ex) * 1.1) * pulse * (.35 + n2)
            c = 1 if X > 0 else 2
            r += P[c, 0] * q
            g += P[c, 1] * q
            b += P[c, 2] * q

            f = 1 - math.exp(-dist * fog)
            r = r * (1 - f) + (P[4, 0] * A[4] * .62 + P[0, 0] * .3) * f
            g = g * (1 - f) + (P[4, 1] * A[4] * .62 + P[0, 1] * .3) * f
            b = b * (1 - f) + (P[4, 2] * A[4] * .62 + P[0, 2] * .3) * f
            out[i, j, 0], out[i, j, 1], out[i, j, 2] = r, g, b


@njit(**SHADER)
def car(out, T, P, sx, sy, scale, lean, brake, boost, paint, key):
    """
    Rear view of a low supercar. (sx, sy) = ground contact point in screen units,
    scale = screen units per metre. `key` picks the palette entry for the underglow.
    """
    H, W = out.shape[0], out.shape[1]
    y0 = max(0, int(H * .5 - (sy + 1.9 * scale) * H))
    y1 = min(H, int(H * .5 - (sy - 1.6 * scale) * H) + 1)
    x0 = max(0, int(W * .5 + (sx - 3.2 * scale) * H))
    x1 = min(W, int(W * .5 + (sx + 3.2 * scale) * H) + 1)
    if y1 <= y0 or x1 <= x0 or scale <= 0:
        return
    aa = 1.0 / (H * scale)
    cl, sl = math.cos(lean), math.sin(lean)
    for i in prange(y0, y1):
        py = ((H * .5 - i - .5) / H - sy) / scale
        for j in range(x0, x1):
            px = ((j + .5 - W * .5) / H - sx) / scale
            if py < 0:
                # Contact shadow, then reflected tail lights and underglow on the wet road
                k = 1 - .93 * math.exp(-(px / 1.15) ** 4) * math.exp(py * 5.0)
                w = tex(T, px * .10, py * .03 + paint)
                st = sstep(.30, .75, tex(T, px * .55 + paint, py * .05 + w * .2))
                ref = math.exp(-px * px * 1.5) * math.exp(-((py + .72) / .46) ** 2) * (.15 + 1.1 * st) * .30 * (1 + brake)
                ug = math.exp(-px * px * 1.3) * math.exp(py * 4.2) * (1 - math.exp(py * 30)) * (.22 + .55 * st)
                out[i, j, 0] = out[i, j, 0] * k + ref + P[key, 0] * ug
                out[i, j, 1] = out[i, j, 1] * k + ref * .035 + P[key, 1] * ug
                out[i, j, 2] = out[i, j, 2] * k + ref * .05 + P[key, 2] * ug
                continue
            x, y = px * cl - (py - .4) * sl, px * sl + (py - .4) * cl + .4
            ax = abs(x)
            body = rbox(x, y - .50, .98 - .06 * clamp((y - .5) * 2, 0, 1), .30, .13)
            hw = .80 - .42 * clamp((y - .72) / .50, 0, 1)          # cabin narrows toward the roof
            cabin = max(max(ax - hw, y - 1.17), .6 - y)
            cabin = max(cabin, math.hypot(ax * .36, y - .20) - .985)
            wheel = rbox(ax - .80, y - .24, .165, .25, .06)
            wing = rbox(x, y - 1.02, .92, .026, .02)
            post = rbox(ax - .52, y - .92, .022, .10, .01)
            d = min(min(body, cabin), min(wheel, min(wing, post)))
            a = clamp(.5 - d / (aa * 1.5), 0, 1)
            if a <= 0:
                continue
            # Body: dark paint with sky and neon rim reflections
            n = tex(T, x * .11 + paint, y * .22)
            up = clamp((y - .3) * 1.4, 0, 1)
            rim = .10 * up * (.4 + 1.2 * n) + 1.05 * math.exp(d * 30) * (.12 + .88 * up)
            r = .010 + P[4, 0] * rim + .05 * n * up * P[1, 0]
            g = .010 + P[4, 1] * rim + .05 * n * up * P[1, 1]
            b = .012 + P[4, 2] * rim + .05 * n * up * P[1, 2]
            if wheel < 0 and body > -.02 and y < .34:
                r, g, b = .004, .004, .005
            glass = max(max(ax - hw + .07, y - 1.09), .78 - y)
            if glass < 0 and cabin < 0:
                q = (.12 + 1.5 * sstep(.8, 1.1, y) * n) * .6
                r, g, b = P[4, 0] * q + .004, P[4, 1] * q + .004, P[4, 2] * q + .006
            if ax < .9:                                             # haunch crease
                cr = math.exp(-((y - .70 + .05 * ax) / .014) ** 2) * .50
                r += P[4, 0] * cr
                g += P[4, 1] * cr
                b += P[4, 2] * cr
            if y < .34 and ax < .60:                                # diffuser fins
                fin = .008 * boxpulse(x * 5.0 + .25, .5, aa * 6)
                r, g, b = r * .3 + fin, g * .3 + fin, b * .3 + fin
            # Full-width light bar
            by = y - (.615 - .05 * ax * ax)
            bar = math.exp(-(by / .020) ** 2) * (1 - sstep(.82, .88, ax))
            blk = math.exp(-((ax - .70) / .10) ** 4) * math.exp(-((by + .035) / .035) ** 4) * .7
            q = (bar + blk) * (3.0 + 7.0 * brake)
            r += q
            g += q * (.045 + .10 * bar)
            b += q * (.06 + .12 * bar)
            # Exhausts: ember glow, or a nitro flame when boosted
            for s in (-.24, .24):
                e = math.exp(-((x - s) ** 2 + (y - .255) ** 2) / (.0036 * (1 + 2.5 * boost)))
                r += e * (.25 + 2.0 * boost)
                g += e * (.10 + 3.6 * boost)
                b += e * (.05 + 9.0 * boost)
            out[i, j, 0] = out[i, j, 0] * (1 - a) + r * a
            out[i, j, 1] = out[i, j, 1] * (1 - a) + g * a
            out[i, j, 2] = out[i, j, 2] * (1 - a) + b * a
