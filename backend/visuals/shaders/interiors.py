"""Built spaces: LED tunnel, gate corridors, fractal chamber, rave stage and crowd."""

import math

from numba import njit, prange

from .common import FN, SHADER, TAU, boxpulse, cam_ray, capsule, clamp, fract, hash2, rbox, sky, sstep, tex


@njit(**SHADER)
def tunnel(out, T, P, A, spec):
    """
    A = [t, travel, twist, squareness, kick, bass, high, seed, panels, fill, style, blurz,
         ox, oy, rot, beat, zoom]
    """
    H, W = out.shape[0], out.shape[1]
    trav, twist, sq, kick, bass, high = A[1], A[2], A[3], A[4], A[5], A[6]
    seed, panels, fill, style, blurz = int(A[7]), A[8], A[9], int(A[10]), A[11]
    bi = int(math.floor(A[15]))
    nb = spec.shape[0]
    cr, sr = math.cos(A[14]), math.sin(A[14])
    for i in prange(H):
        yy = (H * .5 - i - .5) / H
        for j in range(W):
            xx = (j + .5 - W * .5) / H
            # The far end drifts, which reads as the tunnel bending ahead of us.
            bend = .30 / (math.hypot(xx, yy) + .30)
            x, y = xx - A[12] * bend, yy - A[13] * bend
            x, y = x * cr - y * sr, x * sr + y * cr
            rc, rs = math.hypot(x, y), max(abs(x), abs(y)) * 1.08
            rr = rc + (rs - rc) * sq + 1e-4
            z = .42 * A[16] / rr
            zz = z + trav
            u = (math.atan2(y, x) / TAU + twist * z * .02) * panels
            iu = int(math.floor(u)) % int(panels)
            fu = u - math.floor(u)
            v = zz * 1.6
            iv = int(math.floor(v))
            fv = v - iv
            dz = z / rr / H * 1.6 + blurz * 1.6
            du = panels / (TAU * rr * H)
            fog = math.exp(-z * .15)
            r = g = b = 0.0
            if style == 0:
                # Panel wall, repatterned every beat
                on = 1.0 if hash2(iu + seed + bi * 13, iv) < fill else 0.0
                c = 1 if hash2(iv, iu + 7 + bi) < .6 else 2
                blurf = sstep(.4, 1.6, dz)
                on = on * (1 - blurf) + fill * blurf
                m = clamp(boxpulse(fu - .06, .88, du * 1.5), 0, 1) * clamp(boxpulse(fv - .08, .84, dz), 0, 1)
                eu, ev = .44 - abs(fu - .5), .42 - abs(fv - .5)
                rim = (math.exp(-max(eu, 0.0) * 26) + math.exp(-max(ev, 0.0) * 26)) * m * (1 - blurf * .7)
                grid = .55 + .45 * boxpulse(fu * 6, .6, du * 6) * boxpulse(fv * 6, .6, dz * 6)
                amp = on * m * grid * (.16 + 1.3 * kick * (.35 + .65 * hash2(iv * 3, iu + bi))) + rim * (.10 + on * (.9 + 1.6 * kick))
                amp += .012 + .03 * high * (1 - m)
                r, g, b = P[c, 0] * amp, P[c, 1] * amp, P[c, 2] * amp
            elif style == 1:
                # Light hoops with a chase running down the tunnel
                hw = .030 + z / rr / H * .9 + blurz * .28
                hoop = math.exp(-((fv - .5) / hw) ** 2) * min(1.0, .06 / hw)
                hoop += .10 * math.exp(-abs(fv - .5) * 9)            # light spilling onto the wall
                amp = hoop * (.30 + 5.0 * math.exp(-fract(iv * .125 - A[15] * .5) * 5.0)) * (1 + kick)
                c = 1 + (iv % 2)
                w = tex(T, u / panels * 4, zz * .06) * (.05 + .10 * boxpulse(fu, .93, du * 1.5))
                r = P[c, 0] * amp + P[4, 0] * w
                g = P[c, 1] * amp + P[4, 1] * w
                b = P[c, 2] * amp + P[4, 2] * w
            else:
                # Equaliser rails: each longitudinal rail is one frequency band
                k = int(abs((iu / panels) * 2 - 1) * (nb - 1))
                lvl = spec[k]
                e = math.exp(-((fu - .5) / (.09 + du)) ** 2)
                run = fract(zz * .35 - hash2(iu, seed) * 9)
                dash = sstep(1 - (.12 + .75 * lvl), 1.0, run) if lvl > .05 else 0.0
                amp = e * (.10 + 4.2 * dash * lvl)
                q = k / nb
                hoop = math.exp(-((fv - .5) / (.03 + dz * .4)) ** 2) / (1 + dz * 9) * .35
                r = (P[1, 0] * (1 - q) + P[2, 0] * q) * amp + P[4, 0] * hoop
                g = (P[1, 1] * (1 - q) + P[2, 1] * q) * amp + P[4, 1] * hoop
                b = (P[1, 2] * (1 - q) + P[2, 2] * q) * amp + P[4, 2] * hoop
            core = .0045 / (rr + .012) * (.6 + 1.2 * bass + 1.2 * kick)
            haze = (1 - fog) * .13
            out[i, j, 0] = r * fog + P[3, 0] * core + P[4, 0] * haze + P[0, 0] * .25
            out[i, j, 1] = g * fog + P[3, 1] * core + P[4, 1] * haze + P[0, 1] * .25
            out[i, j, 2] = b * fog + P[3, 2] * core + P[4, 2] * haze + P[0, 2] * .25


# ─── corridor of gates ───────────────────────────────────────────────────────
# kind: 0 gothic arches · 1 hexagonal bulkheads · 2 neon portals · 3 torii

@njit(**FN)
def _gate_sdf(kind, x, y):
    """Signed distance to the solid material (negative inside it)."""
    ax = abs(x)
    if kind == 0:
        w, hs, R = 3.0, 4.2, 5.6
        return -(ax - w if y < hs else math.hypot(ax + (R - w), y - hs) - R)
    if kind == 1:
        yy = abs(y - 3.0)
        return -(max(ax * .866 + yy * .5, yy) - 3.0)
    if kind == 2:
        return abs(max(ax - 3.4, abs(y - 2.7) - 2.7) + .12) - .12
    pil = max(abs(ax - 2.7 + .03 * (y - 2)) - .26, y - 5.6)
    top = max(abs(y - 5.75 - .021 * ax * ax) - .34, ax - 4.3)
    tie = max(abs(y - 4.45) - .19, ax - 3.4)
    return min(pil, min(top, tie))


@njit(**FN)
def _beyond(T, P, S, kind, dx, dy, A):
    """What is visible past the last gate."""
    if kind >= 2:
        return sky(T, P, dx, max(dy, 0.0), S)
    q = A[6] * (.55 + .5 * A[2]) * (.55 + 1.6 * math.exp(-(dx * dx + dy * dy) * 60))
    return ((P[4, 0] * .7 + P[3, 0] * .3) * q, (P[4, 1] * .7 + P[3, 1] * .3) * q,
            (P[4, 2] * .7 + P[3, 2] * .3) * q)


@njit(**FN)
def _trace_gates(T, P, kind, cx, cy, z0, dx, dy, A, fog, pix, zmax):
    """
    March the gate planes in front of the ray → (r, g, b, transmittance).
    A = [t, kick, bass, high, chase, spacing, glow, water]
    """
    sp = A[5]
    first = int(math.floor(z0 / sp)) + 1
    slant = math.sqrt(1 + dx * dx + dy * dy)
    tr = 1.0
    r = g = b = 0.0
    for n in range(13):
        idx = first + n
        zi = idx * sp
        z = zi - z0
        if z > zmax:
            break
        x, y = cx + dx * z, cy + dy * z
        dist = z * slant
        f = math.exp(-dist * fog)
        pulse = .35 + 2.6 * math.exp(-fract(idx / 8.0 - A[4]) * 6) + .9 * A[1]
        c = 1 if idx % 2 == 0 else 2
        aa = dist * pix

        if kind == 0:
            # Shafts of stained-glass light crossing the bay in front of this arch
            zz = z - sp * .5
            if zz > 0:
                xs, ys = cx + dx * zz, cy + dy * zz
                sd = 1.0 if idx % 2 == 0 else -1.0
                q = xs * sd + ys * .72 - 3.4
                sh = math.exp(-q * q * 1.5) * sstep(-1.0, 1.0, ys) * sstep(4.6, 1.0, abs(xs))
                sh *= (.55 + .9 * tex(T, xs * .05 + A[0] * .01, ys * .05 + zi * .13)) * f * tr * .62 * (.6 + 1.4 * A[2])
                r += P[c, 0] * sh
                g += P[c, 1] * sh
                b += P[c, 2] * sh

        d = _gate_sdf(kind, x, y)
        glow = math.exp(-abs(d) * (3.2 if kind == 3 else 5.0)) * (.10 if kind == 3 else .16) * pulse * f * tr
        r += P[c, 0] * glow
        g += P[c, 1] * glow
        b += P[c, 2] * glow
        if kind != 3:                                   # emissive edge strip
            ew = .045 + aa
            e = math.exp(-(d / ew) ** 2) * (.045 / ew) * pulse * 3.2 * f * tr
            r += (P[c, 0] + .15) * e
            g += (P[c, 1] + .15) * e
            b += (P[c, 2] + .15) * e

        cov = clamp(.5 - d / (aa * 1.4 + 1e-4), 0, 1)
        if cov > 0:
            m = tex(T, x * .09 + idx * .37, y * .09)
            if kind == 3:
                # Lacquered posts: round shading, darker overhead, a chase of light passing through
                nx = clamp((abs(x) - 2.7) / .27, -1, 1) if y < 4.2 else clamp((y - 5.75) / .4, -1, 1)
                lit = (.035 + .15 * pulse) * (.30 + .85 * nx * nx) * (.55 + .7 * m)
                mr, mg, mb = P[1, 0] * lit, P[1, 1] * lit, P[1, 2] * lit
            else:
                lit = .035 + (.24 if kind == 0 else .09) * pulse * math.exp(d * (.75 if kind == 0 else 1.3))
                k = (.35 + .9 * m) * (.6 + .7 * tex(T, x * .31, y * .31 + idx * .11))
                mr = (P[4, 0] * .06 + P[c, 0] * lit) * k
                mg = (P[4, 1] * .06 + P[c, 1] * lit) * k
                mb = (P[4, 2] * .06 + P[c, 2] * lit) * k
                if kind == 1:                           # panel seams
                    seam = .35 * (boxpulse(d * 1.6, .06, aa * 2 + .01)
                                  + .7 * boxpulse(math.atan2(y - 3, x) / TAU * 12, .03, .01))
                    mr += P[c, 0] * seam
                    mg += P[c, 1] * seam
                    mb += P[c, 2] * seam
            fg = (1 - f) * A[6] * .55
            r += tr * cov * (mr * f + P[4, 0] * fg)
            g += tr * cov * (mg * f + P[4, 1] * fg)
            b += tr * cov * (mb * f + P[4, 2] * fg)
            tr *= 1 - cov
            if tr < .01:
                return r, g, b, 0.0
    return r, g, b, tr


@njit(**SHADER)
def gates(out, T, P, S, cam, A, kind, fog, wet):
    H, W = out.shape[0], out.shape[1]
    pix = 1.0 / (H * cam[6])
    ripple = A[7]
    for i in prange(H):
        py = (H * .5 - i - .5) / H
        for j in range(W):
            px = (j + .5 - W * .5) / H
            dx, dy = cam_ray(px, py, cam)
            zg = cam[1] / -dy if dy < -1e-4 else 1e9
            r, g, b, tr = _trace_gates(T, P, kind, cam[0], cam[1], cam[2], dx, dy, A, fog, pix, zg)
            if tr > 0:
                if zg > 600:
                    er, eg, eb = _beyond(T, P, S, kind, dx, dy, A)
                    r, g, b = r + er * tr, g + eg * tr, b + eb * tr
                else:
                    X, Z = cam[0] + dx * zg, cam[2] + zg
                    slant = math.sqrt(1 + dx * dx + dy * dy)
                    dist = zg * slant
                    f = math.exp(-dist * fog)
                    if ripple > 0:
                        att = 1 / (1 + dist * .02)
                        n1 = tex(T, X * .035 + A[0] * .012, Z * .05 - A[0] * .010) - .5
                        n2 = tex(T, X * .11 - A[0] * .02, Z * .14 + .37) - .5
                        k = (.05 + .07 * A[2]) * ripple * att
                        ndx, ndy = dx + (n1 + .6 * n2) * k, abs(-dy + (n2 + .7 * n1) * k * 1.6) + .002
                        dr, dg, db = P[0, 0] * .5, P[0, 1] * .5, P[0, 2] * .5
                    else:
                        n1 = tex(T, X * .06, Z * .06) - .5
                        ndx, ndy = dx + n1 * .012, -dy + abs(n1) * .035
                        tile = max(boxpulse(X / 1.5, .025, dist * pix / 1.5),
                                   boxpulse(Z / 1.5, .025, dist * pix * 4 / 1.5))
                        q = (.030 + .05 * n1) * (1 - .7 * tile)
                        dr, dg, db = P[4, 0] * q, P[4, 1] * q, P[4, 2] * q
                    fres = wet * (.10 + .90 * (1 - abs(dy) / slant) ** 4)
                    er, eg, eb, t2 = _trace_gates(T, P, kind, X, 0.0, Z, ndx, ndy, A, fog, pix, 1e9)
                    br, bg, bb = _beyond(T, P, S, kind, ndx, ndy, A)
                    hr, hg, hb = _beyond(T, P, S, kind, dx, 0.0, A)
                    k = (1 - f) * .8
                    r += tr * ((dr + (er + br * t2) * fres) * f + hr * k)
                    g += tr * ((dg + (eg + bg * t2) * fres) * f + hg * k)
                    b += tr * ((db + (eb + bb * t2) * fres) * f + hb * k)
            out[i, j, 0], out[i, j, 1], out[i, j, 2] = max(r, 0.0), max(g, 0.0), max(b, 0.0)


# ─── fractal / kaleidoscope ──────────────────────────────────────────────────

@njit(**SHADER)
def kaleido(out, P, A):
    """A = [t, zoom, segments, rot, kick, bass, high, iterations, line]"""
    H, W = out.shape[0], out.shape[1]
    seg = TAU / A[2]
    cr, sr = math.cos(A[3] * .6), math.sin(A[3] * .6)
    sc = 1.52 * A[1]
    for i in prange(H):
        yy = (H * .5 - i - .5) / H
        for j in range(W):
            xx = (j + .5 - W * .5) / H
            rr = math.hypot(xx, yy)
            a = math.atan2(yy, xx) + A[3]
            a = abs(a - seg * math.floor(a / seg + .5))
            l0 = rr * 1.7
            x, y = l0 * math.cos(a), l0 * math.sin(a)
            r, g, b = P[0, 0] * .2, P[0, 1] * .2, P[0, 2] * .2
            damp = math.exp(-l0 * .85)
            for k in range(int(A[7])):
                x, y = (x * cr - y * sr) * sc, (x * sr + y * cr) * sc
                x, y = x - math.floor(x) - .5, y - math.floor(y) - .5
                d = math.sqrt(x * x + y * y) if k % 2 == 0 else max(abs(x), abs(y))
                w = abs(math.sin(d * damp * 8.0 + A[0] * 1.1 + k * .5)) / 8.0
                e = min(A[8] / (w + .0022), 4.0)
                e = e * e * (.30 + .55 * e) * .24 * (.55 + 1.3 * A[4] + .5 * A[5])
                q = abs(2 * fract(l0 * .45 + k * .27 - A[0] * .13) - 1)
                r += (P[1, 0] * q + P[2, 0] * (1 - q)) * e
                g += (P[1, 1] * q + P[2, 1] * (1 - q)) * e
                b += (P[1, 2] * q + P[2, 2] * (1 - q)) * e
            c = .004 / (rr * rr + .006) * (.2 + 1.4 * A[4])
            f = 1 / (1 + rr * rr * .6)
            out[i, j, 0] = r * f + P[3, 0] * c
            out[i, j, 1] = g * f + P[3, 1] * c
            out[i, j, 2] = b * f + P[3, 2] * c


# ─── rave stage ──────────────────────────────────────────────────────────────

@njit(**SHADER)
def stage(out, T, P, spec, A):
    """
    Arena back wall: LED screen, truss and hazy floor.
    A = [t, kick, bass, high, pattern, beat, zoom, ox, oy]
    pattern: 0 equaliser · 1 shock rings · 2 plasma · 3 chevrons · 4 retro sun
    """
    H, W = out.shape[0], out.shape[1]
    nb = spec.shape[0]
    pat = int(A[4])
    t = A[0]
    nx, ny = 128, 34                                    # LED wall resolution
    pixcell = nx / (1.64 * H * A[6])
    resolve = sstep(.55, .22, pixcell)                  # show diodes only where pixels allow
    for i in prange(H):
        yy = ((H * .5 - i - .5) / H) / A[6] - A[8]
        for j in range(W):
            xx = ((j + .5 - W * .5) / H) / A[6] - A[7]
            hz = tex(T, xx * .25 + t * .006, yy * .25 - t * .003)
            hz2 = tex(T, xx * .7 - t * .011, yy * .7 + .3)
            q = .040 * (.25 + 1.52 * hz * hz2) * (1 + 2.0 * A[1])
            r = P[0, 0] * .25 + P[4, 0] * q
            g = P[0, 1] * .25 + P[4, 1] * q
            b = P[0, 2] * .25 + P[4, 2] * q
            # The stage floor mirrors the screen
            sy, dim = yy, 1.0
            if yy < -.135:
                sy = -.27 - yy + (hz2 - .5) * .035
                dim = .16 * math.exp((yy + .135) * 7)
            u, v = (xx / .82 + 1) * .5, (sy / (1 + .10 * xx * xx) + .10) / .42
            if 0 < u < 1 and 0 < v < 1:
                cu, cv = math.floor(u * nx), math.floor(v * ny)
                qu, qv = (cu + .5) / nx, (cv + .5) / ny
                du, dv = u * nx - cu - .5, v * ny - cv - .5
                ex, ey = (qu * 2 - 1) * 1.95, qv - .5
                c1, c2 = 0.0, 0.0                       # weights of key and fill
                hot = 0.0
                if pat == 0:
                    m = abs(ey) * 2
                    on = 1.0 if m < spec[int(abs(qu * 2 - 1) * (nb - 1))] * .80 else .012
                    c1, c2 = (1 - m) * on, m * on
                elif pat == 1:
                    d = math.hypot(ex, ey)
                    ph = d * 1.25 - A[5] * .5
                    q = math.exp(-((fract(ph) - .5) / .13) ** 2) * (1.3 - .35 * d)
                    if int(math.floor(ph)) % 2 == 0:
                        c1 = q
                    else:
                        c2 = q
                elif pat == 2:
                    q = tex(T, ex * .18 + t * .02, ey * .18 + t * .015)
                    m = sstep(.3, .7, tex(T, ex * .3 + q * .35, ey * .3 - t * .03))
                    e = sstep(.30, .85, q) * 1.1
                    c1, c2 = m * e, (1 - m) * e
                elif pat == 3:
                    ph = abs(ex) * 1.5 + abs(ey) * 1.6 - A[5]
                    e = 1.0 if fract(ph) < .36 else .02
                    if int(math.floor(ph)) % 2 == 0:
                        c1 = e
                    else:
                        c2 = e
                else:
                    hot = sstep(.40, .37, math.hypot(ex, ey)) * boxpulse(ey * 11 - t * .4, clamp(.62 + ey, .1, 1), .05)
                    c2 = .12
                dot = math.exp(-(du * du + dv * dv) * 7) * 2.0 * resolve + (1 - resolve) * .85
                lv = dot * dim * (.26 + .95 * A[1])
                r += (P[1, 0] * c1 + P[2, 0] * c2 + P[3, 0] * hot) * lv
                g += (P[1, 1] * c1 + P[2, 1] * c2 + P[3, 1] * hot) * lv
                b += (P[1, 2] * c1 + P[2, 2] * c2 + P[3, 2] * hot) * lv
            # Lighting truss in silhouette
            ty = yy - .345
            if abs(ty) < .016 and abs(xx) < 1.05:
                lat = boxpulse((xx + ty) * 26, .22, .08) + boxpulse((xx - ty) * 26, .22, .08)
                k = .25 if lat > .3 or abs(abs(ty) - .014) < .0028 else .8
                r, g, b = r * k, g * k, b * k
            out[i, j, 0], out[i, j, 1], out[i, j, 2] = r, g, b


@njit(**SHADER)
def crowd(out, A):
    """Audience silhouettes, four rows deep. A = [kick, energy, beat, lift, rim_r, rim_g, rim_b]"""
    H, W = out.shape[0], out.shape[1]
    bob = abs(math.sin(math.pi * A[2]))
    for i in prange(int(H * .40), H):
        yy = (H * .5 - i - .5) / H
        for j in range(W):
            xx = (j + .5 - W * .5) / H
            for l in range(4):
                sc = (.040, .056, .082, .13)[l]
                base = (-.195, -.265, -.355, -.485)[l] + A[3]
                if yy > base + sc * 3.2:
                    continue
                cell = xx / (sc * 1.55) + l * 3.7
                d = 9.0
                for c in range(-1, 2):
                    ic = math.floor(cell) + c
                    h1, h2, h3 = hash2(ic, l * 7 + 1), hash2(ic, l * 7 + 2), hash2(ic, l * 7 + 3)
                    cx = (ic + .5 + (h1 - .5) * .5 - l * 3.7) * sc * 1.55
                    hy = base + sc * ((h2 - .5) * .7 + bob * (.10 + .28 * h2) * A[1])
                    x, y = (xx - cx) / sc, (yy - hy) / sc
                    head = math.hypot(x * 1.12, y) - .30
                    neck = rbox(x, y + .42, .13, .2, .04)
                    torso = min(capsule(x, y, -.36, -.98, .36, -.98, .33), rbox(x, y + 2.3, .58, 1.4, .1))
                    dd = min(head, min(neck, torso))
                    if h3 > .40:
                        # Raised arms, pumping on the beat
                        sw = math.sin(math.pi * A[2] + h1 * 3) * .16
                        up = .85 + .75 * h1 + .35 * bob
                        sg = 1.0 if h1 > .5 else -1.0
                        dd = min(dd, capsule(x, y, sg * .52, -.75, sg * (.66 + sw), .10, .105))
                        dd = min(dd, capsule(x, y, sg * (.66 + sw), .10, sg * (.44 + sw * 2), up, .085))
                        dd = min(dd, math.hypot(x - sg * (.44 + sw * 2), y - up - .08) - .125)
                        if h3 > .74:
                            dd = min(dd, capsule(x, y, -sg * .52, -.75, -sg * (.72 - sw), .05, .105))
                            dd = min(dd, capsule(x, y, -sg * (.72 - sw), .05, -sg * (.5 - sw * 2), up * .92, .085))
                            dd = min(dd, math.hypot(x + sg * (.5 - sw * 2), y - up * .92 - .08) - .125)
                    d = min(d, dd)
                # Shoulder to shoulder: below chest height the crowd is one solid mass
                d = min(d, (yy - base) / sc + 1.12 + .10 * math.sin(xx / sc * 2.1 + l))
                cov = clamp(.5 - d * sc * H / 1.5, 0, 1)
                if cov > 0:
                    # Backlight wraps only the upper edges; lower rows fall to black
                    up = clamp((yy - base) / sc * .55 + .75, 0, 1)
                    q = math.exp(d * (30 - l * 3)) * (.50, .30, .13, .04)[l] * (.20 + 1.1 * A[0]) * up * up
                    q += (.032, .009, .002, .0)[l]
                    out[i, j, 0] = out[i, j, 0] * (1 - cov) + A[4] * q * cov
                    out[i, j, 1] = out[i, j, 1] * (1 - cov) + A[5] * q * cov
                    out[i, j, 2] = out[i, j, 2] * (1 - cov) + A[6] * q * cov
