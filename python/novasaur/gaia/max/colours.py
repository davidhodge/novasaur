"""Colour factors as polynomials in the exact across-scan field angle.

Within one passage, detector, gate and window type, both colour factors are a
quadratic in the field angle of the star, up to float32 rounding. The spline of
``attitude``, the aberration of ``field_angle`` and ``calculated_pos_ac`` give
that angle to a few microarcseconds. Store each quadratic by its values at three
nodes and code the rounding differences. Groups too small for a fit borrow the
polynomial of the nearest passage with the same configuration.

The catalogue evaluated two-dimensional windows, and every sky mapper sample, at
the observed across-scan position. That differs from the calculated one by a
term in magnitude, which is tabulated, and by the noise of the observation. The
along-scan factor reveals that noise, so the across-scan factor can reuse it.

Transits without a scan angle were not part of the astrometric solution. The
catalogue evaluated their factors at the whole pixel number ``mu``.
"""

from __future__ import annotations

import io

import numpy as np

from novasaur import _novasaur_rs as _rs

from ..arithmetic import argsort, exp2, grouped_least_squares, log2
from ..streams import (
    blob,
    float_order,
    from_float_order,
    pack_adaptive,
    pack_array,
    read_blob,
    unpack_adaptive,
    unpack_array,
)
from ..tasks import get_threads
from . import field_angle
from .attitude import GAP
from .field_angle import apply_terms

# Magnitude table of the observed minus calculated position, in 0.01 mas.
MAG0, DMAG, BINS = 6.0, 0.25, 64
NONE = np.uint32(0x7FC00000)
PIXEL, MIDDLE = 1.767984e-4, 996.5
FINER = 4, -3, 2
WARP = 17  # nodes of the sky mapper offset, 125 pixels apart
JOINT = 8  # smallest group whose two curves are solved together
STEEP = (6, 8), (10, 8)  # norms and iterations of the last fit


def position(fa, qv, t, ac, tid):
    """Pixel coordinate at every CCD time, NaN where unknown, and the passages.

    The catalogue rounded the coordinate to float32 before it evaluated the colours.
    """
    n = len(t)
    v, vel = np.full(n, -1, "i8"), fa.velocity(qv)
    v[fa.rows] = fa.v
    k = (tid >> 12) & 15
    # Nominal focal plane: 30 um pixels, 35 m focal length, detector rows 60.5 mm apart.
    shift = np.where(k < 8, 1250.0, -1250.0) + MIDDLE + ((k & 7) - 4) * 2016.6666666666667
    x = np.full((n, 10), np.nan)
    for c in range(10):
        j = np.flatnonzero(np.isfinite(ac[:, c]) & (v >= 0))
        tj, vj = t[j, c], v[j]
        mu = fa.angle(vel, tj, j, vj, ac[j, c] / field_angle.MAS) / 8.571428571428571e-07 + shift[j]
        x[j, c] = np.nan_to_num(mu).clip(-1e6, 1e6)
    return x, v


def add_pixels(raw, v, start, t, mu):
    """Give rows without a scan angle their pixel number as position.

    Returns the rounded position from the middle of the detector in units of
    ``PIXEL``, passages renumbered in time order, these rows, and the unrounded pixels.
    """
    out = v < 0
    raw = np.where(out[:, None], mu.astype("f8"), raw)
    x = (raw.astype("f4").astype("f8") - MIDDLE) * PIXEL
    if out.any():
        ref = np.sort(t[out, 5])
        first = ref[np.r_[True, np.diff(ref) > GAP]]
        begin = np.sort(np.r_[start, first])
        v = np.where(
            out,
            np.searchsorted(begin, t[:, 5], side="right") - 1,
            np.searchsorted(begin, start, side="left")[v],
        )
    return x, v, out, raw


class Plan:
    """Grouping of the cells. Uses only what the decoder already holds."""

    def __init__(self, ccds, deg, ok, x, sx, v, out, raw, tid, g, two):
        self.deg = deg
        cell = ok[:, ccds] & np.isfinite(x[:, ccds])
        i, c = np.nonzero(cell)
        c = np.asarray(ccds)[c]
        self.nv = int(v.max()) + 2
        cfg = (((c * 16 + ((tid[i] >> 12) & 15)) * 16 + np.clip(g[i, c], 0, 15)) * 2 + two[i]).astype("i8")
        key = cfg * self.nv + v[i]
        o = argsort(np.ascontiguousarray(key, dtype="i8"))
        self.i, self.c, key = i[o], c[o], key[o]
        self.x, self.sx, self.raw = x[self.i, self.c], sx[self.i, self.c], raw[self.i, self.c]
        self.cut = np.r_[0, np.flatnonzero(np.diff(key)) + 1, len(key)] if len(key) else np.zeros(1, "i8")
        st = self.cut[:-1]
        self.n = np.diff(self.cut)
        self.g = np.repeat(np.arange(len(st)), self.n)
        self.cfg, self.v = key[st] // self.nv, key[st] % self.nv
        lo = np.minimum.reduceat(self.x, st) if len(st) else np.zeros(0)
        hi = np.maximum.reduceat(self.x, st) if len(st) else np.zeros(0)
        self.mid, self.half = (lo + hi) / 2.0, (hi - lo) / 2.0
        self.fit = (self.n >= deg + 2) & (self.half > 1e-3)
        self.half = np.where(self.half > 1e-3, self.half, 1.0)
        self.u = (self.x - self.mid[self.g]) / self.half[self.g]
        # Fitted groups are in order of configuration, then passage.
        self.f = np.flatnonzero(self.fit)
        cf = self.cfg[self.f]
        new = np.r_[True, cf[1:] != cf[:-1]] if len(cf) else np.zeros(0, "?")
        first = np.flatnonzero(new)
        self.rank = np.arange(len(cf)) - np.repeat(first, np.diff(np.r_[first, len(cf)]))
        self.prev = np.where(self.rank > 0, np.r_[-1, self.f[:-1]] if len(cf) else self.f, -1)
        self.gap = np.where(self.rank > 0, self.v[self.f] - self.v[self.prev], self.nv)
        # The nearest fitted passage serves the small groups.
        self.s = np.flatnonzero(~self.fit)
        fk = cf * self.nv + self.v[self.f]
        sk = self.cfg[self.s] * self.nv + self.v[self.s]
        big = np.int64(1) << 40
        if len(self.f):
            p = np.searchsorted(fk, sk)
            a, b = np.clip(p - 1, 0, len(fk) - 1), np.clip(p, 0, len(fk) - 1)
            da = np.where(cf[a] == self.cfg[self.s], np.abs(sk - fk[a]), big)
            db = np.where(cf[b] == self.cfg[self.s], np.abs(sk - fk[b]), big)
            self.near = np.where(np.minimum(da, db) < big, np.where(da <= db, self.f[a], self.f[b]), -1)
            self.dist = np.minimum(np.minimum(da, db), self.nv)
        else:
            self.near, self.dist = np.full(len(sk), -1), np.full(len(sk), self.nv)

        # Coarser nodes where few or noisy cells depend on them.
        self.out = out[self.i[st]] if len(st) else np.zeros(0, "?")
        wide = (((self.cfg & 1) > 0) | (self.cfg >> 9 == 0)) & ~self.out
        self.joint = wide & (self.n >= JOINT)
        e = np.where(self.n < 8, -23, np.where(self.n < 30, -24, -25))
        e = e + np.where(self.joint, FINER[2], np.where(wide, FINER[0], FINER[1]))
        self.step = np.ldexp(1.0, e.astype("i4"))
        self.wide = wide

    def nodes(self):
        third = 0.3333333333333333
        return (-1.0, 0.0, 1.0) if self.deg == 2 else (-1.0, -third, third, 1.0)


def _coef(N, deg):
    """Monomial coefficients of the polynomial through the node values."""
    if deg == 2:
        a, b, c = N[:, 0], N[:, 1], N[:, 2]
        return np.stack((b, (c - a) * 0.5, (c + a) * 0.5 - b), axis=1)
    a, b, c, d = N[:, 0], N[:, 1], N[:, 2], N[:, 3]
    s, e = (a + d) * 0.5, (b + c) * 0.5
    p, q = (d - a) * 0.5, (c - b) * 0.5
    c2 = (s - e) * 1.125
    c3 = (p - 3.0 * q) * 1.125
    return np.stack((e - c2 / 9.0, p - c3, c2, c3), axis=1)


def _eval(C, u):
    y = C[:, -1]
    for k in range(C.shape[1] - 2, -1, -1):
        y = y * u + C[:, k]
    return y


def _derive(co, u, g):
    d = co[g, 1] + 2.0 * u * co[g, 2]
    return d + 3.0 * u * u * co[g, 3] if co.shape[1] == 4 else d


def _median(x, cut):
    return _rs.segmented_median(np.ascontiguousarray(x), cut, get_threads())


def _powers(u, deg):
    return np.stack([np.ones(len(u)), u, u * u, u * u * u][: deg + 1], axis=1)


def _joint(co, u, g, cut, y1, y2, busy):
    """Curves of both factors that agree on one position per cell. Encoder only.

    Any quadratic in a rescaled position fits equally well, so the result comes with
    the affine map to the position that is closest to the calculated one.
    """
    deg = co.shape[1] - 1
    have = np.isfinite(y2) & busy[g]
    y2 = np.where(have, y2, 0.0)
    e1, e2 = (np.maximum(0.29 * np.spacing(np.abs(q).astype("f4")).astype("f8"), 1e-11) for q in (y1, y2))
    unit = _median(e1, cut)
    X = _powers(u, deg)
    p1, p2, r = co, np.zeros_like(co), y2
    wt = have.astype("f8")
    for _ in range(6):
        p2 = p2 + grouped_least_squares(r, X, g, wt)
        r = y2 - apply_terms(X, p2, g)
        wt = have / (1 + (r / np.maximum(2 * _median(np.abs(r), cut)[g], 1e-9)) ** 2)
    dx = np.zeros(len(u))
    for _ in range(25):
        U = u + dx
        X = _powers(U, deg)
        r1, r2 = (y1 - apply_terms(X, p1, g)) / e1, (y2 - apply_terms(X, p2, g)) / e2
        s1, s2 = _derive(p1, U, g) / e1, _derive(p2, U, g) / e2
        nn = np.sqrt(s1 * s1 + s2 * s2) + 1e-30
        t = np.where(have, (s2 * r1 - s1 * r2) / nn, 0.0)
        med = _median(np.abs(t), cut)
        wt = have / (1 + (t / np.maximum(2 * med[g], 3.0)) ** 2)
        B = np.concatenate(
            (X * (s2 / nn * unit[g] / e1)[:, None], -X * (s1 / nn * unit[g] / e2)[:, None]), axis=1
        )
        d = grouped_least_squares(t, B, g, wt) * unit[:, None]
        p1, p2 = p1 + d[:, : deg + 1], p2 + d[:, deg + 1 :]
        r1, r2 = (y1 - apply_terms(X, p1, g)) / e1, (y2 - apply_terms(X, p2, g)) / e2
        dx = dx + np.clip((s1 * r1 + s2 * r2) / (nn * nn), -0.05, 0.05)
        dx = np.where(have, np.clip(dx, -0.3, 0.3), 0.0)
    L = _powers(u, 1)
    ab, r, wt = np.zeros((len(co), 2)), dx, have.astype("f8")
    for _ in range(8):
        ab = ab + grouped_least_squares(r, L, g, wt)
        r = dx - apply_terms(L, ab, g)
        wt = have / (1 + (r / (2 * _median(np.abs(r), cut)[g] + 1e-12)) ** 2)
    good = busy & np.isfinite(p1).all(axis=1) & (np.abs(ab[:, 1]) < 0.3) & (med < 3)
    return p1, ab, good & (np.bincount(g, have, len(co)) >= JOINT)


def _solve(pl, y, y2=None):
    """Robust node values of the fitted groups. Encoder only."""
    f = pl.fit[pl.g]
    nodes = pl.nodes()
    if not f.any():
        return np.zeros((0, pl.deg + 1))
    g = (np.cumsum(pl.fit) - 1)[pl.g[f]]
    u, yy = pl.u[f], y[f].astype("f8")
    X = _powers(u, pl.deg)
    cut = np.r_[0, np.cumsum(pl.n[pl.fit])].astype("i8")
    word = np.maximum(np.spacing(np.abs(y[f])).astype("f8"), 2.0**-26)
    su = pl.sx[f] / pl.half[pl.g[f]]
    noise, co, e = word, 0.0, yy
    base = (np.minimum.reduceat(noise, cut[:-1])[g] / noise) ** 2
    wt = base
    for it in range(14):
        co = co + grouped_least_squares(e, X, g, wt)
        e = yy - apply_terms(X, co, g)
        if it >= 2:
            # Position noise counts through the slope of the curve.
            z = _derive(co, u, g) * su
            noise = np.sqrt(word * word + z * z)
            base = (np.minimum.reduceat(noise, cut[:-1])[g] / noise) ** 2
        r = np.abs(e) / noise
        wt = base / (1 + (r / np.maximum(0.7, 2 * _median(r, cut)[g])) ** 2) ** (1 if it < 4 else 2)
    N = None
    if y2 is not None and pl.joint.any():
        p1, ab, good = _joint(co, u, g, cut, yy, y2[f].astype("f8"), pl.joint[pl.fit])
        N = np.stack([_eval(p1, z + ab[:, 0] + ab[:, 1] * z) for z in nodes], axis=1)
    # Pure rounding errors are uniform. A steep norm finds the centre of the curves that
    # reproduce every word, and leaves out cells beyond any rounding error.
    exact_group = ~pl.wide[pl.fit]
    exact = exact_group[g]
    half = 0.5 * np.spacing(np.abs(y[f])).astype("f8")
    # Scaled per group, so that the solver's small ridge stays negligible.
    top = np.maximum.reduceat(half, cut[:-1])[g] if len(cut) > 1 else half
    base = exact * (np.minimum(top / half, 1024.0) ** 2)
    for power, steps in STEEP:
        for _ in range(steps):
            q = np.abs(e) / half
            q = np.where(q < 1.5, q, 0.0)
            q = q * q
            wt = q * q if power == 6 else q * q * q * q
            co = co + grouped_least_squares(e, X, g, base * wt) * exact_group[:, None] / (power - 1)
            e = yy - apply_terms(X, co, g)
    M = np.stack([_eval(co, np.full(len(co), z)) for z in nodes], axis=1)
    return M if N is None else np.where(good[:, None], N, M)


def _slope(pl, C):
    return _derive(C, pl.u, pl.g) / pl.half[pl.g]


def _seed(pl, C, pos):
    """Node prediction of fitted groups ``pos`` from the passage before."""
    j, k = pl.f[pos], pl.prev[pos]
    out = np.zeros((len(pos), pl.deg + 1), "i8")
    h = k >= 0
    for q, z in enumerate(pl.nodes()):
        t = (pl.mid[j[h]] + z * pl.half[j[h]] - pl.mid[k[h]]) / pl.half[k[h]]
        out[h, q] = np.rint(
            np.clip(_eval(C[k[h]], np.clip(t, -8, 8)) / pl.step[j[h]], -(2.0**50), 2.0**50)
        ).astype("i8")
    return out


def _gapclass(d):
    return np.clip(np.frexp(np.asarray(d, "f8"))[1], 0, 11)


def _node_ctx(pl):
    c = pl.cfg[pl.f]
    two, gate = c & 1, ((c >> 1) & 15) > 0
    gc = _gapclass(pl.gap)
    return gc, two + 2 * gate + 4 * np.minimum(gc, 5), np.clip(np.frexp(pl.half[pl.f])[1] + 12, 0, 15)


NODE_SCALE = 18 * 256
ULP_SCALE = 17 * 256


def _cell_ctx(pl, pred, C):
    f = pred.astype("f4")
    ulp = np.spacing(np.abs(f)).astype("f8")
    frac = np.clip(np.floor(((pred - f) / ulp + 0.5) * 12), 0, 11)
    g = pl.g
    # Sensitivity of the word to the field angle.
    d = np.abs(C[g, 1] + 2.0 * pl.u * C[g, 2]) / pl.half[g]
    sens = np.clip(np.frexp(d * 1e-8 / ulp)[1] + 6, 0, 15)
    cfg = pl.cfg[g]
    kind = np.where(pl.out[g], 4, (cfg & 1) + 2 * (((cfg >> 1) & 15) > 0))
    size = np.clip(np.frexp(pl.n[g].astype("f8"))[1], 0, 9)
    k = np.where(kind == 4, 2, np.minimum(kind, 1))
    # The rounding of the pixel coordinate may have gone the other way near a tie.
    near = pl.raw.astype("f4")
    grid = np.spacing(np.abs(near)).astype("f8")
    off = pl.raw - near
    gap = np.clip(np.frexp((0.5 * grid - np.abs(off)) * 1.768e5)[1] + 4, 0, 9)
    hop = (_slope(pl, C) * PIXEL) * np.where(off < 0, -grid, grid) / ulp
    jump = np.clip(np.frexp(hop * 1.0)[1] + 3, 0, 7)
    flip = np.where(pl.wide[g], 160, gap * 16 + jump * 2 + (hop * f < 0))
    # Expected size of the residual, with the position noise.
    err = _slope(pl, C) * pl.sx / ulp
    scale = np.rint(128.0 * log2(1.0 + np.minimum(err * err, 1e12))).astype("i4") + 128
    return (
        scale,
        frac + 12 * k,
        size + 10 * kind,
        sens + 16 * k,
        np.where(cfg >> 9, (cfg >> 9) + 10 * k, 30 + ((cfg >> 5) & 15)),
        flip,
    )


def _small(pl, C, y, r):
    """Cells of the small groups, one rank at a time."""
    near = np.full(len(pl.n), -1, "i8")
    near[pl.s] = pl.near
    dist = np.full(len(pl.n), pl.nv, "i8")
    dist[pl.s] = pl.dist
    out = bytearray()
    top = int(pl.n[pl.s].max()) if len(pl.s) else 0
    off = np.zeros(len(pl.n))
    val = y if r is None else np.empty(len(pl.x), "f4")
    for k in range(top):
        s = pl.s[pl.n[pl.s] > k]
        p = pl.cut[:-1][s] + k
        q = near[s]
        h = q >= 0
        pred = np.zeros(len(s))
        t = (pl.x[p[h]] - pl.mid[q[h]]) / pl.half[q[h]]
        raw = np.zeros(len(s))
        raw[h] = _eval(C[q[h]], np.clip(t, -8, 8))
        pred = raw + off[s]
        step = np.zeros(len(s))
        if k:
            step = np.abs(pl.x[p] - pl.x[p - 1])
        word = np.nan_to_num(pred).clip(-1e6, 1e6).astype("f4")
        cfg = pl.cfg[s]
        ctx = (
            np.minimum(k, 3) + 4 * h,
            _gapclass(dist[s]) + 12 * np.minimum(k, 3),
            np.clip(np.frexp(step)[1] + 14, 0, 15) + 16 * np.minimum(k, 3),
            (cfg & 1) + 2 * np.minimum(k, 3),
        )
        # Work in absolute steps: the words cross zero.
        if r is None:
            out += pack_adaptive(
                float_order(y[p]) - float_order(word), ULP_SCALE, *[np.broadcast_to(z, len(s)) for z in ctx]
            )
        else:
            d = unpack_adaptive(r, ULP_SCALE, *[np.broadcast_to(z, len(s)) for z in ctx])
            val[p] = from_float_order(float_order(word) + d)
        good = np.isfinite(val[p]) & (np.abs(val[p]) < 1e6)
        off[s] = np.where(good, val[p].astype("f8") - raw, off[s])
    return bytes(out) if r is None else val


def _encode_part(pl, y, y2=None):
    st = pl.step[pl.f, None]
    N = np.rint(np.clip(_solve(pl, y, y2), -1e6, 1e6) / st).astype("i8")
    C = np.zeros((len(pl.n), pl.deg + 1))
    C[pl.f] = _coef(N * st, pl.deg)
    d = N - _seed(pl, C, np.arange(len(pl.f)))
    out = bytearray()
    ctx = _node_ctx(pl)
    mid = pl.deg // 2
    out += pack_adaptive(d[:, mid], NODE_SCALE, *ctx)
    for q in range(pl.deg + 1):
        if q != mid:
            out += pack_adaptive(d[:, q] - d[:, mid], NODE_SCALE, *ctx)
    f = pl.fit[pl.g]
    pred = _eval(C[pl.g], pl.u)
    diff = float_order(y) - float_order(pred.astype("f4"))
    out += pack_adaptive(diff[f], *[z[f] for z in _cell_ctx(pl, pred, C)])
    return bytes(out + _small(pl, C, y, None)), C


def _decode_part(pl, r):
    mid = pl.deg // 2
    ctx = _node_ctx(pl)
    d = np.zeros((len(pl.f), pl.deg + 1), "i8")
    d[:, mid] = unpack_adaptive(r, NODE_SCALE, *ctx)
    for q in range(pl.deg + 1):
        if q != mid:
            d[:, q] = unpack_adaptive(r, NODE_SCALE, *ctx) + d[:, mid]
    C = np.zeros((len(pl.n), pl.deg + 1))
    o = np.argsort(pl.rank, kind="stable")
    cut = np.r_[0, np.cumsum(np.bincount(pl.rank))] if len(o) else np.zeros(1, "i8")
    for a, b in zip(cut[:-1], cut[1:]):
        pos = o[a:b]
        C[pl.f[pos]] = _coef((d[pos] + _seed(pl, C, pos)) * pl.step[pl.f[pos], None], pl.deg)
    f = pl.fit[pl.g]
    pred = _eval(C[pl.g], pl.u)
    diff = unpack_adaptive(r, *[z[f] for z in _cell_ctx(pl, pred, C)])
    val = from_float_order(float_order(pred.astype("f4"))[f] + diff)
    out = _small(pl, C, None, r)
    out[f] = val
    return out, C


def _refine(pl, C, y):
    """Observed position that a decoded factor implies, and its uncertainty."""
    g, half = pl.g, pl.half[pl.g]
    ok = pl.fit[g] & pl.wide[g] & np.isfinite(y)
    val, var = np.where(ok, y, 0.0).astype("f8"), pl.sx * pl.sx
    fuzz = 0.3 * np.spacing(np.abs(val).astype("f4")).astype("f8")
    dx, gain = np.zeros(len(val)), 0.0
    for _ in range(4):
        u = pl.u + dx / half
        sl = _derive(C, u, g) / half
        top = sl * var
        den = top * sl + fuzz * fuzz
        dx = np.clip(top * (val - _eval(C[g], u) + sl * dx) / den, -20.0 * pl.sx, 20.0 * pl.sx)
        gain = fuzz * fuzz / den
    return np.where(ok, pl.x + dx, pl.x), np.where(ok, np.sqrt(var * gain), pl.sx)


def _shift(table, gmag, two, x, out):
    """Apply the magnitude term. Row 0 serves the sky mapper, row 1 the 2D windows."""
    p = np.clip((np.nan_to_num(gmag.astype("f8"), nan=15.0) - MAG0) / DMAG, 0, BINS - 1.001)
    k = p.astype("i8")
    f = p - k
    q = table.astype("f8") * 1e-8
    x = x.copy()
    x[:, 0] += ~out * (q[0, k] * (1 - f) + q[0, k + 1] * f)
    x[:, 1:] += (~out * two * (q[1, k] * (1 - f) + q[1, k + 1] * f))[:, None]
    return x


def _bin_medians(z, b, size, least, other):
    """Median of ``z`` per bin, ``other`` where a bin holds fewer than ``least`` values."""
    if not len(z):
        return np.full(size, other)
    o = np.lexsort((z, b))
    n = np.bincount(b, minlength=size)
    st = np.r_[0, np.cumsum(n)[:-1]]
    return np.where(n >= least, z[o][np.minimum(st + n // 2, len(o) - 1)], other)


def _spread(z, b):
    """Scatter per magnitude step in eighths of an octave."""
    q = _bin_medians(np.abs(z), b, BINS, 30, np.median(np.abs(z)) if len(z) else 1.0)
    return np.rint(8.0 * log2(np.maximum(q * 1.4826, 0.1))).astype("i4")


def _magnitude_bin(gmag):
    return np.rint((np.nan_to_num(gmag.astype("f8"), nan=15.0) - MAG0) / DMAG).clip(0, BINS - 1).astype("i8")


def _magnitude_table(col, fine, x, v, out, raw, tid, g, two, gmag):
    """Median observed minus calculated position per magnitude step. Encoder only."""
    table, spread = np.zeros((2, BINS), "i4"), np.zeros((2, BINS), "i4")
    none = np.zeros_like(x)
    p = _magnitude_bin(gmag)
    for _ in range(3):
        xs = _shift(table, gmag, two, x, out)
        for part, (ccds, deg) in enumerate(PARTS[::-1]):
            sel = fine & ~out[:, None]
            if part:
                sel &= two[:, None] > 0
            pl = Plan(list(ccds), deg, sel, xs, none, v, out, raw, tid, g, two)
            if not len(pl.f):
                continue
            y = col[pl.i, pl.c]
            N = _solve(pl, y)
            C = np.zeros((len(pl.n), deg + 1))
            C[pl.f] = _coef(N, deg)
            sl = _slope(pl, C)
            e = y.astype("f8") - _eval(C[pl.g], pl.u)
            use = pl.fit[pl.g] & (pl.n[pl.g] >= 8) & (np.abs(sl) > 0.5)
            b = p[pl.i[use]]
            z = (e[use] / sl[use]) * 1e8
            med = _bin_medians(z, b, BINS, 30, 0.0)
            table[part] += np.rint(np.clip(med, -20000, 20000)).astype("i4")
            spread[part] = _spread(z - med[b], b)
    return table, spread


def _warp(table, raw, tid, out, x):
    """Add the smooth offset of the sky mapper, tabulated by detector row and pixel."""
    p = np.clip(np.nan_to_num(raw[:, 0]) * 0.008, 0, WARP - 1.001)
    k = p.astype("i8")
    f = p - k
    q = table[(tid >> 12) & 15] * 1e-8
    i = np.arange(len(k))
    x = x.copy()
    x[:, 0] += ~out * (q[i, k] * (1 - f) + q[i, k + 1] * f)
    return x


def _warp_table(col, other, fine, x, sx, v, out, raw, tid, g, two, gmag):
    """Median offset per row and pixel step, seen when both factors agree. Encoder only."""
    table = np.zeros((16, WARP), "i4")
    for _ in range(2):
        pl = Plan([0], 2, fine & ~out[:, None], _warp(table, raw, tid, out, x), sx, v, out, raw, tid, g, two)
        if not pl.joint.any():
            break
        y = col[pl.i, 0]
        C = np.zeros((len(pl.n), 3))
        C[pl.f] = _coef(_solve(pl, y, other[pl.i, 0]), 2)
        seen, left = _refine(pl, C, y)
        use = pl.joint[pl.g] & (left < 0.2 * pl.sx)
        b = ((tid[pl.i] >> 12) & 15) * WARP + np.rint(np.nan_to_num(pl.raw) * 0.008).clip(0, WARP - 1).astype(
            "i8"
        )
        z, b = (seen - pl.x)[use] * 1e8, b[use]
        med = _bin_medians(z, b, 16 * WARP, 30, 0.0)
        table += np.rint(np.clip(med, -20000, 20000)).astype("i4").reshape(16, WARP)
    if not table.any():
        return table, None
    return table, _spread(z - med[b], _magnitude_bin(gmag)[pl.i[use]])


def _scatter(spread, gmag, two, out):
    """Expected position noise of every cell. Zero where the calculated position was used."""
    k = _magnitude_bin(gmag)
    s = exp2(spread / 8.0) * 1e-8
    sx = np.zeros((len(k), 10))
    sx[:, 0] = ~out * s[0, k]
    sx[:, 1:] = (~out * two * s[1, k])[:, None]
    return sx


PARTS = ((tuple(range(1, 10)), 2), ((0,), 2))


def blank_ac(two):
    """Words of the across-scan factor where the image has no error estimate."""
    return np.where((two[:, None] > 0) | (np.arange(10) == 0), np.uint32(0), NONE)


def encode(col, ok, blank, x, v, out, raw, tid, g, two, gmag=None, sx=None, other=None):
    """``ok`` marks modelled cells. All others should hold their word of ``blank``.

    ``x``, ``v``, ``out`` and ``raw`` come from ``add_pixels``. The along-scan factor
    comes first, with ``gmag``, and with the across-scan one as ``other`` to guide the fit.
    It returns the observed position and its uncertainty, which the other factor needs
    in place of ``x`` and as ``sx``.
    """
    word = col.view("u4").copy()
    # Negative zero and non-finite words do not survive the ordering below.
    fine = ok & np.isfinite(col) & (word != 0x80000000) & (np.abs(np.nan_to_num(col)) < 1e6)
    hole = np.flatnonzero(ok & ~fine)
    buf = bytearray(pack_array(hole.astype("i8")) + pack_array(word.ravel()[hole].astype("i8")))
    if gmag is not None:
        table, spread = _magnitude_table(col, fine, x, v, out, raw, tid, g, two, gmag)
        x, sx = _shift(table, gmag, two, x, out), _scatter(spread, gmag, two, out)
        bend, tight = _warp_table(col, other, fine, x, sx, v, out, raw, tid, g, two, gmag)
        if tight is not None:
            spread[0] = tight
        buf += pack_array(table.ravel()) + pack_array(spread.ravel()) + pack_array(bend.ravel())
        x, sx = _warp(bend, raw, tid, out, x), _scatter(spread, gmag, two, out)
    seen, used, left = x.copy(), np.zeros(col.shape, "?"), sx.copy()
    for ccds, deg in PARTS:
        pl = Plan(list(ccds), deg, fine, x, sx, v, out, raw, tid, g, two)
        used[pl.i, pl.c] = True
        y = col[pl.i, pl.c]
        part, C = _encode_part(pl, y, None if other is None else other[pl.i, pl.c])
        buf += blob(part)
        seen[pl.i, pl.c], left[pl.i, pl.c] = _refine(pl, C, y)
    rest = np.flatnonzero(~used & ~(ok & ~fine) & (word != blank))
    return (
        bytes(buf + pack_array(rest.astype("i8")) + pack_array(word.ravel()[rest].astype("i8"))),
        seen,
        left,
    )


def decode(buf, ok, blank, x, v, out, raw, tid, g, two, gmag=None, sx=None):
    r = io.BytesIO(buf)
    word = np.array(np.broadcast_to(blank, ok.shape), "u4")
    hole = unpack_array(r, "i8")
    word.ravel()[hole] = unpack_array(r, "i8").astype("u4")
    fine = ok.copy()
    fine.ravel()[hole] = False
    if gmag is not None:
        x = _shift(unpack_array(r, "i4").reshape(2, BINS), gmag, two, x, out)
        sx = _scatter(unpack_array(r, "i4").reshape(2, BINS), gmag, two, out)
        x = _warp(unpack_array(r, "i4").reshape(16, WARP), raw, tid, out, x)
    seen, left = x.copy(), sx.copy()
    for ccds, deg in PARTS:
        pl = Plan(list(ccds), deg, fine, x, sx, v, out, raw, tid, g, two)
        y, C = _decode_part(pl, io.BytesIO(read_blob(r)))
        word[pl.i, pl.c] = y.view("u4")
        seen[pl.i, pl.c], left[pl.i, pl.c] = _refine(pl, C, y)
    rest = unpack_array(r, "i8")
    word.ravel()[rest] = unpack_array(r, "i8").astype("u4")
    if r.read(1):
        raise ValueError("Unexpected trailing colour bytes")
    return word.view("f4"), seen, left
