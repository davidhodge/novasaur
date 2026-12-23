"""Across-scan field angle from the attitude spline.

The spin axis of ``attitude`` gives the field angle of every star at any time.
The catalogue's ``zeta`` differs from it by three effects, and all are computed:
the light deflection of the Sun, stellar aberration, and the motion of the
source since the reference epoch. Each passage stores the velocity of the
spacecraft, each source its proper motion and parallax. This reproduces the
unrounded angle to about a microarcsecond.
"""

from __future__ import annotations

import numpy as np

from ..arithmetic import (
    DEG2RAD,
    RAD2DEG,
    asin,
    dot3,
    grouped_least_squares,
    log2,
    sincos,
)
from ..sky import EPOCH, YEAR
from ..streams import (
    float_order,
    from_float_order,
    pack_adaptive,
    pack_array,
    unpack_adaptive,
    unpack_array,
)

MAS = 3.6e6 * RAD2DEG  # per radian
# The CCD whose time defines zeta: AF5, else the nearest valid one.
PRIORITY = np.array([5, 4, 6, 3, 7, 2, 8, 1, 9, 0])
QB = 256.0
# Velocity over c along the axis, towards the stars, along scan, and drift per second.
QV = np.array([2.0**42, 2.0**35, 2.0**30, 2.0**50])
PRIOR = np.array([1e-4, 1e-4, 1e-4, 2e-13])
NEAR = 0.02  # au, the same for the position around its nominal place
BEND = 4.072 / MAS  # solar deflection at 1 au and 90 degrees
PULL = 2.0e-11  # solar gravity at 1 au over c, per second
CLASSES = 8


def _sun(t):
    """Direction and distance (au) of the Sun, good to about 0.2 degrees."""
    n = t * 1e-9 / 86400.0 + 3652.5
    rad = DEG2RAD
    g = (357.528 + 0.9856003 * n) * rad
    sg, cg = sincos(g)
    lon = (280.460 + 0.9856474 * n + 1.915 * sg + 0.040 * sg * cg) * rad
    sl, cl = sincos(lon)
    return np.stack((cl, 0.917482 * sl, 0.397777 * sl), axis=1), 1.0101 - 0.0169 * cg


def radian_word(deg):
    """The float32 radian words that the catalogue may have converted to ``deg``.

    Returns the lowest and highest one, and where none exists.
    """
    r = (deg.astype("f8") * DEG2RAD).astype("f4")
    lo, hi = np.full(len(deg), np.inf, "f4"), np.full(len(deg), -np.inf, "f4")
    base = float_order(r)
    for k in range(-2, 3):
        c = from_float_order(base + k)
        hit = (c.astype("f8") * RAD2DEG).astype("f4") == deg
        lo = np.where(hit & (c < lo), c, lo)
        hi = np.where(hit & (c > hi), c, hi)
    return lo, hi, ~np.isfinite(lo)


def axis(sp, t, v):
    z = sp.axis(t, v)
    return z / np.sqrt(dot3(z, z))[:, None]


def velocity(sp, qv):
    """Velocity in the catalogue frame, and the drift along the axis."""
    b = qv / QV
    z0, e1, e2 = sp.frame
    return (z0 * b[:, :1] + e1 * b[:, 1:2]) + e2 * b[:, 2:3], b[:, 3]


def angle(sp, start, vel, u, t, v, move=0.0, slopes=False):
    """Field angle in radians of sources at ``u``, displaced by ``move`` radians across scan."""
    beta, drift = vel
    z = axis(sp, t, v)
    sun, dist = _sun(t)
    zu, us = dot3(z, u), dot3(u, sun)
    zu = zu + BEND / (dist * (1.0 - us)) * (zu * us - dot3(z, sun))
    dt = (t - start[v]) * 1e-9
    b = beta[v] + (PULL / (dist * dist) * dt)[:, None] * sun
    ub, zb = dot3(u, b), dot3(z, b)
    # The displacement precedes the aberration, which scales it.
    h = np.sqrt(1.0 - zu * zu)
    ub = ub + move * (zb - zu * ub) / h
    zu, zb = zu + move * h, zb + drift[v] * dt
    g = np.sqrt(1.0 - dot3(b, b))
    s = (g * zu + zb + ub * zb / (1.0 + g)) / (1.0 + ub)
    out = asin(np.clip(s, -1.0, 1.0))
    if not slopes:
        return out
    d = z - zu[:, None] * u
    X = np.stack([dot3(d, e[v]) for e in sp.frame] + [dt], axis=1)
    return out, X


class Field:
    """Geometry of all valid rows at their reference time.

    ``when`` is the time that moves the sources, in ns per row. The catalogue used the
    barycentric one, ``obs_time`` plus ``obs_time_bary_corr``. ``px`` belongs to valid rows.
    """

    def __init__(self, sp, ob, t, m, when, px, src):
        self.sp, self.ob = sp, ob
        self.start = ob.t[ob.cut[:-1]]
        self.rows = np.flatnonzero(m.any(1))
        ref = PRIORITY[np.argmax(m[:, PRIORITY], axis=1)]
        self.t = t[self.rows, ref[self.rows]]
        self.v = np.searchsorted(self.start, self.t, side="right") - 1
        z = axis(sp, self.t, self.v)
        dt = (when[self.rows] - EPOCH) / YEAR
        p, q = dot3(z, ob.p[self.rows]), dot3(z, ob.q[self.rows])
        h = np.sqrt(p * p + q * q)
        self.U = np.stack((p / h * dt, q / h * dt, px.astype("f8")), axis=1)
        self.k = np.unique(src[self.rows], return_inverse=True)[1]

    def velocity(self, qv):
        return velocity(self.sp, qv)

    def angle(self, vel, t, rows, v, move=0.0, slopes=False):
        return angle(self.sp, self.start, vel, self.ob.s[rows], t, v, move, slopes)

    def motion(self, qb):
        """Displacement of the sources in radians."""
        return apply_terms(self.U, qb / QB, self.k) / MAS


def apply_terms(X, A, j):
    out = X[:, 0] * A[j, 0]
    for i in range(1, X.shape[1]):
        out = out + X[:, i] * A[j, i]
    return out


def _robust(y, X, j, w0, start, floor, steps):
    """Reweighted fit of increments, free of the ridge bias of a direct solve."""
    A, r, wt = np.zeros((j.max() + 1, X.shape[1])), y, w0
    lim = start
    for _ in range(steps):
        A = A + grouped_least_squares(np.where(w0 > 0, r, 0.0), X, j, wt)
        r = y - apply_terms(X, A, j)
        wt = w0 / (1 + (r / max(floor, lim)) ** 2)
        lim *= 0.6
    return A, r


def _fit_motion(fa, y, off, width, use, sight, cols):
    """Velocity and barycentric position of every passage. Encoder only.

    ``y`` are the angles of sources moved by ``off``, with rounding steps ``width``.
    ``cols`` are the columns that ``barycentre`` predicts.
    """
    from .barycentre import QR, UNITS

    nv, z0 = len(fa.start), fa.sp.frame
    noise = np.maximum(width / 3.4641, 1.5e-12)
    sun, dist = _sun(fa.start)
    r0 = sun * (-1.01 * dist)[:, None]
    side = np.maximum(0.29 * np.spacing(np.abs(cols)).astype("f8") / UNITS, 1e-11)
    good = np.isfinite(cols)
    rows = []
    for c, e in enumerate(sight.axes):
        a = np.stack([dot3(e, f[sight.v]) * sight.dt for f in z0] + [np.zeros(len(sight.v))], axis=1) * PRIOR
        rows.append(np.concatenate((a, e * NEAR), axis=1) / side[:, c, None])
    B = np.concatenate(rows)
    z = np.concatenate(
        [
            (np.where(good[:, c], cols[:, c], 0.0) / UNITS[c] - dot3(e, r0[sight.v])) / side[:, c]
            for c, e in enumerate(sight.axes)
        ]
    )
    ok = good.T.ravel().astype("f8")
    ties = np.tile(np.eye(7), (nv, 1))
    j = np.concatenate((fa.v, np.tile(sight.v, 3), np.repeat(np.arange(nv), 7)))
    th, lim, cap = np.zeros((nv, 7)), 300.0 / MAS, 1e6
    for _ in range(30):
        f, X = fa.angle(fa.velocity(th[:, :4] * PRIOR * QV), fa.t, fa.rows, fa.v, off, slopes=True)
        r = np.where(use, y - f, 0.0)
        wt = use / (1 + (r / np.maximum(6 * noise, lim)) ** 2)
        rest = (z - _dot_rows(B, th[np.tile(sight.v, 3)])) * ok
        wb = ok / (1 + (rest / max(6.0, cap)) ** 2)
        A = np.concatenate(
            (np.concatenate((X * PRIOR, np.zeros((len(X), 3))), axis=1) / noise[:, None], B, ties)
        )
        th = th + grouped_least_squares(
            np.concatenate((r / noise, rest, -th.ravel())), A, j, np.concatenate((wt, wb, np.ones(7 * nv)))
        )
        lim, cap = lim * 0.5, cap * 0.2
    return np.rint(th[:, :4] * PRIOR * QV).astype("i8"), np.rint((r0 + th[:, 4:] * NEAR) * QR).astype("i8")


def _dot_rows(X, A):
    out = X[:, 0] * A[:, 0]
    for i in range(1, X.shape[1]):
        out = out + X[:, i] * A[:, i]
    return out


def _contexts(pred, cls):
    f = pred.astype("f4")
    frac = (pred - f) / np.spacing(np.abs(f))
    return (
        cls,
        np.clip(np.floor((frac + 0.5) * 12), 0, 11) + 12 * np.minimum(cls, 3),
        np.clip(np.frexp(np.abs(pred) * RAD2DEG)[1] + 8, 0, 9) + 10 * np.minimum(cls, 3),
    )


def pack(fa, zeta, ac, good, sight, cols):
    """``ac`` (mas, at the reference CCD) only guides the encoder's fits."""
    lo, hi, none = radian_word(zeta)
    use = good & ~none & np.isfinite(zeta) & np.isfinite(ac)
    a, b = (np.where(use, x, 0).astype("f8") for x in (lo, hi))
    width = (b + 0.5 * np.spacing(np.abs(b).astype("f4"))) - (a - 0.5 * np.spacing(np.abs(a).astype("f4")))
    off = np.where(use, ac, 0.0)
    qv, qr = _fit_motion(fa, (a + b) * 0.5, off / MAS, width, use, sight, cols)
    ns = int(fa.k.max()) + 1
    w0 = use.astype("f8")
    B, _ = _robust(off, fa.U, fa.k, w0, 200.0, 0.002, 24)
    B[np.bincount(fa.k, w0, ns) < 4] = 0
    qb = np.rint(np.nan_to_num(B).clip(-1e6, 1e6) * QB).astype("i4")
    pred = fa.angle(fa.velocity(qv), fa.t, fa.rows, fa.v, fa.motion(qb))
    word = pred.astype("f4")
    # Of several possible radian words take the closest.
    r = np.where(none, word, np.clip(word, np.where(none, word, lo), np.where(none, word, hi)))
    d = float_order(r) - float_order(word)
    odd = np.flatnonzero(
        (from_float_order(float_order(word) + d).astype("f8") * RAD2DEG).astype("f4").view("u4")
        != zeta.view("u4")
    )
    mean = np.bincount(fa.k, log2(1.0 + np.minimum(np.abs(d), 1 << 20).astype("f8")), ns) / np.maximum(
        np.bincount(fa.k), 1
    )
    cls = np.clip(np.floor(np.sqrt(mean * 4)), 0, CLASSES - 1).astype("i2")
    head = pack_array(qv.T.copy()) + pack_array(qr.T.copy()) + pack_array(qb.T.copy())
    out = pack_array(cls) + pack_array(odd.astype("i8")) + pack_array(zeta.view("u4")[odd].astype("i8"))
    return head, out + pack_adaptive(d, 128, *_contexts(pred, cls[fa.k])), qv, qr, qb


def unpack_head(r):
    """Velocities and positions of the passages, motions of the sources. They need no other column."""
    return (
        unpack_array(r, "i8").reshape(4, -1).T,
        unpack_array(r, "i8").reshape(3, -1).T,
        unpack_array(r, "i4").reshape(3, -1).T,
    )


def unpack(r, fa, qv, qb):
    cls = unpack_array(r, "i2")
    odd, raw = unpack_array(r, "i8"), unpack_array(r, "i8").astype("u4")
    pred = fa.angle(fa.velocity(qv), fa.t, fa.rows, fa.v, fa.motion(qb))
    d = unpack_adaptive(r, 128, *_contexts(pred, cls[fa.k]))
    z = (from_float_order(float_order(pred.astype("f4")) + d).astype("f8") * RAD2DEG).astype("f4")
    z.view("u4")[odd] = raw
    return z


def track(fa, qv, qb, t):
    """Across-scan pixel coordinate at every CCD time, before the measured positions are known."""
    n = len(t)
    v, move, vel = np.full(n, -1, "i8"), np.zeros(n), fa.velocity(qv)
    v[fa.rows] = fa.v
    move[fa.rows] = fa.motion(qb)
    out = np.zeros((n, 10))
    j = fa.rows
    for c in range(10):
        out[j, c] = fa.angle(vel, t[j, c], j, v[j], move[j]) * (MAS / 176.8)
    return np.where(np.abs(out) < 1e6, out, 0.0), v
