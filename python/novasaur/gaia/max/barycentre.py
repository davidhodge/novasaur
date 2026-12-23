"""Barycentric time correction and parallax factors from the position of the spacecraft.

All three columns are projections of one vector, the barycentric position of Gaia
at the reference time of the transit: on the direction of the source, and on the
along-scan and across-scan directions there. The position moves with the velocity
that the field angles already need. Each passage therefore stores its position at
the start, and the coder below corrects the few words that round the other way.
"""

from __future__ import annotations

import numpy as np

from ..arithmetic import DEG2RAD, dot3, sincos
from ..streams import (
    float_order,
    from_float_order,
    pack_adaptive,
    pack_array,
    unpack_adaptive,
    unpack_array,
)
from .field_angle import PRIORITY, QV

LIGHT = 499.004783836156412  # seconds per astronomical unit
UNITS = np.array([1.0, 1.0, 499004783836.156412])  # the time correction is in nanoseconds
QR = 2.0**34  # position steps per astronomical unit


class Sight:
    """Directions on which the position is projected, one row per valid transit."""

    def __init__(self, sp, ob, t, m, ang):
        self.frame = sp.frame
        self.start = ob.t[ob.cut[:-1]]
        self.rows = i = np.flatnonzero(m.any(1))
        ref = PRIORITY[np.argmax(m[:, PRIORITY], axis=1)][i]
        t = t[i, ref]
        self.v = np.searchsorted(self.start, t, side="right") - 1
        # Light time since the start of the passage: velocities are in units of c.
        self.dt = (t - self.start[self.v]) * 1e-9 / LIGHT
        sn, cs = sincos(ang[i, ref] * DEG2RAD)
        p, q = ob.p[i], ob.q[i]
        along, across = p * sn[:, None] + q * cs[:, None], p * cs[:, None] - q * sn[:, None]
        self.axes = -along, across, ob.s[i]

    def predict(self, qv, qr):
        b = qv / QV
        z0, e1, e2 = self.frame
        beta = (z0 * b[:, :1] + e1 * b[:, 1:2]) + e2 * b[:, 2:3]
        r = (qr / QR)[self.v] + beta[self.v] * self.dt[:, None]
        return np.stack([dot3(e, r) for e in self.axes], axis=1) * UNITS


def _contexts(pred, c):
    f = pred.astype("f4")
    step = np.spacing(np.abs(f)).astype("f8")
    off = (pred - f) / step
    near = np.clip(-np.frexp(0.5 - np.abs(off))[1], 0, 9)
    return near + 10 * (off < 0), np.full(len(f), c)


def pack(sight, qv, qr, cols):
    """``cols`` has the along-scan and across-scan factors and the time correction."""
    pred = np.nan_to_num(sight.predict(qv, qr)).clip(-1e30, 1e30)
    out = b""
    for c in range(3):
        y = np.ascontiguousarray(cols[:, c])
        p = np.ascontiguousarray(pred[:, c])
        d = float_order(y) - float_order(p.astype("f4"))
        odd = np.flatnonzero(from_float_order(float_order(p.astype("f4")) + d).view("u4") != y.view("u4"))
        out += pack_array(odd.astype("i8")) + pack_array(y.view("u4")[odd].astype("i8"))
        out += pack_adaptive(d, 0, *_contexts(p, c))
    return out


def unpack(r, sight, qv, qr):
    pred = np.nan_to_num(sight.predict(qv, qr)).clip(-1e30, 1e30)
    out = []
    for c in range(3):
        p = np.ascontiguousarray(pred[:, c])
        odd, raw = unpack_array(r, "i8"), unpack_array(r, "i8").astype("u4")
        y = from_float_order(float_order(p.astype("f4")) + unpack_adaptive(r, 0, *_contexts(p, c)))
        y.view("u4")[odd] = raw
        out.append(y)
    return out
