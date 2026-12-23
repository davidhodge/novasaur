"""Along-scan positions from the spin phase of the attitude spline.

The control points of ``attitude`` fix the whole attitude quaternion up to one
rotation about the spin axis per passage, because no other rotation keeps both
components cubic splines. The spin phase gives the along-scan field angle of
every reference position at every CCD time. The catalogue's along-scan
position minus that angle is therefore the field angle at which the star was
observed, a property of the detector and not of the star.

The encoder stores what is left: a slow correction of the spin phase per
passage, the differential aberration, and the detector calibration. The model
predicts each CCD on its own, without a free offset per transit.

Everything the decoder evaluates uses fixed-order IEEE operations and the Rust
fdlibm kernels.
"""

from __future__ import annotations

import functools
import threading

import numpy as np

from novasaur import _novasaur_rs as _rs

from ..arithmetic import atan2, dot3
from ..sky import MAS
from ..streams import pack_array, unpack_array
from ..tasks import get_threads
from . import attitude
from .attitude import bspline
from .field_angle import PRIORITY

KNOT = 1.2
TABLES = 15
ROUNDS = 4
BEND = 0.005
RIDGE = 6.0
LEAD = 3.0
SMOOTH = 14
YEAR = 31557600 * 10**9
QK, QC, QS, QT = 256.0, (256.0, 256.0, 128.0), 256.0, 512.0


def longitude(sp, s, t, v):
    """Angle in mas from the rotating reference meridian to direction ``s``."""
    d = t - (sp.k0[v] * attitude.STEP + sp.phase[v])
    j = np.clip(d // attitude.STEP, 0, sp.n[v] - 4)
    b = bspline((d - j * attitude.STEP).astype("f8") / attitude.STEP)
    k = sp.off[v] + j
    ar, ai, cr, ci = (
        b[0] * q[k] + b[1] * q[k + 1] + b[2] * q[k + 2] + b[3] * q[k + 3]
        for q in (sp.ar, sp.ai, sp.cr, sp.ci)
    )
    z0, e1, e2 = sp.frame
    sz, s1, s2 = dot3(s, z0[v]), dot3(s, e1[v]), dot3(s, e2[v])
    a2, a2i = ar * ar - ai * ai, 2.0 * (ar * ai)
    c2, c2i = cr * cr - ci * ci, 2.0 * (cr * ci)
    ac, aci = ar * cr - ai * ci, ar * ci + ai * cr
    re = ((a2 - c2) * s1 - (a2i + c2i) * s2) - 2.0 * (ac * sz)
    im = ((a2i - c2i) * s1 + (a2 + c2) * s2) - 2.0 * (aci * sz)
    return atan2(im, re) * MAS


def _uq(*parts):
    """Dense index of a composite key of small non-negative integers."""
    k = np.zeros(len(parts[0][0]), "i8")
    for x, size in parts:
        k = k * size + np.clip(x, 0, size - 1)
    keys = getattr(_LOCAL, "keys", None)
    if keys is not None:
        return keys.index(k)
    return np.unique(k, return_inverse=True)[1].astype("i4")


_LOCAL = threading.local()


def _keyed(name):
    """Let ``frame.keys``, if set, resolve the composite keys of a table builder."""

    def wrap(f):
        @functools.wraps(f)
        def run(fr, *args):
            if fr.keys is None:
                return f(fr, *args)
            _LOCAL.keys = fr.keys
            fr.keys.begin(name + "".join(str(int(x)) for x in args if isinstance(x, bool)))
            try:
                return f(fr, *args)
            finally:
                _LOCAL.keys = None

        return run

    return wrap


class Frame:
    """Samples covered by the spline, sorted by passage, with their covariates."""

    def __init__(self, sp, ob, bad, a, mag, nu, cls, zeta, ccds, dx0=None, v=None, ok=None, keys=None):
        t, m = a[6], np.isfinite(a[8])
        self.keys = keys
        n = len(t)
        start = ob.t[ob.cut[:-1]]
        ref = PRIORITY[np.argmax(m[:, PRIORITY], axis=1)]
        tr = t[np.arange(n), ref]
        if v is None:
            v = np.searchsorted(start, tr, side="right") - 1
        use = m.any(1) & (v >= 0)
        use[use] &= ~bad[v[use]]
        o = np.flatnonzero(use)
        o = o[np.argsort(v[o], kind="stable")]
        sel = m[np.ix_(o, ccds)]
        r, c = np.nonzero(sel)
        self.i, self.c = o[r], np.asarray(ccds)[c]
        i, c = self.i, self.c
        self.v = v[i]
        self.nv = len(start)
        self.ptr = np.searchsorted(self.v, np.arange(self.nv + 1)).astype("i8")
        tm = t[i, c]
        self.H = longitude(sp, ob.s[i], tm, self.v)
        fr = ((a[2] >> 12) & 15).astype("i8")
        self.fov = (fr >> 3).astype("u1")
        self.cell = fr[i] * 10 + c
        # Position in the passage.
        T = np.maximum((tm - start[self.v]).astype("f8") * 1e-9 + LEAD, 0.0) / KNOT
        k = np.floor(T)
        self.knot, self.frac = k.astype("i4"), T - k
        nk = np.full(self.nv, 4, "i8")
        np.maximum.at(nk, self.v, self.knot + 4)
        self.nk, self.ok = nk, np.r_[0, np.cumsum(nk)]
        if ok is not None:
            # Predicted times may leave the knots of their passage by one interval.
            self.nk, self.ok = np.diff(ok), ok
            self.knot = np.minimum(self.knot, self.nk[self.v] - 4).astype("i4")
        # Detector cells seen in each passage.
        key = self.v * 160 + self.cell
        seen, idx = np.unique(key, return_inverse=True)
        self.seen = seen
        self.oc = np.searchsorted(seen, np.arange(self.nv + 1) * 160)
        self.kc = idx
        mu = a[36].astype("f8")
        self.mu = mu[i, c].astype("i8")
        self.x = mu[i, c] * 0.001 - 1.0
        z = np.zeros(n)
        z[m.any(1)] = np.nan_to_num(zeta.astype("f8"))
        nu = np.nan_to_num(nu.astype("f8"), nan=1.45)
        mag = np.nan_to_num(mag.astype("f8"), nan=18.0)
        rate = np.nan_to_num(a[34].astype("f8"))
        T5, zz = np.zeros(n), z * 3.0
        T5[use] = (tr[use] - start[v[use]]).astype("f8") * 1e-9 / 120.0 - 1.0
        cols = []
        for p in range(4):
            for q in range(4 - p):
                f = np.ones(n)
                for _ in range(p):
                    f = f * T5
                for _ in range(q):
                    f = f * zz
                cols.append(f)
        self.n4, self.m4 = (nu - 1.45) * 4.0, (mag - 14.5) * 0.5
        cols += [self.n4, self.n4 * self.n4, self.m4, self.m4 * self.m4]
        self.S = np.stack(cols, axis=1)
        dx = ((z[i] * 3600.0 / 0.1768) * 1.00048 + rate[i] * ((tm - tr[i]).astype("f8") * 1e-9)) - mu[i, c]
        if dx0 is None:
            dx0 = np.zeros(160, "i4")
            for q in np.unique(self.cell):
                dx0[q] = np.rint(np.median(dx[self.cell == q]) * 64)
        self.dx0 = dx0
        dx = dx - dx0[self.cell] / 64.0
        self.dx = np.where(np.abs(dx) < 4.0, dx, 0.0)
        self.mag = mag
        self.nu, self.rate = nu, rate
        self.charge = np.clip(np.nan_to_num(np.abs(a[33][i, c].astype("f8"))), 0.0, 2000.0)
        self.phase = np.nan_to_num(a[35][i, c].astype("f8"))
        self.when = start[self.v]
        self.gate = a[32][i, c].astype("i8")
        self.bright = cls[i] < 2

    @_keyed("t")
    def tables(self):
        """Additive calibration tables as (index, factor or None)."""
        i, c, cell = self.i, self.c, self.cell
        first = int(self.when.min()) if len(self.when) else 0
        era = lambda k: (self.when - first) * k // YEAR
        fo = self.fov[i].astype("i8")
        cf = c * 2 + fo
        cb = np.floor(np.sqrt(self.charge + 1.0) * 1.5).astype("i8")
        pb = np.clip(np.floor(16.0 * self.phase), 0, 31).astype("i8")
        mag = self.mag[i]
        m2, m4, m8 = (np.floor(mag * k).astype("i8") for k in (2, 4, 8))
        nb = np.clip(np.floor((self.nu[i] - 1.0) * 20.0), 0, 31).astype("i8")
        nu = self.n4[i]
        C = (cell, 160)
        out = [
            (_uq(C, (self.mu >> 2, 600)), None),
            (_uq(C), self.dx),
            (_uq((era(4), 99), (c, 10), (cb, 128)), None),
            (_uq((era(4), 99), (fo, 2), (m4, 128)), None),
            (_uq(C, (nb, 32)), None),
            (_uq(C, (m8, 256)), None),
            (_uq(C, (pb, 32)), None),
            (_uq((era(1), 99), C, ((self.mu + 113) // 250, 9)), None),
            (_uq((era(1), 99), C, (m2, 64)), None),
            (_uq((era(4), 99), (cf, 20), (pb, 32)), None),
            (_uq((era(2), 99), C), nu),
            (_uq((era(4), 99), C), self.dx),
            (_uq(C, (cb, 128)), None),
            (_uq((era(1), 99), C, (nb, 32)), None),
            (_uq(C, ((self.mu + 113) // 250, 9)), self.dx),
        ]
        return out

    def poly(self, q):
        """Per-passage cell calibration, ``q`` has one row per seen cell."""
        k = self.kc
        return q[k, 0] + self.x * (q[k, 1] + self.x * q[k, 2])

    def spin(self, p):
        k = self.ok[self.v] + self.knot
        b = bspline(self.frac)
        return b[0] * p[k] + b[1] * p[k + 1] + b[2] * p[k + 2] + b[3] * p[k + 3]

    def smooth(self, s):
        """Smooth terms, ``s`` has shape (passage, field of view, term)."""
        k = self.v * 2 + self.fov[self.i]
        s = s.reshape(-1, SMOOTH)
        out = s[k, 0]
        for j in range(1, SMOOTH):
            out = out + self.S[self.i, j] * s[k, j]
        return out


def _med(k, y, n):
    """Median of ``y`` in every group."""
    o = np.lexsort((y, k))
    cnt = np.bincount(k, minlength=n)
    st = np.r_[0, np.cumsum(cnt)[:-1]]
    out = np.zeros(n)
    g = cnt > 0
    out[g] = y[o][st[g] + cnt[g] // 2]
    return out


def solve(fr, al, regular, rounds=None, log=None, hold=None):
    """Fit the model to ``al`` (mas, one per sample). Encoder only."""
    rounds = rounds or ROUNDS
    y0 = al + fr.H
    n = len(y0)
    base = regular.astype("f8")
    if hold is not None:
        base = base * ~hold
    g = base > 0
    side = fr.v * 2 + fr.fov[fr.i]
    # Nominal field angle of each cell, then one offset per passage and field of view.
    off = _med(side[g & (fr.c == 5)], y0[g & (fr.c == 5)], 2 * fr.nv)
    nominal = np.rint(_med(fr.cell[g], (y0 - off[side])[g], 160))
    off = np.rint(_med(side[g], (y0 - nominal[fr.cell])[g], 2 * fr.nv))
    y0 = y0 - nominal[fr.cell] - off[side]
    y0 = np.clip(y0, -1e5, 1e5)
    tabs = fr.tables()
    coef = [np.zeros(int(k.max()) + 1) for k, _ in tabs]
    cube = np.zeros((160, 3))
    stat = np.zeros(n)
    e = np.zeros(n)
    icell = (fr.kc - fr.oc[fr.v]).astype("i4")
    args = (np.ascontiguousarray(fr.knot), np.ascontiguousarray(fr.frac), icell, np.ascontiguousarray(fr.x))
    more = (fr.i.astype("i4"), np.ascontiguousarray(fr.S), fr.fov)
    size = (fr.nk, np.diff(fr.oc).astype("i8"))

    def passages(target, prior, its, start):
        a, b, c = _rs.spin_fit(
            fr.ptr, target, base, *args, prior, *more, *size, its, BEND, start, get_threads()
        )
        return a, b.reshape(-1, 3), c.reshape(fr.nv, 2, SMOOTH)

    cellof = fr.seen % 160
    seen_n = np.bincount(fr.kc, base, len(fr.seen))
    for it in range(rounds):
        P = passages(y0 - stat, e, 6 if it == 0 else 2, 100.0 if it == 0 else 0.02)
        # Move the mean calibration of all passages into the static part.
        cnt = np.maximum(np.bincount(cellof, seen_n, 160), 1.0)
        mean = np.stack([np.bincount(cellof, seen_n * P[1][:, j], 160) / cnt for j in range(3)], axis=1)
        cube += mean
        P[1][:] -= mean[cellof]
        stat += _cube(fr, mean)
        e = y0 - stat - fr.spin(P[0]) - fr.poly(P[1]) - fr.smooth(P[2])
        if log:
            log(it, e)
        last = it == rounds - 1
        s = 1.48 * np.median(np.abs(e[g]))
        for _ in range(1 if last else 3):
            wt = base / (1.0 + (e / (3.0 * s)) ** 2)
            for j, (k, f) in enumerate(tabs):
                nk = len(coef[j])
                if f is None:
                    d = np.bincount(k, wt * e, nk) / (RIDGE + np.bincount(k, wt, nk))
                else:
                    d = np.bincount(k, wt * f * e, nk) / (RIDGE + np.bincount(k, wt * f * f, nk))
                coef[j] += d
                q = d[k] if f is None else d[k] * f
                e -= q
                stat += q
    qt = [np.rint(c * QT).astype("i4") for c in coef]
    cube = np.rint(cube * QT).astype("i4")
    stat = static(fr, qt, cube)
    P = passages(y0 - stat, e, 3, 0.02)
    e = y0 - stat - fr.spin(P[0]) - fr.poly(P[1]) - fr.smooth(P[2])
    if log:
        log(rounds, e)
    qk = np.rint(P[0] * QK).astype("i4")
    qc = np.rint(P[1] * np.array(QC)).astype("i4")
    qs = np.rint(P[2] * QS).astype("i4")
    return nominal.astype("i8"), off.astype("i8"), qt, cube, qk, qc, qs


def _cube(fr, q):
    return q[fr.cell, 0] + fr.x * (q[fr.cell, 1] + fr.x * q[fr.cell, 2])


def static(fr, qt, cube):
    out = _cube(fr, cube / QT)
    for (k, f), q in zip(fr.tables(), qt):
        c = q[k] / QT
        out = out + (c if f is None else c * f)
    return out


def evaluate(fr, model):
    nominal, off, qt, cube, qk, qc, qs = model
    side = fr.v * 2 + fr.fov[fr.i]
    near = static(fr, qt, cube) + fr.spin(qk / QK) + fr.poly(qc / np.array(QC)) + fr.smooth(qs / QS)
    return ((nominal[fr.cell] + off[side]).astype("f8") - fr.H) + near


def _diff(x, off):
    """Second differences inside each passage."""
    x = x.astype("i8")
    first = off[:-1]
    for _ in range(2):
        d = np.diff(x, prepend=np.int64(0))
        d[first] = x[first]
        x = d
    return x


def write(fr, model, sizes=None):
    nominal, off, qt, cube, qk, qc, qs = model
    o = np.lexsort((fr.seen // 160, fr.seen % 160))
    parts = [
        ("nominal", [fr.dx0, nominal, off, cube.T.copy()]),
        ("tables", qt),
        ("knots", [_diff(qk, fr.ok)]),
        ("cells", [np.diff(qc[o, j].astype("i8"), prepend=np.int64(0)) for j in range(3)]),
        ("smooth", [qs[:, k, j].copy() for k in (0, 1) for j in range(SMOOTH)]),
    ]
    out = b""
    for name, arrs in parts:
        b = b"".join(pack_array(x) for x in arrs)
        if sizes is not None:
            sizes[name] = [len(pack_array(x)) for x in arrs]
        out += b
    return out


# --- Additive corrections on top of the common model -------------------------


class Stack:
    """Offsets of a coarse key plus additive tables, each with its own step."""

    def __init__(self, key, tabs, step):
        self.key, self.tabs, self.step = key, tabs, step
        self.n = int(key.max()) + 1 if len(key) else 0

    def fit(self, r, base, sweeps=12, ridge=1.5, start=None):
        g = base > 0
        coef = [np.zeros(int(k.max()) + 1) for k, _ in self.tabs]
        e = r
        if start is not None and g.any():
            # Medians first: scale and offset are strongly coupled.
            k, f = self.tabs[0]
            h = g & (f > 0)
            e = r - _med(start[g], r[g], int(start.max()) + 1)[start]
            for _ in range(3):
                d = _med(k[h], e[h] / f[h], len(coef[0]))
                coef[0] += d
                e = e - d[k] * f
                e = e - _med(self.key[g], e[g], self.n)[self.key]
            e = r - coef[0][k] * f
        med = np.rint(_med(self.key[g], e[g], self.n)).astype("i8")
        e = np.clip(e - med[self.key], -1e4, 1e4)
        if g.any():
            for it in range(sweeps):
                s = 1.48 * np.median(np.abs(e[g])) + 1e-6
                wt = base / (1.0 + (e / (3.0 * s)) ** 2)
                for j, (k, f) in enumerate(self.tabs):
                    nk = len(coef[j])
                    if f is None:
                        d = np.bincount(k, wt * e, nk) / (ridge + np.bincount(k, wt, nk))
                    else:
                        d = np.bincount(k, wt * f * e, nk) / (ridge + np.bincount(k, wt * f * f, nk))
                    coef[j] += d
                    e = e - (d[k] if f is None else d[k] * f)
        return med, [np.rint(np.clip(c * self.step, -(2.0**30), 2.0**30)).astype("i4") for c in coef]

    def value(self, model):
        med, q = model
        out = med[self.key].astype("f8") if self.n else np.zeros(0)
        for (k, f), c in zip(self.tabs, q):
            v = c[k] / self.step
            out = out + (v if f is None else v * f)
        return out

    @staticmethod
    def write(model):
        return pack_array(model[0]) + b"".join(pack_array(c) for c in model[1])

    def read(self, r):
        med = unpack_array(r, "i8")
        return med, [unpack_array(r, "i4") for _ in self.tabs]


@_keyed("i")
def _irregular(fr, q, gclass):
    """Corrections for bright ungated samples and for gated ones, on subset ``q``."""
    i, c, cell, x = fr.i[q], fr.c[q], fr.cell[q], fr.x[q]
    g = fr.gate[q]
    first = int(fr.when.min()) if len(fr.when) else 0
    era = lambda k: (fr.when[q] - first) * k // YEAR
    G, C, B = (np.clip(g, 0, 15), 16), (cell, 160), (gclass[i].astype("i8"), 8)
    mag = fr.mag[i]
    m4 = np.floor(mag * 4).astype("i8")
    pb = np.clip(np.floor(16.0 * fr.phase[q]), 0, 31).astype("i8")
    key = _uq(G, B, C)
    gated = g > 0
    br = (B[0] < 2).astype("i8")
    # A gate moves the effective line of the exposure. The offset is constant in the
    # proper frame, so aberration scales it by the radial velocity of each passage.
    shift = GATE_LINES[np.clip(g, 0, 15)]
    tabs = [
        (_uq((fr.v[q] * 2 + fr.fov[i], 2 * fr.nv)), shift),
        (key, None),
        (_uq(G, B, (np.where(gated, fr.v[q] + 1, 0), fr.nv + 1)), None),
        (_uq(C, (br, 2), (gated.astype("i8"), 2), (era(1), 99), ((fr.mu[q] + 113) // 250, 9)), None),
        (_uq(G, B, C), x),
        (_uq(G, B, C), x * x),
        (_uq((np.where(gated, 0, era(20) + 1), 2000), G, B, C), None),
        (_uq((era(4), 99), G, B, (m4, 128)), None),
        (_uq(C), fr.dx[q]),
        (_uq((c, 10), (br, 2), (pb, 32)), None),
    ]
    return key, tabs


@_keyed("m")
def _mapper(fr, gclass, across):
    """Sky mapper calibration: along scan, or across scan for 1D windows."""
    i, cell, x = fr.i, fr.cell, fr.x
    first = int(fr.when.min()) if len(fr.when) else 0
    era = lambda k: (fr.when - first) * k // YEAR
    C, B, V = (cell, 160), ((gclass[i] < 2).astype("i8"), 2), (fr.v, fr.nv)
    mag, nu = fr.mag[i], fr.n4[i]
    m4, m8 = (np.floor(mag * k).astype("i8") for k in (4, 8))
    pb = np.clip(np.floor(16.0 * fr.phase), 0, 31).astype("i8")
    key = _uq(C, B)
    P16, P4 = (fr.mu >> 4, 160), (fr.mu >> 2, 600)
    if across:
        rate = np.clip(np.rint(fr.rate[i] * 20.0) + 50.0, 0, 100).astype("i8")
        return key, [
            (_uq(C, P16), None),
            (_uq(C, B, V), None),
            (_uq(C, B, V), x),
            (_uq(C, (era(4), 99), (m4, 128)), None),
            (_uq((rate, 128)), None),
            (_uq(C, (era(4), 99)), nu),
        ]
    return key, [
        (_uq(V), None),
        (_uq(C, P16), None),
        (_uq(C, B, V), None),
        (_uq(C, B, V), x),
        (_uq(C, (m8, 256)), None),
        (_uq(C, B, (pb, 32)), None),
        (_uq(C, B, (era(4), 99)), nu),
        (_uq(C, P4), None),
        (_uq(C, B), fr.dx),
    ]


# Nominal gate offsets in units of 100 arcsec.
GATE_LINES = np.array(
    [0.0, 0.0, 0.0, 0.0, 1.3197, 0.0, 0.0, 1.2863, 1.24859, 1.17315, 1.02232, 0.72063, 0.46963, 0.0, 0.0, 0.0]
)
STEPS = 128.0, 256.0, 16.0
AF = np.arange(1, 10)


def _frames(kept, a, mag, nu, cls):
    more = [kept.get(k) for k in ("v", "ok", "keys")]
    f = lambda ccds, dx=None: Frame(
        kept["sp"], kept["ob"], kept["bad"], a, mag, nu, cls, a[9], ccds, dx, *more
    )
    return f


def _mapper_base(fr0, af, model):
    """Spin phase and smooth terms at the sky mapper from the AF model."""
    _, off, _, _, qk, _, qs = model
    p = qk / QK
    lo = af.ok[fr0.v]
    k = np.minimum(lo + fr0.knot, af.ok[fr0.v + 1] - 4)
    b = bspline(fr0.frac)
    spin = b[0] * p[k] + b[1] * p[k + 1] + b[2] * p[k + 2] + b[3] * p[k + 3]
    side = fr0.v * 2 + fr0.fov[fr0.i]
    return (off[side].astype("f8") - fr0.H) + (spin + fr0.smooth(qs / QS))


def encode(kept, a, mag, nu, cls, sizes=None):
    """Fit and store the model. Returns the bytes and the predictions."""
    make = _frames(kept, a, mag, nu, cls)
    fr = make(AF)
    n = len(mag)
    al = np.full((n, 10), np.nan)
    sm_ac = np.zeros(n)
    if len(fr.i) == 0:
        return b"\x00", al, sm_ac
    kept["knots"] = fr.nk
    out = bytearray(b"\x01")
    regular = (fr.gate == 0) & ~fr.bright
    truth = a[16][fr.i, fr.c]
    # Too few regular samples cannot carry the model.
    if regular.sum() < 1000:
        return b"\x00", al, sm_ac
    model = solve(fr, truth, regular)
    out += write(fr, model, sizes)
    p = evaluate(fr, model)
    q = np.flatnonzero(~regular)
    if len(q):
        st = Stack(*_irregular(fr, q, cls), STEPS[0])
        r = truth[q] - p[q]
        sm = st.fit(r, np.ones(len(q)), start=_uq((fr.gate[q], 16)))
        b = st.write(sm)
        out += b
        p[q] = p[q] + st.value(sm)
        if sizes is not None:
            sizes["irregular"] = len(b)
    al[fr.i, fr.c] = p
    f0 = make(np.array([0]))
    if len(f0.i):
        base = _mapper_base(f0, fr, model)
        st = Stack(*_mapper(f0, cls, False), STEPS[1])
        sm = st.fit(a[16][f0.i, 0] - base, np.ones(len(f0.i)))
        b = st.write(sm)
        al[f0.i, 0] = base + st.value(sm)
        st = Stack(*_mapper(f0, cls, True), STEPS[2])
        # Observed minus calculated position. The coder starts from the same anchor CCD.
        v = np.isfinite(a[8][f0.i])
        k = np.where(v[:, 5], 5, 1 + v[:, 1:].argmax(axis=1))
        acres = a[18][f0.i, 0] - a[18][f0.i, k]
        good = ((cls[f0.i] >= 2) & np.isfinite(acres)).astype("f8")
        sm = st.fit(np.where(good > 0, acres, 0.0), good)
        b2 = st.write(sm)
        sm_ac[f0.i] = np.where(cls[f0.i] >= 2, st.value(sm), 0.0)
        out += pack_array(f0.dx0) + b + b2
        if sizes is not None:
            sizes["mapper"] = len(b), len(b2)
    return bytes(out), al, sm_ac


def undiff(x, off):
    n = np.diff(off)
    for _ in range(2):
        c = np.cumsum(x)
        base = np.r_[np.int64(0), c[off[1:-1] - 1]]
        x = c - np.repeat(base, n)
    return x


def _read(r, make):
    dx0 = unpack_array(r, "i4")
    fr = make(AF, dx0)
    nominal, off = unpack_array(r, "i8"), unpack_array(r, "i8")
    cube = unpack_array(r, "i4").reshape(3, 160).T
    qt = [unpack_array(r, "i4") for _ in range(TABLES)]
    qk = undiff(unpack_array(r, "i8"), fr.ok)
    o = np.lexsort((fr.seen // 160, fr.seen % 160))
    qc = np.zeros((len(o), 3), "i8")
    for j in range(3):
        qc[o, j] = np.cumsum(unpack_array(r, "i8"))
    qs = np.zeros((fr.nv, 2, SMOOTH), "i4")
    for k in (0, 1):
        for j in range(SMOOTH):
            qs[:, k, j] = unpack_array(r, "i4")
    return fr, (nominal, off, qt, cube, qk, qc, qs)


def decode(r, kept, a, mag, nu, cls):
    """Predictions from the stored model, bit for bit those of ``encode``."""
    n = len(mag)
    al = np.full((n, 10), np.nan)
    sm_ac = np.zeros(n)
    if r.read(1) == b"\x00":
        return al, sm_ac
    make = _frames(kept, a, mag, nu, cls)
    fr, model = _read(r, make)
    p = evaluate(fr, model)
    q = np.flatnonzero((fr.gate != 0) | fr.bright)
    if len(q):
        st = Stack(*_irregular(fr, q, cls), STEPS[0])
        p[q] = p[q] + st.value(st.read(r))
    al[fr.i, fr.c] = p
    f0 = make(np.array([0]), np.zeros(160, "i4"))
    if len(f0.i):
        f0 = make(np.array([0]), unpack_array(r, "i4"))
        st = Stack(*_mapper(f0, cls, False), STEPS[1])
        al[f0.i, 0] = _mapper_base(f0, fr, model) + st.value(st.read(r))
        st = Stack(*_mapper(f0, cls, True), STEPS[2])
        sm_ac[f0.i] = np.where(cls[f0.i] >= 2, st.value(st.read(r)), 0.0)
    return al, sm_ac
