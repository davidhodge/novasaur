"""Positions as the double-precision direction vectors they were computed from.

``centroid_pos_al`` and ``calculated_pos_ac`` are gnomonic coordinates of a
direction ``u`` about the reference position of the source, turned by the scan
angle. ``directions.rs`` repeats that calculation bit for bit, so the packet holds
``u`` in integer steps of its three components.

The along-scan position is predicted by ``spin_phase``, the across-scan position by
the source fit, and the length of ``u`` by the light deflection of the Sun, which
was removed without normalising the vector again. An online network codes the
component that carries the along-scan measurement; the other two hold only the
rounding noise of the original calculation, except where the across-scan position
was measured too.
"""

from __future__ import annotations

import numpy as np

from novasaur import _novasaur_rs as _rs

from .. import sky
from ..arithmetic import DEG2RAD, log2, runs, sincos, solve
from ..decoder import valid_rows
from ..motion import AU_S, SCAN_RATE, YEAR_S, SourceRows, full_forecast, transit_motion
from ..positions import anchors
from ..scan_angles import scan_frames
from ..sky import fit_sources, scan_axes, source_inputs
from ..streams import (
    blob,
    pack_array,
    pack_array_tight,
    pack_odd_nans,
    read_blob,
    unpack_array,
    unpack_odd_nans,
)
from ..tasks import get_threads

UNIT = 2.0**-53
MAS = 1.0 / (sky.MAS * UNIT)
ORDER = (5, 4, 3, 2, 1, 6, 7, 8, 9, 0)
# Spread of the along-scan residual that the network starts from, mas:
# faint, bright, gated, no model. The sky mapper starts from the image errors.
SPREAD = 0.01, 0.05, 0.2, 100.0
SCALE = 0.25, 0.5
NETS, RATE, HIDDEN = 1, (0.0012, 7e-7), (48, 16)
SUN = 1.97412574e-8


# --- Reference directions -------------------------------------------------------


def _reference(ra, dec, src):
    start, ix = runs(src)
    return ra[start].astype("f8"), dec[start].astype("f8"), ix.astype("u4")


def _coder(ref, steps):
    return _rs.DirectionCoder(ref[0], ref[1], steps, SETS)


def find_steps(ref, i, c, al, ac, th):
    """Last-bit corrections of the reference angles in radians. Encoder only."""
    n = len(ref[0])
    steps, best = np.zeros((n, 2), "i1"), np.full(n, -1.0)
    s = ref[2][i]
    # Every fourth sample is enough to tell the candidates apart.
    sub = np.arange(0, len(i), 4) if len(i) > 200000 else np.arange(len(i))
    for a, b in sorted(((x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)), key=lambda q: abs(q[0]) + abs(q[1])):
        k = sub[best[s[sub]] < 0.97]
        if not len(k):
            break
        trial = _coder(ref, np.tile(np.array([[a, b]], "i1"), (n, 1)))
        hit = trial.exists(s[k], th[k], al[k], ac[k], get_threads())
        cnt = np.bincount(s[k], minlength=n)
        f = np.bincount(s[k], hit, n) / np.maximum(cnt, 1)
        up = (f > best) & (cnt > 0)
        best[up] = f[up]
        steps[up] = a, b
    return steps


# --- Motion of the source -----------------------------------------------------------
#
# The calculated across-scan position follows from six numbers per source: two
# offsets of the reference position, proper motion, parallax and the relative
# change of the distance, which the original software knew for bright stars.

COEF_STEP = 2.0**-28
# Rounds of the fit, reweightings in each, and samples per source above which three detectors serve.
ROUNDS, SWEEPS, ENOUGH = 3, 7, 90
CORE = np.array([5, 4, 3, 6, 2, 7, 1, 8, 9, 0])


def factors(a, ra, dec):
    """Parallax factors beyond float32, from all transits of a passage together."""
    ang, t = a[8], a[6]
    v = np.isfinite(ang)
    n = len(t)
    row = np.flatnonzero(v.any(1))
    out = np.full((2, n), np.nan)
    x = np.stack([a[7] / (AU_S * 1e9), a[10], a[11]]).astype("f8")
    out[:, row] = x[1:]
    ok = np.isfinite(x).all(0)
    row, x = row[ok], x[:, ok]
    if not len(row):
        return out
    c = CORE[v[row][:, CORE].argmax(1)]
    b, tm = scan_frames(ang[row, c], ra[row], dec[row]), t[row, c]
    o = np.argsort(tm, kind="stable")
    row, x, b, tm = row[o], x[:, o], b[o], tm[o]
    gap = np.r_[True, np.diff(tm) > 500 * 10**9]
    k, first = np.cumsum(gap) - 1, np.flatnonzero(gap)
    m = len(first)
    cnt = np.bincount(k, minlength=m).astype("f8")
    z = (tm - tm[first][k]) * 1e-9
    z = z - (np.bincount(k, z, m) / cnt)[k]
    # Quadratic in time for each component, constant for small passages.
    z = np.where(cnt[k] > 30, z / 100.0, 0.0)
    P = np.stack([np.ones(len(z)), z, z * z], axis=1)
    G = np.stack([np.bincount(k, P[:, i] * P[:, j], m) for i in range(3) for j in range(3)], axis=1).reshape(
        m, 3, 3
    )
    G = G + 1e-9 * np.eye(3)
    pos = [x[0] * b[:, 0, d] + x[1] * b[:, 1, d] + x[2] * b[:, 2, d] for d in range(3)]
    fit = []
    for y in pos:
        q = solve(G, np.stack([np.bincount(k, P[:, j] * y, m) for j in range(3)], axis=1))[k]
        fit.append(q[:, 0] + q[:, 1] * P[:, 1] + q[:, 2] * P[:, 2])
    for j in (0, 1):
        f = fit[0] * b[:, j + 1, 0] + fit[1] * b[:, j + 1, 1] + fit[2] * b[:, j + 1, 2]
        half = np.spacing(np.abs(x[j + 1]).astype("f4")).astype("f8") * 0.51
        out[j, row] = np.clip(f, x[j + 1] - half, x[j + 1] + half)
    return out


class Motion:
    """Calculated positions for given source parameters."""

    def __init__(self, a, ra, dec, src):
        v = np.isfinite(a[8])
        self.ang, self.t, self.src, self.ix = a[8], a[6], src, runs(src)[1]
        self.bc = source_inputs(a, v.any(1), src)[5]
        self.fal, self.fac = factors(a, ra, dec)
        self.rows = SourceRows(
            self.ang, self.t, src, ra, dec, self.fal, self.fac, self.bc, valid_rows(a[9], v.any(1)), a[34]
        )
        self.anchor = anchors(v)[0]
        m = self.motion = transit_motion(self.rows)
        turn = m["drift"][:, None] * (self.t - self.t[:, 4, None]) * 1e-9
        self.ab, self.ab2 = m["tilt"][:, None] - turn * m["speed"][:, None], m["curve"][:, None]
        sn, cs = sincos(np.nan_to_num(self.ang) * DEG2RAD)
        self.sn, self.cs = sn, cs
        self.cos, self.sin, _ = scan_axes(self.ang)
        self.years = np.nan_to_num((self.t + self.bc.astype("f8")[:, None]) / (365.25 * 86400e9) - 7.5)
        self.zero = np.zeros(int(self.ix[-1]) + 1 if len(self.ix) else 0)

    def _drift(self, coef):
        """Across-scan motion between the detectors for fitted coefficients."""
        m = self.motion
        ds = (self.t - self.t[np.arange(len(self.t)), self.anchor, None]) * 1e-9
        cs = coef[self.ix].astype("f8")
        mot = (cs[:, 0, None] * self.cos + cs[:, 1, None] * self.sin) / YEAR_S
        return ds * (m["growth"][:, None] * mot + cs[:, 2, None] * m["across"][:, None])

    def set(self, coef, off, radial):
        with np.errstate(invalid="ignore", divide="ignore"):
            ac, self.pal = full_forecast(self.rows, coef)
            pm = self._drift(coef)
        self.base = np.nan_to_num(ac + pm)
        j = self.ix[:, None]
        self.pac = (
            self.base * (1.0 - radial[j] * self.years)
            + (self.cs * off[:, 0][j] + self.sn * off[:, 1][j]) / MAS
        )

    def across(self, i, c, al):
        """Across-scan position for an along-scan position, mas."""
        d = al - self.pal[i, c]
        return np.nan_to_num(self.pac[i, c] + (self.ab[i, c] + self.ab2[i, 0] * d) * d)


def fit_source(mo, i, c, al, ac, coef):
    """Six parameters per source from samples (i, c). Encoder only."""
    n = len(mo.zero)
    use = np.isin(c, (2, 5, 8)) | (np.bincount(mo.ix[i], minlength=n)[mo.ix[i]] < ENOUGH)
    i, c, al, ac = i[use], c[use], al[use], ac[use]
    k = mo.ix[i]
    coef = coef.astype("f8")
    off, rad = np.zeros((n, 2)), np.zeros(n)
    cs, sn, t = mo.cs[i, c], mo.sn[i, c], mo.years[i, c]
    many = np.bincount(k, minlength=n)
    w = np.ones(len(i))
    for it in range(ROUNDS):
        mo.set(coef, off, rad)
        y = (ac - mo.across(i, c, al)) * MAS
        y = np.where(np.abs(y) < 1e7, y, 0.0)
        g = -t * mo.base[i, c]
        size = np.sqrt(np.bincount(k, g * g, n) / np.maximum(many, 1)) + 1e-9
        X = [cs, sn, cs * t, sn * t, np.nan_to_num(mo.fac[i]), g / size[k]]
        free = (
            np.ones(n)
            if it < ROUNDS - 1
            else np.where(np.abs(new[:, 5] + rad * size * MAS) > 4.0 * err, 1.0, 0.0)
        )
        X[5] = X[5] * free[k]
        rad = rad * free
        for _ in range(SWEEPS):
            G = np.empty((n, 6, 6))
            for p in range(6):
                z = w * X[p]
                for q in range(p + 1):
                    G[:, p, q] = G[:, q, p] = np.bincount(k, z * X[q], n)
            G = G + np.diag([0.02, 0.02, 1e-4, 1e-4, 1e-4, 1e-3])
            new = solve(G, np.stack([np.bincount(k, w * X[p] * y, n) for p in range(6)], axis=1))
            e = y - sum(new[k, p] * X[p] for p in range(6))
            w = 1.0 / (1.0 + (e / 3.0) ** 2)
        unit = np.zeros((n, 6))
        unit[:, 5] = 1.0
        err = np.sqrt(np.maximum(solve(G, unit)[:, 5], 1e-12))
        off = off + new[:, :2]
        coef = coef + new[:, 2:5] / MAS
        rad = rad + new[:, 5] / (size * MAS)
    return coef, off, rad


def _radial_step(mo):
    """Step of the radial term for an error of a few tenths of a unit."""
    v = np.isfinite(mo.ang)
    x = np.where(v, np.abs(mo.years * mo.base), 0.0).max(axis=1)
    top = np.zeros(len(mo.zero))
    np.maximum.at(top, mo.ix, x)
    # A power of two next to the wanted step.
    m, e = np.frexp(0.5 / (np.maximum(top, 1e-3) * MAS))
    return np.ldexp(1.0, e)


def _pack_int(x):
    return pack_array(np.ascontiguousarray(x.T).ravel())


def pack_source(mo, coef, off, rad):
    coarse = coef.astype("f4")
    lo = np.rint((coef - coarse.astype("f8")) / COEF_STEP).astype("i8")
    full = coarse.astype("f8") + lo * COEF_STEP
    mo.set(full, np.zeros((len(rad), 2)), np.zeros(len(rad)))
    step = _radial_step(mo)
    q = np.rint(rad / step).astype("i8")
    o = np.rint(off * 2.0).astype("i8")
    mo.set(full, o * 0.5, q * step)
    return pack_array_tight(coarse.T.copy()) + _pack_int(lo) + _pack_int(o) + _pack_int(q[:, None])


def unpack_source(r, mo):
    coarse = unpack_array(r, "f4").reshape(3, -1).T.copy()
    lo, o = (unpack_array(r, "i8").reshape(k, -1).T for k in (3, 2))
    q = unpack_array(r, "i8")
    full = coarse.astype("f8") + lo * COEF_STEP
    mo.set(full, np.zeros((len(q), 2)), np.zeros(len(q)))
    mo.set(full, o * 0.5, q * _radial_step(mo))


# --- Predictions ------------------------------------------------------------------


class Scene:
    """Everything that is known before the positions."""

    def __init__(self, a, mag, nu, cls, ra, dec, src, spin, motion):
        v = np.isfinite(a[8])
        self.ang, self.t = a[8], a[6]
        self.v, self.cls = v, cls
        n = len(v)
        self.n = n
        ang, t, _, pal, pac, bc = source_inputs(a, v.any(1), src)
        self.pal, self.ab, self.ab2, self.across = motion.pal, motion.ab, motion.ab2, motion.across
        self.spin, self.shift = spin
        self.rho = _deflection(ang, pal, pac, bc)
        self.group = np.where(a[32] > 0, 2, np.where(cls < 2, 1, 0)[:, None])
        self.group[:, 0] = np.where(cls < 2, 1, 0)
        sn, cs = sincos(np.nan_to_num(ang) * DEG2RAD)
        self.s2 = sn * sn
        ref = np.where(v[:, 5], t[:, 5], t[np.arange(n), np.argmax(v, axis=1)])
        self.order = np.argsort(ref, kind="stable")
        self.a, self.mag, self.nu = a, mag, nu
        self.static(ref, src)

    def static(self, ref, src):
        a, n = self.a, self.n
        fin = lambda x, d=0.0: np.nan_to_num(x.astype("f8"), nan=d)
        G, nu = fin(self.mag, 18.0), fin(self.nu, 1.45)
        z = np.zeros(n)
        z[self.v.any(1)] = fin(a[9])
        rate = fin(a[34])
        fr = ((a[2] >> 12) & 15).astype("i8")
        self.fr = fr
        lo = int(ref.min())
        self.when = (ref - lo) / float(max(int(ref.max()) - lo, 1)) * 2.0 - 1.0
        f = np.zeros((n, 32), "f4")
        cols = [
            (G - 14) / 3,
            ((G - 14) / 3) * ((G - 14) / 3),
            np.clip(G - 13, -3, 0),
            (nu - 1.45) * 4,
            self.when,
            rate,
            z * 2,
            self.cls == 0,
            self.cls == 1,
            self.cls == 2,
            self.cls >= 3,
            (self.v.sum(1) - 9) * 0.5,
        ]
        for k, x in enumerate(cols):
            f[:, k] = x
        f[np.arange(n), 12 + fr] = 1
        self.row = f[:, :28]
        self.source = runs(src)[1]
        self.dx = z * 3600.0 / 0.1768 * 1.00048
        self.rate = rate


def _deflection(ang, pal, pac, bc):
    """Radial offset of the vectors in units of 2^-53, per transit.

    The deflection was subtracted at right angles to the observed direction,
    so the vector is short by half its square.
    """
    v = np.isfinite(ang)
    x = [np.nan_to_num(q.astype("f8")) for q in (bc / (AU_S * 1e9), pal, pac)]
    d2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2]
    d = np.sqrt(np.maximum(d2, 0.25))
    cos = np.clip(-x[0] / d, -0.99, 0.99)
    q = SUN / d
    return np.where(v.any(1), -0.984 * 0.5 * (q * q) * ((1.0 + cos) / (1.0 - cos)) / UNIT, 0.0)


# Kinds of samples (calculated across scan, bright, gated, mapper, bright mapper), classes of the densities.
SETS = 5, 40, 40


def _bucket(k):
    return np.minimum(k, 5)


class State:
    """What the decoded detectors of each transit say about the next one."""

    def __init__(self, sc):
        n = sc.n
        self.sc = sc
        self.cnt = np.zeros(n)
        self.ac, self.rad = np.zeros(n), np.zeros(n)
        self.last, self.have = np.zeros(n), np.full(n, -1)
        self.hist, self.side, self.net = {}, {}, None

    def guess(self, c, i):
        sc = self.sc
        al = sc.spin[i, c]
        model = np.isfinite(al)
        have = self.have[i]
        k = np.flatnonzero(~model)
        if len(k):
            r = i[k]
            seen = have[k] >= 0
            carry = self.last[r] + SCAN_RATE * (sc.t[r, c] - sc.t[r, np.maximum(have[k], 0)])
            al = al.copy()
            al[k] = np.nan_to_num(np.where(seen, carry, sc.pal[r, c]))
        g = np.where(model, sc.group[i, c], 3)
        faint = sc.cls[i] >= 2
        seen = np.full(len(i), c == 0) | ~faint
        err = [
            np.clip(np.nan_to_num(sc.a[k][i, c].astype("f8"), nan=d), 1e-3, 1e3)
            for k, d in ((28, 1.0), (29, 0.1))
        ]
        cnt = self.cnt[i]
        ac = sc.across(i, c, al)
        kappa = np.nan_to_num(sc.ab[i, c] + 2.0 * sc.ab2[i, 0] * (al - sc.pal[i, c]))
        # Shrunk means of the earlier samples.
        shrink = cnt / (cnt + np.where(faint, 0.05, 1.0))
        ac = ac * MAS + self.ac[i] * shrink
        sac = np.where(seen, err[1] * SCALE[1] * MAS, np.where(cnt > 0, 1.0, 3.0))
        if c == 0:
            ac = ac + sc.shift[i] * MAS
        rho = sc.rho[i] + self.rad[i] * (cnt / (cnt + 1.4))
        sal = np.where(model, err[0] * SCALE[0] if c == 0 else np.array(SPREAD)[g], SPREAD[3]) * MAS
        e = np.stack([al * MAS, ac, rho, kappa, sal, sac, np.full(len(i), 1.0)], axis=1)
        b = _bucket(cnt.astype("i8"))
        side = np.minimum((sc.s2[i, c] * 6).astype("i8"), 5)
        kind = np.where(faint, 0, 1 + (g == 2)) if c else np.where(faint, 3, 4)
        cls = np.where(kind == 0, b * 6 + side, 35 + kind)
        ctx = np.stack([kind, cls, cls], axis=1).astype("u2")
        return e, ctx, g, model, seen

    def update(self, c, i, e, al, x):
        sc = self.sc
        base = sc.across(i, c, x[:, 0] / MAS) * MAS
        if c:
            k = self.cnt[i]
            d = np.clip(np.nan_to_num(x[:, 1] - base), -1e12, 1e12)
            self.ac[i] = (self.ac[i] * k + d) / (k + 1.0)
            r = np.clip(np.nan_to_num(x[:, 2] - sc.rho[i]), -50, 50)
            self.rad[i] = (self.rad[i] * k + r) / (k + 1.0)
            self.cnt[i] = k + 1.0
        self.last[i], self.have[i] = np.nan_to_num(al), c


# --- Along-scan network ---------------------------------------------------------------


def _features(sc, st, c, i, e, g):
    f = [sc.row[i]]
    a = sc.a
    n = len(i)
    fin = lambda x, d=0.0: np.nan_to_num(x[i, c].astype("f8"), nan=d)
    one = np.zeros((n, 14), "f4")
    one[:, c] = 1
    one[np.arange(n), 10 + g] = 1
    f.append(one)
    mu = fin(a[36]) * 0.001 - 1.0
    q = np.clip(np.abs(fin(a[33], 2000.0)), 0.0, 2000.0)
    ph = fin(a[35])
    s1, c1 = sincos(2 * np.pi * ph)
    dx = np.clip(sc.dx[i] + sc.rate[i] * ((sc.t[i, c] - sc.t[i, 5]) * 1e-9) - fin(a[36]), -4, 4)
    block = ((fin(a[36]) + 113.0) % 250.0) / 125.0 - 1.0
    ipd = np.clip(log2(np.maximum(fin(a[28], 1.0), 1e-3)), -8, 6)
    gate = a[32][i, c]
    cols = [
        mu,
        mu * mu,
        1.0 / (1.0 + q / 20.0),
        1.0 / (1.0 + q / 150.0),
        q * 0.001 - 1.0,
        s1,
        c1,
        dx,
        block,
        ipd * 0.5,
        gate * 0.1,
    ]
    known = np.zeros(n)
    tot, dev, cnt = np.zeros(n), np.zeros(n), np.zeros(n)
    for k in ORDER[:-1]:
        if k not in st.hist:
            cols += [known, known]
            continue
        h = st.hist[k][i]
        cols += [np.clip(h, -3, 3), np.clip(h * 0.1, -3, 3)]
        x = np.clip(h, -10, 10)
        tot, dev, cnt = tot + x, dev + np.abs(x), cnt + (h != 0)
    m = np.maximum(cnt, 1.0)
    cols += [np.clip(tot / m, -3, 3), log2(dev / m + 0.05) * 0.5, cnt > 0]
    f.append(np.stack(cols, axis=1).astype("f4"))
    return np.concatenate(f, axis=1).astype("f4")


def _second(sc, st, c, i, k, e, at, f, n1, coder, ix, ang, grp, ctx1):
    """Network inputs for the across-scan position where it was measured."""
    at2 = coder.second(ix[k], ang[k], e[k], n1[k])
    y1 = np.clip((n1[k] - at[k, 0]) / at[k, 1], -4, 4)
    ip = np.clip(log2(np.clip(np.nan_to_num(sc.a[29][i[k], c].astype("f8"), nan=1.0), 1e-3, 64.0)), -8, 6)
    cols = [y1, np.abs(y1), ip * 0.5, np.isfinite(sc.a[29][i[k], c])]
    for q in ORDER[:-1]:
        cols.append(np.clip(st.side[q][i[k]], -3, 3) if q in st.side else np.zeros(len(k)))
    f = np.concatenate([f[k], np.stack(cols, axis=1).astype("f4")], axis=1).astype("f4")
    if st.net is None or c == 0:
        st.net = _rs.ResidualNet(NETS, f.shape[1], [1, 40, 28], [160, 160 * 512], RATE, HIDDEN, 0.0)
    return at2, f, grp[k], ctx1[k]


def _run(sc, coder, read=None):
    """Shared by both directions: ``read`` returns the next blob when decoding."""
    enc = read is None
    out = bytearray()
    ref = sc.ref
    al, ac = (sc.al, sc.ac) if enc else (np.full(sc.v.shape, np.nan), np.full(sc.v.shape, np.nan))
    st, net = State(sc), None
    th = get_threads()
    for c in ORDER:
        i = sc.order[sc.v[sc.order, c]]
        if not len(i):
            continue
        e, ctx, g, model, seen = st.guess(c, i)
        ang, ix = np.ascontiguousarray(sc.ang[i, c]), np.ascontiguousarray(ref[2][i])
        at = coder.first(ix, ang, e, ctx, th)
        f = _features(sc, st, c, i, e, g)
        ctx1 = np.stack(
            [
                np.zeros(len(i), "i8"),
                g * 10 + c,
                np.clip((np.nan_to_num(sc.mag[i], nan=0.0) - 8) * 2, 0, 27).astype("i8"),
            ],
            axis=1,
        ).astype("u2")
        cell = sc.fr[i] * 10 + c
        grp = np.stack(
            [cell, cell * 512 + (np.clip(sc.a[36][i, c], 0, 2047).astype("i8") >> 2)], axis=1
        ).astype("u4")
        if net is None or c == 0:
            net = _rs.ResidualNet(NETS, f.shape[1], [1, 40, 28], [160, 160 * 512], RATE, HIDDEN, 0.0)
        k = np.flatnonzero(seen)
        if enc:
            y, x = np.ascontiguousarray(al[i, c]), np.ascontiguousarray(ac[i, c])
            n1, n2 = coder.pick(ix, ang, e, ctx, y, x, th)
            b1 = net.encode_int(n1, at, f, grp, ctx1)
            if len(k):
                args = _second(sc, st, c, i, k, e, at, f, n1, coder, ix, ang, grp, ctx1)
                b3 = st.net.encode_int(n2[k], *args)
            else:
                b3 = b""
            b2, pos = coder.encode(ix, ang, e, ctx, y, x)
            out += blob(b1) + blob(b3) + blob(b2)
        else:
            n1 = net.decode_int(read(), at, f, grp, ctx1)
            b3, n2 = read(), np.zeros(len(i), "i8")
            if len(k):
                args = _second(sc, st, c, i, k, e, at, f, n1, coder, ix, ang, grp, ctx1)
                n2[k] = st.net.decode_int(b3, *args)
            y, x, pos = coder.decode(read(), ix, ang, e, ctx, n1, n2)
            al[i, c], ac[i, c] = y, x
        st.update(c, i, e, y, pos)
        h = np.zeros(sc.n)
        h[i] = np.where(model, np.clip((pos[:, 0] - e[:, 0]) / e[:, 4], -60, 60), 0.0)
        st.hist[c] = h
        h = np.zeros(sc.n)
        h[i[k]] = np.clip(((pos[:, 1] - e[:, 1]) / e[:, 5])[k], -60, 60)
        st.side[c] = h
    return bytes(out) if enc else (al, ac)


# --- Packet ------------------------------------------------------------------------------


def encode(a, mag, nu, cls, ra, dec, src, spin):
    v = np.isfinite(a[8])
    al, ac = a[16], a[18]
    mo = Motion(a, ra, dec, src)
    good = v & np.isfinite(al) & np.isfinite(ac)
    calc = good & (cls >= 2)[:, None]
    calc[:, 0] = False
    i, c = np.nonzero(calc)
    with np.errstate(invalid="ignore", divide="ignore"):
        first = fit_sources(*source_inputs(a, v.any(1), src), ac)
    head = pack_source(mo, *fit_source(mo, i, c, al[i, c], ac[i, c], first))
    sc = Scene(a, mag, nu, cls, ra, dec, src, spin, mo)
    sc.ref, sc.al, sc.ac = _reference(ra, dec, src), al, ac
    i, c = np.nonzero(good)
    steps = find_steps(sc.ref, i, c, al[i, c], ac[i, c], a[8][i, c])
    head += pack_array(steps.T.astype("i2").copy())
    body = _run(sc, _coder(sc.ref, steps))
    tail = pack_odd_nans(al, v) + pack_odd_nans(ac, v)
    return head + body + tail


def decode(r, a, mag, nu, cls, ra, dec, src, spin):
    mo = Motion(a, ra, dec, src)
    unpack_source(r, mo)
    steps = np.ascontiguousarray(unpack_array(r, "i2").reshape(2, -1).T).astype("i1")
    sc = Scene(a, mag, nu, cls, ra, dec, src, spin, mo)
    sc.ref = _reference(ra, dec, src)
    al, ac = _run(sc, _coder(sc.ref, steps), read=lambda: read_blob(r))
    unpack_odd_nans(r, al)
    unpack_odd_nans(r, ac)
    return al, ac
