"""CCD times predicted from the stored attitude, one crossing at a time.

Three modules hold what fixes the moment at which a star crosses a detector:
``attitude`` the spline of the spin axis, ``spin_phase`` the rotation about it and
the detector calibration, and ``field_angle`` the across-scan geometry. Their
parameters are read before the times. This module solves
for the crossing of AF5, evaluates the position model at guessed times of all
ten CCDs, and moves each guess by the remaining field angle.

What is left is the photon noise of each image and one along-scan displacement
per transit, shared by its CCDs. Transits without a usable attitude go through
the chain of ``times``.
"""

from __future__ import annotations

import io

import numpy as np

from .. import streams
from ..arithmetic import dot3, exp2, log2, sincos, solve
from ..decoder import brightness_class
from ..focal_plane import GATE_DELAY
from ..sky import EPOCH, YEAR
from ..streams import (
    pack_adaptive,
    pack_array,
    read_blob,
    unpack_adaptive,
    unpack_array,
)
from ..times import fit_clock, pack_lost, pack_times, unpack_lost, unpack_times
from . import field_angle, spin_phase
from .attitude import bspline
from .field_angle import PRIORITY, angle, apply_terms, axis
from .spin_phase import QK, QS, QT, SMOOTH, TABLES, longitude, undiff
from .times import SourceChain, coder_scale

RATE = 59955.65  # nominal scan rate, mas per second
NS = 1e9 / RATE
TURN = 1.296e9
ORDER = (5, 4, 6, 3, 7, 2, 8, 1, 9, 0)
QB = np.array([16.0, 16.0, 64.0, 64.0, 32.0])
FLOOR = 0.02


def across_angle(hd, i, v, t):
    """Across-scan field angle in mas, with aberration, without source motion."""
    return angle(hd.sp, hd.start, hd.vel, hd.s[i], t, v) * field_angle.MAS


def _sun(t):
    """Direction towards the barycentre times distance, in ecliptic order, to about 1e-3."""
    y = t / YEAR
    g = 2 * np.pi * (y + 357.529 / 360.0)
    s1, c1 = sincos(g)
    s2, c2 = 2 * s1 * c1, c1 * c1 - s1 * s1
    lam = 2 * np.pi * (y + 280.459 / 360.0) + 0.0334 * s1 + 0.00035 * s2
    r = 1.01 * (1.00014 - 0.01671 * c1 - 0.00014 * c2)
    sl, cl = sincos(lam)
    return r * cl, r * sl * 0.9174821, r * sl * 0.3977772


def _basis(hd, i, v, t):
    """Along-scan displacement of a source per unit of its five parameters."""
    z = axis(hd.sp, t, v)
    # Scan direction: the spin axis turned by a right angle around the star.
    p, q = hd.p[i], hd.q[i]
    zp, zq = dot3(z, p), dot3(z, q)
    r = np.sqrt(zp * zp + zq * zq)
    P, Q = zq / r, -zp / r
    dt = (t - EPOCH) / YEAR
    x, y, zz = _sun(t.astype("f8"))
    d = p * P[:, None] + q * Q[:, None]
    return np.stack((P, Q, P * dt, Q * dt, (d[:, 0] * x + d[:, 1] * y) + d[:, 2] * zz), axis=1)


class Keys:
    """Table keys of the exact samples, in the order in which a decoder asks for them.

    A predicted sample can fall into a table cell that no exact sample uses, and
    the other way round. The list of used keys then has to be stored.
    """

    def __init__(self, sets=None, r=None):
        self.sets = {} if sets is None else sets
        self.find, self.r, self.out = sets is not None, r, bytearray()

    def begin(self, name):
        self.name, self.n = name, 0

    def index(self, k):
        name = self.name, self.n
        self.n += 1
        u, inv = np.unique(k, return_inverse=True)
        if self.r is None and not self.find:
            self.sets[name] = u
            return inv.astype("i4")
        if self.r is None:
            known = self.sets[name]
            same = len(u) == len(known) and bool((u == known).all())
            self.out += b"\x00" if same else b"\x01" + pack_array(np.diff(known, prepend=np.int64(0)))
        else:
            known = u if self.r.read(1) == b"\x00" else np.cumsum(unpack_array(self.r, "i8"))
        # The nearest key usually differs only in its last, finest part.
        hi = np.clip(np.searchsorted(known, u), 0, len(known) - 1)
        lo = np.maximum(hi - 1, 0)
        near = np.where(np.abs(known[lo] - u) < np.abs(known[hi] - u), lo, hi)
        return near[inv].astype("i4")


class _Rows:
    """The part of ``attitude.Obs`` that the position model reads."""

    def __init__(self, start, s):
        self.t, self.cut, self.s = start, np.arange(len(start) + 1), s


def _near(blob, hd, ok):
    """Common part of the position model at AF5, without the per-passage tables."""
    r = io.BytesIO(blob)
    r.read(1)
    un = lambda dt: unpack_array(r, dt)
    un("i4")
    nominal, off = un("i8"), un("i8")
    cube = un("i4").reshape(3, 160).T / QT
    for _ in range(TABLES):
        un("i4")
    qk = undiff(un("i8"), ok) / QK
    for _ in range(3):
        un("i8")
    qs = np.stack([un("i4") for _ in range(2 * SMOOTH)], axis=1)
    return nominal, off, cube, qk, qs.reshape(-1, SMOOTH) / QS


def wrap(x):
    return x - np.rint(x / TURN) * TURN


def predict(blob, hd, ok, i, v, m, B, mu_cal, lead, shift, tid, gates, mag, nu, cls, keys):
    """Times of all CCDs for rows ``i`` in passages ``v``, and where the model holds."""
    nominal, off, cube, qk, qs = _near(blob, hd, ok)
    n = len(i)
    fr = ((tid >> 12) & 15).astype("i8")
    side = v * 2 + (fr >> 3)
    c5 = fr * 10 + 5
    eta = (nominal[c5] + off[side]).astype("f8") + cube[c5, 0]
    start = hd.start[v]
    T0 = (start - 60 * 10**9).astype("i8")
    n4, m4 = (nu - 1.45) * 4.0, (mag - 14.5) * 0.5
    last = ok[v + 1] - 4
    move, extra = np.zeros(n), np.zeros(n)

    def model(t):
        return wrap(eta - longitude(hd.sp, hd.s[i], t, v))

    # The model position grows by RATE per second: start from one minute before the passage.
    x = model(T0)
    t = T0 + np.rint(np.where(x > 0, TURN - x, -x) * NS).astype("i8")
    for it in range(5):
        if it > 1:
            z = across_angle(hd, i, v, t)
            zz = z / 3.6e6 * 3.0
            T5 = (t - start).astype("f8") * 1e-9 / 120.0 - 1.0
            cols = []
            for a in range(4):
                for b in range(4 - a):
                    f = np.ones(n)
                    for _ in range(a):
                        f = f * T5
                    for _ in range(b):
                        f = f * zz
                    cols.append(f)
            cols += [n4, n4 * n4, m4, m4 * m4]
            extra = cols[0] * qs[side, 0]
            for j in range(1, SMOOTH):
                extra = extra + cols[j] * qs[side, j]
            y = np.maximum((t - start).astype("f8") * 1e-9 + spin_phase.LEAD, 0.0) / spin_phase.KNOT
            k = np.floor(y)
            b = bspline(y - k)
            k = np.clip(ok[v] + k.astype("i8"), ok[v], last)
            extra = extra + (b[0] * qk[k] + b[1] * qk[k + 1] + b[2] * qk[k + 2] + b[3] * qk[k + 3])
        if it == 2:
            move = apply_terms(_basis(hd, i, v, t), B, np.arange(n))
        t = t - np.rint((model(t) + extra - move) * NS).astype("i8")
    # All CCDs from the nominal geometry and the local scan rate.
    H0, H1 = (longitude(hd.sp, hd.s[i], t + d, v) for d in (-15 * 10**9, 15 * 10**9))
    slope = -30e9 / wrap(H1 - H0)
    cell = fr[:, None] * 10 + np.arange(10)
    step = (nominal[cell] + cube[cell, 0]) - (nominal[c5] + cube[c5, 0])[:, None]
    guess = t[:, None] - np.rint(step * slope[:, None]).astype("i8") + shift
    guess[:, 0] = t + lead[fr]
    # Across-scan pixel coordinate: a parabola through three CCDs.
    x = [across_angle(hd, i, v, guess[:, c]) / 176.8 for c in (1, 5, 9)]
    span = (guess[:, 9] - guess[:, 1]).astype("f8")
    u = (guess - guess[:, 1:2]) / span[:, None]
    xc = x[0][:, None] + u * (
        (4 * x[1] - 3 * x[0] - x[2])[:, None] + u * (2 * x[0] + 2 * x[2] - 4 * x[1])[:, None]
    )
    mu = np.rint(mu_cal[cell, 0] + (1.0 + mu_cal[cell, 1]) * xc)
    mu = np.clip(mu, 0, 1999)
    a = {
        2: tid,
        6: guess,
        8: np.where(m, 0.0, np.nan),
        9: (across_angle(hd, i, v, guess[:, 5]) / 3.6e6).astype("f4"),
        32: gates,
        33: np.full((n, 10), 600.0),
        34: (x[2] - x[0]) / (span * 1e-9),
        35: np.full((n, 10), 0.5),
        36: mu,
    }
    kept = {"sp": hd.sp, "ob": _Rows(hd.start, hd.s[i]), "bad": hd.bad, "v": v, "ok": ok, "keys": keys}
    al, _ = spin_phase.decode(io.BytesIO(blob), kept, a, mag, nu, cls)
    d = np.where(np.isfinite(al), (al - move[:, None]) * slope[:, None], 0.0)
    return guess - np.rint(np.clip(d, -1e15, 1e15)).astype("i8"), xc, slope


def _sources(X, y, wt, k, ns, prior):
    """Robust along-scan fit per source and its scatter. Encoder only."""
    B, ex = prior.copy(), np.full(ns, 0.05)
    use = wt > 1e-3
    ph = 1.0 / np.maximum(wt, 1e-9)
    cnt = np.maximum(np.bincount(k, use, ns), 1.0)
    pull = np.array([4.0, 4.0, 400.0, 400.0, 400.0])
    for _ in range(12):
        r = y - apply_terms(X, B, k)
        var = ph + (ex * ex)[k]
        wr = use / (var * (1.0 + r * r / (9.0 * var)))
        N = np.zeros((ns, 5, 5))
        g = np.zeros((ns, 5))
        for a in range(5):
            g[:, a] = np.bincount(k, wr * X[:, a] * r, ns) - pull[a] * (B[:, a] - prior[:, a])
            for b in range(a + 1):
                N[:, a, b] = N[:, b, a] = np.bincount(k, wr * X[:, a] * X[:, b], ns)
            N[:, a, a] += pull[a]
        B = B + solve(N, g)
        r = y - apply_terms(X, B, k)
        ex = np.sqrt(np.maximum(np.bincount(k, use * (np.minimum(r * r, 9.0 * var) - ph), ns) / cnt, 1e-4))
    return B, ex


def _residuals(d, sig, ex, m, count, r=None):
    """Code or decode the photon noise ``d`` in ns, CCD by CCD, given one shift per transit."""
    n = len(m)
    enc = r is None
    out = bytearray()
    if not enc:
        d = np.zeros((n, 10), "i8")
    var = sig * sig
    sw, sy = 1.0 / (ex * ex), np.zeros(n)
    seen = np.zeros(n)
    size = np.minimum(count, 15)
    for h, c in enumerate(ORDER):
        i = np.flatnonzero(m[:, c])
        mean = np.rint(sy[i] / sw[i] * NS).astype("i8")
        s = np.sqrt(var[i, c] + 1.0 / sw[i])
        lev = np.clip(np.floor(log2(seen[i] / (h + 1) + 0.02) * 2) + 12, 0, 20)
        ctx = np.full(len(i), c), np.clip(np.floor(log2(s) * 2), -10, 6) + 10, lev, size[i]
        scale = coder_scale(s)
        if enc:
            e = d[i, c] - mean
            out += pack_adaptive(e, scale, *ctx)
        else:
            e = unpack_adaptive(r, scale, *ctx)
            d[i, c] = mean + e
        z = e / (NS * s)
        wt = 1.0 / (var[i, c] * (1.0 + (z / 4.0) ** 2))
        sw[i] += wt
        sy[i] += wt * (d[i, c] / NS)
        seen += 0.7
        seen[i] += np.minimum(np.abs(z), 8.0) - 0.7
    return bytes(out), d, np.rint(sy / sw * NS).astype("i8")


class Input:
    """Everything known on both sides before the times, for the rows that ``shared`` keeps."""

    def __init__(self, keep, m, tid, gates, f, row, ra, dec, src, mag, nu, cls, rough, qb):
        valid = m.any(1)
        k = np.full(len(m), -1, "i8")
        k[valid] = np.unique(src[valid], return_inverse=True)[1]
        self.k, self.m = k[keep], m[keep]
        self.tid, self.gates, self.f, self.row = tid[keep], gates[keep], f[keep], row[keep]
        self.ra, self.dec, self.src = ra[keep], dec[keep], src[keep]
        self.mag = np.nan_to_num(mag[keep].astype("f8"), nan=18.0)
        self.nu = np.nan_to_num(nu[keep].astype("f8"), nan=1.45)
        self.cls, self.rough, self.qb, self.keep = cls[keep], rough, qb, keep

    def shift(self, i):
        s = GATE_DELAY[self.gates[i]].copy()
        s[:, 0] = 0
        return s

    def sigma(self, i):
        x = np.nan_to_num(self.rough[i].astype("f8"), nan=1000.0)
        return np.sqrt(x * x + FLOOR * FLOOR)

    def without_attitude(self, j):
        """Arguments of the coder for rows ``j`` of passages without a spline."""
        rough = self.rough[j]
        chain = SourceChain(brightness_class(rough), rough, self.src[j])
        return self.gates[j], self.f[j], self.row[j], self.ra[j], self.dec[j], chain


def _lattice(guess, t0, gates, m, v, coef, y=None, r=None):
    """Failed images: their times sit on a tenth-pixel lattice of the detector clock."""
    i, c = np.nonzero(~m)
    if not len(i):
        return b"" if r is None else (i, c, np.zeros(0, "i8"))
    args = guess[i, c], t0[i], gates[i, c], coef[v[i]]
    if r is None:
        return pack_lost(*args, y[i, c])
    return i, c, unpack_lost(r, *args)


def pack(t, v, hd, blob, knots, keys, inp, al, x, mu):
    """``al``, ``x`` and ``mu`` guide the encoder's fits; ``t`` is all it stores."""
    t, v = t[inp.keep], v[inp.keep]
    nv = len(hd.start)
    ref = PRIORITY[np.argmax(inp.m[:, PRIORITY], axis=1)]
    tr = t[np.arange(len(t)), ref]
    i, j = np.flatnonzero(v >= 0), np.flatnonzero(v < 0)
    out = bytearray()
    if len(i):
        k, vi, m = inp.k[i], v[i], inp.m[i]
        ns = len(inp.qb)
        out += pack_array((knots - _knots(hd)).astype("i4"))
        ok = np.r_[0, np.cumsum(knots)]
        # Across-scan pixel of the windows against the spline.
        cell = (((inp.tid[i] >> 12) & 15)[:, None] * 10 + np.arange(10))[m]
        xm, dm = x[inp.keep][i][m], (mu[inp.keep][i].astype("f8") - x[inp.keep][i])[m]
        n0 = np.maximum(np.bincount(cell, minlength=160), 1)
        mx, md = np.bincount(cell, xm, 160) / n0, np.bincount(cell, dm, 160) / n0
        u = xm - mx[cell]
        b1 = np.bincount(cell, u * (dm - md[cell]), 160) / np.maximum(np.bincount(cell, u * u, 160), 1.0)
        cal = np.stack((md - b1 * mx, b1), axis=1).astype("<f4")
        # Source motion: the across-scan solution of zeta plus a correction.
        sig = inp.sigma(i)
        wt = np.where(m, 1.0 / (sig * sig), 0.0)
        wt[:, 0] = 0
        W = wt.sum(1)
        y = (wt * np.where(m, np.nan_to_num(al[inp.keep][i]), 0.0)).sum(1) / np.maximum(W, 1e-9)
        X = _basis(hd, inp.keep[i], vi, tr[i])
        base = np.zeros((ns, 5))
        base[:, 2:] = inp.qb / field_angle.QB
        B, ex = _sources(X, y, W, k, ns, base)
        dq = np.rint(np.clip((B - base) * QB, -1e6, 1e6)).astype("i4")
        qe = np.clip(np.rint(4.0 * log2(ex)), -28, 40).astype("i4")
        # The sky mapper has no nominal place in the position model.
        fr, lead = (inp.tid[i] >> 12) & 15, np.zeros(16, "i8")
        for a in np.unique(fr[m[:, 0]]):
            q = m[:, 0] & (fr == a) & m[:, 5]
            lead[a] = np.median((t[i, 0] - t[i, 5] + inp.shift(i)[:, 5])[q]) if q.any() else 0
        out += cal.tobytes() + lead.astype("<i8").tobytes() + pack_array(dq.T.copy()) + pack_array(qe)
        args = _args(hd, inp, i, vi, ok, base + dq / QB, cal, lead)
        find = Keys(keys.sets)
        guess, _, _ = predict(blob, *args, find)
        out += find.out
        d = t[i] - guess
        b, _, common = _residuals(d, sig, exp2(qe / 4.0)[k], m, np.bincount(k, minlength=ns)[k])
        out += b
        guess = guess + common[:, None]
        t0 = hd.start[vi]
        ii, jj = np.nonzero(~m)
        coef = fit_clock(t[i][ii, jj], t0[ii], inp.gates[i][ii, jj], vi[ii])
        coef = np.concatenate((coef, np.zeros((nv - len(coef), 2))))
        b = streams.blob(coef.astype("<f8").tobytes()) + _lattice(
            guess, t0, inp.gates[i], m, vi, coef, y=t[i]
        )
        out += b
    if len(j):
        out += pack_times(t[j], *inp.without_attitude(j))
    return bytes(out)


def _knots(hd):
    """Expected number of spin knots of every passage."""
    n = np.floor((hd.stop - hd.start).astype("f8") * 1e-9 + spin_phase.LEAD) / spin_phase.KNOT
    return np.floor(n).astype("i8") + 4


def _args(hd, inp, i, vi, ok, B, cal, lead):
    return (
        hd,
        ok,
        inp.keep[i],
        vi,
        inp.m[i],
        B[inp.k[i]],
        cal.astype("f8"),
        lead,
        inp.shift(i),
        inp.tid[i],
        inp.gates[i],
        inp.mag[i],
        inp.nu[i],
        inp.cls[i],
    )


def unpack(r, v, hd, blob, inp):
    """Exact times of the kept rows."""
    v, n = v[inp.keep], len(inp.keep)
    i, j = np.flatnonzero(v >= 0), np.flatnonzero(v < 0)
    t = np.zeros((n, 10), "i8")
    if len(i):
        k, vi, m = inp.k[i], v[i], inp.m[i]
        ns = len(inp.qb)
        knots = unpack_array(r, "i4") + _knots(hd)
        cal = np.frombuffer(r.read(1280), "<f4").reshape(160, 2)
        lead = np.frombuffer(r.read(128), "<i8")
        dq = unpack_array(r, "i4").reshape(5, ns).T
        qe = unpack_array(r, "i4")
        base = np.zeros((ns, 5))
        base[:, 2:] = inp.qb / field_angle.QB
        args = _args(hd, inp, i, vi, np.r_[0, np.cumsum(knots)], base + dq / QB, cal, lead)
        guess, _, _ = predict(blob, *args, Keys(r=r))
        _, d, common = _residuals(
            None, inp.sigma(i), exp2(qe / 4.0)[k], m, np.bincount(k, minlength=ns)[k], r=r
        )
        part = guess + d
        coef = np.frombuffer(read_blob(r), "<f8").reshape(-1, 2)
        ii, jj, y = _lattice(guess + common[:, None], hd.start[vi], inp.gates[i], m, vi, coef, r=r)
        part[ii, jj] = y
        t[i] = part
    if len(j):
        t[j] = unpack_times(r, *inp.without_attitude(j))
    return t
