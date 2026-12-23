"""Attitude spline model for the scan position angle.

``scan_pos_angle`` is the position angle of Gaia's scan direction at the
reference position of the source. It carries no measurement noise. The spin
axis behind it is a cubic quaternion spline with uniform knots every 30 s, and
the angle reproduces from that spline to about one unit in the last place of a
float64. We therefore store the spline of every field-of-view passage and code
the rounding differences.

Write the quaternion as two complex cubic splines ``A = sum a_n B_n`` and
``C = sum c_n B_n``. The spin axis is then
``(|A|^2 - |C|^2) z0 + 2 Re(conj(A) C) e1 + 2 Im(conj(A) C) e2`` in a local
frame. Control points use ``a_n = exp(-i n w) (1 + e_n)`` and
``c_n = a_n x_n``, where ``w`` is half the nominal rotation in one knot step.

The packet stores quantized control points, so a decoder never repeats the fit.
The evaluation, shared by both sides, uses fixed-order IEEE operations and the
Rust fdlibm kernels only. The fit follows the same rule, without NumPy complex
products, which may be fused, so that packets match between platforms as well.
"""

from __future__ import annotations

import numpy as np

from novasaur import _novasaur_rs as _rs

from ..arithmetic import DEG2RAD, RAD2DEG, atan2, dot3, log2, sincos
from ..scan_angles import pack_angles, unpack_angles
from ..sky import tangent_axes
from ..streams import (
    pack_adaptive,
    pack_array,
    read_u32,
    u32,
    unpack_adaptive,
    unpack_array,
)
from ..tasks import get_threads, thread_pool

STEP = 30 * 10**9
GAP = 30 * 10**9
HALF = 59.95565 / 3600.0 * 0.017453292519943295 * 30.0 / 2.0
QX = (2.0**49, 2.0**54)
QE = 2.0**41
SIG = 2.0e-16
# Largest accepted angle between a control point and the axis of its passage, in radians.
TILT = 0.05


def bspline(u):
    v = 1.0 - u
    return (
        v * v * v / 6.0,
        ((3.0 * u - 6.0) * u * u + 4.0) / 6.0,
        ((3.0 * v - 6.0) * v * v + 4.0) / 6.0,
        u * u * u / 6.0,
    )


def dbspline(u):
    v = 1.0 - u
    return (-v * v / 2.0, (3.0 * u - 4.0) * u / 2.0, (4.0 - 3.0 * v) * v / 2.0, u * u / 2.0)


def _unit(a):
    return a / np.sqrt(dot3(a, a))[:, None]


class Obs:
    """Valid CCD samples in time order, split into passages."""

    def __init__(self, t, ra, dec, m):
        self.i, self.c = np.nonzero(m)
        tm = t[self.i, self.c]
        self.order = np.argsort(tm, kind="stable")
        self.i, self.c = self.i[self.order], self.c[self.order]
        self.t = tm[self.order]
        self.cut = np.r_[0, np.flatnonzero(np.diff(self.t) > GAP) + 1, len(self.t)]
        self.p, self.q = tangent_axes(ra, dec)
        self.s = np.cross(self.p, self.q)


class Spline:
    """Quantized control points of all passages, evaluated at any time inside them."""

    def __init__(self, t_lo, t_hi, phase, z0q, first):
        self.t_lo, self.t_hi, self.phase = t_lo, t_hi, phase
        self.k0 = (t_lo - phase) // STEP
        self.n = (t_hi - phase) // STEP - self.k0 + 4
        self.off = np.r_[0, np.cumsum(self.n)]
        self.z0q = z0q
        z0 = _unit(z0q.astype("f8"))
        e1 = _unit(first - z0 * dot3(first, z0)[:, None])
        self.frame = z0, e1, np.cross(z0, e1)
        n = np.arange(self.off[-1]) - np.repeat(self.off[:-1], self.n)
        sn, cs = sincos(n * HALF)
        self.wr, self.wi = cs, -sn

    def set(self, x_re, x_im, e_re, e_im):
        x, y = x_re / QX[0], x_im / QX[1]
        e, f = 1.0 + e_re / QE, e_im / QE
        self.ar = self.wr * e - self.wi * f
        self.ai = self.wr * f + self.wi * e
        self.cr = self.ar * x - self.ai * y
        self.ci = self.ar * y + self.ai * x

    def axis(self, t, v):
        """Unnormalized spin axis at time ``t`` (ns) in passage ``v``."""
        d = t - (self.k0[v] * STEP + self.phase[v])
        # Allow a small extrapolation, for example to the sky mapper.
        j = np.clip(d // STEP, 0, self.n[v] - 4)
        b = bspline((d - j * STEP).astype("f8") / STEP)
        k = self.off[v] + j
        s = [
            b[0] * a[k] + b[1] * a[k + 1] + b[2] * a[k + 2] + b[3] * a[k + 3]
            for a in (self.ar, self.ai, self.cr, self.ci)
        ]
        ar, ai, cr, ci = s
        u0 = (ar * ar + ai * ai) - (cr * cr + ci * ci)
        u1 = 2.0 * (ar * cr + ai * ci)
        u2 = 2.0 * (ar * ci - ai * cr)
        z0, e1, e2 = self.frame
        return (z0[v] * u0[:, None] + e1[v] * u1[:, None]) + e2[v] * u2[:, None]


def _angle(z, s, p, q):
    a = np.cross(z, s)
    return atan2(dot3(a, p), dot3(a, q))


def _radians(y):
    """Radian word whose product with 180/pi is exactly ``y``, and where none exists.

    The catalogue converted the angles from radians, so they occupy a coarser
    lattice than their own float64 spacing suggests.
    """
    r = y * DEG2RAD
    out, miss = r.copy(), np.ones(len(y), "?")
    for k in (0, -1, 1, -2, 2):
        c = (r.view("i8") + k).view("f8")
        hit = miss & (c * RAD2DEG == y)
        out[hit] = c[hit]
        miss &= ~hit
    return out, miss


def _fit(t, s, p, q, ang, phase0, cap=250, passes=7, wide=1.0):
    """Gauss-Newton fit of one passage. Encoder only."""
    n = len(t)
    st = max(1, int(n / (cap * max(1.0, (t[-1] - t[0]) / STEP))))
    ix = np.unique(np.r_[np.arange(0, n, st), n - 1])
    if len(ix) < 6:
        return None  # Fewer samples than the priors leave free. The fallback takes the passage.
    t, s0, th = t[ix], s[0], ang[ix] * DEG2RAD
    sa, ca = sincos(th)
    W = p[ix] * sa[:, None] + q[ix] * ca[:, None]
    zq = np.rint(_unit(np.cross(s[ix], W).sum(0)[None])[0] * 2.0**30).astype("i8")
    z0 = _unit(zq[None].astype("f8"))[0]
    e1 = s0 - z0 * dot3(s0[None], z0[None])[0]
    e1 = _unit(e1[None])[0]
    e2 = np.cross(z0, e1)
    A0, gr, gi = dot3(W, z0[None]), dot3(W, e1[None]), -dot3(W, e2[None])
    ph, nk = float(phase0), -1
    for it in range(passes):
        pi = int(round(ph))
        k0 = (int(t[0]) - pi) // STEP
        d = t - (k0 * STEP + pi)
        j = d // STEP
        if int(j[-1]) + 4 != nk:
            nk = int(j[-1]) + 4
            # Rows: real and imaginary part of e, then of x.
            P = np.zeros((4, nk))
            sn, cs = sincos(np.arange(nk) * HALF)
        u = (d - j * STEP) / STEP
        B, dB = bspline(u), dbspline(u)
        er, ei, xr, xi = P
        ar, ai = cs * (1.0 + er) + sn * ei, cs * ei - sn * (1.0 + er)
        cr, ci = ar * xr - ai * xi, ar * xi + ai * xr
        Ar, Ai, Cr, Ci = (sum(B[h] * a[j + h] for h in range(4)) for a in (ar, ai, cr, ci))
        # conj(A) C and the residual of the measured direction.
        hr, hi = Ar * Cr + Ai * Ci, Ar * Ci - Ai * Cr
        r = -(A0 * ((Ar * Ar + Ai * Ai) - (Cr * Cr + Ci * Ci)) + 2.0 * (hr * gr - hi * gi))
        # Conjugates of 2 (A0 A + C g) and 2 (A conj(g) - A0 C).
        gar, gai = 2.0 * (A0 * Ar + (Cr * gr - Ci * gi)), -2.0 * (A0 * Ai + (Cr * gi + Ci * gr))
        gcr, gci = 2.0 * ((Ar * gr + Ai * gi) - A0 * Cr), -2.0 * ((Ai * gr - Ar * gi) - A0 * Ci)
        M = np.zeros((4 * nk + 1, len(t)))
        rows = np.arange(len(t))
        slope = np.zeros(len(t))
        for h in range(4):
            jj = j + h
            # ga + gc x, then times the nominal rotation.
            qr = gar + (gcr * xr[jj] - gci * xi[jj])
            qi = gai + (gcr * xi[jj] + gci * xr[jj])
            M[jj, rows] = (qr * cs[jj] + qi * sn[jj]) * B[h]
            M[nk + jj, rows] = -(qi * cs[jj] - qr * sn[jj]) * B[h]
            M[2 * nk + jj, rows] = (gcr * ar[jj] - gci * ai[jj]) * B[h]
            M[3 * nk + jj, rows] = -(gcr * ai[jj] + gci * ar[jj]) * B[h]
            slope += dB[h] * (((gar * ar[jj] - gai * ai[jj]) + gcr * cr[jj]) - gci * ci[jj])
        # Knot phase in units of 30 ms.
        M[-1] = -1e-3 * slope
        if it >= passes - 2:
            # The last passes keep the integer phase that the packet stores.
            ph = float(pi)
            M[-1] = 0.0
        D = np.zeros((nk - 3, nk))
        for h in range(nk - 3):
            D[h, h : h + 4] = -1, 3, -3, 1
        R = np.zeros((2 * nk + 2 * (nk - 3) + 1, 4 * nk + 1))
        R[:nk, :nk] = np.eye(nk) * SIG / 3e-7
        R[nk : 2 * nk, nk : 2 * nk] = np.eye(nk) * SIG / 2e-6
        R[2 * nk : 3 * nk - 3, 2 * nk : 3 * nk] = D * SIG / 2e-7
        R[3 * nk - 3 : 4 * nk - 6, 3 * nk : 4 * nk] = D * SIG / 2e-7
        R[-1, -1] = SIG / wide
        now = np.r_[P.ravel(), (ph - phase0) / (1e-3 * STEP)]
        soft = 6 * SIG + (1e-9, 1e-12, 1e-14, 0.0)[min(it, 3)]
        wt = 1.0 / np.sqrt(1.0 + (r / soft) * (r / soft))
        pull = np.zeros(len(R))
        for h in range(4 * nk + 1):
            pull -= R[:, h] * now[h]
        # One column of the least-squares system per row, as the solver expects.
        dx = _rs.det_qr(np.concatenate((M * wt, R.T), axis=1), np.r_[r * wt, pull])
        if not np.isfinite(dx).all():
            return None
        if it >= passes - 2:
            dx[-1] = 0.0
        P = P + dx[:-1].reshape(4, nk)
        ph += float(np.clip(dx[-1] * 1e-3 * STEP, -2e7 * wide, 2e7 * wide))
    return int(round(ph)), zq, P, float(np.median(np.abs(r)))


def _phase_guess(t):
    """Knot phase modulo 30 s. The knot clock gains about 1.4e-8 on TCB."""
    y = t * 1e-15 - 241.505
    return ((25.0717971 + 0.0139514624 * y - 3.03884836e-06 * y * y) * 1e9).astype("i8")


def _diff(x, off, order):
    """Differences of the given order inside each passage, as int64."""
    x = x.copy()
    first = np.zeros(len(x), "?")
    first[off[:-1]] = True
    for _ in range(order):
        d = np.diff(x, prepend=np.int64(0))
        d[first] = x[first]
        x = d
    return x


def _undiff(x, off, order):
    n = np.diff(off)
    for _ in range(order):
        c = np.cumsum(x)
        base = np.r_[np.int64(0), c[off[1:-1] - 1]]
        x = c - np.repeat(base, n)
    return x


def _interp(x, xp, fp):
    """Linear interpolation, constant outside. ``np.interp`` may fuse its product and sum."""
    k = np.clip(np.searchsorted(xp, x, side="right") - 1, 0, max(len(xp) - 2, 0))
    n = np.minimum(k + 1, len(xp) - 1)
    f = np.clip((x - xp[k]) / np.maximum(xp[n] - xp[k], 1.0), 0.0, 1.0)
    return fp[k] + f * (fp[n] - fp[k])


def _solve(ob, y):
    """Fit all passages. Returns the stored integers and a passage status."""
    lo, hi = ob.cut[:-1], ob.cut[1:]
    guess = _phase_guess(ob.t[lo])
    big = np.argsort(lo - hi, kind="stable")
    fits = [None] * len(lo)

    def run(v, g):
        sl = slice(lo[v], hi[v])
        i = ob.i[sl]
        fits[v] = _fit(ob.t[sl], ob.s[i], ob.p[i], ob.q[i], y[sl], g)

    dense = [v for v in big if hi[v] - lo[v] >= 3000]
    rest = [v for v in big if hi[v] - lo[v] < 3000]

    def each(vs, gs):
        n = get_threads()
        if n == 1:
            for v, g in zip(vs, gs):
                run(v, g)
        else:
            with thread_pool(n if n > 1 else 4) as ex:
                list(ex.map(run, vs, gs))

    each(dense, guess[dense] if dense else [])
    good = lambda v: fits[v] is not None and fits[v][3] < 30 * SIG
    # The knot clock was reset between some mission periods. Search the whole
    # 30 s for one passage of each such period and hand its phase to the rest.
    left = [v for v in dense if not good(v)]
    for _ in range(12):
        if not left:
            break
        v = left[0]
        sl = slice(lo[v], hi[v])
        i = ob.i[sl]
        best = None
        for shift in range(0, 30, 2):
            f = _fit(
                ob.t[sl],
                ob.s[i],
                ob.p[i],
                ob.q[i],
                y[sl],
                guess[v] + shift * 10**9,
                cap=100,
                passes=10,
                wide=50.0,
            )
            if f is not None and (best is None or f[3] < best[3]):
                best = f
        if best is None or best[3] > 30 * SIG:
            left = left[1:]
            continue
        near = np.abs(ob.t[lo] - ob.t[lo[v]]) < 20 * 86400 * 10**9
        near &= np.array([f is None or f[3] >= 30 * SIG for f in fits])
        guess[near] += best[0] - guess[v]
        again = [u for u in left if near[u]]
        each(again, guess[again])
        left = [u for u in left if u != v and not good(u)]
    ok = [v for v in dense if good(v)]
    if ok:
        tv = ob.t[lo[ok]].astype("f8")
        dv = np.array([fits[v][0] - guess[v] for v in ok], "f8")
        o = np.argsort(tv)
        # A running median rejects isolated bad phases.
        pad = np.pad(dv[o], 2, mode="edge")
        med = np.median(np.stack([pad[k : k + len(o)] for k in range(5)]), axis=0)
        guess = guess + np.rint(_interp(ob.t[lo].astype("f8"), tv[o], med)).astype("i8")
    each(rest, guess[rest] if rest else [])
    return fits, guess


def pack(t, ra, dec, m, ang, keep=None):
    """Encode the spline and the angles. ``keep`` receives the spline for the other coders."""
    ob = Obs(t, ra, dec, m)
    y = ang[ob.i, ob.c]
    lo, hi = ob.cut[:-1], ob.cut[1:]
    fits, guess = _solve(ob, y)
    nv = len(lo)
    use = np.array([f is not None for f in fits])
    phase = np.where(use, [f[0] if f else 0 for f in fits], guess).astype("i8")
    zq = np.stack([f[1] if f else np.array([0, 0, 1 << 30]) for f in fits]).astype("i8")
    sp = Spline(ob.t[lo], ob.t[hi - 1], phase, zq, ob.s[ob.i[lo]])
    P = [np.zeros(sp.off[-1], "i8") for _ in range(4)]
    for v, f in enumerate(fits):
        if f is None or f[2].shape[1] != sp.n[v]:
            use[v] = False
            continue
        a = slice(sp.off[v], sp.off[v + 1])
        for arr, val in zip(P, (f[2][2] * QX[0], f[2][3] * QX[1], f[2][0] * QE, f[2][1] * QE)):
            arr[a] = np.rint(np.clip(val, -(2.0**62), 2.0**62)).astype("i8")
    sp.set(*P)
    vis = np.repeat(np.arange(nv), hi - lo)
    pred = _angle(sp.axis(ob.t, vis), ob.s[ob.i], ob.p[ob.i], ob.q[ob.i])
    coarse, deg = _lattice(pred)
    rad, miss = _radians(y)
    miss &= coarse
    d = np.where(coarse, rad.view("i8") - pred.view("i8"), y.view("i8") - deg.view("i8"))
    # Passages that the spline does not describe are interpolated in time instead.
    size = np.bincount(vis, log2(1.0 + np.abs(d.astype("f8"))), nv) / np.maximum(hi - lo, 1)
    # A handful of samples can fit an axis that no spacecraft had, up to 0.4 rad off, and the
    # crossing times then diverge. Real passages stay below 0.004 rad.
    flat = sp.cr * sp.cr + sp.ci * sp.ci <= TILT * TILT * (sp.ar * sp.ar + sp.ai * sp.ai)
    bad = ~use | (size > 14) | ~np.logical_and.reduceat(flat, sp.off[:-1])
    # The time coder needs the spline before any time, so the ends of the passages go first.
    out = bytearray(u32(nv)) + pack_array(np.diff(ob.t[lo], prepend=np.int64(0)))
    out += pack_array(ob.t[hi - 1] - ob.t[lo]) + pack_array(ob.i[lo].astype("i4"))
    out += pack_array((phase - _phase_guess(ob.t[lo])).astype("i8"))
    out += pack_array(zq.ravel()) + np.packbits(bad).tobytes()
    for arr, od in zip(P, (2, 2, 0, 0)):
        arr[np.repeat(bad, sp.n)] = 0
        out += pack_array(_diff(arr, sp.off, od))
    if keep is not None:
        # The decoder sees zeros where a passage was rejected.
        sp.set(*P)
        keep.update(sp=sp, ob=ob, bad=bad)
    head, out = bytes(out), bytearray()
    keep_obs = ~bad[vis]
    key = _band(pred)
    out += pack_adaptive(d[keep_obs], 128, *_contexts(ob, vis, key, keep_obs))
    miss = np.flatnonzero(miss)
    out += pack_array(miss.astype("i8")) + pack_array(y[miss].view("i8"))
    if bad.any():
        sub = np.zeros_like(m)
        sub[ob.i[~keep_obs], ob.c[~keep_obs]] = True
        out += pack_angles(t, ra, dec, sub, ang)
    # Values outside the mask are canonical NaN in both coders.
    return head, bytes(out)


def _lattice(pred):
    """Predictions in degrees, and where the radian lattice is the coarser one."""
    deg = pred * RAD2DEG
    return np.spacing(np.abs(pred)) * RAD2DEG > np.spacing(np.abs(deg)), deg


def _band(pred):
    """Size of the coding step relative to one radian, in half octaves."""
    coarse, deg = _lattice(pred)
    e = np.where(coarse, 2 * np.frexp(np.abs(pred))[1], 2 * np.frexp(np.abs(deg))[1] - 12)
    return np.clip(e + coarse, -24, 5)


def _contexts(ob, vis, key, use):
    """Size class, detector and fit freedom of every coded sample."""
    k = key[use] + 24
    size = np.frexp(np.diff(ob.cut).astype("f8"))[1][vis[use]]
    return k, k * 10 + ob.c[use], k * 24 + np.clip(size, 0, 23)


class Head:
    """Everything the packet holds about the attitude before the first time."""

    def __init__(self, sp, bad, ra, dec):
        self.sp, self.bad, self.start, self.stop = sp, bad, sp.t_lo, sp.t_hi
        self.p, self.q = tangent_axes(ra, dec)
        self.s = np.cross(self.p, self.q)


def unpack_head(r, ra, dec):
    nv = read_u32(r)
    start = np.cumsum(unpack_array(r, "i8"))
    stop = start + unpack_array(r, "i8")
    p, q = tangent_axes(ra, dec)
    first = np.cross(p, q)[unpack_array(r, "i4")]
    phase = unpack_array(r, "i8") + _phase_guess(start)
    zq = unpack_array(r, "i8").reshape(-1, 3)
    bad = np.unpackbits(np.frombuffer(r.read((nv + 7) // 8), "u1"), count=nv).astype(bool)
    sp = Spline(start, stop, phase, zq, first)
    sp.set(*(_undiff(unpack_array(r, "i8"), sp.off, od) for od in (2, 2, 0, 0)))
    return Head(sp, bad, ra, dec)


def unpack(r, hd, t, ra, dec, m, keep=None):
    ob = Obs(t, ra, dec, m)
    lo, hi = ob.cut[:-1], ob.cut[1:]
    sp, bad, nv = hd.sp, hd.bad, len(hd.bad)
    if nv != len(lo) or not np.array_equal(ob.t[lo], hd.start):
        raise ValueError("Attitude passages do not match the packet")
    vis = np.repeat(np.arange(nv), hi - lo)
    pred = _angle(sp.axis(ob.t, vis), ob.s[ob.i], ob.p[ob.i], ob.q[ob.i])
    if keep is not None:
        keep.update(sp=sp, ob=ob, bad=bad)
    good = ~bad[vis]
    key = _band(pred)
    d = np.zeros(len(pred), "i8")
    d[good] = unpack_adaptive(r, 128, *_contexts(ob, vis, key, good))
    coarse, deg = _lattice(pred)
    y = np.where(coarse, (pred.view("i8") + d).view("f8") * RAD2DEG, (deg.view("i8") + d).view("f8"))
    miss = unpack_array(r, "i8")
    y[miss] = unpack_array(r, "i8").view("f8")
    out = np.full(m.shape, np.nan)
    if bad.any():
        sub = np.zeros_like(m)
        sub[ob.i[~good], ob.c[~good]] = True
        out = unpack_angles(r, t, ra, dec, sub)
    out[ob.i[good], ob.c[good]] = y[good]
    return out
