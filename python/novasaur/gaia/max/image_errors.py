"""Image location errors, coded after the clock and the scan geometry.

``ipd_error_al`` follows from magnitude, detector, exposure, colour and from
where the image falls on the pixels. That last part needs the CCD times, so the
missing-value mask and a rough magnitude law go first, the times use that law as
their noise scale, and the exact words come after the geometry. Online networks
(``residual_net.rs``) learn the remaining dependence while they code. They also see the
quality flags, which the layout stream restores before anything else.

Sky mapper samples span two pixel periods. The count of pixel periods is known up to
one parity per passage, which is stored.
"""

from __future__ import annotations

import io

import numpy as np

from novasaur import _novasaur_rs as _rs

from .. import pages
from ..arithmetic import exp2, group_sum, least_squares, log2, pow10, predict, sincos
from ..files import MEASUREMENTS
from ..focal_plane import PIXEL_TIME, UNFITTED
from ..pages import dictionary_indices
from ..standard.errors import expected_kind
from ..streams import (
    blob,
    pack_array,
    pack_array_tight,
    pack_bools,
    pack_bytes,
    read_blob,
    unpack_array,
    unpack_bools,
    unpack_bytes,
)
from .error_grid import AC, AL, read_escapes, snap

NAN = np.uint32(0x7FC00000)
UNIT = 0.05
# Networks per detector group, learning rate and its decay per value, layer widths.
NETS = 1
RATE = 0.0006, 7e-7
HIDDEN = 128, 48
# Middle and half length of the time axis in ns of TCB. Fixed, so that it means the same in every file.
SPAN = 232 * 10**15, 85e15
SCALE = 8192.0
ORDER = (4, 3, 2, 1, 5, 6, 7, 8, 9, 0)
GATES = (4, 7, 8, 9, 10, 11, 12)


# Mode -----------------------------------------------------------------------


def find_tags(controls, lengths, free):
    """Quality flags of all rows from the row group controls of the layout stream."""
    part = []
    for ctrl, n in zip(controls, lengths):
        r = io.BytesIO(ctrl)
        r.seek(free * 8)
        for _ in range(2 * MEASUREMENTS.index(28)):
            read_blob(r)
        part.append(read_tags(pages.frames(read_blob(r), []), n))
    return tuple(np.concatenate(a) for a in zip(*part))


def open_mode(controls, lengths, free):
    """Encoder: mode byte and flags."""
    try:
        tags = find_tags(controls, lengths, free)
    except Exception:  # Any other page layout: go without the flags.
        tags = None
    return bytes([tags is not None]), tags


def read_mode(r, controls, lengths, free):
    k = r.read(1)
    if k not in (b"\0", b"\1"):
        raise ValueError("Unknown image error mode")
    return find_tags(controls, lengths, free) if k == b"\1" else None


# Quality flags --------------------------------------------------------------


def read_tags(frames, n):
    """``transit_acq_flags``, ``transit_proc_flags`` and ``ccd_proc_flags`` of a row group.

    ``frames`` are the unpacked pages between ``centroid_pos_error_al`` and
    ``ipd_error_al``. These three columns are the only ones there with a dictionary.
    The encoder runs this function too and marks the flags unusable if it fails.
    """
    out, dic, got = [], None, []
    for prefix, v in frames:
        kind, _, _, count, _, _ = _rs.parse_thrift_page_header(prefix, 0)
        if kind == 2:
            if dic is not None:
                out.append(np.concatenate(got))
            dic, got = np.frombuffer(v, "<i4"), []
        elif dic is not None and sum(map(len, got)) < (n if len(out) < 2 else 10 * n):
            at = 0
            if kind == 0:
                for _ in range(1 if len(out) < 2 else 2):  # levels
                    at += 4 + int.from_bytes(v[at : at + 4], "little")
            elif kind != 3:
                raise ValueError("Unexpected flag page")
            got.append(dic[dictionary_indices(v[at:], count)])
    out.append(np.concatenate(got))
    acq, proc, ccd = out
    if len(acq) != n or len(proc) != n or len(ccd) != 10 * n:
        raise ValueError("Unexpected flag count")
    return acq, proc, ccd.reshape(n, 10)


def _bits(a, which):
    return [(a >> b) & 1 for b in which]


# Mask ---------------------------------------------------------------------


def _expected(m, tid):
    empty = ~m.any(1)
    pred = ~m
    pred[empty, :] = False
    pred[empty, 9] = ((tid[empty] >> 12) & 7) == 4
    return empty, pred


def pack_mask(ipd, m, tid):
    word = ipd.view("u4")
    empty, pred = _expected(m, tid)
    miss = word == NAN
    hold = word[:, 0] == UNFITTED
    out = pack_bools(miss[empty] ^ pred[empty])
    out += pack_array_tight(np.flatnonzero((miss ^ pred) & ~empty[:, None]).astype("u8"))
    return out + pack_bools(hold), miss, hold


def unpack_mask(r, m, tid):
    empty, miss = _expected(m, tid)
    miss[empty] ^= unpack_bools(r).reshape(-1, 10)
    miss.ravel()[unpack_array(r, "u8").astype(np.intp)] ^= True
    return miss, unpack_bools(r)


# Magnitude law ------------------------------------------------------------


class Static:
    """Per-row quantities available before the times."""

    def __init__(self, gmag, nu, g, tid, gclass, m, tags=None):
        self.G = np.clip(np.nan_to_num(gmag.astype("f8"), nan=18.0), 8.0, 22.0)
        x = np.clip(self.G - 18.0, -5, 4)
        bg = pow10(0.4 * (x - 0.5))
        self.prior = 0.6643856 * x + 0.5 * log2(1.0 + bg) - 0.8
        self.sky = bg / (1.0 + bg)
        self.nu = np.clip(np.nan_to_num(nu.astype("f8"), nan=1.45), 0.9, 2.2)
        self.wide = 1.45 / self.nu - 1.0
        self.g, self.gclass = g, gclass
        self.fr = ((tid >> 12) & 15).astype("i8")
        off = np.maximum(0.0, 13.0 - self.G)
        self.base = [
            np.ones(len(x)),
            x,
            x * x,
            x * x * x,
            off,
            off * off,
            (self.G < 13).astype("f8"),
            1.45 / self.nu - 1.0,
        ]
        self.count = m.sum(1)
        self.tags = tags

    def marks(self, c):
        """Flags of the transit, of this detector, and of any other detector."""
        if self.tags is None:
            return [0] * 28
        acq, proc, ccd = self.tags
        rest = np.bitwise_or.reduce(ccd[:, [k for k in range(10) if k != c]], axis=1)
        return (
            _bits(ccd[:, c], range(1, 11))
            + _bits(rest, (1, 6, 8, 9))
            + _bits(acq, range(9))
            + _bits(proc, (2, 7, 12, 13, 15))
        )

    def columns(self, c):
        return (
            self.base
            + [(self.g[:, c] == k).astype("f8") for k in GATES]
            + [(self.fr == k).astype("f8") for k in range(1, 16)]
        )


def _law_fit(cols, y, ok):
    j = np.flatnonzero(ok)
    j = j[:: max(1, len(j) // 40000)]
    if not len(j):
        return np.zeros(len(cols), "i2")
    A = np.column_stack([a[j] for a in cols])
    wt = np.ones(len(j))
    for _ in range(4):
        b = least_squares(A, y[j], 0.05, wt)
        wt = 1.0 / (1.0 + ((y[j] - predict(A, b)) / 0.17) ** 2)
    return np.rint(np.clip(b, -15.9, 15.9) * 2048.0).astype("i2")


def _law(cols, b):
    z = np.zeros(len(cols[0]))
    for a, k in zip(cols, b):
        z = z + a * (float(k) / 2048.0)
    return z


def _log(word):
    v = word.view("f4").astype("f8")
    return log2(np.where((v > 1e-30) & (v < 1e30), v, 1.0))


def fit_law(st, ipd, miss, hold):
    coef = []
    for c in range(10):
        ok = ~miss[:, c]
        if c == 0:
            ok = ok & ~hold
        coef.append(_law_fit(st.columns(c), _log(ipd[:, c].view("u4")) - st.prior, ok))
    return np.stack(coef)


def law(st, coef):
    return np.stack([st.prior + _law(st.columns(c), coef[c]) for c in range(10)], axis=1)


def rough(z, miss, hold):
    """Stand-in for ``ipd_error_al`` that serves the timing coder as a noise scale."""
    out = exp2(np.clip(z, -20, 20)).astype("f4")
    out[miss] = np.nan
    out[hold, 0] = np.uint32(UNFITTED).view("f4")
    return out


# Geometry -----------------------------------------------------------------


class Scene:
    """Per-row geometry known once times, angles and windows are decoded."""

    def __init__(self, t, sub, mu, rate, x, v, src, charge):
        self.order = np.argsort(t[:, 5], kind="stable")
        self.src = np.unique(src, return_inverse=True)[1]
        self.when = np.clip((t[:, 5] - SPAN[0]) / SPAN[1], -2.0, 2.0)
        self.phase = np.nan_to_num(sub.astype("f8"))
        self.mu = np.nan_to_num(mu.astype("f8")) / 1000.0 - 1.0
        self.rate = np.clip(np.nan_to_num(rate.astype("f8")), -1.5, 1.5)
        self.x, self.v = x, v
        # Lines since the last charge injection.
        self.charge = np.clip(np.nan_to_num(charge.astype("f8"), nan=2000.0), 0.0, 2000.0)
        # Star position inside its window, less the mean per detector and field.
        self.fine = x - np.nan_to_num(mu.astype("f8"))
        self.nv = int(v.max()) + 2 if len(v) else 1
        k = v + 1
        first = np.full(self.nv, np.iinfo("i8").max)
        np.minimum.at(first, k, t[:, 0])
        turn = (t[:, 0] - first[k]) / float(PIXEL_TIME) - self.phase[:, 0]
        lead = np.zeros(self.nv)
        start = np.flatnonzero(t[:, 0] == first[k])
        lead[k[start[::-1]]] = turn[start[::-1]]
        self.pair = np.rint(turn - lead[k]).astype("i8") & 1

    def centre(self, fr):
        for c in range(10):
            ok = np.abs(self.x[:, c]) > 0
            n = np.bincount(fr[ok], minlength=16)
            mean = group_sum(fr[ok], self.fine[ok, c], 16) / np.maximum(n, 1)
            self.fine[:, c] = np.where(ok, np.clip(self.fine[:, c] - mean[fr], -2, 2), 0.0)


# Image sampling ------------------------------------------------------------


def _sampling(st, sc, c, j):
    """Response of the image fit to sub-pixel phase, column, smear and charge loss."""
    s1, c1 = sincos(2 * np.pi * sc.phase[j, c])
    s2, c2 = 2 * s1 * c1, c1 * c1 - s1 * s1
    s3, c3 = s2 * c1 + c2 * s1, c2 * c1 - s2 * s1
    u, r, sky, wide = sc.mu[j, c], sc.rate[j], st.sky[j], st.wide[j]
    u2, r2, one = u * u, r * r, np.ones(len(j))
    out = [h * b for h in (c1, s1, c2, s2) for b in (one, u, u2, u2 * u, sky, wide, r2)]
    out += [
        c3,
        s3,
        c3 * u,
        s3 * u,
        u,
        u2,
        u2 * u,
        u2 * u2,
        r2,
        r2 * r2,
        r,
        r * u,
        r2 * sky,
        u * sky,
        u * wide,
    ]
    q = sc.charge[j, c]
    for h in (1.0 / (1.0 + q / 20.0), 1.0 / (1.0 + q / 150.0), q / 2000.0):
        out += [h, h * sky, h * sky * sky]
    return out


def fit_sampling(st, sc, z, words, skip):
    """One coefficient set per detector and field row. Encoder only."""
    coef, known = [], []
    for c in ORDER:
        j = np.flatnonzero(~skip[:, c])
        cols = _sampling(st, sc, c, j)
        k = len(cols)
        near = [a[j] for a in known[-3:]]
        A = np.column_stack(cols + near + [a[j] for a in st.base])
        y = _log(words[j, c]) - z[j, c]
        t, fr = np.clip(y, -1.0, 1.0), st.fr[j]
        code = np.zeros((16, k), "i2")
        for f in range(16):
            i = np.flatnonzero(fr == f)
            if len(i) < 4 * A.shape[1]:
                continue
            i = i[:: max(1, len(i) // 20000)]
            B, wt = A[i], 1.0 / (1.0 + (t[i] / 0.1) ** 2)
            for floor in (0.05, 0.03):
                b = least_squares(B, t[i], 1.0, wt)
                wt = 1.0 / (1.0 + ((y[i] - predict(B, b)) / floor) ** 2)
            code[f] = np.rint(np.clip(b[:k], -3.9, 3.9) * SCALE)
        coef.append(code)
        dev = np.zeros(len(z))
        dev[j] = np.clip(y - _response(cols, code, fr), -0.4, 0.4)
        known.append(dev)
    return np.stack(coef)


def _response(cols, code, fr):
    out = np.zeros(len(fr))
    for a, b in zip(cols, code.T):
        out = out + a * (b.astype("f8") / SCALE)[fr]
    return out


def sampling(st, sc, z, coef, skip):
    z = z.copy()
    for c, code in zip(ORDER, coef):
        j = np.flatnonzero(~skip[:, c])
        z[j, c] += _response(_sampling(st, sc, c, j), code, st.fr[j])
    return z


def _features(st, sc, c, z, known, late, flip, extra=()):
    n = len(st.G)
    sm = c == 0
    f = np.zeros((n, 120), "f4")
    k = 0

    def put(a):
        nonlocal k
        f[:, k] = a
        k += 1

    G = st.G
    put((G - 13) / 2)
    put(np.clip(G - 13, -3, 0))
    put((st.nu - 1.45) * 5)
    put(sc.when)
    put((st.count - 9) / 2)
    f[np.arange(n), k + st.fr] = 1
    k += 16
    f[np.arange(n), k + np.clip(st.gclass, 0, 3)] = 1
    k += 4
    f[:, k + c] = 1
    k += 10
    put(st.g[:, c] > 0)
    put(st.g[:, c] * 0.1)
    put(z - 0.33 * G + 4)
    near = sorted(known, key=lambda a: abs(a - c))[:4]
    for j in range(4):
        if j < len(near):
            d, bad = known[near[j]]
            put(np.clip(d, -2, 2))
            put(np.clip(d / 8, -3, 3))
            put(np.abs(np.clip(d, -3, 3)))
            put(bad)
        else:
            k += 3
            put(1.0)
    if known:
        tot, mag, cnt = np.zeros(n), np.zeros(n), np.zeros(n)
        for d, bad in known.values():
            q = np.clip(d, -10, 10)
            tot += q
            mag += np.abs(q)
            cnt += ~bad
        cnt = np.maximum(cnt, 1)
        put(tot / cnt)
        put(log2(mag / cnt + 0.1) * 0.5)
    else:
        k += 2
    put(sc.rate)
    mu = sc.mu[:, c]
    put(mu)
    put(mu * mu)
    turn = sc.phase[:, c]
    s1, c1 = sincos(2 * np.pi * turn)
    s2, c2 = sincos(4 * np.pi * turn)
    g3 = (G - 13) * 0.3
    for a in (s1, c1, s2, c2, s1 * g3, c1 * g3):
        put(a)
    fine = sc.fine[:, c]
    s3, c3 = sincos(2 * np.pi * fine)
    for a in (fine, np.abs(fine), s3, c3):
        put(a)
    if sm:
        half = ((sc.pair ^ flip[sc.v + 1]) + turn) * 0.5
        s4, c4 = sincos(2 * np.pi * half)
        s5, c5 = sincos(4 * np.pi * half)
        s6, c6 = sincos(np.pi * sc.x[:, 0])
        for a in (s4, c4, s5, c5, s4 * g3, c4 * g3, s6, c6):
            put(a)
    else:
        k += 8
    for a in extra:
        put(a)
    # What the networks could not predict on the detectors decoded before.
    tot, mag, cnt = np.zeros(n, "f4"), np.zeros(n, "f4"), np.zeros(n, "f4")
    for j, a in enumerate(near):
        f[:, k + j] = np.clip(late[a], -4, 4)
    for a, e in late.items():
        tot += np.clip(e, -4, 4)
        mag += np.minimum(np.abs(e), 8)
        cnt += ~known[a][1]
    cnt = np.maximum(cnt, 1)
    f[:, k + 4] = tot / cnt
    f[:, k + 5] = np.minimum(mag / cnt, 4)
    k += 6
    for a in st.marks(c):
        put(a)
    return f[:, :k]


def _flips(sc, r, ok):
    """Parity per passage that puts the larger residuals on odd counts. Encoder only."""
    k = sc.v[ok] + 1
    s = np.where(sc.pair[ok] == 1, 1.0, -1.0) * np.clip(r[ok], -8, 8)
    return (group_sum(k, s, sc.nv) < 0).astype("i8")


def _contexts(st, c, j):
    return np.stack(
        (
            np.zeros(len(j)),
            np.full(len(j), c),
            np.clip((st.G[j] - 8) * 2, 0, 20),
            (st.g[j, c] > 0) + 2 * np.clip(st.gclass[j], 0, 3),
        ),
        axis=1,
    ).astype("u2")


def _run(st, sc, z, miss, words, r, column, grid):
    """Shared by both directions: ``words`` when encoding, reader ``r`` when decoding."""
    enc = r is None
    sc.centre(st.fr)
    n = len(z)
    out = bytearray()
    if enc:
        words, side = snap(words, ~miss, grid)
        out += side
    else:
        odd, true = read_escapes(r)
    res = words if enc else np.full((n, 10), NAN, "u4")
    known, late, net, flip = {}, {}, None, np.zeros(sc.nv, "i8")
    sets, groups = [1, 10, 21, 8], [16, int(sc.src.max()) + 1]
    grp = np.stack((st.fr, sc.src), axis=1).astype("u4")
    for c in ORDER:
        j = sc.order[~miss[sc.order, c]]
        if not len(j):
            continue
        if c == 0:
            net = None
            if enc:
                full = (_log(words[:, 0]) - z[:, 0]) / UNIT
                flip = _flips(sc, full, ~miss[:, 0])
                out += pack_bytes(np.packbits(flip.astype("u1")).tobytes())
            else:
                flip = np.unpackbits(np.frombuffer(unpack_bytes(r), "u1"), count=sc.nv).astype("i8")
        f = _features(st, sc, c, z[:, c], known, late, flip, column(c))
        if net is None:
            net = _rs.ResidualNet(NETS, f.shape[1], sets, groups, RATE, HIDDEN, grid.m)
        args = (
            np.ascontiguousarray(z[j, c]),
            np.ascontiguousarray(f[j]),
            np.ascontiguousarray(grp[j]),
            _contexts(st, c, j),
        )
        if enc:
            b, e = net.encode(np.ascontiguousarray(words[j, c]), *args)
            out += blob(b)
        else:
            res[j, c], e = net.decode(read_blob(r), *args)
        late[c] = np.zeros(n, "f4")
        late[c][j] = e
        d = np.where(miss[:, c], 0.0, np.clip((_log(res[:, c]) - z[:, c]) / UNIT, -60, 60))
        known[c] = d, miss[:, c]
    if enc:
        return bytes(out)
    res.ravel()[odd] = true
    return res


def encode_al(st, sc, z, ipd, miss, hold):
    skip = miss.copy()
    skip[:, 0] |= hold
    word = ipd.view("u4")
    coef = fit_sampling(st, sc, z, word, skip)
    side = pack_bytes(coef.transpose(0, 2, 1).astype("<i2").tobytes())
    return side + _run(st, sc, sampling(st, sc, z, coef, skip), skip, word, None, lambda c: (), AL)


def decode_al(r, st, sc, z, miss, hold):
    skip = miss.copy()
    skip[:, 0] |= hold
    coef = np.frombuffer(unpack_bytes(r), "<i2").reshape(10, -1, 16).transpose(0, 2, 1)
    word = _run(st, sc, sampling(st, sc, z, coef, skip), skip, None, r, lambda c: (), AL)
    word[hold, 0] = UNFITTED
    return word.view("f4")


# Across-scan error --------------------------------------------------------


def _across_law(st, ipd, c):
    cols = st.columns(c)
    al = _log(np.where(np.isfinite(ipd[:, c]), ipd[:, c], np.float32(1)).view("u4")) - st.prior
    return cols + [np.clip(al, -6, 6)], al + st.prior


def _al_deviation(ipd, z, c):
    d = (_log(ipd[:, c].view("u4")) - z[:, c]) / UNIT
    d = np.where(np.isfinite(ipd[:, c]) & (np.abs(d) < 60), d, 0.0)
    return np.clip(d, -2, 2), np.clip(d / 8, -3, 3)


def encode_ac(st, sc, z, ipd, ipdac):
    out = expected_kind(ipd, st.gclass)
    word = ipdac.view("u4")
    ix = np.flatnonzero((out != 0) & (out != word))
    buf = bytearray(pack_array(ix.astype("i8")))
    out.ravel()[ix] = 0
    miss = out != 0
    coef, base = [], np.zeros(ipd.shape)
    for c in range(10):
        cols, al = _across_law(st, ipd, c)
        b = _law_fit(cols, _log(word[:, c]) - al, ~miss[:, c])
        coef.append(b)
        base[:, c] = al + _law(cols, b)
    buf += pack_array(np.stack(coef).ravel())
    return bytes(buf) + _run(st, sc, base, miss, word, None, lambda c: _al_deviation(ipd, z, c), AC)


def decode_ac(r, st, sc, z, ipd):
    out = expected_kind(ipd, st.gclass)
    out.ravel()[unpack_array(r, "i8")] = 0
    miss = out != 0
    coef = unpack_array(r, "i2").reshape(10, -1)
    base = np.zeros(ipd.shape)
    for c in range(10):
        cols, al = _across_law(st, ipd, c)
        base[:, c] = al + _law(cols, coef[c])
    word = _run(st, sc, base, miss, None, r, lambda c: _al_deviation(ipd, z, c), AC)
    return np.where(miss, out, word).view("f4")
