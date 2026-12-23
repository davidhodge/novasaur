"""Which transits a file lists, derived from the stored attitude.

Attitude and star position give every crossing of the focal plane: passage,
field of view, detector row and time. The packet only says which of these
crossings are present, how often, and in which order the rows appear.

The rows of a source are not in time order. Their order follows a fixed but
arbitrary ranking of data blocks. One block is a stretch of on-board time within
one HEALPix tile of level 5. Some cuts lie at multiples of 10^11 units of
``transit_id`` (156.25 s). No rule is known for the others, so the encoder fits
all cuts to the row order. The packet stores the cuts and the ranking once, and
the rows that break it one by one.

Rows without a scan angle, or in a passage without a spline, are listed directly.
"""

from __future__ import annotations

import io

import numpy as np

from ..arithmetic import dot3
from ..streams import (
    pack_adaptive,
    pack_array,
    pack_smaller,
    unpack_adaptive,
    unpack_array,
    unpack_smaller,
)
from .ccd_times import NS, TURN, across_angle, wrap
from .spin_phase import longitude

TILE = 49  # source_id bits below a level 5 tile
CHUNK = 10**11  # transit_id units of one data block
REACH = 0.0105  # sine of the largest across-scan angle considered, 0.6 degrees
HALF = 1060.0  # half width of a detector row in pixels, with margin
MARGIN = 40 * 10**9
GRID = 26  # cuts are stored in steps of 2^26 ns


def _crossings(hd, blob, star, fov, centre):
    """All crossings of the stars (rows ``star``) in passage and time order."""
    r = io.BytesIO(blob)
    r.read(1)
    unpack_array(r, "i4")
    nominal, off = unpack_array(r, "i8"), unpack_array(r, "i8")
    good = np.flatnonzero(~hd.bad)
    a = hd.sp.axis((hd.start[good] + hd.stop[good]) // 2, good)
    a = a / np.sqrt(dot3(a, a))[:, None]
    s = hd.s[star]
    near = (s[:, 0:1] * a[:, 0] + s[:, 1:2] * a[:, 1]) + s[:, 2:3] * a[:, 2]
    i, p = np.nonzero(np.abs(near) < REACH)
    p = good[p]
    out = []
    for f in (0, 1):
        q = np.flatnonzero(fov[p, f])
        j, v = i[q], p[q]
        k = star[j]
        eta = (nominal[(f * 8 + 4) * 10 + 5] + off[v * 2 + f]).astype("f8")
        t = hd.start[v] - 60 * 10**9
        for it in range(4):
            x = wrap(eta - longitude(hd.sp, hd.s[k], t, v))
            # The model position grows with time: the first step only goes forward.
            x = np.where(x > 0, x - TURN, x) if it == 0 else x
            t = t - np.rint(x * NS).astype("i8")
        q = (t > hd.start[v] - MARGIN) & (t < hd.stop[v] + MARGIN)
        j, v, t = j[q], v[q], t[q]
        x = across_angle(hd, star[j], v, t) / 176.8
        d = x[:, None] - centre[f * 8 : f * 8 + 8]
        row = np.argmin(np.abs(d), axis=1)
        d = d[np.arange(len(d)), row]
        q = np.abs(d) < HALF
        out.append((j[q], v[q], t[q], f * 8 + row[q], d[q]))
    j, v, t, fr, d = (np.concatenate(z) for z in zip(*out))
    o = np.lexsort((t, v, j))
    return j[o], v[o], t[o], fr[o].astype("i8"), d[o]


def _contexts(hd, j, v, t, d, mag):
    edge = np.clip(np.floor((HALF - np.abs(d)) / 5.0), 0, 23).astype("i8")
    side = edge + 24 * (d > 0)
    wide = np.minimum(edge // 4, 5)
    late = np.clip((t - hd.start[v]) // (10 * 10**9) + 4, 0, 63)
    # Only crossings well inside a row share the outages of their passage.
    inner = np.where(edge > 20, v + 1, 0)
    return (
        side,
        np.minimum(v, 9000) * 6 + wide,
        np.where(inner > 0, (inner % 1000) * 64 + late, 0),
        wide * 32 + np.clip(np.floor(np.nan_to_num(mag, nan=0.0) * 1.5), 0, 31).astype("i8"),
        np.where(inner > 0, np.minimum(j, 60000) + 1, 0),
    )


def _blocks(cell, t, base, cuts):
    """Data block of every crossing. Cell ``c`` holds blocks ``base[c]`` to ``base[c + 1] - 1``."""
    # ``cuts`` has one entry per block: where it starts, zero for the first block of a cell.
    owner = np.repeat(np.arange(len(base) - 1), np.diff(base))
    return np.searchsorted((owner << 40) + (cuts << GRID), (cell << 40) + t, side="right") - 1


def _rank(x):
    return np.argsort(np.argsort(x, kind="stable"), kind="stable")


def _segment(star, cell, t, tid, rounds=16, gain=3):
    """Split the cells into blocks and rank them so that few rows break the order. Encoder only."""
    n = len(star)
    head = np.r_[True, star[1:] != star[:-1]]
    tail = np.r_[head[1:], True]
    lo_, hi_ = np.flatnonzero(head)[np.cumsum(head) - 1], np.flatnonzero(tail)[np.cumsum(head) - 1]
    pos = (np.arange(n) - lo_ + 0.5) / (hi_ - lo_ + 1)
    # Whole blocks first: their cuts lie at multiples of CHUNK on the on-board clock.
    o = np.lexsort((t, cell))
    c0, turn = cell[o], tid[o] // CHUNK
    key = np.zeros(n, "i8")
    key[o] = np.cumsum(np.r_[False, (c0[1:] != c0[:-1]) | (turn[1:] > turn[:-1])])
    rank = _rank(np.bincount(key, pos) / np.bincount(key)).astype("f8")
    for it in range(rounds):
        rho = rank[key]
        lo = np.where(head, -1.0, np.r_[0.0, rho[:-1]])
        hi = np.where(tail, np.inf, np.r_[rho[1:], 0.0])
        o = np.lexsort((t, key))
        edge = np.r_[0, np.flatnonzero(np.diff(key[o])) + 1, n]
        bad = np.add.reduceat(((lo > rho) | (hi < rho))[o].astype("i8"), edge[:-1])
        new, more, moved = rank.copy(), [], 0
        for b in np.flatnonzero(bad):
            i = o[edge[b] : edge[b + 1]]
            k = key[i[0]]
            l, h = lo[i], hi[i]
            e = np.unique(np.r_[l, h[np.isfinite(h)]])
            cand = np.r_[rank[k], (e[1:] + e[:-1]) / 2, e[-1] + 0.5, e[0] - 0.5]
            cost = np.cumsum((l[:, None] > cand).astype("i4") + (h[:, None] < cand), axis=0)
            total = cost[-1]
            best = int(total.argmin())
            if total[best] < total[0]:
                new[k] = cand[best]
                moved += 1
            if len(i) < 4:
                continue
            left, right = cost[:-1], total - cost[:-1]
            both = left.min(1) + right.min(1)
            g = int(both.argmin())
            if both[g] + gain <= total[best] and (t[i[g + 1]] >> GRID) > (t[i[g]] >> GRID):
                new[k] = cand[left[g].argmin()]
                more.append((i[g + 1 :], cand[right[g].argmin()]))
                moved += 1
        for q, (i, _) in enumerate(more):
            key[i] = len(new) + q
        rank = _rank(np.r_[new, [x for _, x in more]]).astype("f8")
        if not moved:
            break
    # Blocks in time order inside their cells.
    start = np.full(len(rank), 1 << 62)
    np.minimum.at(start, key, t)
    owner = np.full(len(rank), -1)
    owner[key] = cell
    k = np.lexsort((start, owner))
    owner, start = owner[k], start[k]
    cuts = np.where(np.r_[True, owner[1:] != owner[:-1]], 0, start >> GRID)
    return owner, cuts, _rank(rank[k])


def _stars(src):
    head = np.r_[True, src[1:] != src[:-1]] if len(src) else np.zeros(0, "?")
    return np.flatnonzero(head), np.cumsum(head) - 1


def pack(hd, blob, src, valid, v, t5, f, row, tid, mag):
    """``v`` is the passage of every row, -1 without an attitude, and ``t5`` its time at AF5."""
    n, nv = len(src), len(hd.start)
    fr = f.astype("i8") * 8 + row
    first, star = _stars(src)
    out = bytearray()
    a = np.flatnonzero(valid)
    if len(a) and blob[:1] == b"\x01":
        fov = np.zeros((nv, 2), "?")
        known = a[v[a] >= 0]
        fov[v[known], fr[known] >> 3] = True
        x = across_angle(hd, known, v[known], t5[known]) / 176.8
        centre = np.full(16, 1e9)
        for g in np.unique(fr[known]):
            z = x[fr[known] == g]
            centre[g] = np.rint((np.percentile(z, 0.5) + np.percentile(z, 99.5)) / 2)
        out += np.packbits(fov).tobytes() + centre.astype("<f4").tobytes()
        j, cv, ct, cfr, d = _crossings(hd, blob, first, fov, centre.astype("f4").astype("f8"))
        name = (j * nv + cv) * 16 + cfr
        want = np.where(v[a] >= 0, (star[a] * nv + v[a]) * 16 + fr[a], -1)
        o = np.argsort(name, kind="stable")
        at = o[np.minimum(np.searchsorted(name[o], want), len(o) - 1)] if len(o) else np.zeros(len(a), "i8")
        hit = name[at] == want if len(o) else np.zeros(len(a), "?")
        odd = a[~hit]
        a, at = a[hit], at[hit]
        out += pack_array(np.diff(odd, prepend=np.int64(0))) + pack_array(v[odd]) + pack_array(fr[odd])
        count = np.bincount(at, minlength=len(j))
        out += pack_adaptive(count - 1, 0, *_contexts(hd, j, cv, ct, d, mag[first[j]]))
        if len(a):
            cell, t = _cells(hd, j, cv, ct, src[first])
            owner, cuts, rank = _segment(star[a], cell[at], t[at], tid[a])
            base = np.searchsorted(owner, np.arange(int(cell.max()) + 2))
            out += _pack_blocks(base, cuts, rank)
            fix = _misplaced(_expected(count, cell, t, base, cuts, rank, j), at, star[a])
            out += pack_array(fix[0]) + pack_array(fix[1])
        rest = np.flatnonzero(~valid)
    else:
        rest = np.arange(n)
    return bytes(out) + pack_smaller(fr[rest].astype("u1"))


def unpack(r, hd, blob, src, valid, mag):
    """Passage (-1 without an attitude), field of view and detector row of every row."""
    n, nv = len(src), len(hd.start)
    v, fr = np.full(n, -1, "i8"), np.zeros(n, "i8")
    first, star = _stars(src)
    rest = np.arange(n)
    if valid.any() and blob[:1] == b"\x01":
        fov = (
            np.unpackbits(np.frombuffer(r.read((2 * nv + 7) // 8), "u1"), count=2 * nv)
            .reshape(nv, 2)
            .astype("?")
        )
        centre = np.frombuffer(r.read(64), "<f4").astype("f8")
        j, cv, ct, cfr, d = _crossings(hd, blob, first, fov, centre)
        odd = np.cumsum(unpack_array(r, "i8"))
        v[odd], fr[odd] = unpack_array(r, "i8"), unpack_array(r, "i8")
        listed = valid.copy()
        listed[odd] = False
        a = np.flatnonzero(listed)
        count = unpack_adaptive(r, 0, *_contexts(hd, j, cv, ct, d, mag[first[j]])) + 1
        if len(a):
            cell, t = _cells(hd, j, cv, ct, src[first])
            base, cuts, rank = _unpack_blocks(r)
            at = _expected(count, cell, t, base, cuts, rank, j)
            at = _move(at, unpack_array(r, "i8"), unpack_array(r, "i8"))
            v[a], fr[a] = cv[at], cfr[at]
        rest = np.flatnonzero(~valid)
    fr[rest] = unpack_smaller(r, "u1")
    return v, (fr >> 3).astype("?"), (fr & 7).astype("i4")


def _expected(count, cell, t, base, cuts, rank, star):
    """Crossings in the order that the ranking of the blocks implies."""
    c = np.repeat(np.arange(len(count)), count)
    return c[np.lexsort((c, rank[_blocks(cell[c], t[c], base, cuts)], star[c]))]


def _cells(hd, j, v, t, s0):
    """Passage and sky tile of every crossing, and its time since the passage began."""
    tiles, tile = np.unique(s0 >> TILE, return_inverse=True)
    return v * len(tiles) + tile[j], t - hd.start[v] + MARGIN


def _pack_blocks(base, cuts, rank):
    first = np.zeros(len(rank), "?")
    first[base[:-1][np.diff(base) > 0]] = True
    step = np.diff(rank, prepend=np.int64(0))
    gap = np.diff(cuts, prepend=np.int64(0))
    return (
        pack_array(np.diff(base).astype("i4"))
        + pack_array(rank[first].astype("i4"))
        + pack_array(step[~first].astype("i4"))
        + pack_array(gap[~first].astype("i4"))
    )


def _unpack_blocks(r):
    base = np.r_[0, np.cumsum(unpack_array(r, "i4").astype("i8"))]
    first = np.zeros(base[-1], "?")
    first[base[:-1][np.diff(base) > 0]] = True
    rank, step, cuts = np.zeros(base[-1], "i8"), np.zeros(base[-1], "i8"), np.zeros(base[-1], "i8")
    rank[first] = unpack_array(r, "i4")
    step[~first] = unpack_array(r, "i4")
    cuts[~first] = unpack_array(r, "i4")
    # Sums restart at the first block of every cell.
    group = np.cumsum(first) - 1
    head = np.flatnonzero(first)
    c, g = np.cumsum(step), np.cumsum(cuts)
    return base, g - g[head][group], rank[head][group] + (c - c[head][group])


def _misplaced(exp, at, star):
    """Moves that turn the expected sequence into the actual one, in the order to apply them."""
    src, dst = [], []
    cur = exp.copy()
    c = np.r_[0, np.flatnonzero(np.diff(star)) + 1, len(star)]
    for a, b in zip(c[:-1], c[1:]):
        if (cur[a:b] == at[a:b]).all():
            continue
        z, y = cur[a:b].tolist(), at[a:b].tolist()
        for h in range(len(y)):
            if z[h] != y[h]:
                g = z.index(y[h], h)
                # Prefer moving the present element away when that repairs the sequence.
                if h + 1 < len(z) and z[h + 1] == y[h]:
                    x = z[h]
                    e = y.index(x, h)
                    if z[h + 1 : e + 1] == y[h:e]:
                        z.insert(e, z.pop(h))
                        src.append(a + h)
                        dst.append(e - h)
                        continue
                z.insert(h, z.pop(g))
                src.append(a + g)
                dst.append(h - g)
    return np.diff(np.array(src, "i8"), prepend=np.int64(0)), np.array(dst, "i8")


def _move(seq, src, dst):
    src = np.cumsum(src)
    for s, d in zip(src.tolist(), dst.tolist()):
        x = seq[s]
        if d > 0:
            seq[s : s + d] = seq[s + 1 : s + d + 1].copy()
        else:
            seq[s + d + 1 : s + 1] = seq[s + d : s].copy()
        seq[s + d] = x
    return seq
