"""``windows``: the window columns, as NumPy coded them.

Which CCDs were used, field of view and detector row, gates, the across-scan rate
and window position, and the transit number.
"""

from __future__ import annotations

import numpy as np

from novasaur.gaia.arithmetic import argsort, groups, least_squares, lexsort
from novasaur.gaia.focal_plane import GROUPS, PIXEL_TIME, SLOT_BITS
from novasaur.gaia.streams import (
    pack_array,
    pack_bytes_tight,
    pack_smaller,
    unpack_array,
    unpack_bytes,
    unpack_smaller,
)

_BITS = np.arange(10, dtype="u2")


def pack_mask(m: np.ndarray) -> bytes:
    """Which CCDs of each transit have a scan angle."""
    return pack_smaller((m * (1 << _BITS)).sum(1).astype("u2"))


def unpack_mask(r, n: int) -> np.ndarray:
    pattern = unpack_smaller(r, "u2")
    assert len(pattern) == n
    return ((pattern[:, None] >> _BITS) & 1).astype(np.bool_)


def pack_rows(f: np.ndarray, row: np.ndarray) -> bytes:
    """Field of view and detector row."""
    return pack_bytes_tight(((f.astype("u1") << 3) | row.astype("u1")).tobytes())


def unpack_rows(r, n: int) -> tuple[np.ndarray, np.ndarray]:
    joint = np.frombuffer(unpack_bytes(r), "u1").copy()
    assert len(joint) == n
    return (joint >> 3).astype(np.bool_), (joint & 7).astype("i4")


def pack_gates(gates: np.ndarray) -> bytes:
    assert gates.min() >= 0 and gates.max() <= 255
    return pack_bytes_tight(np.ascontiguousarray(gates.astype("u1")).tobytes())


def unpack_gates(r, n: int) -> np.ndarray:
    return np.frombuffer(unpack_bytes(r), "u1").reshape(n, 10).astype("i4")


# Across-scan rate -----------------------------------------------------------


def halving(count: int):
    """Passes over ``count`` rows: every 128th first, then the rows halfway between known ones.

    Yields the rows of a pass and their known neighbours, which the first pass lacks.
    """
    yield np.arange(0, count, 128), None, None
    for gap in (64, 32, 16, 8, 4, 2, 1):
        j = np.arange(gap, count, 2 * gap)
        yield j, j - gap, np.minimum(j + gap, (count - 1) // (2 * gap) * (2 * gap))


def _rate_order(t, row, mode):
    """The fourth row has a shorter astrometric strip, so the rates of the rows differ."""
    if mode == 0:
        return argsort(t)
    return lexsort(t, (row == 4 if mode in (1, 3) else row).astype("i4"))


def _rate_passes(t, y, mode):
    """Rows of each pass and their predicted float words. The caller fills ``y`` in between."""
    n = len(t)
    for j, l, h in halving(n):
        if l is None:
            yield j, None
            continue
        dt = t[h] - t[l]
        a = np.where(dt > 0, (t[j] - t[l]) / np.maximum(dt, 1), 0.0)
        yl, yh = y[l].astype("f8"), y[h].astype("f8")
        pred = yl + (yh - yl) * a
        if mode >= 3:
            gap = j[0] if len(j) else 1
            ll = np.maximum(0, l - 2 * gap)
            hh = np.minimum(h + 2 * gap, ((n - 1) // (2 * gap)) * (2 * gap))
            left, right = t[l] - t[ll], t[hh] - t[h]
            ok = (dt > 0) & (dt < 2_000_000_000)
            ok &= (left > 0) & (right > 0) & (left < 3_000_000_000) & (right < 3_000_000_000)
            slope = (yh - yl) / np.maximum(dt, 1)
            before = (yl - y[ll]) / np.maximum(left, 1)
            after = (y[hh] - yh) / np.maximum(right, 1)
            b0 = (slope - before) / np.maximum(dt + left, 1)
            b1 = (after - slope) / np.maximum(dt + right, 1)
            # Second divided difference interpolated to the target.
            b = b0 + (b1 - b0) * (t[j] - t[ll]) / np.maximum(t[hh] - t[ll], 1)
            bend = b * (t[j] - t[l]) * (t[j] - t[h])
            pred += np.where(ok & (abs(bend) < 0.25 * abs(yh - yl)), bend, 0.0)
        yield j, pred.astype("f4").view("i4")


def pack_rate_stream(t, rate, row=None, mode=0, order=None) -> bytes:
    """Interpolate in time, over all rows (mode 0) or within groups of detector rows."""
    order = _rate_order(t, row, mode) if order is None else order
    y = rate[order]
    return b"".join(
        pack_array(y[j] if word is None else y[j].view("i4") - word)
        for j, word in _rate_passes(t[order], y, mode)
    )


def unpack_rate_stream(r, t, row=None, mode=0) -> np.ndarray:
    order = _rate_order(t, row, mode)
    y = np.empty(len(t), "f4")
    for j, word in _rate_passes(t[order], y, mode):
        y[j] = unpack_array(r, "f4") if word is None else (word + unpack_array(r, "i4")).view("f4")
    out = np.empty_like(y)
    out[order] = y
    return out


def pack_rate(t, rate, row) -> bytes:
    """The shortest of five streams. A byte says which one it is."""
    # Modes 1 and 3 share one order, 2 and 4 the other.
    orders = [_rate_order(t, row, mode) for mode in (0, 1, 2)]
    use = {0: 0, 1: 1, 2: 2, 3: 1, 4: 2}
    streams = [bytes([mode]) + pack_rate_stream(t, rate, row, mode, orders[k]) for mode, k in use.items()]
    return min(streams, key=len)


def unpack_rate(r, t, row) -> np.ndarray:
    return unpack_rate_stream(r, t, row, r.read(1)[0])


# Across-scan window position ------------------------------------------------


def _window_basis(f, row, zeta, rate, m):
    valid = m.any(1)
    z = np.zeros(len(m), "f8")
    z[valid] = np.nan_to_num(zeta)
    x = np.column_stack((np.ones(len(m)), z, np.nan_to_num(rate).astype("f8")))
    return f.astype("i4") * 8 + row, valid, x


def _window_centre(x, betas, group, valid):
    pred = np.rint(np.sum(x * betas[group], axis=1)).astype("i4")
    pred[~valid] = 0
    return pred


def _window_orders(t, group, low):
    # The tracking offsets are nearly piecewise constant in exposure order.
    # Preserve every jump including gate-specific changes and exceptions.
    return lexsort(t[:, 0], group * 2 + (low & 1)), lexsort(t[:, 0], group)


def pack_windows(mu, t, f, row, zeta, rate, m, transit_id) -> bytes:
    """Column ``mu``, and with it the low twelve bits of the transit number.

    Those bits are the AF1 coordinate before the centre of the window was rounded to
    an even pixel.
    """
    group, valid, x = _window_basis(f, row, zeta, rate, m)
    low = (transit_id & 4095).astype("i4")
    w = mu.astype("i4")
    assert np.array_equal(w.astype("f4").view("u4"), mu.view("u4"))
    betas = np.zeros((GROUPS, 3), "f8")
    for g in range(GROUPS):
        ok = (group == g) & valid
        if ok.sum() > 10:
            betas[g] = least_squares(x[ok], low[ok])
    first, rest = _window_orders(t, group, low)
    return b"".join((
        betas.astype("<f8").tobytes(),
        pack_array(low - _window_centre(x, betas, group, valid)),
        pack_array(w[:, 1] - ((low + 1) & ~1)),
        pack_array(np.diff((w[:, 0] - w[:, 1])[first], prepend=np.int32(0))),
        pack_array(np.diff((w[:, 2:] - low[:, None])[rest], axis=0, prepend=np.int32(0)).T),
    ))


def unpack_windows(r, t, f, row, zeta, rate, m) -> tuple[np.ndarray, np.ndarray]:
    """The column and the low bits of the transit number."""
    group, valid, x = _window_basis(f, row, zeta, rate, m)
    betas = np.frombuffer(r.read(384), "<f8").reshape(GROUPS, 3)
    low = _window_centre(x, betas, group, valid) + unpack_array(r, "i4")
    w = np.empty((len(t), 10), "i4")
    w[:, 1] = ((low + 1) & ~1) + unpack_array(r, "i4")
    first, rest = _window_orders(t, group, low)
    w[first, 0] = w[first, 1] + np.cumsum(unpack_array(r, "i4"), dtype="i4")
    steps = unpack_array(r, "i4").reshape(8, len(t)).T
    w[rest, 2:] = low[rest, None] + np.cumsum(steps, axis=0, dtype="i4")
    return w.astype("f4"), low


# Transit number -------------------------------------------------------------


class _Counter:
    """The high bits of a transit number count on-board time.

    One pixel time spans 2457/512 ticks. 890 is the fitted upper residue.
    """

    def __init__(self, t, f, row, low):
        self.phase = t[:, 0] / PIXEL_TIME
        _, _, self.slot, self.count = groups(t[:, 0] >> SLOT_BITS)
        self.tail = ((f.astype("i8") * 8 + row) << 12) + low

    def align(self, coarse):
        """Expected counts, the side of the rounding they are on, and their distance to it."""
        y = self.phase + coarse[self.slot] / 256
        self.base = np.rint(y).astype("i8")
        self.side = np.where(y >= self.base, 1, -1)
        self.band = np.minimum((np.abs(y - self.base) * 8).astype("i4"), 3)

    def number(self, count):
        return (((count * 2457 + 890) // 512) << 17) + self.tail


def pack_transit_ids(transit_id, t, f, row) -> bytes:
    c = _Counter(t, f, row, transit_id & 4095)
    count = ((transit_id >> 17) * 512) // 2457
    coarse = np.rint(np.bincount(c.slot, count - c.phase) / c.count * 256).astype("i8")
    c.align(coarse)
    error = (count - c.base) * c.side
    bands = b"".join(pack_array(error[c.band == b]) for b in range(4))
    return pack_array(coarse) + bands + pack_array(transit_id - c.number(count))


def unpack_transit_ids(r, t, f, row, low) -> np.ndarray:
    c = _Counter(t, f, row, low)
    c.align(unpack_array(r, "i8"))
    error = np.empty_like(c.base)
    for b in range(4):
        error[c.band == b] = unpack_array(r, "i8")
    return c.number(c.base + error * c.side) + unpack_array(r, "i8")
