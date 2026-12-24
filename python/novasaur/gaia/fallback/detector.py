"""Window positions, transit numbers, pixel fractions and injection distances.

These coders do without the field angle of the attitude and predict from neighbours in time.
"""

from __future__ import annotations

import numpy as np

from novasaur import _novasaur_rs as _rs

from ..arithmetic import argsort, least_squares, row_sum
from ..focal_plane import GRID_CHANGES, GROUPS, PIXEL_TIME
from ..streams import (
    pack_array,
    pack_bytes_tight,
    read_u32,
    u32,
    unpack_array,
    unpack_bytes,
)
from ..tasks import get_threads

# Longest gap in ns over which the pixel clock is followed.
_CLOCK_GAP = 100_000_000_000


# Across-scan window position ------------------------------------------------


def _full(zeta, valid):
    z = np.zeros(len(valid), "f8")
    z[valid] = np.nan_to_num(zeta)
    return z


def pack_windows(window, t, f, row, zeta, rate, m) -> bytes:
    """AF1 from a fit per detector row, the other CCDs from the scan rate and the CCD before."""
    n = len(window)
    w = window.astype("i4")
    assert np.array_equal(w.astype("f4").view("u4"), window.view("u4"))
    group, valid = f.astype("i4") * 8 + row, m.any(1)
    z, rate = _full(zeta, valid), np.nan_to_num(rate).astype("f8")
    betas = np.zeros((GROUPS, 3), "f8")
    first = w[:, 1].copy()
    for g in range(GROUPS):
        k = (group == g) & valid
        if k.sum() > 10:
            x = np.column_stack([np.ones(k.sum()), z[k], rate[k]])
            betas[g] = least_squares(x, w[k, 1])
            first[k] -= np.rint(row_sum(x * betas[g])).astype("i4")

    drift = np.diff(t, axis=1).astype("f8") * 1e-9 * rate[:, None]
    step = np.diff(w, axis=1)
    raw = step - drift
    centre = np.zeros((GROUPS, 9), "f8")
    error = np.zeros((n, 9), "i4")
    for g in range(GROUPS):
        k = group == g
        if k.any():
            centre[g] = np.median(raw[k], axis=0)
            error[k] = step[k] - np.rint(drift[k] + centre[g]).astype("i4")
    return (
        betas.astype("<f8").tobytes() + centre.astype("<f8").tobytes() + pack_array(first)
        + b"".join(pack_array(error[:, c]) for c in range(9))
    )


def unpack_windows(r, t, f, row, zeta, rate, m) -> np.ndarray:
    n = len(t)
    group, valid = f.astype("i4") * 8 + row, m.any(1)
    z, rate = _full(zeta, valid), np.nan_to_num(rate).astype("f8")
    betas = np.frombuffer(r.read(GROUPS * 3 * 8), "<f8").reshape(GROUPS, 3)
    centre = np.frombuffer(r.read(GROUPS * 9 * 8), "<f8").reshape(GROUPS, 9)
    first = unpack_array(r, "i4")
    error = np.column_stack([unpack_array(r, "i4") for _ in range(9)])
    expected = np.zeros(n, "i4")
    x = np.column_stack([np.ones(n), z, rate])
    expected[valid] = np.rint(row_sum(x[valid] * betas[group[valid]])).astype("i4")
    w = np.empty((n, 10), "i4")
    w[:, 1] = first + expected
    drift = np.diff(t, axis=1).astype("f8") * 1e-9 * rate[:, None]
    step = error + np.rint(drift + centre[group]).astype("i4")
    w[:, 0] = w[:, 1] - step[:, 0]
    for c in range(2, 10):
        w[:, c] = w[:, c - 1] + step[:, c - 1]
    return w.astype("f4")


# Transit number -------------------------------------------------------------

_GATE_TICKS = np.array([0, 0, 0, 0, -10748, 0, 0, -10478, -10169, -9555, -8326, -5868, -3823], "i8")


def _expected_ids(t, window, gates, f, row):
    high = (t[:, 1] * 0.639999991 - 77239861200000000).astype("i8") >> 17
    high += _GATE_TICKS[gates[:, 1]]
    return (high << 17) + ((row.astype("i8") + 8 * f.astype("i8")) << 12) + window[:, 1].astype("i8") - 1


def pack_transit_ids(t, window, gates, f, row, transit_id) -> bytes:
    order = argsort(t[:, 1])
    error = (transit_id - _expected_ids(t, window, gates, f, row))[order]
    low = (error & 1).astype("u1")
    high = (error - low) >> 17
    assert np.all((error - low) == (high << 17)), "Unexpected low bits of a transit number"
    return pack_array(np.diff(high, prepend=0)) + pack_bytes_tight(np.packbits(low).tobytes())


def unpack_transit_ids(r, t, window, gates, f, row) -> np.ndarray:
    ids = _expected_ids(t, window, gates, f, row)
    high = np.cumsum(unpack_array(r, "i8"))
    low = np.unpackbits(np.frombuffer(unpack_bytes(r), "u1"), count=len(t)).astype("i8")
    ids[argsort(t[:, 1])] += (high << 17) + low
    return ids


# Pixel fractions ------------------------------------------------------------


class _Clock:
    """Rows in time order, and the slots of 2^40 ns that share a pixel period."""

    def __init__(self, t):
        self.t = t
        self.order = argsort(t[:, 0])
        slot = t[self.order, 0] >> 40
        starts = np.flatnonzero(slot[1:] != slot[:-1]) + 1
        self.cuts = np.asarray(np.r_[0, starts, len(t)], dtype="i8")
        self.slot = np.empty_like(self.order)
        self.slot[self.order] = np.repeat(np.arange(len(self.cuts) - 1), np.diff(self.cuts))

    def advance(self, grid, period):
        """Expected steps from CCD to CCD, and from row to row in time order."""
        o = self.order
        across = np.rint(np.diff(self.t, axis=1) * (grid / period[self.slot][:, None])).astype("i8")
        dt = np.diff(self.t[o, 0], prepend=self.t[o[0], 0])
        down = np.rint(dt * (grid[o, 0] / period[self.slot[o]])).astype("i8")
        down[dt > _CLOCK_GAP] = 0
        return across, down


def _grid(t):
    return 262144 >> np.searchsorted(GRID_CHANGES, t[:, :1])


def pack_fractions(t, s) -> bytes:
    grid = _grid(t)
    fine = np.any((s * grid) != np.rint(s * grid), axis=1)
    grid[fine] = 262144
    a = np.rint(s * grid).astype("i8")
    assert np.array_equal((a / grid).astype("f4").view("u4"), s.view("u4")) and (a < grid).all()

    # The pixel period per slot is the median over its rows.
    clock = _Clock(t)
    dt = np.diff(t, axis=1)
    ds = np.diff(s.astype("f8"), axis=1)
    pixels = np.rint(dt / PIXEL_TIME - ds)
    period = np.median(dt / (pixels + ds), axis=1)
    period = _rs.segmented_median(period[clock.order], clock.cuts, get_threads())
    period = np.where(np.isfinite(period) & (np.abs(period - PIXEL_TIME) < 10.0), period, PIXEL_TIME)

    across, down = clock.advance(grid, period)
    rest = ((np.diff(a, axis=1) - across + grid // 2) % grid - grid // 2).astype("i4")
    g = grid[clock.order, 0]
    lead = a[clock.order, 0]
    before = np.r_[0, lead[:-1]]
    before[1:][g[1:] != g[:-1]] = 0
    lead = ((lead - before - down + g // 2) % g - g // 2).astype("i4")
    return (
        u32(len(period)) + period.astype("<f8").tobytes() + pack_bytes_tight(np.packbits(fine).tobytes())
        + pack_array(lead) + pack_array(rest.T)
    )


def unpack_fractions(r, t) -> np.ndarray:
    n = len(t)
    period = np.frombuffer(r.read(read_u32(r) * 8), "<f8")
    fine = np.unpackbits(np.frombuffer(unpack_bytes(r), "u1"), count=n).view("?")
    lead = unpack_array(r, "i4").astype("i8")
    rest = unpack_array(r, "i4").reshape(9, n).T.astype("i8")
    grid = _grid(t)
    grid[fine] = 262144
    clock = _Clock(t)
    across, down = clock.advance(grid, period)
    g = grid[clock.order, 0]
    a = np.empty((n, 10), "i8")
    a[clock.order, 0] = running_sum(lead + down, g) % g
    a[:, 1:] = rest + across
    return ((np.cumsum(a, axis=1) % grid) / grid).astype("f4")


def running_sum(steps, grid):
    """Cumulative sum that starts again wherever the grid of the fractions changes."""
    z = np.cumsum(steps)
    start = np.flatnonzero(np.r_[True, grid[1:] != grid[:-1]])
    return z - np.repeat(np.r_[0, z[start[1:] - 1]], np.diff(np.r_[start, len(grid)]))


# Charge injection -----------------------------------------------------------


def _injection_inputs(t, s, gates, transit_id):
    x = np.ascontiguousarray
    return x(t, "i8"), x(s, "f4"), x(gates, "i4"), x(transit_id, "i8")


def injection_words(t, s, gates, transit_id, distance):
    """Native prediction from detector row, gate and pixel phase.

    A word has its high bit set if it is the plain value. Otherwise it holds a pixel
    count and a fraction, both zigzag coded. The signs of the input come back as indices.
    """
    bits = distance.view("u4")
    signs = np.flatnonzero(bits.ravel() >> 31)
    if len(signs):
        distance = (bits & np.uint32(0x7FFFFFFF)).view("f4")
    inputs = _injection_inputs(t, s, gates, transit_id)
    return _rs.encode_injection(*inputs, np.ascontiguousarray(distance, "f4"), get_threads()), signs


def restore_injection(t, s, gates, transit_id, words, signs) -> np.ndarray:
    inputs = _injection_inputs(t, s, gates, transit_id)
    distance = _rs.decode_injection(*inputs, np.ascontiguousarray(words, "u4"), get_threads())
    if signs is not None:
        distance.view("u4").flat[signs.astype(np.intp)] |= np.uint32(0x80000000)
    return distance


def pack_injection(t, s, gates, transit_id, distance, m) -> bytes:
    """Plain values, pixel counts and fractions in separate streams."""
    words, signs = injection_words(t, s, gates, transit_id, distance)
    plain = words >= 0x80000000
    out = bytearray(b"S" + pack_array(signs.astype("u8")) if len(signs) else b"0")
    # The sky mapper is nearly always plain, the other CCDs only without a scan angle.
    if plain[:, 0].all():
        out += b"1"
    else:
        out += b"0" + pack_bytes_tight(np.packbits(plain[:, 0]).tobytes())
    out += pack_bytes_tight(np.packbits((plain[:, 1:] ^ ~m[:, 1:]).T).tobytes())
    out += pack_array((words[plain] & 0x7FFFFFFF).astype("u4"))
    rest = words.T[~plain.T]
    pixels = ((rest >> 20) & 2047).astype("u2")
    fraction = (rest & ((1 << 20) - 1)).astype("u4")
    out += pack_array(((pixels >> 1) ^ (-(pixels & 1))).astype("i2"))
    out += pack_array(((fraction >> 1) ^ (-(fraction & 1))).astype("i4"))
    return bytes(out)


def unpack_injection(r, t, s, gates, transit_id, m) -> np.ndarray:
    n = len(t)

    def bits(count):
        return np.unpackbits(np.frombuffer(unpack_bytes(r), "u1"), count=count).view("?")

    signs = unpack_array(r, "u8") if r.read(1) == b"S" else None
    kind = r.read(1)
    plain = np.empty((n, 10), "?")
    if kind == b"1":
        plain[:, 0] = True
    else:
        assert kind == b"0"
        plain[:, 0] = bits(n)
    plain[:, 1:] = bits(n * 9).reshape(9, n).T ^ ~m[:, 1:]
    words = np.empty((n, 10), "u4")
    words[plain] = unpack_array(r, "u4") | np.uint32(0x80000000)
    pixels = unpack_array(r, "i2").astype("i4")
    fraction = unpack_array(r, "i4")
    pixels = ((pixels << 1) ^ (pixels >> 31)).view("u4")
    fraction = ((fraction << 1) ^ (fraction >> 31)).view("u4")
    words.T[~plain.T] = (pixels << 20) | fraction
    return restore_injection(t, s, gates, transit_id, words, signs)
