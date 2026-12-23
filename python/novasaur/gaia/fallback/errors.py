"""The three error columns, for files with missing colours.

Each value is predicted as a power of two from the image errors already known in its row.
The powers and logarithms are NumPy's own, not the portable ones of ``arithmetic``.
That is part of the format.
"""

from __future__ import annotations

import io
import warnings

import numpy as np

from novasaur import _novasaur_rs as _rs

from ..arithmetic import argsort, least_squares
from ..streams import (
    NAN32,
    pack_array_tight,
    pack_bools,
    pack_bytes,
    pack_exceptions,
    unpack_array,
    unpack_bools,
    unpack_bytes,
    unpack_exceptions,
)
from ..tasks import get_threads

# CCDs from the middle of the field outwards, the sky mapper last.
_ORDER = (4, 5, 3, 6, 2, 7, 8, 9, 1, 0)
_MAGNITUDES = np.array([14.0, 16.0, 18.0, 19.0, 20.0], dtype="f8")
_PRIOR_WEIGHT = 0.25


def _magnitude_class(g_mag):
    return np.searchsorted(_MAGNITUDES, np.nan_to_num(g_mag, nan=18.0)).astype("i8")


def _positive(x):
    return np.isfinite(x) & (x > 0)


def _log2(x, ok):
    """Logarithm of the values marked ``ok``, and 0 elsewhere."""
    return np.where(ok, np.log2(np.where(ok, x.astype("f8"), 1.0)), 0.0)


def _power(x):
    """Expected float32 words for a base-2 logarithm."""
    return np.exp2(np.clip(x, -100.0, 100.0)).astype("f4").view("u4")


def _by_magnitude(g_mag):
    return _rs.argsort_f32(np.ascontiguousarray(g_mag, dtype="f4"), get_threads())


def _difference(actual, expected):
    return (actual - expected).view("i4")


def _in_order(values, order):
    out = np.empty(len(values), values.dtype)
    out[order] = values
    return out


# Along-scan image error -----------------------------------------------------


class _AlongScan:
    """Level of each row plus an offset per CCD, detector row, gate and magnitude class."""

    def __init__(self, coef, table, cell, g_mag, source):
        x = np.clip((np.nan_to_num(g_mag.astype("f8"), nan=18.0) - 18.0) / 5.0, -4.0, 4.0)
        self.prior = np.zeros_like(x)
        for c in coef:
            self.prior = self.prior * x + float(c)
        self.offset = np.column_stack([table[c, cell[:, c]].astype("f8") for c in range(10)])
        self.g_mag, self.source = g_mag, source
        self.sum, self.count = np.zeros(len(x)), np.zeros(len(x))

    def expect(self, c):
        level = self.prior
        if c != _ORDER[0]:
            level = (self.sum + _PRIOR_WEIGHT * self.prior) / (self.count + _PRIOR_WEIGHT)
        return _power(level + self.offset[:, c])

    def repeats(self, ok):
        """Whether a row has the source of the row before, and the order of the first stream."""
        source = self.source[ok]
        same = np.r_[False, source[1:] == source[:-1]]
        order = _rs.lexsort_f32_u8(
            np.ascontiguousarray(self.g_mag[ok], dtype="f4"), same.view("u1"), get_threads()
        )
        return same, order

    def learn(self, c, values, present):
        if 2 <= c <= 9:
            ok = present & _positive(values)
            self.sum = np.where(ok, self.sum + (_log2(values, ok) - self.offset[:, c]), self.sum)
            self.count = np.where(ok, self.count + 1.0, self.count)


def _cells(group, gates, g_mag):
    gate = np.clip(gates, 0, 12).astype("i8")
    return (group.astype("i8")[:, None] * 13 + gate) * 6 + _magnitude_class(g_mag)[:, None]


def _pack_words(x):
    # Pages of this size suit residuals that are sorted by magnitude.
    return pack_array_tight(x, page_size=32768 if x.size > 32768 else None)


def pack_error_al(error, m, gates, group, g_mag, source) -> bytes:
    words = error.view("u4")
    blank = words == NAN32
    odd = np.flatnonzero(blank & m)
    present = ~blank
    ok = present & _positive(error)
    level = np.where(ok, np.log2(np.where(ok, error.astype("f8"), 1.0)), np.nan)
    with warnings.catch_warnings():
        # A row without any value has no mean.
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(level[:, 2:9], axis=1)
    known = np.isfinite(g_mag) & np.isfinite(mean)
    if known.sum() >= 10:
        x = np.clip((g_mag[known].astype("f8") - 18.0) / 5.0, -4.0, 4.0)
        coef = least_squares(np.vander(x, 6), mean[known]).astype("f4")
    else:
        coef = np.zeros(6, "f4")
    table = _rs.error_offset_table(
        np.ascontiguousarray(level), np.ascontiguousarray(ok).view("u1"), np.ascontiguousarray(mean),
        group.astype("i8"), np.ascontiguousarray(np.clip(gates, 0, 12), dtype="i8"),
        _magnitude_class(g_mag), get_threads(),
    )
    out = bytearray(pack_bools(blank[~m]) + pack_array_tight(odd.astype("u8")))
    out += coef.tobytes() + pack_bytes(table.tobytes())
    model = _AlongScan(coef, table, _cells(group, gates, g_mag), g_mag, source)
    for c in _ORDER:
        k = present[:, c]
        if not k.any():
            out += pack_array_tight(np.empty(0, "i4"))
            continue
        d = _difference(words[k, c], model.expect(c)[k])
        if c == _ORDER[0]:
            # Follow the source from transit to transit.
            same, order = model.repeats(k)
            d = np.where(same, _difference(d.view("u4"), np.roll(d, 1).view("u4")), d)
        else:
            order = _by_magnitude(g_mag[k])
        out += _pack_words(d[order])
        model.learn(c, error[:, c], k)
    return bytes(out)


def unpack_error_al(data, m, gates, group, g_mag, source) -> np.ndarray:
    r = io.BytesIO(data)
    present = np.ones(m.shape, "?")
    present[~m] = ~unpack_bools(r)
    present.ravel()[unpack_array(r, "u8").astype(np.intp)] = False
    coef = np.frombuffer(r.read(24), "f4")
    table = np.frombuffer(unpack_bytes(r), "f4").reshape(10, -1)
    model = _AlongScan(coef, table, _cells(group, gates, g_mag), g_mag, source)
    words = np.full(m.shape, NAN32, "u4")
    for c in _ORDER:
        d = unpack_array(r, "i4")
        k = present[:, c]
        if not k.any():
            continue
        if c == _ORDER[0]:
            same, order = model.repeats(k)
            total = np.cumsum(_in_order(d, order).view("u4").astype("u8"))
            starts = np.flatnonzero(~same)
            before = np.r_[np.uint64(0), total[starts[1:] - 1]]
            d = (total - before[np.cumsum(~same) - 1]).astype("u4")
        else:
            d = _in_order(d, _by_magnitude(g_mag[k])).view("u4")
        words[k, c] = model.expect(c)[k] + d
        model.learn(c, words[:, c].view("f4"), k)
    return words.view("f4")


# Across-scan image error ----------------------------------------------------


class _AcrossScan:
    def __init__(self, error_al, transit_id, g_mag, g_class):
        self.error_al, self.g_mag = error_al, g_mag
        self.known = _positive(error_al)
        # Files have the sky mapper always, and the other CCDs for bright stars only.
        self.expected = np.zeros(error_al.shape, "?")
        self.expected[:, 0] = True
        self.expected[:, 1:] = (g_class[:, None] < 2) & np.isfinite(error_al[:, 1:])
        group = ((transit_id >> 12) & 15).astype("i8")
        self.cell = (group * 4 + np.clip(g_class, 0, 3).astype("i8")) * 6 + _magnitude_class(g_mag)
        self.sum, self.count = np.zeros(len(g_mag)), np.zeros(len(g_mag))

    def expect_sky_mapper(self, table):
        return _power(_log2(self.error_al[:, 0], self.known[:, 0]) + table[self.cell].astype("f8"))

    def expect(self, c, ratio):
        along = _log2(self.error_al[:, c], self.known[:, c]) + float(ratio)
        return _power(np.where(self.count > 0, self.sum / np.maximum(self.count, 1.0), along))

    def learn(self, values, present):
        ok = present & _positive(values)
        self.sum = np.where(ok, self.sum + _log2(values, ok), self.sum)
        self.count = np.where(ok, self.count + 1.0, self.count)


def _sky_mapper_table(model, error, k):
    """Median ratio of both errors per detector row, window class and magnitude class."""
    table = np.full(16 * 4 * 6, 1.8, "f4")
    if k.any():
        ratio = np.log2(error[k, 0].astype("f8")) - np.log2(model.error_al[k, 0].astype("f8"))
        table[:] = np.median(ratio)
        cell = model.cell[k]
        order = np.lexsort((ratio, cell))
        cell, ratio = cell[order], ratio[order]
        cuts = np.r_[0, np.flatnonzero(np.diff(cell)) + 1, len(cell)]
        table[cell[cuts[:-1]]] = ratio[cuts[:-1] + np.diff(cuts) // 2]
    return table


def pack_error_ac(error, error_al, transit_id, g_mag, g_class) -> bytes:
    words = error.view("u4")
    present = words != NAN32
    model = _AcrossScan(error_al, transit_id, g_mag, g_class)
    usable = present & _positive(error) & model.known
    table = _sky_mapper_table(model, error, usable[:, 0])
    odd = np.flatnonzero(present.ravel() != model.expected.ravel())
    out = bytearray(pack_array_tight(odd.astype("u8")) + pack_bytes(table.tobytes()))

    def residuals(c, expected):
        k = present[:, c]
        if not k.any():
            return pack_array_tight(np.empty(0, "i4"))
        return pack_array_tight(_difference(words[k, c], expected[k])[_by_magnitude(g_mag[k])])

    out += residuals(0, model.expect_sky_mapper(table))
    ratios = np.full(9, 1.35, "f4")
    for c in range(1, 10):
        k = usable[:, c]
        if k.any():
            ratios[c - 1] = np.median(np.log2(error[k, c].astype("f8") / error_al[k, c].astype("f8")))
    out += ratios.tobytes()
    for c in range(1, 10):
        out += residuals(c, model.expect(c, ratios[c - 1]))
        model.learn(error[:, c], present[:, c])
    return bytes(out)


def unpack_error_ac(data, error_al, transit_id, g_mag, g_class) -> np.ndarray:
    r = io.BytesIO(data)
    model = _AcrossScan(error_al, transit_id, g_mag, g_class)
    present = model.expected
    present.ravel()[unpack_array(r, "u8").astype(np.intp)] ^= True
    table = np.frombuffer(unpack_bytes(r), "f4")
    words = np.full(present.shape, NAN32, "u4")

    def restore(c, expected):
        k = present[:, c]
        d = unpack_array(r, "i4")
        if k.any():
            words[k, c] = expected[k] + _in_order(d, _by_magnitude(g_mag[k])).view("u4")

    restore(0, model.expect_sky_mapper(table))
    ratios = np.frombuffer(r.read(36), "f4")
    for c in range(1, 10):
        restore(c, model.expect(c, ratios[c - 1]))
        model.learn(words[:, c].view("f4"), present[:, c])
    return words.view("f4")


# Error of the along-scan position -------------------------------------------


def _ordered(x):
    """float32 words as unsigned integers in numerical order."""
    u = x.view("u4")
    return np.where(u >> np.uint32(31), ~u, u ^ np.uint32(0x80000000))


def _from_ordered(o):
    return np.where(o >> np.uint32(31), o ^ np.uint32(0x80000000), ~o)


class _CentroidError:
    """A scale per 1000 s from the sky mapper, and a variance per calibration unit and time."""

    def __init__(self, error_al, m, gates, transit_id, t, zeta, g_mag):
        self.error_al, self.m, self.gates, self.t = error_al, m, gates, t
        self.cosine = 1.0 - 0.5 * (zeta.astype("f8") * (np.pi / 180.0)) ** 2
        self.cosine[~np.isfinite(self.cosine)] = 1.0
        self.group = ((transit_id >> 12) & 15).astype("i8")
        self.magnitude = np.clip(np.floor(np.nan_to_num(g_mag, nan=18.0)).astype("i8"), 0, 22)

    @staticmethod
    def _cut(key):
        order = argsort(key)
        key = key[order]
        return order, np.r_[0, np.flatnonzero(np.diff(key)) + 1, len(key)]

    def scale_groups(self):
        return self._cut(self.t[self.m[:, 0], 0] // 10**12)

    def expect_sky_mapper(self, scale, order, cuts):
        k = self.m[:, 0]
        spread = np.empty(int(k.sum()))
        spread[order] = np.repeat(scale, np.diff(cuts))
        return (self.error_al[k, 0].astype("f8") * spread * self.cosine[k]).astype("f4")

    def set_scale(self, sky_mapper):
        """Exact scale of each row, once the sky mapper is known."""
        x = self.error_al[:, 0]
        k = self.m[:, 0] & np.isfinite(x) & (x != 0) & np.isfinite(sky_mapper) & (sky_mapper != 0)
        self.scale = np.ones(len(x))
        self.scale[k] = sky_mapper[k].astype("f8") / x[k].astype("f8")

    def variance_groups(self, c):
        k = self.m[:, c]
        time = self.t[k, c] // 10**13
        time = (time - time.min()).astype("i8")
        unit = self.group[k] * 16 + np.clip(self.gates[k, c], 0, 15).astype("i8")
        unit = unit * 24 + self.magnitude[k]
        order, cuts = self._cut(unit * (int(time.max()) + 1) + time)
        return order, cuts, unit[order][cuts[:-1]]

    def image(self, c):
        return np.nan_to_num(self.error_al[self.m[:, c], c].astype("f8"), nan=0.0)

    def expect(self, c, new, values, order, cuts):
        x = self.image(c)
        added = np.empty(len(x))
        added[order] = np.repeat(values[np.cumsum(new) - 1].astype("f8"), np.diff(cuts))
        return (np.sqrt(np.maximum(added + x**2, 0.0)) * self.scale[self.m[:, c]]).astype("f4")


def _merge(values, units):
    """Join neighbouring groups of a calibration unit that have nearly the same variance."""
    new, kept = np.zeros(len(values), "?"), []
    last, last_unit = -1e30, -1
    for i, value in enumerate(values):
        if not np.isfinite(value):
            value = 0.0
        if units[i] != last_unit or abs(value - last) > 1e-4 * max(abs(last), 1e-4):
            new[i] = True
            last, last_unit = value, units[i]
            kept.append(value)
    return new, np.array(kept, "f4")


def _median(values, order, cuts):
    return _rs.segmented_median(np.ascontiguousarray(values[order]), cuts.astype("i8"), get_threads())


def pack_centroid_error(error, *inputs) -> bytes:
    model = _CentroidError(*inputs)
    m, error_al = model.m, model.error_al
    out = bytearray(pack_exceptions(error.view("u4")[~m], np.full(int((~m).sum()), NAN32, "u4")))

    def residuals(values, expected, order):
        return pack_array_tight((_ordered(values) - _ordered(expected)).view("i4")[order])

    k = m[:, 0]
    if k.any():
        x = error_al[k, 0]
        x = np.where(np.isfinite(x) & (x != 0), x.astype("f8"), 1.0)
        order, cuts = model.scale_groups()
        scale = _median((error[k, 0].astype("f8") / x) / model.cosine[k], order, cuts)
        out += pack_array_tight(scale)
        out += residuals(error[k, 0], model.expect_sky_mapper(scale, order, cuts), order)
    else:
        out += pack_array_tight(np.empty(0, "f8")) + pack_array_tight(np.empty(0, "i4"))
    model.set_scale(error[:, 0])
    for c in range(1, 10):
        k = m[:, c]
        if not k.any():
            out += pack_bools(np.empty(0, "?")) + 2 * pack_array_tight(np.empty(0, "i4"))
            continue
        order, cuts, units = model.variance_groups(c)
        added = (error[k, c].astype("f8") / model.scale[k]) ** 2 - model.image(c) ** 2
        new, values = _merge(_median(added, order, cuts), units)
        out += pack_bools(new) + pack_array_tight(values)
        out += residuals(error[k, c], model.expect(c, new, values, order, cuts), order)
    return bytes(out)


def unpack_centroid_error(data, *inputs) -> np.ndarray:
    model = _CentroidError(*inputs)
    m = model.m
    r = io.BytesIO(data)
    words = np.full(m.shape, NAN32, "u4")
    other = np.full(int((~m).sum()), NAN32, "u4")
    unpack_exceptions(r, other)
    words[~m] = other

    def restore(expected, d, order):
        return _from_ordered(_ordered(expected) + _in_order(d, order).view("u4"))

    scale, d = unpack_array(r, "f8"), unpack_array(r, "i4")
    if m[:, 0].any():
        order, cuts = model.scale_groups()
        words[m[:, 0], 0] = restore(model.expect_sky_mapper(scale, order, cuts), d, order)
    model.set_scale(words[:, 0].view("f4"))
    for c in range(1, 10):
        new, values, d = unpack_bools(r), unpack_array(r, "f4"), unpack_array(r, "i4")
        if m[:, c].any():
            order, cuts, _ = model.variance_groups(c)
            words[m[:, c], c] = restore(model.expect(c, new, values, order, cuts), d, order)
    return words.view("f4")
