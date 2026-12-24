"""Errors of the along-scan positions.

``centroid_pos_error_al`` is the error of the image fit times the cosine of the field
angle and a calibration of the along-scan scale. In the astrometric field a constant
variance per group of magnitude, gate, detector row and time is added. What remains is
the rounding of the last digit.
"""

from __future__ import annotations

import io

import numpy as np

from novasaur import _novasaur_rs as _rs

from .arithmetic import argsort, group_sum, groups, row_sum, solve
from .streams import (
    NAN32,
    pack_adaptive,
    pack_array_tight,
    pack_bools,
    pack_exceptions,
    unpack_adaptive,
    unpack_array,
    unpack_bools,
    unpack_exceptions,
)
from .tasks import get_threads

# Time cells of the scale calibration, and of the added variance, in ns.
_SCALE_CELL = 10**12
_VARIANCE_CELL = 10**13
# Uncertainty of the input in units of its last digit, as a variance.
_INPUT_VARIANCE = 0.01


class _Model:
    def __init__(self, error_al, m, gates, transit_id, t, zeta, g_mag, rate):
        self.error_al, self.m, self.t, self.zeta, self.rate = error_al, m, t, zeta, rate
        group = ((transit_id >> 12) & 15).astype("i8")
        # The magnitude in whole steps, with all stars brighter than 8 in one class.
        g_mag = np.clip(np.floor(np.nan_to_num(g_mag, nan=18.0)).astype("i8"), 0, 22)
        self.g_mag = np.clip(g_mag, 7, 20)
        self.group, self.gates = group, np.clip(gates, 0, 15).astype("i8")

    def scale_terms(self):
        j = np.flatnonzero(self.m[:, 0])
        zeta = np.nan_to_num(self.zeta.astype("f8"), nan=0.0)
        cosine = 1 - 0.5 * np.deg2rad(zeta) ** 2
        t = self.t[j, 0]
        cells, _, ix, _ = groups(t // _SCALE_CELL)
        x = (t % _SCALE_CELL).astype("f8") / _SCALE_CELL - 0.5
        x = x - group_sum(ix, x)[ix] / np.bincount(ix)[ix]
        return j, cosine, len(cells), ix, np.column_stack((np.ones(len(j)), x * 25, zeta[j]))

    def fit_scale(self, words):
        """Calibrate the scale in the sky mapper, where no variance is added."""
        j, cosine, cells, ix, terms = self.scale_terms()
        y = words.view("f4")[j, 0].astype("f8")
        y = y / np.maximum(self.error_al[j, 0].astype("f8"), 1e-20) / cosine[j]
        y = np.nan_to_num((y - 1) * 1e7, nan=0.0).clip(-2000.0, 2000.0)
        a, b = np.zeros((cells, 3, 3)), np.zeros((cells, 3))
        w = np.ones(len(j))
        for _ in range(4):
            for i in range(3):
                b[:, i] = np.bincount(ix, weights=w * terms[:, i] * y)
                for k in range(i + 1):
                    a[:, i, k] = a[:, k, i] = np.bincount(ix, weights=w * terms[:, i] * terms[:, k])
            coef = solve(a + np.diag([1e-9, 0.01, 0.01]), b)
            w = 1 / (1 + ((y - row_sum(terms * coef[ix])) / 0.8) ** 2)
        coef = np.rint(coef * 128).astype("i4")
        self.set_scale(coef)
        return pack_array_tight(coef.T)

    def set_scale(self, coef):
        j, cosine, _, ix, terms = self.scale_terms()
        self.scale = np.ones(len(self.m))
        self.scale[j] = cosine[j] * (1 + 1e-7 * row_sum(terms * coef[ix]) / 128)

    def column(self, c, j):
        """The input error and the scale of the rows ``j`` of a CCD."""
        error = np.nan_to_num(self.error_al[j, c].astype("f8"), nan=0.0)
        scale = self.scale[j]
        if c:
            # The field angle moves on after the sky mapper.
            dt = (self.t[j, c] - self.t[j, 0]) * 1e-9
            dz = np.nan_to_num(self.rate[j].astype("f8") * dt * 0.1768 / 3600)
            scale = scale * (1 - np.deg2rad(self.zeta[j].astype("f8")) * np.deg2rad(dz))
        return error, scale

    def variance_groups(self, c, j):
        """An order of the rows, the cuts between the groups, and the group without its time."""
        cell = self.t[j, c] // _VARIANCE_CELL
        kind = (self.group[j] * 16 + self.gates[j, c]) * 24 + self.g_mag[j]
        key = kind * (cell.max() - cell.min() + 1) + cell - cell.min()
        order = argsort(key)
        cuts = np.r_[0, np.flatnonzero(np.diff(key[order])) + 1, len(j)]
        return order, cuts, kind[order[cuts[:-1]]]


def _fit_variance(excess, error, cuts, kind):
    """Added variance per group. Neighbouring groups share a value if the rounding allows it.

    Returns which groups start a new value, and the values. The rows are in group order.
    """
    median = _rs.segmented_median(np.ascontiguousarray(excess), np.ascontiguousarray(cuts, "i8"), get_threads())
    median = np.nan_to_num(median, nan=0.0).astype("f4")
    length = np.diff(cuts)
    variance = np.minimum.reduceat(error * error, cuts[:-1])
    tolerance = 64.0 * 1.0e-7 * (variance + abs(median)) / np.sqrt(length)
    step = abs(np.diff(median.astype("f8")))
    new = np.r_[True, (np.diff(kind) != 0) | (step >= np.maximum(tolerance[1:], tolerance[:-1]))]
    starts = np.flatnonzero(new)
    at = np.cumsum(new) - 1
    # Start from the most precise group and weight all rows by their float precision.
    best = np.minimum.reduceat(tolerance, starts)[at]
    count = len(tolerance)
    pivot = np.minimum.reduceat(np.where(tolerance == best, np.arange(count), count), starts)
    value = median[pivot].astype("f8")
    row = np.repeat(at, length)
    for _ in range(3):
        unit = 1e-7 * np.maximum(error**2 + value[row], 1.0e-8)
        residual = (excess - value[row]) / unit
        w = 1.0 / ((unit**2) * (1.0 + (residual / 2.0) ** 2))
        value = np.bincount(row, weights=excess * w) / np.bincount(row, weights=w)
    return new, np.nan_to_num(value, nan=0.0).astype("f4")


class _Rounded:
    """Expected float words and the distance of the exact value to the rounding boundary."""

    def __init__(self, value):
        self.value = value
        expected = value.astype("f4")
        self.words = expected.view("u4")
        self.spacing = np.spacing(expected)
        self.side = np.where(value >= expected, 1, -1).astype("i4")
        self.distance = abs((value - expected) / self.spacing)

    def contexts(self, error, ambiguous, count, g_mag):
        """Contexts of the adaptive coder. ``count`` is the size of the variance group."""
        ratio = np.abs(np.spacing(error.astype("f4")) * error / (np.maximum(self.value, 1e-9) * self.spacing))
        ratio = ratio * ambiguous
        margin = (0.5 - self.distance) / np.sqrt(np.clip(ratio, 0.01, 3.0) ** 2 + _INPUT_VARIANCE)
        near = np.rint(np.nan_to_num(margin) * 32).clip(-24, 167).astype("i8") + 24
        noise = np.clip(np.rint(np.nan_to_num(ratio) * 8), 0, 31) + 32 * ambiguous
        return near, count * 24 + near // 8, noise, count * 16 + g_mag - 7


def _native(error_al, m, gates, transit_id, t, zeta, g_mag, rate):
    x = np.ascontiguousarray
    return (
        x(error_al, "f4"), x(m, "u1"), x(gates, "i4"), x(transit_id, "i8"), x(t, "i8"), x(zeta, "f4"),
        x(g_mag, "f4"), x(rate, "f4"),
    )


def pack_centroid_error(error, error_al, m, gates, transit_id, t, zeta, g_mag, rate, grid=None) -> bytes:
    """Column ``centroid_pos_error_al``. ``grid`` holds the exact pixel units of the input.

    With a grid the residuals go through the adaptive coder. Without one, as in the
    default level, the extension codes the column.
    """
    if grid is None:
        inputs = _native(error_al, m, gates, transit_id, t, zeta, g_mag, rate)
        return _rs.encode_centroid_error(np.ascontiguousarray(error, "f4"), inputs)
    ambiguous = None
    if grid is not None:
        error_al, ambiguous = grid.refine(error_al)
    words = error.view("u4")
    out = bytearray(pack_exceptions(words[~m], np.full((~m).sum(), NAN32, "u4")))
    model = _Model(error_al, m, gates, transit_id, t, zeta, g_mag, rate)
    out += model.fit_scale(words)
    for c in range(10):
        j = np.flatnonzero(m[:, c])
        if not len(j):
            continue
        x, scale = model.column(c, j)
        value, count = x * scale, np.zeros(len(j), "i8")
        if c:
            order, cuts, kind = model.variance_groups(c, j)
            excess = (words.view("f4")[j, c].astype("f8") / scale) ** 2 - x**2
            new, shared = _fit_variance(excess[order], x[order], cuts, kind)
            out += pack_bools(new) + pack_array_tight(shared)
            value = _add_variance(x, order, cuts, new, shared) * scale
            count[order] = _group_size(cuts)
        if grid is None:
            expected, side, order = _rs.rounding_order(value, x, _INPUT_VARIANCE)
            difference = (words[j, c] - expected.view("u4")).view("i4") * side
            out += pack_array_tight(difference[order])
        else:
            near = _Rounded(value)
            contexts = near.contexts(x, ambiguous[j, c], count, model.g_mag[j])
            out += pack_adaptive((words[j, c] - near.words).view("i4") * near.side, 128, *contexts)
    return bytes(out)


def unpack_centroid_error(data, error_al, m, gates, transit_id, t, zeta, g_mag, rate, grid=None) -> np.ndarray:
    if grid is None:
        inputs = _native(error_al, m, gates, transit_id, t, zeta, g_mag, rate)
        return _rs.decode_centroid_error(bytes(data), inputs).view("f4")
    ambiguous = None
    if grid is not None:
        error_al, ambiguous = grid.refine(error_al)
    r = io.BytesIO(data)
    words = np.full(m.shape, NAN32, "u4")
    absent = words[~m]
    unpack_exceptions(r, absent)
    words[~m] = absent
    model = _Model(error_al, m, gates, transit_id, t, zeta, g_mag, rate)
    model.set_scale(unpack_array(r, "i4").reshape(3, -1).T)
    for c in range(10):
        j = np.flatnonzero(m[:, c])
        if not len(j):
            continue
        x, scale = model.column(c, j)
        value, count = x * scale, np.zeros(len(j), "i8")
        if c:
            order, cuts, _ = model.variance_groups(c, j)
            value = _add_variance(x, order, cuts, unpack_bools(r), unpack_array(r, "f4")) * scale
            count[order] = _group_size(cuts)
        if grid is None:
            expected, side, order = _rs.rounding_order(value, x, _INPUT_VARIANCE)
            difference = unpack_array(r, "i4") * side[order]
            words[j[order], c] = expected.view("u4")[order] + difference.view("u4")
        else:
            near = _Rounded(value)
            contexts = near.contexts(x, ambiguous[j, c], count, model.g_mag[j])
            difference = unpack_adaptive(r, 128, *contexts).astype("i4") * near.side
            words[j, c] = near.words + difference.view("u4")
    return words.view("f4")


def _add_variance(error, order, cuts, new, shared):
    added = np.empty_like(error)
    added[order] = np.repeat(shared[np.cumsum(new) - 1], np.diff(cuts))
    return np.sqrt(np.maximum(0.0, error**2 + added))


def _group_size(cuts):
    """Binary order of the group size for every row, in group order."""
    length = np.diff(cuts)
    return np.frexp(np.repeat(length, length).astype("f8"))[1].clip(0, 15)
