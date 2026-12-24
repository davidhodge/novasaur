"""Arithmetic that gives the same bits on every supported processor.

The decoder repeats each prediction of the encoder, so both must round alike.
Elementary functions therefore come from the extension instead of the system
library, and sums run in a fixed order, independent of BLAS and of the number
of threads.
"""

from __future__ import annotations

import math

import numpy as np

from novasaur import _novasaur_rs as _rs

from .tasks import get_threads

DEG2RAD = 0.017453292519943295
RAD2DEG = 57.29577951308232


def _f64(x) -> np.ndarray:
    return np.ascontiguousarray(x, dtype=np.float64)


# Elementary functions -------------------------------------------------------


def sincos(x) -> tuple[np.ndarray, np.ndarray]:
    return _rs.det_sincos(_f64(x), get_threads())


def cos(x) -> np.ndarray:
    return sincos(x)[1]


def atan2(y, x) -> np.ndarray:
    y, x = np.broadcast_arrays(_f64(y), _f64(x))
    return _rs.det_atan2(_f64(y), _f64(x), get_threads())


def asin(x) -> np.ndarray:
    return _rs.det_asin(_f64(x), get_threads())


def exp2(x) -> np.ndarray:
    return _rs.det_exp2(_f64(x), get_threads())


def log2(x) -> np.ndarray:
    return _rs.det_log2(_f64(x), get_threads())


def pow10(x) -> np.ndarray:
    return _rs.det_pow10(_f64(x), get_threads())


def hypot(x, y) -> np.ndarray:
    x, y = np.broadcast_arrays(_f64(x), _f64(y))
    return _rs.det_hypot(_f64(x), _f64(y), get_threads())


# Sums and fits --------------------------------------------------------------


def mean(x) -> float:
    """Mean from the exactly rounded sum."""
    return float(math.fsum(np.asarray(x, dtype=np.float64).tolist()) / len(x))


def row_sum(x):
    """Sum of the columns of each row, added from left to right."""
    total = x[:, 0]
    for k in range(1, x.shape[1]):
        total = total + x[:, k]
    return total


def group_sum(group, values, count=0):
    """Sum of ``values`` per group, added in row order. At least ``count`` groups."""
    return _rs.group_sum(np.ascontiguousarray(group, "i8"), _f64(values), count)


def segment_sum(x, starts):
    """``np.add.reduceat(x, starts)`` of one column, in the order of additions of NumPy 2."""
    return _rs.segment_sum(_f64(x), np.ascontiguousarray(starts, "i8"))


def cross(a, b):
    """Vector product along the last axis."""
    a, b = np.broadcast_arrays(a, b)
    return np.stack(
        [a[..., i] * b[..., j] - a[..., j] * b[..., i] for i, j in ((1, 2), (2, 0), (0, 1))], axis=-1
    )


def quantiles_f32(x, shares):
    """Quantiles of a float32 array, interpolated linearly between its sorted values."""
    x = np.sort(x)
    out = []
    for share in shares:
        at = (len(x) - 1) * share
        low = math.floor(at)
        t = at - low
        a, b = x[low], x[min(low + 1, len(x) - 1)]
        step = float(b - a)
        out.append(float(b) - step * (1 - t) if t >= 0.5 else float(a) + step * t)
    return np.array(out, "f8")


def dot3(a, b):
    """Row-wise scalar product of two arrays of 3-vectors."""
    return a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1] + a[:, 2] * b[:, 2]


def solve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve one or a stack of linear systems by elimination with partial pivoting."""
    a, b = _f64(a), _f64(b)
    if a.ndim == 2 and b.ndim == 1:
        return _rs.det_solve(a[None, :, :], b[None, :], get_threads())[0]
    if a.ndim == 3 and b.ndim == 2:
        return _rs.det_solve(a, b, get_threads())
    raise ValueError(f"Unsupported shapes {a.shape} and {b.shape}")


def least_squares(x, y, ridge=1.0e-12, weights=None) -> np.ndarray:
    """Coefficients of ``y`` on the columns of ``x``, from sums in row order."""
    return _rs.fit_linear(_f64(x), _f64(y), ridge, None if weights is None else _f64(weights))


def predict(x, coef) -> np.ndarray:
    """Matrix product of the columns of ``x`` with coefficients, added in column order."""
    return _rs.predict_linear(_f64(x), _f64(coef))


def grouped_least_squares(y, x, group, weight):
    """Weighted least squares per group, with a small ridge."""
    size = x.shape[1]
    a = np.zeros((group.max() + 1, size, size))
    b = np.zeros((group.max() + 1, size))
    for i in range(size):
        xw = x[:, i] * weight
        b[:, i] = np.bincount(group, xw * y)
        for j in range(i + 1):
            a[:, i, j] = a[:, j, i] = np.bincount(group, xw * x[:, j])
    return solve(a + np.eye(size) * 1.0e-8, b)


def crossed_fit(y, x, group, u, source, count, floors, first):
    """Alternate robust linear fits: ``x`` per group and ``u`` per source.

    ``count`` is the number of rows of each source. Every entry of ``floors`` is one
    round, with that scale for the weights.
    """
    return _rs.crossed_fit(
        _f64(y), np.ascontiguousarray(x), np.ascontiguousarray(group, dtype="i8"), int(group.max()) + 1,
        np.ascontiguousarray(u), np.ascontiguousarray(source, dtype="i8"),
        np.ascontiguousarray(count, dtype="i8"), [float(f) for f in floors], first,
    )


def weighted_sum(features, weights, start=None) -> np.ndarray:
    """Add ``f * w`` to ``start`` over the features in order.

    Without ``start`` the sum begins at zero, and NaN and infinities count as zero.
    """
    cols = []
    for f in features:
        f = np.ascontiguousarray(f)
        cols.append(f if f.dtype in (np.float64, np.float32, np.bool_) else f.astype("f8"))
    if start is not None:
        start = np.ascontiguousarray(start, "f8")
    return _rs.weighted_sum(cols, [float(w) for w in weights], start, get_threads())


# Order and groups -----------------------------------------------------------

_SORTABLE = (np.dtype("i8"), np.dtype("i4"), np.dtype("f8"), np.dtype("f4"))


def argsort(x: np.ndarray) -> np.ndarray:
    """``np.argsort(x, kind="stable")`` for one dimension."""
    x = np.ascontiguousarray(x)
    if x.ndim != 1 or x.dtype not in _SORTABLE:
        return np.argsort(x, kind="stable")
    return _rs.argsort(x)


def lexsort(minor: np.ndarray, major: np.ndarray) -> np.ndarray:
    """``np.lexsort((minor, major))`` for two keys of one dimension."""
    o = argsort(minor)
    return o[argsort(major[o])]


def _whole(key: np.ndarray) -> np.ndarray | None:
    key = np.ascontiguousarray(key)
    if key.ndim != 1 or key.dtype.kind not in "iuf" or key.dtype == np.uint64:
        return None
    k = key.astype("i8", copy=False)
    return k if key.dtype.kind != "f" or np.array_equal(k, key) else None


def rank(key: np.ndarray) -> np.ndarray:
    """``np.unique(key, return_inverse=True)[1]`` for one dimension."""
    k = _whole(key)
    return np.unique(key, return_inverse=True)[1] if k is None else _rs.unique(k)[2]


def groups(key: np.ndarray):
    """Distinct keys, their first rows, the group of every row and the group sizes."""
    if key.dtype != np.int64 or key.ndim != 1:
        return np.unique(key, return_index=True, return_inverse=True, return_counts=True)
    return _rs.unique(np.ascontiguousarray(key))


def runs(key: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First row of each run of equal values, and the run of every row."""
    new = key[1:] != key[:-1]
    return np.r_[0, 1 + np.flatnonzero(new)], np.r_[0, np.cumsum(new)]
