"""Errors of the along-scan positions of one row group.

Each error is the image error times a scale of the row, plus a variance that
observations with the same calibration share. ``x`` stands for the image errors, ``y``
for the errors of the positions and ``v`` for the mask of the measured positions.
"""

from __future__ import annotations

import numpy as np

from ..arithmetic import argsort
from .row_group_streams import pack_numbers, unpack_columns, unzigzag32, zigzag32

_BITS = 1 << np.arange(10)
# Typical variance per CCD, for faint and in addition for bright images.
_FAINT = np.array([0, 0.00335, 0.00245, 0.00295, 0.0024, 0.00225, 0.0029, 0.0035, 0.0017, 0.00145])
_BRIGHT = np.array([0, 0.0078, 0.0055, 0.0045, 0.0042, 0.0052, 0.0034, 0.0034, 0.0042, 0.0042])
# The CCDs that follow a reference row. The other two are the references of a row.
_FOLLOWERS = [1, 2, 3, 5, 6, 7, 8, 9]
_PLAIN = np.uint32(1 << 31)


def _words(x):
    return x.astype("f4").view("u4")


def _by_table(y, x, gates, v, undo=False):
    """Residuals to the typical variances."""
    q = x.astype("f8")
    e = _FAINT + _BRIGHT * np.minimum(1, (q / 0.26) * np.sqrt(q / 0.26))
    e[:, 1:] = np.where(gates[:, 1:] > 0, 0.004, e[:, 1:])
    p = np.sqrt(q * q + e).astype("f4")
    p[~v] = np.nan
    return (unzigzag32(y).view("u4") + p.view("u4")).view("f4") if undo else zigzag32(y.view("u4") - p.view("u4"))


def _reference_rows(e, gates, transit_id, v):
    """The row in the middle of each group with the same calibration and variance ``e`` at AF4."""
    n = len(e)
    base = gates[:, 4] * 16 + ((transit_id >> 12) & 15)
    order = np.lexsort((e, base))
    jump = (np.diff(base[order]) != 0) | (abs(np.diff(e[order])) > 2.0e-8) | ~np.isfinite(e[order][1:])
    cuts = np.r_[0, np.flatnonzero(jump) + 1, n]
    size = np.diff(cuts)
    # Prefer rows with many positions, then those close to the middle.
    distance = (10 - v[order].sum(1)) * n + np.abs(np.arange(n) - np.repeat(cuts[:-1] + size // 2, size))
    best = np.repeat(np.minimum.reduceat(distance, cuts[:-1]), size)
    first = np.minimum.reduceat(np.where(distance == best, np.arange(n), n), cuts[:-1])
    reference = np.arange(n)
    reference[order] = np.repeat(order[first], size)
    return reference


def _by_reference(y, x, gates, v, transit_id, undo=False):
    """Residuals to the variances of a reference row."""
    out = _by_table(y, x, gates, v, undo)
    known = out if undo else y
    scale = known[:, :1].astype("f8") / x[:, :1]
    e = (known[:, 4].astype("f8") / scale[:, 0]) ** 2 - x[:, 4].astype("f8") ** 2
    reference = _reference_rows(e, gates, transit_id, v)
    follows = reference != np.arange(len(reference))
    pattern = v @ _BITS
    grouped = np.lexsort((pattern, follows))
    plain = np.argsort(pattern, kind="stable")
    if undo:
        y = y.copy()
        y[np.ix_(grouped, _FOLLOWERS)] = y[plain][:, _FOLLOWERS]
        out = known = _by_table(y, x, gates, v, True)
    square = x.astype("f8") ** 2
    added = (known[reference].astype("f8") / scale[reference]) ** 2 - square[reference]
    p = _words(np.sqrt(added + square) * scale)
    use = follows[:, None] & v & v[reference] & (np.arange(10) != 4) & (np.arange(10) != 0)
    z = unzigzag32(y).view("u4") + p if undo else zigzag32(y.view("u4") - p)
    out.view("u4")[use] = z[use]
    if not undo:
        out[np.ix_(plain, _FOLLOWERS)] = out[grouped][:, _FOLLOWERS]
    return out


def _by_scale(y, x, gates, v, t, transit_id, zeta, undo=False):
    """As ``_by_reference``, with the sky mapper and AF4 predicted as well.

    The sky mapper gives the scale of the row, which varies slowly with time. AF4 is
    stored as its added variance in steps of 2^-24, next to a small residual.
    """
    plain = np.argsort(v @ _BITS, kind="stable")
    rows = np.flatnonzero(v[:, 0])
    _, first, group = np.unique(t[rows, 0] // 10**12, return_index=True, return_inverse=True)
    reference = rows[first][group]
    cosine = 1.0 - 0.5 * (zeta.astype("f8") * (np.pi / 180)) ** 2
    cosine[~np.isfinite(cosine)] = 1.0
    order0 = np.lexsort((zeta, t[:, 0] // 10**12, v[:, 0]))
    order4 = np.lexsort((x[:, 4], t[:, 4] // 10**13, gates[:, 4], transit_id >> 12 & 15, v[:, 4]))
    if undo:
        out = y.copy()
        out[order0, 0] = y[plain, 0]
        out[order4, 4] = y[plain, 4]
        known = _by_table(out, x, gates, v, True)
    else:
        known = y
        out = _by_reference(y, x, gates, v, transit_id)
    scale = known[reference, 0].astype("f8") / x[reference, 0]
    p = (x[rows, 0].astype("f8") * scale * cosine[rows] / cosine[reference]).astype("f4")
    own = rows == reference
    p[own] = x[rows[own], 0]
    if undo:
        known[rows, 0] = (unzigzag32(out[rows, 0]).view("u4") + p.view("u4")).view("f4")
    else:
        out[rows, 0] = zigzag32(known[rows, 0].view("u4") - p.view("u4"))
    scale = known[:, 0].astype("f8") / x[:, 0]
    square = x[:, 4].astype("f8") ** 2
    if undo:
        added = out[:, 4] >> 8
    else:
        added = np.rint(((known[:, 4].astype("f8") / scale) ** 2 - square) * 2**24).astype("u4")
    p = _words(np.sqrt(added / (2**24) + square) * scale)
    if undo:
        rest = p + unzigzag32(out[:, 4] & 255).view("u4")
        known[:, 4] = np.where(out[:, 4] & _PLAIN, out[:, 4] ^ _PLAIN, rest).view("f4")
        out[:, [0, 4]] = _by_table(known, x, gates, v)[:, [0, 4]]
        return _by_reference(out, x, gates, v, transit_id, True)
    z = zigzag32(y[:, 4].view("u4") - p)
    assert not np.signbit(y[:, 4]).any()
    small = (added < 1 << 23) & (z < 256)
    out[:, 4] = np.where(small, (added << 8) | z, y[:, 4].view("u4") | _PLAIN)
    out[plain, 0] = out[order0, 0]
    out[plain, 4] = out[order4, 4]
    return out


def pack_centroid_error(error, error_al, gates, v, t, transit_id, zeta) -> bytes:
    inputs = error_al, gates, v
    try:
        kind, x = b"3", _by_scale(error, *inputs, t, transit_id, zeta)
        assert _by_scale(x, *inputs, t, transit_id, zeta, True).tobytes() == error.tobytes()
    except (AssertionError, IndexError):
        kind, x = b"2", _by_reference(error, *inputs, transit_id)
    # Group rows by the set of CCDs that are present.
    return kind + pack_numbers(x[argsort(v @ _BITS)].T)


def unpack_centroid_error(r, error_al, gates, v, t, transit_id, zeta) -> np.ndarray:
    kind = r.read(1)
    x = np.empty(v.shape, "u4")
    x[argsort(v @ _BITS)] = unpack_columns(r, len(v), "u4")
    if kind == b"3":
        return _by_scale(x, error_al, gates, v, t, transit_id, zeta, True)
    return _by_reference(x, error_al, gates, v, transit_id, True)
