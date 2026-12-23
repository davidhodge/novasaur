"""Observation times of one row group.

Rows with a similar detector row and window position see nearly the same interval from
CCD to CCD. The first time of a row comes from a polynomial in the position per slot of
nine minutes, if the row group is large enough to hold its coefficients.
"""

from __future__ import annotations

import numpy as np

from ..arithmetic import solve
from ..focal_plane import SLOT_BITS, gate_delays
from ..streams import unzigzag64, zigzag64
from ..times import position_basis
from .row_group_streams import pack_numbers, unpack_columns

# Period in ns that separates exposures of the same region.
_PERIOD = 2048000000000


def field_angles(zeta, valid):
    """The field angle of every row, 0 where it is missing.

    Single precision if every row has one. This is part of the format.
    """
    if len(zeta) == len(valid):
        return np.nan_to_num(zeta)
    out = np.zeros(len(valid), "f8")
    out[valid] = np.nan_to_num(zeta)
    return out


# First time -----------------------------------------------------------------


def _polynomial(basis, coef):
    return np.rint(sum(basis[:, k] * coef[:, k] for k in range(6))).astype("i8")


def _pack_first(t, ra, dec):
    """Residuals with the slot number above them. The top bytes together hold the fit."""
    assert np.isfinite(ra).all() and np.isfinite(dec).all()
    basis = position_basis(ra, dec)[2]
    slots, slot = np.unique(t >> SLOT_BITS, return_inverse=True)
    assert len(slots) < 65536 and len(t) >= 8 + 56 * len(slots)
    low = t - (slots[slot] << SLOT_BITS)
    a, b = np.empty((len(slots), 6, 6)), np.empty((len(slots), 6))
    for i in range(6):
        b[:, i] = np.bincount(slot, weights=basis[:, i] * low)
        for j in range(i + 1):
            a[:, i, j] = a[:, j, i] = np.bincount(slot, weights=basis[:, i] * basis[:, j])
    coef = np.rint(solve(a + np.eye(6) * 1e-9, b)).astype("i8")
    error = low - _polynomial(basis, coef[slot])
    assert np.all(np.abs(error) < 1 << 39)
    out = (((error << 1) ^ (error >> 63)) | (slot << 40)).view("u8")
    side = np.r_[len(slots), slots, coef.ravel()].astype("<i8").view("u1")
    out[: len(side)] |= side.astype("u8") << 56
    return out


def _unpack_first(x, ra, dec):
    assert np.isfinite(ra).all() and np.isfinite(dec).all()
    basis = position_basis(ra, dec)[2]
    side = (x >> 56).astype("u1")
    side = side[: len(side) // 8 * 8].view("<i8")
    count = int(side[0])
    assert 0 < count < 65536 and len(x) >= 8 + 56 * count
    slots = side[1 : count + 1]
    coef = side[count + 1 : 7 * count + 1].reshape(count, 6)
    slot = ((x >> 40) & 65535).astype("i8")
    error = (x & ((1 << 40) - 1)).view("i8")
    return (slots[slot] << SLOT_BITS) + _polynomial(basis, coef[slot]) + ((error >> 1) ^ (-(error & 1)))


# All CCDs -------------------------------------------------------------------


def _order(first, f, window, zeta, valid):
    z = field_angles(zeta, valid)
    row = 8 * f + np.rint(4 + (f - 0.5) * 1.23 - z / 0.099).astype("i8")
    return np.lexsort((window[:, 1], first // _PERIOD, row))


def _encode(t, window, gates, zeta, valid, position):
    first = t[:, 0]
    f = t[:, 1] - first < 8000000000
    order = _order(first, f, window, zeta, valid)
    step = np.diff(t, axis=1) - np.diff(gate_delays(gates), axis=1)
    x = zigzag64(np.diff(step[order], axis=0, prepend=0))
    assert np.max(x[:, 0]) < (1 << 63)
    # The field of view goes along with the first interval, although in file order.
    x[:, 0] = (x[:, 0] << 1) | f
    return np.column_stack((first.view("u8") if position is None else _pack_first(first, *position), x))


def pack_times(t, window, gates, zeta, m, ra, dec) -> bytes:
    valid = m.any(1)
    try:
        return b"7" + pack_numbers(_encode(t, window, gates, zeta, valid, (ra, dec)).T)
    except (AssertionError, np.linalg.LinAlgError):
        # Too few rows for the polynomials. Store the first times as they are.
        return b"6" + pack_numbers(_encode(t, window, gates, zeta, valid, None).T)


def unpack_times(r, window, gates, zeta, m, ra, dec) -> np.ndarray:
    kind = r.read(1)
    x = unpack_columns(r, len(m), "u8")
    assert kind in (b"6", b"7")
    first = _unpack_first(x[:, 0], ra, dec) if kind == b"7" else x[:, 0].view("i8")
    f = (x[:, 1] & 1).astype("?")
    x = x[:, 1:].copy()
    x[:, 0] >>= 1
    step = np.diff(gate_delays(gates), axis=1)
    step[_order(first, f, window, zeta, m.any(1))] += np.cumsum(unzigzag64(x), axis=0)
    return np.cumsum(np.column_stack((first, step)), axis=1)
