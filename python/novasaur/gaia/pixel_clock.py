"""Pixel fractions and injection distances, both read off the detector clock.

The charge advances one pixel per ``PIXEL_TIME``. So the fraction of a pixel at the
observation time, and the distance to the last charge injection, are linear functions
of time apart from the drift between barycentric time and the detector clock. That
drift is fitted per slot of nine minutes.
"""

from __future__ import annotations

import numpy as np

from novasaur import _novasaur_rs as _rs

from .focal_plane import GRID_CHANGES, PIXEL_TIME
from .streams import (
    blob,
    pack_array,
    pack_bytes_tight,
    read_blob,
    unpack_array,
    unpack_bytes,
)

# Fractional delay per gate in pixels.
GATE_PHASE = np.array(
    [-95736.0, 0, 0, 0, -29500.0, 0, 0, -119612.0, -107324.0, -101180.0, -98108.0, -96572.0, -96120.75]
) / 262144


# Pixel fractions ------------------------------------------------------------


def _grid(t):
    return 262144 >> np.searchsorted(GRID_CHANGES, t[:, 0])


def pack_fractions(t, s) -> bytes:
    """Column ``sub_pixel_coord``."""
    grid = _grid(t)
    t, s = np.ascontiguousarray(t), np.ascontiguousarray(s)
    steps = s * grid[:, None]
    fine = np.any(steps != np.rint(steps), axis=1)
    grid[fine] = 262144
    # One affine clock and five rounding corrections per slot are fitted in order,
    # each from the prediction that the ones before it leave.
    clock, codes, pred, side, zone = _rs.pixel_fractions(t, grid, PIXEL_TIME, s=s)
    residual = _rs.pixel_fraction_residual(s, grid, pred, side)
    assert residual is not None
    return b"".join((
        pack_bytes_tight(np.packbits(fine).tobytes()),
        blob(clock.astype("<f8").tobytes()),
        *(pack_array(code) for code in codes),
        *(pack_array(part) for part in _rs.split_groups(residual, zone.ravel(), 11)),
    ))


def unpack_fractions(r, t) -> np.ndarray:
    n, grid = len(t), _grid(t)
    grid[np.unpackbits(np.frombuffer(unpack_bytes(r), "u1"), count=n).view("?")] = 262144
    clock = np.frombuffer(read_blob(r), "<f8").reshape(-1, 2).astype("f8")
    codes = [unpack_array(r, "i2") for _ in range(5)]
    _, _, pred, side, zone = _rs.pixel_fractions(np.ascontiguousarray(t), grid, PIXEL_TIME, fit=(clock, *codes))
    parts = [unpack_array(r, "i4") for _ in range(11)]
    residual = _rs.join_groups(parts, zone.ravel()).reshape(n, 10)
    return (((pred + side * residual) % grid[:, None]) / grid[:, None]).astype("f4")


# Charge injection -----------------------------------------------------------


def pack_injection(t, s, gates, transit_id, distance, error_al) -> bytes:
    """Column ``source_dist_to_last_ci``. It is absent where ``error_al`` is.

    The distances recur every 2000 pixels. A continuous clock phase per slot, fitted
    to the pixel fractions, replaces the noisy published fraction. One start per
    detector row and slot calibrates each CCD, and the float words are stored as signed
    ULP errors, grouped by the distance of the exact value to its rounding boundary.
    """
    x = np.ascontiguousarray
    clock = x(t, "i8"), x(s, "f4"), x(gates, "i4"), x(transit_id, "i8")
    return _rs.encode_injection_stream(clock, x(distance, "f4"), x(error_al, "f4"))


def unpack_injection(r, t, s, gates, transit_id, error_al) -> np.ndarray:
    x = np.ascontiguousarray
    clock = x(t, "i8"), x(s, "f4"), x(gates, "i4"), x(transit_id, "i8")
    with r.getbuffer() as whole, whole[r.tell():] as rest:
        distance, used = _rs.decode_injection_stream(rest, clock, x(error_al, "f4"))
    r.seek(used, 1)
    return distance
