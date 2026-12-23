"""Scan angle, across-scan field angle, and the barycentric quantities of a transit.

All three vary smoothly with time once they are expressed in a frame fixed to the
stars. So the rows are coded in time order from coarse to fine, and each value is
interpolated between rows that are already known.
"""

from __future__ import annotations

import numpy as np

from novasaur import _novasaur_rs as _rs

from .arithmetic import DEG2RAD, sincos
from .streams import NUMBERS, pack_array, read_blob, unpack_array
from .tasks import get_threads

# Streams of the scan angle, one per pass.
ANGLE_STREAMS = 10


# Scan angle -----------------------------------------------------------------


def _angle_inputs(t, ra, dec, m):
    return (
        np.ascontiguousarray(t, dtype="i8"), np.ascontiguousarray(ra, dtype="f8"),
        np.ascontiguousarray(dec, dtype="f8"), np.ascontiguousarray(m, dtype="?").view("u1"),
    )


def pack_angles(t, ra, dec, m, angle) -> bytes:
    inputs = _angle_inputs(t, ra, dec, m)
    return _rs.encode_angles(*inputs, np.ascontiguousarray(angle, "f8"), NUMBERS, get_threads())


def read_angle_streams(r) -> list[np.ndarray]:
    return [unpack_array(r, "f8" if k == 0 else "i8") for k in range(ANGLE_STREAMS)]


def restore_angles(streams, t, ra, dec, m) -> np.ndarray:
    first, *rest = (np.ascontiguousarray(x) for x in streams)
    return _rs.decode_angles(first, rest, *_angle_inputs(t, ra, dec, m), get_threads())


def unpack_angles(r, t, ra, dec, m) -> np.ndarray:
    return restore_angles(read_angle_streams(r), t, ra, dec, m)


# Across-scan field angle ----------------------------------------------------
#
# The spin axis at each transit follows from star, scan angle and field angle. The
# rows are coded in passes of ``windows.halving``, each interpolated between known
# ones: the first pass as floats, the others as float words less the expected ones.

ZETA_PASSES = 8


def _frame_inputs(t, angle, ra, dec, m):
    return (
        np.ascontiguousarray(t, dtype="i8"), np.ascontiguousarray(angle, dtype="f8"),
        np.ascontiguousarray(ra, dtype="f8"), np.ascontiguousarray(dec, dtype="f8"),
        np.ascontiguousarray(m, dtype="?").view("u1"),
    )


def pack_zeta(t, angle, ra, dec, m, zeta) -> bytes:
    inputs = _frame_inputs(t, angle, ra, dec, m)
    return _rs.encode_zeta_stream(*inputs, np.ascontiguousarray(zeta, dtype="f4"))


def unpack_zeta(r, t, angle, ra, dec, m) -> np.ndarray:
    blobs = [read_blob(r) for _ in range(ZETA_PASSES)]
    return _rs.decode_zeta_stream(*_frame_inputs(t, angle, ra, dec, m), blobs)


# Barycentric time correction and parallax factors ----------------------------


def scan_frames(angle, ra, dec):
    """Line of sight, along-scan and across-scan axes of each row, all in degrees."""
    sa, ca = sincos(ra * DEG2RAD)
    sd, cd = sincos(dec * DEG2RAD)
    s, c = (x[:, None] for x in sincos(angle * DEG2RAD))
    east = np.stack((-sa, ca, np.zeros_like(sa)), axis=1)
    north = np.stack((-ca * sd, -sa * sd, cd), axis=1)
    sight = np.stack((ca * cd, sa * cd, sd), axis=1)
    return np.stack((sight, -s * east - c * north, c * east - s * north), axis=1)


def observer_residuals(t, angle, ra, dec, m, values) -> np.ndarray:
    """Differences between float words. ``values`` has a row per transit with a scan angle.

    The three values are the position of Gaia in the frame of star and scan.
    """
    values = np.ascontiguousarray(values, dtype="f4").reshape(-1, 3)
    return _rs.observer_residuals(*_frame_inputs(t, angle, ra, dec, m), values)


def restore_observer(t, angle, ra, dec, m, residuals) -> np.ndarray:
    residuals = np.ascontiguousarray(residuals, dtype="i4").reshape(-1, 3)
    return _rs.restore_observer(*_frame_inputs(t, angle, ra, dec, m), residuals)


def pack_observer(t, angle, ra, dec, m, values) -> bytes:
    """Barycentric correction and parallax factors, given as three columns."""
    error = observer_residuals(t, angle, ra, dec, m, values)
    return b"".join(pack_array(error[:, k]) for k in range(3))


def unpack_observer(r, t, angle, ra, dec, m) -> np.ndarray:
    """The three columns as rows of an array."""
    error = np.column_stack([unpack_array(r, "i4") for _ in range(3)])
    return restore_observer(t, angle, ra, dec, m, error).T
