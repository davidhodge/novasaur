"""Offsets of the default level: a source model, detector distortion and tracking.

The codec of a row group runs in the extension. It fits a robust source model per
star and corrects it for the motion of Gaia during the transit, rounds both offsets
onto an integer lattice with the rotation of the original program, and predicts the
CCDs one by one: the primary coordinate from the CCD before, through a low-rank
detector distortion, and the secondary one from a running ridge line.
"""

from __future__ import annotations

import numpy as np

from novasaur import _novasaur_rs as _rs

from ..tasks import get_threads


def native_rows(rows):
    """The columns of ``positions.Rows`` in the order and types of the extension."""
    x = np.ascontiguousarray
    sky = (
        x(rows.angle, "f8"), x(rows.t, "i8"), x(rows.source, "i8"), x(rows.ra, "f8"), x(rows.dec, "f8"),
        x(rows.factor_al, "f4"), x(rows.factor_ac, "f4"), x(rows.correction, "f4"),
    )
    detector = (
        x(rows.zeta, "f4"), x(rows.rate, "f4"), x(rows.gates, "i4"), x(rows.window, "f4"), x(rows.transit_id, "i8"),
        x(rows.g_mag, "f4"), x(rows.g_class, "i4"), x(rows.colour, "f4"),
    )
    return sky, detector


class StandardPositions:
    """Coder of the offsets of one row group."""

    def __init__(self, rows):
        self.rows = rows

    def pack(self, al, ac) -> bytes:
        al, ac = np.ascontiguousarray(al, "f8"), np.ascontiguousarray(ac, "f8")
        return _rs.encode_standard_positions(native_rows(self.rows), al, ac, get_threads())

    def unpack(self, data):
        """Both offsets, with NaN where there is no scan angle."""
        return _rs.decode_standard_positions(native_rows(self.rows), bytes(data), get_threads())
