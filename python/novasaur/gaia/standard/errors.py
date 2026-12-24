"""Along- and across-scan errors of the image fits for the default level.

The error of an image with F photons follows width * sqrt(F + B) / F, with B for the
background and the read noise. A robust fit per CCD calibrates this, and the errors of
the CCDs already known add what is particular to the transit. The ratio of both errors
depends on magnitude, exposure, position and the motion of the image across the scan
during the exposure, and a linear fit in octaves predicts it. Both run in the extension.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from novasaur import _novasaur_rs as _rs

from ..focal_plane import UNFITTED
from ..streams import NAN32

_x = np.ascontiguousarray


def _along(m, gates, group, g_mag, colour):
    return _x(m, "u1"), _x(gates, "i4"), _x(group, "i4"), _x(g_mag, "f4"), _x(colour, "f4")


def pack_error_al(error, m, gates, group, g_mag, colour) -> bytes:
    """Column ``ipd_error_al``. ``group`` is the field of view and detector row."""
    return _rs.encode_error_al_stream(_x(error, "f4"), _along(m, gates, group, g_mag, colour))


def unpack_error_al(data, m, gates, group, g_mag, colour) -> np.ndarray:
    return _rs.decode_error_al_stream(bytes(data), _along(m, gates, group, g_mag, colour)).view("f4")


@dataclass
class ErrorInputs:
    """Columns that the across-scan errors are predicted from."""

    error_al: np.ndarray
    t: np.ndarray
    angle: np.ndarray
    zeta: np.ndarray
    gates: np.ndarray
    window: np.ndarray
    rate: np.ndarray
    fraction: np.ndarray
    transit_id: np.ndarray
    g_mag: np.ndarray
    g_class: np.ndarray
    colour: np.ndarray

    def native(self):
        return (
            (_x(self.error_al, "f4"), _x(self.t, "i8"), _x(self.angle, "f8"), _x(self.zeta, "f4"),
             _x(self.gates, "i4"), _x(self.window, "f4")),
            (_x(self.rate, "f4"), _x(self.fraction, "f4"), _x(self.transit_id, "i8"), _x(self.g_mag, "f4"),
             _x(self.g_class, "i4")),
        )


def expected_kind(error_al, g_class):
    """Zero where an ordinary value is expected, else the expected special word.

    An error across the scan was fitted for bright stars, and in the sky mapper. The
    unfitted placeholder comes in pairs.
    """
    out = np.full(error_al.shape, NAN32, dtype="u4")
    out[:, 0] = np.where(error_al[:, 0].view("u4") == UNFITTED, UNFITTED, 0)
    out[:, 1:] = np.where((g_class[:, None] < 2) & np.isfinite(error_al[:, 1:]), 0, NAN32)
    return out


def pack_error_ac(error, inputs) -> bytes:
    """Column ``ipd_error_ac``."""
    return _rs.encode_error_ac_stream(_x(error, "f4"), inputs.native())


def unpack_error_ac(data, inputs) -> np.ndarray:
    return _rs.decode_error_ac_stream(bytes(data), inputs.native()).view("f4")
