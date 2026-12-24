"""Chain of CCD times for the default level.

Within a slot, the times relative to AF5 depend linearly on the position across the
scan and on time. What remains is an error that neighbouring CCDs share: a common
shift and a drift of the image, estimated from the CCDs already known. Their weights
follow from the errors of the image fits.
"""

from __future__ import annotations

import numpy as np

from novasaur import _novasaur_rs as _rs

from ..arithmetic import group_sum, rank
from ..focal_plane import SLOT_BITS, gate_delays
from ..streams import blob, read_blob
from ..times import AF5, CCD_ORDER, fit_clock

# CCD positions along the scan, relative to AF5.
CCD_POSITION = np.array([-5.5, -4, -3, -2, -1, 0, 1, 2, 3, 4])
PLANE_STEPS = np.array([2048.0, 65536.0, 64.0])
VARIANCE_FLOOR = 0.08
DRIFT_RIDGE = 40.0


class Rows:
    """The inputs of a chain in the order of the frame."""

    def __init__(self, frame, error_al):
        o = frame.order
        self.t5, self.gates, self.segment = frame.t5[o], frame.gates[o], frame.segment
        count = np.bincount(self.segment)

        def centred(z):
            return z - (group_sum(self.segment, z) / count)[self.segment]

        self.x = centred(frame.across[o])
        self.dt = centred((self.t5 - (self.t5 >> SLOT_BITS << SLOT_BITS)) * 1.0e-9)
        # Times that the calibration alone predicts, for the images without a fit.
        self.base = self.t5[:, None] + frame.centre[frame.group[o]]
        self.base = self.base + frame.gate_centre[np.arange(10), self.gates] + gate_delays(self.gates)
        error = error_al[o]
        self.seen = np.isfinite(error)
        self.variance = np.square(np.nan_to_num(error.astype("f8"), nan=1000.0)) + VARIANCE_FLOOR

    def fit_planes(self, d):
        """A robust plane in position and time per segment and CCD, in stored steps."""
        out = []
        for c in CCD_ORDER:
            # Centering each segment keeps the normal equations well conditioned.
            plane = _rs.plane_fit(
                np.ascontiguousarray(d[:, c]), self.x, self.dt, self.variance[:, c] + self.variance[:, AF5],
                np.ascontiguousarray(self.segment, dtype="i8"), int(self.segment.max()) + 1,
            )
            out.append(np.rint(np.stack(plane) / PLANE_STEPS[:, None]).astype("i8"))
        return np.stack(out)

    def lost(self):
        """Rows and CCDs without an image fit, and the slot number of each."""
        i, c = np.nonzero(~self.seen)
        slot = rank(self.t5[i] >> SLOT_BITS)
        slot_of_row = np.zeros(len(self.t5), "i4")
        slot_of_row[i] = slot
        return i, c, slot, slot_of_row

    def pack_clock(self, d):
        i, c, slot, slot_of_row = self.lost()
        clock = fit_clock((d + self.base)[i, c], self.t5[i], self.gates[i, c], slot)
        return blob(clock.astype("<f8").tobytes()), self._spread(clock, slot_of_row)

    def unpack_clock(self, r):
        _, _, _, slot_of_row = self.lost()
        return self._spread(np.frombuffer(read_blob(r), "<f8").reshape(-1, 2), slot_of_row)

    @staticmethod
    def _spread(clock, slot_of_row):
        # A file without a lost image has no clock, and no row that asks for one.
        return clock[slot_of_row] if len(clock) else np.zeros((len(slot_of_row), 2))


def _inputs(gates, f, row, ra, dec, error_al):
    x = np.ascontiguousarray
    return x(gates, "i4"), x(f, "?").view("u1"), x(row, "i4"), x(ra, "f8"), x(dec, "f8"), x(error_al, "f4")


def pack_standard_times(t, gates, f, row, ra, dec, error_al) -> bytes:
    """``times.pack_times`` with the drift chain, its classes taken from ``error_al``."""
    return _rs.encode_standard_times(np.ascontiguousarray(t, "i8"), _inputs(gates, f, row, ra, dec, error_al))


def unpack_standard_times(r, gates, f, row, ra, dec, error_al) -> np.ndarray:
    """Read the times from the binary file ``r`` and advance it past them."""
    inputs = _inputs(gates, f, row, ra, dec, error_al)
    with r.getbuffer() as whole, whole[r.tell():] as rest:
        t, used = _rs.decode_standard_times(rest, inputs)
    r.seek(used, 1)
    return t
