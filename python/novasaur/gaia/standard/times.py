"""Chain of CCD times for the default level.

Within a slot, the times relative to AF5 depend linearly on the position across the
scan and on time. What remains is an error that neighbouring CCDs share: a common
shift and a drift of the image, estimated from the CCDs already known. Their weights
follow from the errors of the image fits.
"""

from __future__ import annotations

import numpy as np

from novasaur import _novasaur_rs as _rs

from ..arithmetic import rank
from ..focal_plane import SLOT_BITS, gate_delays
from ..streams import blob, pack_array, read_blob, unpack_array
from ..times import AF5, CCD_ORDER, Chain, fit_clock, pack_lost, unpack_lost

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
            return z - (np.bincount(self.segment, z) / count)[self.segment]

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


class DriftChain(Chain):
    def __init__(self, brightness, error_al):
        super().__init__(brightness)
        self.error_al = error_al

    def _steps(self, rows, planes, d):
        """Expected residuals and precision class per CCD. ``d`` may fill up in between."""
        state = np.zeros((len(rows.t5), 5))
        state[:, 0] = 1 / rows.variance[:, AF5]
        segment = np.ascontiguousarray(rows.segment, dtype="i8")
        last = None
        for plane, c in zip(planes, CCD_ORDER):
            variance = np.ascontiguousarray(rows.variance[:, c])
            seen = np.ascontiguousarray(rows.seen[:, c])
            geometry, expected, zone = _rs.time_step(
                state, last, tuple(plane * PLANE_STEPS[:, None]), segment, rows.x, rows.dt, variance, seen,
                float(CCD_POSITION[c]), DRIFT_RIDGE,
            )
            yield c, expected, zone
            last = variance, np.ascontiguousarray(d[:, c]), geometry, float(CCD_POSITION[c])

    def pack(self, frame, d) -> bytes:
        rows = Rows(frame, self.error_al)
        planes = rows.fit_planes(d)
        out = bytearray(pack_array(planes))
        stream, clock = rows.pack_clock(d)
        out += stream
        for c, expected, zone in self._steps(rows, planes, d):
            error = d[:, c] - expected
            for k in range(-2, 6):
                out += pack_array(error[zone == k])
            k = ~rows.seen[:, c]
            base = rows.base[k, c] + expected[k]
            out += pack_lost(base, rows.t5[k], rows.gates[k, c], clock[k], base + error[k])
        return bytes(out)

    def unpack(self, frame, r) -> np.ndarray:
        rows = Rows(frame, self.error_al)
        planes = unpack_array(r, "i8").reshape(len(CCD_ORDER), 3, -1)
        clock = rows.unpack_clock(r)
        d = np.zeros((len(rows.t5), 10), "i8")
        for c, expected, zone in self._steps(rows, planes, d):
            error = np.empty(len(d), "i8")
            for k in range(-2, 6):
                error[zone == k] = unpack_array(r, "i8")
            k = ~rows.seen[:, c]
            base = rows.base[k, c] + expected[k]
            error[k] = unpack_lost(r, base, rows.t5[k], rows.gates[k, c], clock[k]) - base
            d[:, c] = expected + error
        return d
