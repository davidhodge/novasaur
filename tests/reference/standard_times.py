"""``standard.times``: the drift chain of the default level, as NumPy computed it.

The default level codes its times with ``times.pack_times(..., DriftChain(...))``.
"""

from __future__ import annotations

import numpy as np

from novasaur import _novasaur_rs as _rs
from novasaur.gaia.decoder import brightness_class
from novasaur.gaia.standard.times import CCD_POSITION, DRIFT_RIDGE, PLANE_STEPS, Rows
from novasaur.gaia.streams import pack_array, unpack_array
from novasaur.gaia.times import AF5, CCD_ORDER, Chain, pack_lost, pack_times, unpack_lost, unpack_times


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


def pack_standard_times(t, gates, f, row, ra, dec, error_al) -> bytes:
    return pack_times(t, gates, f, row, ra, dec, DriftChain(brightness_class(error_al), error_al))


def unpack_standard_times(r, gates, f, row, ra, dec, error_al) -> np.ndarray:
    return unpack_times(r, gates, f, row, ra, dec, DriftChain(brightness_class(error_al), error_al))
