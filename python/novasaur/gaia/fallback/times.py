"""Chain of CCD times for files with missing colours."""

from __future__ import annotations

import numpy as np

from novasaur import _novasaur_rs as _rs

from ..streams import pack_array, unpack_array
from ..tasks import get_threads
from ..times import AF5, CCD_ORDER, Chain


def _neighbours(d, frame):
    """Expected values from every eighth row of a segment, and whether a row uses them."""
    start, stop = frame.start[frame.segment], frame.stop[frame.segment]
    step = np.arange(len(d), dtype="i8") - start
    left = start + (step & ~7)
    left2 = np.maximum(start, left - 8)
    right = np.where(left + 8 < stop, left + 8, left)
    right2 = np.where(left + 16 < stop, left + 16, right)
    known = np.clip(d, -400_000, 400_000).astype("f8")
    pred = 0.35 * (known[left] + known[right]) + 0.15 * (known[left2] + known[right2])
    return np.rint(pred).astype("i8"), (step & 7) != 0


class NeighbourChain(Chain):
    """Predict each CCD from the ones already coded, after removing the trend across the scan."""

    # Part of the format: the C library's function, not the portable one.
    hypot = staticmethod(np.hypot)

    def _steps(self, frame, d):
        field = np.ascontiguousarray(frame.group[frame.order] >= 8).view(np.uint8)
        known = [AF5]
        for c in CCD_ORDER:
            yield c, _rs.predict_ccd_times(d, np.array(known, dtype=np.int64), field, c, get_threads())
            if c != 0:
                known.append(c)

    def pack(self, frame, d) -> bytes:
        pred, use = _neighbours(d, frame)
        d = d.copy()
        d[use] -= pred[use]
        brightness = self.brightness[frame.order]
        out = bytearray()
        for c, expected in self._steps(frame, d):
            error = d[:, c] - expected
            for b in range(5):
                out += pack_array(error[brightness == b])
        return bytes(out)

    def unpack(self, frame, r) -> np.ndarray:
        d = np.zeros((len(frame.order), 10), dtype="i8")
        brightness = self.brightness[frame.order]
        for c, expected in self._steps(frame, d):
            error = np.empty(len(d), dtype="i8")
            for b in range(5):
                error[brightness == b] = unpack_array(r, "i8")
            d[:, c] = error + expected
        # The rows that the others refer to hold plain values, so they are complete.
        pred, use = _neighbours(d, frame)
        d[use] += pred[use]
        return d
