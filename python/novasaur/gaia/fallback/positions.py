"""Along- and across-scan offsets for files with missing colours.

Without colour there is no model of the detector distortion. The primary coordinate is
interpolated between rows with a similar window position instead.
"""

from __future__ import annotations

import numpy as np

from novasaur import _novasaur_rs as _rs

from ..positions import PositionCodec, anchors, interpolate_across
from ..sky import fit_sources, forecast
from ..streams import pack_array_tight, unpack_array, unzigzag16, zigzag16
from ..tasks import get_threads

# Streams of the primary coordinate: nine CCDs, each by which coordinate is the primary one.
_PRIMARY_STREAMS = 18


class FallbackPositions(PositionCodec):
    # Part of the format: NumPy's logarithm, not the portable one.
    log2 = staticmethod(np.log2)

    def _set_model(self, model):
        self.forecast = forecast(*self.rows.sources, model)

    def fit(self, al, ac) -> bytes:
        model = fit_sources(*self.rows.sources, ac)
        self._set_model(model)
        return pack_array_tight(model.T.copy())

    def read_model(self, r) -> None:
        self._set_model(unpack_array(r, "f4").reshape(3, -1).T.copy())

    def pack_tags(self, divisor, step, angle) -> bytes:
        return pack_array_tight(zigzag16(np.diff(divisor, prepend=np.int8(0)))) + pack_array_tight(step)

    def unpack_tags(self, r, angle):
        divisor = np.cumsum(unzigzag16(unpack_array(r, "u2")).astype("i1"), dtype="i4").astype("i1")
        return divisor, unpack_array(r, "u2")

    def _native_primary(self):
        # The flag turns on the grouping by detector row, period and window.
        return *self._native(), self.geometry.t, True, *self.geometry.grouping, get_threads()

    def pack_primary(self, y) -> bytes:
        streams = _rs.encode_field_positions(np.ascontiguousarray(y), *self._native_primary())
        return b"".join(pack_array_tight(x) for x in streams)

    def unpack_primary(self, r) -> np.ndarray:
        streams = [np.ascontiguousarray(unpack_array(r, "u8")) for _ in range(_PRIMARY_STREAMS)]
        return _rs.decode_field_positions(streams, *self._native_primary())

    def predict_secondary(self, y, x, undo: bool) -> np.ndarray:
        return interpolate_across(
            self.rows, self.forecast, y, self.c, self.s, self.use, self.qx, self.qy, x, undo
        )

    def secondary_streams(self):
        v = self.v
        k, j = anchors(v)
        ccd = np.arange(10)
        first = v & (ccd == k[:, None])
        second = v & (ccd == j[:, None]) & ~first
        between = v & ~first & ~second
        between[:, 0] = False
        for part in (first, second, between):
            for use in (True, False):
                c, row = np.nonzero((part & (self.use == use)).T)
                yield row, c
