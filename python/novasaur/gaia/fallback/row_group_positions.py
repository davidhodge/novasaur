"""Along- and across-scan offsets of one row group, with one lattice for all stars."""

from __future__ import annotations

import io

import numpy as np
import pyarrow as pa

from ..arithmetic import argsort
from ..positions import Rotation, common_exponent, interpolate_across, to_plane
from ..sky import MAS, fit_sources, forecast, scan_axes
from ..streams import blob, read_blob, unzigzag64, zigzag64
from .row_group_streams import pack_numbers, unpack_numbers

_BITS = 1 << np.arange(10)


class _Lattice:
    def __init__(self, rows, model, kx, ky):
        self.rows = rows
        self.v = np.isfinite(rows.angle)
        self.c, self.s, self.use = scan_axes(rows.angle)
        n = len(self.v)
        self.qx, self.qy = np.full(n, 2.0**kx), np.full(n, 2.0**ky)
        self.forecast = forecast(*rows.sources, model)
        # Rows with the same CCDs together.
        self.order = argsort(self.v @ _BITS)

    def primary(self):
        """Expected primary coordinate from the source model alone."""
        ac, al = self.forecast
        c, s = self.c, self.s
        y = np.where(
            self.use, (c * al + s * ac) * (self.qy / MAS)[:, None], (c * ac - s * al) * (self.qx / MAS)[:, None]
        )
        y[:, 0] = 0.0
        return np.rint(np.where(np.isfinite(y), y, 0.0)).astype("i8")

    def secondary(self, y, value, undo):
        return interpolate_across(
            self.rows, self.forecast, y, self.c, self.s, self.use, self.qx, self.qy, value, undo
        )

    def rotation(self, x, y):
        return Rotation(self.rows.angle, x, y, self.use, self.qx[:, None], self.qy[:, None])


def pack_positions(rows, al, ac) -> bytes:
    model = fit_sources(*rows.sources, ac)
    c, s, use = scan_axes(rows.angle)
    px, py = to_plane(al, ac, c, s)
    kx, ky = common_exponent(px), common_exponent(py)
    lattice = _Lattice(rows, model, kx, ky)
    px, py = np.rint(px * 2.0**kx), np.rint(py * 2.0**ky)
    px = np.where(np.isfinite(px), px, 0).astype("i8")
    py = np.where(np.isfinite(py), py, 0).astype("i8")
    y, x = np.where(use, py, px), np.where(use, px, py)
    rotation = lattice.rotation(x, y)
    tag = rotation.find_tags(al, ac)
    tags = pa.Codec("zstd", compression_level=7).compress(tag).to_pybytes()
    out = blob(model.tobytes()) + bytes([kx, ky]) + blob(tags)
    out += pack_numbers(zigzag64(y - lattice.primary()).T[lattice.v.T])
    out += pack_numbers(zigzag64(lattice.secondary(y, x, False))[lattice.order].T)
    for a, b in zip((al, ac), rotation.apply(tag)):
        out += pack_numbers(zigzag64(a.view("i8") - b.view("i8")))
    return out


def unpack_positions(data, rows):
    r = io.BytesIO(data)
    model = np.frombuffer(read_blob(r), "f4").reshape(-1, 3)
    kx, ky = r.read(2)
    lattice = _Lattice(rows, model, kx, ky)
    v = lattice.v
    tag = pa.decompress(read_blob(r), decompressed_size=int(v.sum()), codec="zstd")
    y = np.zeros(v.shape, "i8")
    y.T[v.T] = unzigzag64(unpack_numbers(r, "u8"))
    y += lattice.primary()
    y[~v] = 0
    residual = np.empty_like(y)
    residual[lattice.order] = unzigzag64(unpack_numbers(r, "u8")).reshape(10, -1).T
    x = lattice.secondary(y, residual, True)
    return tuple(
        (a.view("i8") + unzigzag64(unpack_numbers(r, "u8")).reshape(v.shape)).view("f8")
        for a in lattice.rotation(x, y).apply(np.frombuffer(tag, "u1"))
    )
