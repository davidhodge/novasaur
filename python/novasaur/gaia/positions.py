"""Along- and across-scan offsets of a star, as integers on a lattice.

``centroid_pos_al`` and ``calculated_pos_ac`` are the two components of one tangent-plane
position, rotated by the scan angle. Before that rotation the coordinates were rounded
to multiples of a power of two, which depends on the position of the star. So
the integers are predicted and stored, and rotated back with the rounding of the
original program.

Of the two lattice coordinates, the *primary* one lies closer to the scan direction
and carries the measurement. The *secondary* one then follows from the across-scan
offset, which the catalogue calculated from its own source model.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np

from novasaur import _novasaur_rs as _rs

from .arithmetic import DEG2RAD, RAD2DEG, argsort, log2, sincos
from .focal_plane import gate_delays
from .motion import SourceRows
from .sky import MAS, scan_axes
from .streams import (
    pack_array_tight,
    pack_odd_nans,
    unpack_array,
    unpack_odd_nans,
    unzigzag64,
    zigzag64,
)
from .tasks import get_threads

# Flags of a stream: exponents that depend on the star, and two that are always set.
_PER_STAR, _ALWAYS = 1, 6


@dataclass
class Rows(SourceRows):
    """The columns that positions are predicted from, for one row group."""

    gates: np.ndarray
    window: np.ndarray
    transit_id: np.ndarray
    g_mag: np.ndarray
    g_class: np.ndarray
    colour: np.ndarray | None


# Lattice --------------------------------------------------------------------


def _spacing_exponent(x, log2):
    ulp = np.abs(np.nextafter(x, np.inf) - x)
    return np.round(-log2(np.maximum(ulp, 2.0**-80))).astype("i4")


def star_exponents(ra, dec, log2=log2):
    """Lattice exponents of both axes from the float spacing of the star's direction."""
    sd, cd = sincos(dec * DEG2RAD)
    s, c = sincos(ra * DEG2RAD)
    kx = _spacing_exponent(np.minimum(np.abs(cd * c), np.abs(cd * s)), log2)
    ky = np.maximum(_spacing_exponent(sd, log2), _spacing_exponent(cd, log2))
    return np.clip(np.maximum(54, kx), 54, 66), np.clip(np.maximum(54, ky), 54, 66)


def _on_lattice(x) -> float:
    return np.mean(np.abs(x - np.rint(x)) < 0.02)


def common_exponent(z) -> int:
    """The smallest exponent that makes nearly all coordinates integers."""
    small = z[np.isfinite(z) & (np.abs(z) < 5.0e-7)]
    if len(small) == 0:
        return 60
    for k in range(51, 64):
        if _on_lattice(small * (2.0**k)) > 0.993:
            return k
    return 63


def _shifted(per_star, shift):
    return np.clip(per_star + shift, 51, 66)


def _choose_exponents(z, v, per_star):
    """Stored mode and exponent per row: one for all, or 128 plus a shift of the star's own."""
    common = common_exponent(z)
    everywhere = common, np.full(len(z), common, "i4")
    use = v & np.isfinite(z) & (np.abs(z) < 5.0e-7)
    if not use.any() or per_star.min() == per_star.max():
        return everywhere
    for shift in (0, 1, 2):
        k = _shifted(per_star, shift)
        if float(_on_lattice(z[use] * np.broadcast_to((2.0**k)[:, None], z.shape)[use])) > 0.993:
            better = float(k.mean()) < common - 0.05 or per_star.max() > 63
            return (128 + shift, k) if better else everywhere
    return everywhere


def to_plane(al, ac, c, s):
    """Tangent-plane coordinates in radians."""
    al, ac = al / MAS, ac / MAS
    h = 1.0 - 0.5 * (ac**2 + al**2)
    return (ac * c - al * s) * h, (al * c + ac * s) * h


def rotate(x, y, c, s, use, qx, qy):
    """Offsets of lattice points, to second order. ``y`` is the primary coordinate."""
    a = np.where(use, x, y) / qx
    b = np.where(use, y, x) / qy
    h = 1 + 0.5 * (a * a + b * b)
    a *= h
    b *= h
    return (c * b - s * a) * MAS, (c * a + s * b) * MAS


class Rotation:
    """Rotate lattice points with the rounding of the original program.

    That program took the angle in radians, of which the file keeps only the value in
    degrees, and divided by a rounded denominator. A tag per value holds the step of
    the angle (0, up, down) times 32 and the correction of the denominator plus 12.
    """

    def __init__(self, angle, x, y, use, qx, qy):
        self.v = np.isfinite(angle)
        self.angle = angle[self.v]
        self.radians = (angle / RAD2DEG)[self.v]
        self.a = (np.where(use, x, y) / qx)[self.v]
        self.b = (np.where(use, y, x) / qy)[self.v]
        self.divisor = 1 - 0.5 * (self.a * self.a + self.b * self.b)

    def find_tags(self, al, ac) -> np.ndarray:
        inputs = self.radians, self.angle, self.a, self.b, self.divisor, al[self.v], ac[self.v]
        return _rs.unrotate_search(*(np.ascontiguousarray(x, dtype="f8") for x in inputs), get_threads())

    def apply(self, tag):
        """Both offsets, with NaN where there is no scan angle."""
        r = self.radians
        turned = np.where(tag >= 32, np.nextafter(r, np.inf), r)
        s, c = sincos(np.where(tag >= 64, np.nextafter(r, -np.inf), turned))
        d = self.divisor + ((tag & 31).astype("i4") - 12) * 2.0**-53
        a, b = self.a / d, self.b / d
        al = np.full(self.v.shape, np.nan)
        ac = al.copy()
        al[self.v] = (c * b - s * a) * MAS
        ac[self.v] = (c * a + s * b) * MAS
        return al, ac


# Reference CCDs -------------------------------------------------------------


def anchors(v):
    """The CCD that starts the across-scan prediction, and the one farthest from it."""
    first = 1 + v[:, 1:].argmax(axis=1)
    last = 9 - v[:, 1:][:, ::-1].argmax(axis=1)
    k = np.where(v[:, 5], 5, first)
    return k, np.where(last - k >= k - first, last, first)


class Geometry:
    """Inputs of the native predictors, as contiguous arrays."""

    def __init__(self, rows, v):
        t = rows.t
        self.t = np.ascontiguousarray(t, dtype="i8")
        f = (t[:, 1] - t[:, 0] < 8000000000).astype("i8")
        # Single precision if every row has a field angle. This is part of the format.
        zeta = np.nan_to_num(rows.zeta if v.any(1).all() else rows.zeta.astype("f8"))
        # Detector row, judged by the field angle.
        row = 8 * f + np.rint(4 + (f - 0.5) * 1.23 - zeta / 0.099).astype("i8")
        self.row = np.ascontiguousarray(row, dtype="i8")
        self.period = np.ascontiguousarray(t[:, 0] // 2048000000000, dtype="i8")
        self.ungated = np.ascontiguousarray(t - gate_delays(np.clip(rows.gates, 0, 12)), dtype="i8")
        self.window = np.ascontiguousarray(rows.window, dtype="f4")

    @property
    def grouping(self):
        return self.row, self.period, self.ungated, self.window


def interpolate_across(rows, forecast, y, c, s, use, qx, qy, value, undo: bool):
    """Secondary coordinates of the astrometric field, less a prediction from two CCDs.

    The first anchor follows the source model and the second one the first. The
    others lie on the line between both. With ``undo``, ``value`` holds the residuals.
    """
    angle, t = rows.angle, rows.t
    v = np.isfinite(angle)
    i = np.arange(len(t))
    k, j = anchors(v)
    ac, al = forecast

    def solve_for(column, expected):
        """Secondary coordinate at which the across-scan offset is the expected one."""
        u = use[i, column]
        d = (expected / MAS) - np.where(u, s[i, column], c[i, column]) * y[i, column] / np.where(u, qy, qx)
        x = np.rint(d * np.where(u, qx, qy) / np.where(u, c[i, column], s[i, column]))
        x[~np.isfinite(x)] = 0
        return x.astype("i8")

    def offsets(x):
        return rotate(x, y, c, s, use, qx[:, None], qy[:, None])[1]

    at_first = solve_for(k, ac[i, k])
    x = value.copy()
    if undo:
        x[i, k] += at_first
    known = offsets(x)
    at_second = solve_for(j, known[i, k] + (angle[i, j] - angle[i, k]) / RAD2DEG * al[i, k])
    at_second[k == j] = 0
    if undo:
        x[i, j] += at_second
        known = offsets(x)
    span = t[i, j] - t[i, k]
    span[span == 0] = 1
    w = (t - t[i, k, None]) / span[:, None]
    line = known[i, k, None] + w * (known[i, j, None] - known[i, k, None])
    turn = (angle - angle[i, k, None]) - w * (angle[i, j, None] - angle[i, k, None])
    line += turn / RAD2DEG * al[i, k, None]
    wide_x, wide_y = qx[:, None], qy[:, None]
    p = np.rint(
        ((line / MAS) - np.where(use, s, c) * y / np.where(use, wide_y, wide_x))
        * np.where(use, wide_x, wide_y) / np.where(use, c, s)
    )
    p[~v | ~np.isfinite(p)] = 0.0
    p[:, 0] = 0
    p[i, j] = at_second
    p[i, k] = at_first
    p = p.astype("i8")
    return value + p if undo else value - p


# Codec ----------------------------------------------------------------------


class PositionCodec:
    """Coder of one row group. Subclasses bring the source model and the predictors."""

    log2 = staticmethod(log2)

    def __init__(self, rows: Rows):
        self.rows = rows
        self.v = np.isfinite(rows.angle)
        self.c, self.s, self.use = scan_axes(rows.angle)
        self.order = argsort(rows.t[:, 0])
        self.geometry = Geometry(rows, self.v)
        # Across- and along-scan offsets from the source model, set by the subclass.
        self.forecast = None

    # Supplied by the subclasses.

    def fit(self, al, ac) -> bytes:
        """Fit the source model, set the forecast and return the model's stream."""
        raise NotImplementedError

    def read_model(self, r) -> None:
        raise NotImplementedError

    def pack_tags(self, divisor, step, angle) -> bytes:
        """Tags of the rotation, in time order."""
        raise NotImplementedError

    def unpack_tags(self, r, angle):
        raise NotImplementedError

    def pack_primary(self, y) -> bytes:
        raise NotImplementedError

    def unpack_primary(self, r) -> np.ndarray:
        raise NotImplementedError

    def predict_secondary(self, y, x, undo: bool) -> np.ndarray:
        """Residuals of the secondary coordinate, or the coordinate from its residuals."""
        raise NotImplementedError

    def secondary_streams(self):
        """Index of the residuals in each stream."""
        raise NotImplementedError

    # Shared parts.

    def _set_scale(self, kx, ky):
        self.qx, self.qy = 2.0**kx, 2.0**ky

    @property
    def lattice(self):
        """Forecast across the scan, scan axes and scales."""
        return self.forecast[0], self.c, self.s, self.use, self.qx, self.qy

    def _native(self):
        def x(a, dtype="f8"):
            return np.ascontiguousarray(a, dtype=dtype)

        ac, al = self.forecast
        return (
            x(self.v, "?").view("u1"), x(self.c), x(self.s), x(self.use, "?").view("u1"),
            x(self.qx), x(self.qy), x(ac), x(al),
        )

    def _sky_mapper(self, y, x):
        """Arguments of the sky mapper's predictor, which uses all other CCDs."""
        al, ac = rotate(x, y, self.c, self.s, self.use, self.qx[:, None], self.qy[:, None])
        k, _ = anchors(self.v)
        return (
            *self._native(), np.ascontiguousarray(k, dtype="i8"), np.ascontiguousarray(al),
            np.ascontiguousarray(ac), *self.geometry.grouping, get_threads(),
        )

    def _sky_mapper_streams(self):
        for use in (True, False):
            yield self.v[:, 0] & (self.use[:, 0] == use)

    def pack(self, al, ac) -> bytes:
        rows, v = self.rows, self.v
        model = self.fit(al, ac)
        px, py = to_plane(al, ac, self.c, self.s)
        star_x, star_y = star_exponents(rows.ra, rows.dec, self.log2)
        mode_x, kx = _choose_exponents(px, v, star_x)
        mode_y, ky = _choose_exponents(py, v, star_y)
        self._set_scale(kx, ky)
        qx, qy = self.qx[:, None], self.qy[:, None]
        px, py = np.rint(px * qx), np.rint(py * qy)
        px = np.where(np.isfinite(px), px, 0).astype("i8")
        py = np.where(np.isfinite(py), py, 0).astype("i8")
        y, x = np.where(self.use, py, px), np.where(self.use, px, py)
        del px, py

        rotation = Rotation(rows.angle, x, y, self.use, qx, qy)
        tag = rotation.find_tags(al, ac)
        al2, ac2 = rotation.apply(tag)
        rest = [pack_array_tight(zigzag64(a[v].view("i8") - b[v].view("i8"))) for a, b in ((al, al2), (ac, ac2))]
        del rotation, al2, ac2
        divisor, step = np.zeros(v.shape, "i1"), np.zeros(v.shape, "u1")
        divisor[v] = ((tag & 31).astype("i4") - 12).astype("i1")
        step[v] = (tag >> 5).astype("u1")
        o = self.order
        tags = self.pack_tags(divisor[o][v[o]], step[o][v[o]].astype("u2"), rows.angle[o][v[o]])

        out = bytearray([_ALWAYS | (_PER_STAR if mode_x >= 128 or mode_y >= 128 else 0), mode_x, mode_y])
        out += model + tags + self.pack_primary(y)
        residual = self.predict_secondary(y, x, undo=False)
        for k in self.secondary_streams():
            out += pack_array_tight(zigzag64(residual[k]))
        del residual
        first = _rs.encode_sky_mapper_positions(np.ascontiguousarray(y), np.ascontiguousarray(x), *self._sky_mapper(y, x))
        for part in first:
            for k in self._sky_mapper_streams():
                out += pack_array_tight(zigzag64(part[k]))
        return bytes(out + b"".join(rest) + pack_odd_nans(al, v) + pack_odd_nans(ac, v))

    def unpack(self, data):
        rows, v, n = self.rows, self.v, len(self.v)
        r = io.BytesIO(data)
        flags, mode_x, mode_y = r.read(3)
        if flags & ~_PER_STAR != _ALWAYS:
            raise ValueError("Unsupported position stream")
        star = star_exponents(rows.ra, rows.dec, self.log2) if flags & _PER_STAR else (None, None)
        self._set_scale(*(
            _shifted(own, mode - 128) if mode >= 128 else np.full(n, mode, "i4")
            for mode, own in zip((mode_x, mode_y), star)
        ))
        self.read_model(r)
        o = self.order
        parts = self.unpack_tags(r, rows.angle[o][v[o]])
        tag = np.zeros(v.shape, "u1")
        ordered = np.zeros(v.shape, "u1")
        ordered[v[o]] = (parts[1].astype("u1") << 5) | (parts[0].astype("i4") + 12).astype("u1")
        tag[o] = ordered

        y = self.unpack_primary(r)
        residual = np.zeros(v.shape, "i8")
        for k in self.secondary_streams():
            residual[k] = unzigzag64(unpack_array(r, "u8"))
        x = self.predict_secondary(y, residual, undo=True)
        del residual
        first = np.zeros(n, "i8"), np.zeros(n, "i8")
        for part in first:
            for k in self._sky_mapper_streams():
                part[k] = unzigzag64(unpack_array(r, "u8"))
        y[:, 0], x[:, 0] = _rs.decode_sky_mapper_positions(*first, *self._sky_mapper(y, x))

        rotation = Rotation(rows.angle, x, y, self.use, self.qx[:, None], self.qy[:, None])
        offsets = rotation.apply(tag[v])
        for a in offsets:
            a[v] = (a[v].view("i8") + unzigzag64(unpack_array(r, "u8"))).view("f8")
        for a in offsets:
            unpack_odd_nans(r, a)
        assert r.tell() == len(data), "Unexpected bytes after a position stream"
        return offsets
