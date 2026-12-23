"""Scan angle, across-scan field angle, and the barycentric quantities of a transit.

All three vary smoothly with time once they are expressed in a frame fixed to the
stars. So the rows are coded in time order from coarse to fine, and each value is
interpolated between rows that are already known.
"""

from __future__ import annotations

import numpy as np

from novasaur import _novasaur_rs as _rs

from .arithmetic import DEG2RAD, RAD2DEG, argsort, atan2, sincos
from .sky import central_ccd, tangent_axes
from .streams import NUMBERS, pack_array, unpack_array
from .tasks import get_threads
from .windows import halving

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


class _SpinAxis:
    """The spin axis at each transit follows from star, scan angle and field angle."""

    def __init__(self, t, angle, ra, dec, m):
        v = m.any(1)
        k = central_ccd(m[v])
        when = t[v, k]
        self.order = argsort(when)
        self.t = when[self.order]
        p, q = tangent_axes(ra[v][self.order], dec[v][self.order])
        self.star = np.cross(p, q)
        s, c = sincos(angle[v, k][self.order] * DEG2RAD)
        self.pole = np.cross(self.star, p * s[:, None] + q * c[:, None])

    def passes(self, zeta):
        """Rows of each pass and the expected float words. The caller fills ``zeta`` in between."""
        axis = np.zeros((len(self.t), 3), dtype="f8")
        for j, l, h in halving(len(self.t)):
            if l is None:
                yield j, None
            else:
                dt = (self.t[h] - self.t[l]).astype("f8")
                a = np.where(dt > 0, (self.t[j] - self.t[l]).astype("f8") / np.maximum(dt, 1.0), 0.0)
                x = axis[l] + (axis[h] - axis[l]) * a[:, None]
                x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
                s = np.clip((self.star[j] * x).sum(1), -1.0, 1.0)
                yield j, (atan2(s, np.sqrt(1.0 - s * s)) * RAD2DEG).astype("f4").view("i4")
            s, c = sincos(zeta[j].astype("f8") * DEG2RAD)
            axis[j] = self.pole[j] * c[:, None] + self.star[j] * s[:, None]


def pack_zeta(t, angle, ra, dec, m, zeta) -> bytes:
    axis = _SpinAxis(t, angle, ra, dec, m)
    y = zeta[axis.order]
    return b"".join(
        pack_array(y[j] if word is None else y[j].view("i4") - word) for j, word in axis.passes(y)
    )


def unpack_zeta(r, t, angle, ra, dec, m) -> np.ndarray:
    axis = _SpinAxis(t, angle, ra, dec, m)
    y = np.empty(len(axis.order), dtype="f4")
    for j, word in axis.passes(y):
        y[j] = unpack_array(r, "f4") if word is None else (word + unpack_array(r, "i4")).view("f4")
    out = np.empty_like(y)
    out[axis.order] = y
    return out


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


class _Observer:
    """The three values are the position of Gaia in the frame of star and scan."""

    # Light travel time per astronomical unit in ns. The factors are in units of one.
    SCALE = np.array([499004783836.1564, 1.0, 1.0])

    def __init__(self, t, angle, ra, dec, m):
        v = np.flatnonzero(m.any(1))
        k = central_ccd(m[v])
        when = t[v, k]
        self.order = argsort(when)
        self.t = when[self.order]
        self.frame = scan_frames(angle[v, k], ra[v], dec[v])[self.order]

    def passes(self, values):
        """Rows of each pass and the expected float words. The caller fills ``values`` in between."""
        place = np.zeros((len(self.t), 3))
        for j, l, h in halving(len(self.t)):
            f = self.frame[j]
            if l is None:
                expected = np.zeros((len(j), 3), "f4")
            else:
                a = (self.t[j] - self.t[l]) / np.maximum(self.t[h] - self.t[l], 1)
                x = place[l] + (place[h] - place[l]) * a[:, None]
                x = f[:, :, 0] * x[:, None, 0] + f[:, :, 1] * x[:, None, 1] + f[:, :, 2] * x[:, None, 2]
                expected = (x * self.SCALE).astype("f4")
            yield j, expected.view("i4")
            x = values[j] / self.SCALE
            place[j] = f[:, 0, :] * x[:, 0:1] + f[:, 1, :] * x[:, 1:2] + f[:, 2, :] * x[:, 2:3]


def observer_residuals(t, angle, ra, dec, m, values) -> np.ndarray:
    """Differences between float words. ``values`` has a row per transit with a scan angle."""
    model = _Observer(t, angle, ra, dec, m)
    y, error = values[model.order], np.empty(values.shape, "i4")
    for j, word in model.passes(y):
        error[j] = y[j].view("i4") - word
    out = np.empty_like(error)
    out[model.order] = error
    return out


def restore_observer(t, angle, ra, dec, m, residuals) -> np.ndarray:
    model = _Observer(t, angle, ra, dec, m)
    error, y = residuals[model.order], np.empty(residuals.shape, "f4")
    for j, word in model.passes(y):
        y[j] = (word + error[j]).view("f4")
    out = np.empty_like(y)
    out[model.order] = y
    return out


def pack_observer(t, angle, ra, dec, m, values) -> bytes:
    """Barycentric correction and parallax factors, given as three columns."""
    error = observer_residuals(t, angle, ra, dec, m, values)
    return b"".join(pack_array(error[:, k]) for k in range(3))


def unpack_observer(r, t, angle, ra, dec, m) -> np.ndarray:
    """The three columns as rows of an array."""
    error = np.column_stack([unpack_array(r, "i4") for _ in range(3)])
    return restore_observer(t, angle, ra, dec, m, error).T
