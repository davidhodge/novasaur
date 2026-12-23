"""Codec of one row group on its own, for files with gaps in the CCD times.

It needs no other row group and no catalogue column besides the position and the source.
The streams follow each other in the order in which the columns depend on each other.
"""

from __future__ import annotations

import io

import numpy as np

from novasaur import _novasaur_rs as _rs

from .. import pages, scan_angles
from ..arithmetic import argsort
from ..decoder import valid_rows
from ..focal_plane import GRID_CHANGES, PIXEL_TIME
from ..layout import MEASUREMENTS
from ..motion import SourceRows
from ..sky import source_inputs
from ..streams import (
    blob,
    pack_bytes,
    raw_bytes,
    read_blob,
    read_u32,
    u32,
    unpack_bytes,
    unzstd,
)
from ..tasks import get_threads, run_all
from . import detector
from .row_group_errors import pack_centroid_error, unpack_centroid_error
from .row_group_positions import pack_positions, unpack_positions
from .row_group_streams import (
    pack_numbers,
    pack_sparse,
    unpack_columns,
    unpack_numbers,
    unpack_rows,
    unpack_sparse,
    unzigzag32,
    zigzag32,
)
from .row_group_times import field_angles, pack_times, unpack_times

# Clock gap in ns after which the pixel fractions start again.
_CLOCK_GAP = 100000000000
_PLAIN = np.uint32(0x80000000)


# Window position ------------------------------------------------------------

# Seconds from AF1 to each CCD, and the usual rounding of the window there.
_ELAPSED = np.array([-9.915, 0, 4.856, 9.716, 14.576, 19.436, 24.296, 29.156, 34.016, 38.873])
_ROUNDING = np.array([-0.5, 0, 0, 0, 0.2, 0.2, 0.3, 0.45, 0.5, 0.55])


class _Windows:
    def __init__(self, zeta, rate, valid):
        self.z = field_angles(zeta, valid)
        self.rate = np.nan_to_num(rate).astype("f8")
        self.valid = valid

    def centre(self, f):
        """Window at AF1. ``f`` is the field of view, for all rows or per row."""
        row = np.rint(4 + (f - 0.5) * 1.23 - self.z / 0.099)
        w = 2246.5 + 2017 * (row - 4) - 2500.5 * f + 20367 * self.z - 19.4 * self.rate
        return np.rint(w).astype("i4")

    def drift(self, f):
        d = np.rint(_ELAPSED[None, :] * self.rate[:, None] + _ROUNDING).astype("i4")
        d[f, 0] = np.rint(-5.06 * self.rate[f] - 0.5).astype("i4")
        return d

    def pack(self, window) -> bytes:
        w = window.astype("i4")
        assert np.array_equal(w.astype("f4").view("u4"), window.view("u4"))
        f = abs(self.centre(True) - w[:, 1]) < abs(self.centre(False) - w[:, 1])
        centre, drift = self.centre(f), self.drift(f)
        centre[~self.valid] = 0
        w[:, 0] -= w[:, 1] + drift[:, 0]
        w[:, 0] = (w[:, 0] << 1) | f
        w[:, 2:] -= w[:, 1:2] + drift[:, 2:]
        w[:, 1] -= centre
        return pack_numbers(zigzag32(w))

    def unpack(self, r) -> np.ndarray:
        w = unzigzag32(unpack_rows(r, len(self.valid), "u4"))
        f = (w[:, 0] & 1).astype("?")
        w[:, 0] >>= 1
        centre, drift = self.centre(f), self.drift(f)
        centre[~self.valid] = 0
        w[:, 1] += centre
        w[:, 0] += w[:, 1] + drift[:, 0]
        w[:, 2:] += w[:, 1:2] + drift[:, 2:]
        return w.astype("f4")


# Transit number -------------------------------------------------------------


def _transit_inputs(t, window, gates, zeta, valid):
    x = np.ascontiguousarray
    return x(t, "i8"), x(window, "f4"), x(gates, "i4"), x(field_angles(zeta, valid), "f8")


def _pack_transit_ids(transit_id, *inputs) -> bytes:
    ids = np.ascontiguousarray(transit_id, "i8")
    return pack_numbers(_rs.encode_transit_ids(*_transit_inputs(*inputs), ids, get_threads()))


def _unpack_transit_ids(r, *inputs) -> np.ndarray:
    return _rs.decode_transit_ids(*_transit_inputs(*inputs), unpack_numbers(r, "u8"), get_threads())


# Pixel fractions ------------------------------------------------------------


def _fraction_grid(t):
    return 262144 >> np.searchsorted(GRID_CHANGES, t[:, :1])


def _advance(t, grid, order):
    """Pixels from row to row in time order, and from CCD to CCD."""
    first = t[order, 0]
    dt = np.diff(first, prepend=first[0])
    down = np.rint(dt * (grid[order, 0] / PIXEL_TIME)).astype("i8")
    down[dt > _CLOCK_GAP] = 0
    return down, np.rint(np.diff(t, axis=1) * (grid / PIXEL_TIME)).astype("i8")


def _pack_fractions(t, s) -> bytes:
    grid = _fraction_grid(t)
    fine = np.any((s * grid) != np.rint(s * grid), axis=1)
    grid[fine] = 262144
    a = np.rint(s * grid).astype("i8")
    assert np.array_equal((a / grid).astype("f4").view("u4"), s.view("u4")) and (a < grid).all()
    order = argsort(t[:, 0])
    down, across = _advance(t, grid, order)
    a[:, 1:] = (np.diff(a, axis=1) - across + grid // 2) % grid - grid // 2
    g, lead = grid[order, 0], a[order, 0]
    before = np.r_[0, lead[:-1]]
    before[1:][g[1:] != g[:-1]] = 0
    # The first value of a row is that of the row's place in time order.
    a[:, 0] = (lead - before - down + g // 2) % g - g // 2
    out = zigzag32(a.astype("i4"))
    out[fine, 0] |= _PLAIN
    return pack_numbers(out)


def _unpack_fractions(r, t) -> np.ndarray:
    x = unpack_rows(r, len(t), "u4")
    grid = _fraction_grid(t)
    grid[(x[:, 0] & _PLAIN) != 0] = 262144
    a = unzigzag32(x & 0x7FFFFFFF).astype("i8")
    order = argsort(t[:, 0])
    down, across = _advance(t, grid, order)
    g = grid[order, 0]
    a[order, 0] = detector.running_sum(a[:, 0] + down, g) % g
    a[:, 1:] += across
    return ((np.cumsum(a, axis=1) % grid) / grid).astype("f4")


# Charge injection -----------------------------------------------------------


def _pack_injection(a) -> bytes:
    words, signs = detector.injection_words(a[6], a[35], a[32], a[2], a[33])
    prefix = b"S" + pack_numbers(signs.astype("u8")) if len(signs) else b""
    return prefix + pack_numbers(words.T)


def _unpack_injection(r, n, a) -> np.ndarray:
    signs = None
    if r.read(1) == b"S":
        signs = unpack_numbers(r, "u8")
    else:
        r.seek(-1, 1)
    return detector.restore_injection(a[6], a[35], a[32], a[2], unpack_columns(r, n, "u4"), signs)


# Scan angle, colour factors and positions -----------------------------------


def _angle_inputs(t, ra, dec, m):
    x = np.ascontiguousarray
    return x(t, "i8"), x(ra, "f8"), x(dec, "f8"), x(m, "?").view("u1")


def _colour_factor(a, valid, i, values, undo: bool):
    """Words of a colour factor less its prediction from three rows per calibration unit."""
    x = np.ascontiguousarray
    return _rs.code_row_group_colour(
        x(values).view("u4"), x(a[36], "f4"), x(a[6], "i8"), x(a[29], "f4"), x(a[32], "i4"), x(a[2], "i8"),
        valid_rows(a[9], valid), x(a[34], "f4"), x(a[28], "f4"), i == 13, undo, get_threads(),
    )


def _position_rows(a, valid, source) -> SourceRows:
    angle, t, source, factor_al, factor_ac, correction = source_inputs(a, valid, source)
    return SourceRows(angle, t, source, None, None, factor_al, factor_ac, correction, None, None)


# Row group ------------------------------------------------------------------


def pack_group(table, a, control: bytes) -> bytes:
    """All streams of a row group. ``a`` holds its measurements, ``control`` its layout."""
    n = len(table)
    source, ra, dec = (table[i].to_numpy() for i in (1, 3, 4))
    m = np.isfinite(a[8])
    valid = m.any(1)
    assert np.all(table[7].is_valid().to_numpy(zero_copy_only=False) == valid)
    observer = np.stack([a[7], a[10], a[11]], axis=1)
    zeta = valid_rows(a[9], valid)
    colours = run_all({
        i: lambda i=i: pack_numbers(_colour_factor(a, valid, i, a[i], False)) for i in (12, 13)
    })
    return b"".join((
        u32(n), blob(control),
        pack_bytes(raw_bytes(ra) + raw_bytes(dec) + raw_bytes(source.astype("i8"))),
        pack_bytes(np.packbits(m).tobytes()),
        pack_numbers(a[9]),
        pack_numbers(a[34]),
        _Windows(a[9], a[34], valid).pack(a[36]),
        pack_numbers(a[32]),
        pack_times(a[6], a[36], a[32], a[9], m, ra, dec),
        _pack_transit_ids(a[2], a[6], a[36], a[32], a[9], valid),
        _pack_fractions(a[6], a[35]),
        _pack_injection(a),
        pack_numbers(_rs.encode_angle_words(
            *_angle_inputs(a[6], ra, dec, m), np.ascontiguousarray(a[8], "f8"), get_threads()
        )),
        pack_numbers(zigzag32(scan_angles.observer_residuals(a[6], a[8], ra, dec, m, observer)).T),
        blob(pack_positions(_position_rows(a, valid, source), a[16], a[18])),
        pack_sparse(a[28]),
        pack_centroid_error(a[19], a[28], a[32], np.isfinite(a[16]), a[6], a[2], zeta),
        pack_sparse(a[29]),
        colours[12], colours[13],
    ))


def unpack_group(r) -> tuple[dict[int, np.ndarray], bytes]:
    """Read one row group. Returns its measurements and its layout."""
    n = read_u32(r)
    control = read_blob(r)
    ra, dec, source = np.frombuffer(unpack_bytes(r), "f8").reshape(3, n)
    m = np.unpackbits(np.frombuffer(unpack_bytes(r), "u1"), count=10 * n).view("?").reshape(n, 10)
    valid = m.any(1)
    a = {}
    a[9] = unpack_numbers(r, "f4")
    a[34] = unpack_numbers(r, "f4")
    a[36] = _Windows(a[9], a[34], valid).unpack(r)
    a[32] = unpack_rows(r, n, "i4")
    a[6] = unpack_times(r, a[36], a[32], a[9], m, ra, dec)
    a[2] = _unpack_transit_ids(r, a[6], a[36], a[32], a[9], valid)
    a[35] = _unpack_fractions(r, a[6])
    a[33] = _unpack_injection(r, n, a)
    a[8] = _rs.decode_angle_words(*_angle_inputs(a[6], ra, dec, m), unpack_numbers(r, "u8"), get_threads())
    error = unzigzag32(unpack_numbers(r, "u4")).reshape(3, -1).T
    a[7], a[10], a[11] = scan_angles.restore_observer(a[6], a[8], ra, dec, m, error).T
    a[16], a[18] = unpack_positions(read_blob(r), _position_rows(a, valid, source.view("i8")))
    a[28] = unpack_sparse(r, n)
    a[19] = unpack_centroid_error(
        r, a[28], a[32], np.isfinite(a[16]), a[6], a[2], valid_rows(a[9], valid)
    )
    a[29] = unpack_sparse(r, n)
    words = {i: unpack_rows(r, n, "u4") for i in (12, 13)}
    a |= run_all({
        i: lambda i=i: _colour_factor(a, valid, i, words[i], True).view("f4") for i in (12, 13)
    })
    return a, control


def restore_group(a, control: bytes, no_split: bool) -> bytes:
    """The bytes of the row group from its measurements."""
    r = io.BytesIO(unzstd(control))
    out = []
    for i in MEASUREMENTS:
        out += read_blob(r), pages.join_column(read_blob(r), a[i], no_split, get_threads())
    return b"".join(out) + r.read()
