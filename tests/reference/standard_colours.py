"""``standard.colours``: the colour streams of the default level, as NumPy wrote them.

``colour_factor_al`` and ``colour_factor_ac`` say by how much the position of an image
shifts with the colour of the star. They come from a calibration table, so a native
predictor learns the table row by row. This module stores its tables and residuals.
"""

from __future__ import annotations

import io

import numpy as np

from novasaur import _novasaur_rs as _rs

from novasaur.gaia.arithmetic import argsort
from novasaur.gaia.streams import (
    NAN32,
    pack_array_tight,
    pack_bools,
    pack_exceptions,
    read_u32,
    u32,
    unpack_array,
    unpack_bools,
    unpack_exceptions,
)
from novasaur.gaia.tasks import get_threads

_BLOCK = 40


def _pack_blocks(x) -> bytes:
    """Integers in blocks of 40, each plain or as differences, sorted by their size.

    Sorting makes the pages of the integer coder more homogeneous.
    """
    n = len(x)
    if n < _BLOCK:
        return u32(n) + pack_array_tight(x)
    x = np.pad(x, (0, (-n) % _BLOCK))
    d = np.diff(x, prepend=np.int32(0)).reshape(-1, _BLOCK)
    x = x.reshape(-1, _BLOCK)
    plain, stepped = _rs.block_scale(x.ravel(), d.ravel())
    use = stepped + 0.5 / _BLOCK < plain
    size = np.rint(1.5 * np.minimum(plain, stepped)).astype("i4")
    x[use] = d[use]
    return (
        u32(n) + pack_bools(use) + pack_array_tight(size)
        + pack_array_tight(x[argsort(size)].ravel(), page_size=32768)
    )


def _unpack_blocks(r) -> np.ndarray:
    n = read_u32(r)
    if n < _BLOCK:
        return unpack_array(r, "i4")
    use = unpack_bools(r)
    size = unpack_array(r, "i4")
    d = unpack_array(r, "i4").reshape(-1, _BLOCK)
    x = np.empty_like(d)
    x[argsort(size)] = d
    # Cumulative sum that starts again after every plain block.
    total = np.cumsum(x.ravel(), dtype="i4").reshape(-1, _BLOCK)
    offset = np.r_[np.int32(0), total[:, -1] - x[:, -1]]
    start = np.maximum.accumulate(np.where(use, 0, np.arange(1, len(use) + 1)))
    x[use] = total[use] - offset[start[use], None]
    return x.ravel()[:n]


def native_inputs(error, m, gates, transit_id, t, zeta, rate, window, g_class):
    """Arguments that both directions of the native predictor share."""
    x = np.ascontiguousarray
    return (
        x(np.isfinite(error), "u1"), x(m, "u1"), x(gates, "i4"), x(transit_id, "i8"), x(t, "i8"),
        x(zeta, "f4"), x(rate, "f4"), x(window, "f4"), x(g_class, "i4"),
    )


def pack_colours(factor, *columns, shift=None):
    """One of the two factors. ``columns`` are the arguments of ``native_inputs``.

    The across-scan factor needs the ``shift`` that the along-scan factor implies for
    each value. Returns the stream and that shift.
    """
    across = shift is not None
    inputs = native_inputs(*columns)
    missing = ~inputs[0].view("?")
    blank = NAN32 if across else 0
    out = bytearray(pack_exceptions(factor.view("u4")[missing], np.full(missing.sum(), blank, "u4")))
    values = np.ascontiguousarray(factor, "f4")
    if across:
        native = _rs.encode_colour_across(values, *inputs, np.ascontiguousarray(shift, "f8"), get_threads())
        tables, setup, residual, plain = native
    else:
        tables, setup, residual, plain, shift = _rs.encode_colour_along(values, *inputs, get_threads())
    for c in range(10):
        out += pack_array_tight(tables[c].reshape(-1, 3).T)
        out += pack_array_tight(setup[c].reshape(-1, 3).T)
        out += pack_array_tight(residual[c]) if across and c else _pack_blocks(residual[c])
        out += pack_array_tight(plain[c])
    return bytes(out), shift


def unpack_colours(data, *columns, shift=None):
    """The factor and its shift."""
    across = shift is not None
    inputs = native_inputs(*columns)
    r = io.BytesIO(data)
    missing = ~inputs[0].view("?")
    blank = NAN32 if across else 0
    words = np.full(missing.shape, blank, "u4")
    other = np.full(missing.sum(), blank, "u4")
    unpack_exceptions(r, other)
    words[missing] = other
    tables, setup, residual, plain = [], [], [], []
    for c in range(10):
        tables.append(unpack_array(r, "f4").reshape(3, -1).T.flatten())
        setup.append(unpack_array(r, "f4").reshape(3, -1).T.flatten())
        residual.append(unpack_array(r, "i4") if across and c else _unpack_blocks(r))
        plain.append(unpack_array(r, "u4"))
    if r.read(1):
        raise ValueError("Unexpected bytes after the colour factors")
    if across:
        shift = np.ascontiguousarray(shift, "f8")
    out, shift = _rs.decode_colour(words, tables, setup, residual, plain, *inputs, shift, get_threads())
    return out.view("f4"), shift
