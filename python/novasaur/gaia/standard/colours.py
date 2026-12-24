"""Colour factors of the default level.

``colour_factor_al`` and ``colour_factor_ac`` say by how much the position of an image
shifts with the colour of the star. They come from a calibration table, so a native
predictor learns the table row by row. The extension stores its tables and residuals:
the words of images without a fit as exceptions, then per CCD the table, its setup,
the residuals and the plain words. The along-scan residuals go in blocks of 40, each
plain or as differences, sorted by their size.
"""

from __future__ import annotations

import numpy as np

from novasaur import _novasaur_rs as _rs

from ..tasks import get_threads


def _pack_blocks(x) -> bytes:
    """Integers in blocks of 40, each plain or as differences, sorted by their size."""
    return _rs.pack_blocks(np.ascontiguousarray(x, "i4"))


def _unpack_blocks(r) -> np.ndarray:
    with r.getbuffer() as whole, whole[r.tell():] as rest:
        x, used = _rs.unpack_blocks(rest)
    r.seek(used, 1)
    return x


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
    inputs = native_inputs(*columns)
    if shift is not None:
        shift = np.ascontiguousarray(shift, "f8")
    stream, along = _rs.encode_colour_stream(np.ascontiguousarray(factor, "f4"), inputs, shift, get_threads())
    return stream, shift if along is None else along


def unpack_colours(data, *columns, shift=None):
    """The factor and its shift."""
    if shift is not None:
        shift = np.ascontiguousarray(shift, "f8")
    words, along = _rs.decode_colour_stream(bytes(data), native_inputs(*columns), shift, get_threads())
    return words.view("f4"), shift if along is None else along
