"""Colour factors for files with missing colours.

The native predictor is the one of the ``standard`` level. Only the streams differ.
"""

from __future__ import annotations

import io

import numpy as np

from novasaur import _novasaur_rs as _rs

from ..standard.colours import native_inputs
from ..streams import (
    NAN32,
    pack_array_tight,
    pack_exceptions,
    unpack_array,
    unpack_exceptions,
)
from ..tasks import get_threads


def pack_colours(factor, *columns, shift=None):
    """One of the two factors, and the shift that the along-scan factor implies per value."""
    across = shift is not None
    inputs = native_inputs(*columns)
    missing = ~inputs[0].view("?")
    blank = np.full(int(missing.sum()), NAN32 if across else 0, "u4")
    out = bytearray(pack_exceptions(factor.view("u4")[missing], blank))
    values = np.ascontiguousarray(factor, "f4")
    if across:
        native = _rs.encode_colour_across(values, *inputs, np.ascontiguousarray(shift, "f8"), get_threads())
        parts = [part[c] for c in range(10) for part in native]
    else:
        tables, setup, residual, plain, shift = _rs.encode_colour_along(values, *inputs, get_threads())
        parts = [part[c] for c in range(10) for part in (tables, setup)]
        parts += [part[c] for c in range(10) for part in (residual, plain)]
    for part in parts:
        out += pack_array_tight(part)
    return bytes(out), shift


def unpack_colours(data, *columns, shift=None):
    across = shift is not None
    inputs = native_inputs(*columns)
    r = io.BytesIO(data)
    missing = ~inputs[0].view("?")
    blank = NAN32 if across else 0
    words = np.full(missing.shape, blank, "u4")
    other = np.full(int(missing.sum()), blank, "u4")
    unpack_exceptions(r, other)
    words[missing] = other
    parts = tables, setup, residual, plain = [], [], [], []
    kinds = "f4", "f4", "i4", "u4"
    passes = [(0, 1, 2, 3)] if across else [(0, 1), (2, 3)]
    for members in passes:
        for _ in range(10):
            for k in members:
                parts[k].append(np.ascontiguousarray(unpack_array(r, kinds[k])))
    if across:
        shift = np.ascontiguousarray(shift, "f8")
    out, shift = _rs.decode_colour(words, tables, setup, residual, plain, *inputs, shift, get_threads())
    return out.view("f4"), shift
