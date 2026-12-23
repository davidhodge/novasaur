"""Small columns that describe the observation windows.

Which CCDs were used, field of view and detector row, gates, the across-scan rate
and window position, and the transit number.
"""

from __future__ import annotations

import numpy as np

from novasaur import _novasaur_rs as _rs

from .arithmetic import argsort, lexsort
from .streams import (
    pack_array,
    pack_bytes_tight,
    pack_smaller,
    unpack_array,
    unpack_bytes,
    unpack_smaller,
)

_BITS = np.arange(10, dtype="u2")


def pack_mask(m: np.ndarray) -> bytes:
    """Which CCDs of each transit have a scan angle."""
    return pack_smaller((m * (1 << _BITS)).sum(1).astype("u2"))


def unpack_mask(r, n: int) -> np.ndarray:
    pattern = unpack_smaller(r, "u2")
    assert len(pattern) == n
    return ((pattern[:, None] >> _BITS) & 1).astype(np.bool_)


def pack_rows(f: np.ndarray, row: np.ndarray) -> bytes:
    """Field of view and detector row."""
    return pack_bytes_tight(((f.astype("u1") << 3) | row.astype("u1")).tobytes())


def unpack_rows(r, n: int) -> tuple[np.ndarray, np.ndarray]:
    joint = np.frombuffer(unpack_bytes(r), "u1").copy()
    assert len(joint) == n
    return (joint >> 3).astype(np.bool_), (joint & 7).astype("i4")


def pack_gates(gates: np.ndarray) -> bytes:
    assert gates.min() >= 0 and gates.max() <= 255
    return pack_bytes_tight(np.ascontiguousarray(gates.astype("u1")).tobytes())


def unpack_gates(r, n: int) -> np.ndarray:
    return np.frombuffer(unpack_bytes(r), "u1").reshape(n, 10).astype("i4")


# Across-scan rate -----------------------------------------------------------


def halving(count: int):
    """Passes over ``count`` rows: every 128th first, then the rows halfway between known ones.

    Yields the rows of a pass and their known neighbours, which the first pass lacks.
    """
    yield np.arange(0, count, 128), None, None
    for gap in (64, 32, 16, 8, 4, 2, 1):
        j = np.arange(gap, count, 2 * gap)
        yield j, j - gap, np.minimum(j + gap, (count - 1) // (2 * gap) * (2 * gap))


def _rate_order(t, row, mode):
    """The fourth row has a shorter astrometric strip, so the rates of the rows differ."""
    if mode == 0:
        return argsort(t)
    return lexsort(t, (row == 4 if mode in (1, 3) else row).astype("i4"))


def _rate_passes(t, y, mode):
    """Rows of each pass and their predicted float words. The caller fills ``y`` in between."""
    n = len(t)
    for j, l, h in halving(n):
        if l is None:
            yield j, None
            continue
        dt = t[h] - t[l]
        a = np.where(dt > 0, (t[j] - t[l]) / np.maximum(dt, 1), 0.0)
        yl, yh = y[l].astype("f8"), y[h].astype("f8")
        pred = yl + (yh - yl) * a
        if mode >= 3:
            gap = j[0] if len(j) else 1
            ll = np.maximum(0, l - 2 * gap)
            hh = np.minimum(h + 2 * gap, ((n - 1) // (2 * gap)) * (2 * gap))
            left, right = t[l] - t[ll], t[hh] - t[h]
            ok = (dt > 0) & (dt < 2_000_000_000)
            ok &= (left > 0) & (right > 0) & (left < 3_000_000_000) & (right < 3_000_000_000)
            slope = (yh - yl) / np.maximum(dt, 1)
            before = (yl - y[ll]) / np.maximum(left, 1)
            after = (y[hh] - yh) / np.maximum(right, 1)
            b0 = (slope - before) / np.maximum(dt + left, 1)
            b1 = (after - slope) / np.maximum(dt + right, 1)
            # Second divided difference interpolated to the target.
            b = b0 + (b1 - b0) * (t[j] - t[ll]) / np.maximum(t[hh] - t[ll], 1)
            bend = b * (t[j] - t[l]) * (t[j] - t[h])
            pred += np.where(ok & (abs(bend) < 0.25 * abs(yh - yl)), bend, 0.0)
        yield j, pred.astype("f4").view("i4")


def pack_rate_stream(t, rate, row=None, mode=0, order=None) -> bytes:
    """Interpolate in time, over all rows (mode 0) or within groups of detector rows."""
    order = _rate_order(t, row, mode) if order is None else order
    y = rate[order]
    return b"".join(
        pack_array(y[j] if word is None else y[j].view("i4") - word)
        for j, word in _rate_passes(t[order], y, mode)
    )


def unpack_rate_stream(r, t, row=None, mode=0) -> np.ndarray:
    order = _rate_order(t, row, mode)
    y = np.empty(len(t), "f4")
    for j, word in _rate_passes(t[order], y, mode):
        y[j] = unpack_array(r, "f4") if word is None else (word + unpack_array(r, "i4")).view("f4")
    out = np.empty_like(y)
    out[order] = y
    return out


def pack_rate(t, rate, row) -> bytes:
    """The shortest of five streams. A byte says which one it is.

    Modes 1 and 3 share one order, 2 and 4 the other. Modes 3 and 4 add the bend of
    the rate between its neighbours.
    """
    x = np.ascontiguousarray
    return _rs.encode_rate_stream(x(t, "i8"), x(rate, "f4"), x(row, "i4"))


def _unpack_native(r, decode, *args):
    """Run a native decoder on the rest of ``r`` and advance ``r`` past what it read."""
    with r.getbuffer() as whole, whole[r.tell():] as rest:
        *out, used = decode(rest, *args)
    r.seek(used, 1)
    return out[0] if len(out) == 1 else tuple(out)


def unpack_rate(r, t, row) -> np.ndarray:
    return _unpack_native(r, _rs.decode_rate_stream, np.ascontiguousarray(t, "i8"), np.ascontiguousarray(row, "i4"))


# Across-scan window position ------------------------------------------------


def _basis(f, row, zeta, rate, m):
    x = np.ascontiguousarray
    return x(f, "?").view("u1"), x(row, "i4"), x(zeta, "f4"), x(rate, "f4"), x(m, "?").view("u1")


def pack_windows(mu, t, f, row, zeta, rate, m, transit_id) -> bytes:
    """Column ``mu``, and with it the low twelve bits of the transit number.

    Those bits are the AF1 coordinate before the centre of the window was rounded to
    an even pixel. A line in field angle and rate per detector group predicts them, and
    the window edges follow in exposure order, where they are nearly piecewise constant.
    """
    x = np.ascontiguousarray
    return _rs.encode_window_stream(x(mu, "f4"), x(t, "i8"), _basis(f, row, zeta, rate, m), x(transit_id, "i8"))


def unpack_windows(r, t, f, row, zeta, rate, m) -> tuple[np.ndarray, np.ndarray]:
    """The column and the low bits of the transit number."""
    return _unpack_native(r, _rs.decode_window_stream, np.ascontiguousarray(t, "i8"), _basis(f, row, zeta, rate, m))


# Transit number -------------------------------------------------------------
#
# The high bits of a transit number count on-board time. One pixel time spans 2457/512
# ticks, and 890 is the fitted upper residue. A coarse phase per slot of 2^39 ns
# predicts the count.


def pack_transit_ids(transit_id, t, f, row) -> bytes:
    x = np.ascontiguousarray
    return _rs.encode_transit_id_stream(x(transit_id, "i8"), x(t, "i8"), x(f, "?").view("u1"), x(row, "i4"))


def unpack_transit_ids(r, t, f, row, low) -> np.ndarray:
    x = np.ascontiguousarray
    return _unpack_native(r, _rs.decode_transit_id_stream, x(t, "i8"), x(f, "?").view("u1"), x(row, "i4"), x(low, "i4"))
