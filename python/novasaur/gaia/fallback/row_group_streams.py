"""Number arrays of the row-group codec, with their own container and settings."""

from __future__ import annotations

import numpy as np

from novasaur import _novasaur_rs as _rs

from ..streams import NAN32, pack_bytes, read_blob, unpack_bytes
from ..tasks import get_threads


def pack_numbers(x) -> bytes:
    """Pcodec or byte-shuffled Zstandard, whichever is smaller."""
    x = np.ascontiguousarray(x.ravel())
    if not x.size:
        return b"0"
    return _rs.encode_numbers(x.view("u1"), x.dtype.str[1:], "auto", get_threads())


def unpack_numbers(r, dtype) -> np.ndarray:
    kind = r.read(1)
    if kind == b"0":
        return np.empty(0, dtype=dtype)
    if kind == b"p":
        return _rs.pco_decompress(read_blob(r), np.dtype(dtype).str[1:]).view(dtype)
    assert kind == b"z"
    return np.frombuffer(_rs.byte_unshuffle(unpack_bytes(r), np.dtype(dtype).itemsize), dtype=dtype).copy()


def pack_sparse(x) -> bytes:
    """Values that are not the usual NaN, behind a mask."""
    blank = x.view("u4") == NAN32
    return pack_bytes(np.packbits(blank).tobytes()) + pack_numbers(x[~blank])


def unpack_sparse(r, n: int) -> np.ndarray:
    blank = np.unpackbits(np.frombuffer(unpack_bytes(r), "u1"), count=n * 10).view("?")
    words = np.full(n * 10, NAN32, "u4")
    words[~blank] = unpack_numbers(r, "f4").view("u4")
    return words.view("f4").reshape(n, 10)


def unpack_rows(r, n: int, dtype) -> np.ndarray:
    return unpack_numbers(r, dtype).reshape(n, 10)


def unpack_columns(r, n: int, dtype) -> np.ndarray:
    """Values that were stored CCD by CCD."""
    return unpack_numbers(r, dtype).reshape(10, n).T.copy()


def zigzag32(x) -> np.ndarray:
    """Signed integers as unsigned ones, the smallest magnitudes first."""
    x = x.view("i4")
    return ((x << 1) ^ (x >> 31)).view("u4")


def unzigzag32(u) -> np.ndarray:
    return ((u >> 1) ^ (-(u & 1))).view("i4")
