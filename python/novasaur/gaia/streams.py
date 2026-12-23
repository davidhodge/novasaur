"""Byte streams of a packet: length prefixes, compressed blocks and number arrays.

Every ``pack_*`` function has a reader ``unpack_*`` that takes a binary file
object and advances it past the block.
"""

from __future__ import annotations

import lzma
from struct import pack, unpack

import numpy as np

from novasaur import _novasaur_rs as _rs

# Compression levels are part of the format: another level gives other packets.
ZSTD_FAST = 7
ZSTD_TIGHT = 19
NUMBERS = 10
NUMBERS_TIGHT = 12

# Page headers and level bytes of the Parquet layout repeat over long distances.
_LZMA = [dict(id=lzma.FILTER_LZMA2, preset=8 | lzma.PRESET_EXTREME, lc=4, pb=0, lp=0)]

NAN32 = np.uint32(0x7FC00000)
_NAN64 = np.float64(np.nan).view("u8")


# Bytes ----------------------------------------------------------------------


def u32(value) -> bytes:
    return pack("<I", int(value))


def read_u32(r) -> int:
    word = r.read(4)
    if len(word) != 4:
        raise ValueError("Truncated packet")
    return unpack("<I", word)[0]


def blob(data: bytes) -> bytes:
    """Bytes behind their length."""
    return u32(len(data)) + data


def read_blob(r) -> bytes:
    size = read_u32(r)
    data = r.read(size)
    if len(data) != size:
        raise ValueError("Truncated packet")
    return data


def raw_bytes(a: np.ndarray) -> bytes:
    return np.ascontiguousarray(a).tobytes()


def zstd(data: bytes, level: int) -> bytes:
    return _rs.zstd_compress(data, level)


def unzstd(data: bytes) -> bytes:
    return _rs.zstd_decompress(data)


def lzma_pack(data: bytes) -> bytes:
    return lzma.compress(data, format=lzma.FORMAT_RAW, filters=_LZMA)


def lzma_unpack(data: bytes) -> bytes:
    return lzma.decompress(data, format=lzma.FORMAT_RAW, filters=_LZMA)


def pack_bytes(data: bytes, level: int = ZSTD_FAST) -> bytes:
    """One Zstandard frame behind its plain and compressed lengths."""
    return u32(len(data)) + blob(zstd(data, level))


def pack_bytes_tight(data: bytes) -> bytes:
    return pack_bytes(data, ZSTD_TIGHT)


def unpack_bytes(r) -> bytes:
    size = read_u32(r)
    return _rs.zstd_decompress_exact(read_blob(r), size)


# Number arrays --------------------------------------------------------------


def pack_array(x: np.ndarray, level: int = NUMBERS, page_size: int | None = None) -> bytes:
    """The values of ``x`` in memory order, compressed with Pcodec."""
    x = np.ascontiguousarray(x.ravel())
    if x.size == 0:
        return u32(0)
    if x.dtype.itemsize == 1:
        x = x.astype("i2" if x.dtype.kind == "i" else "u2")
    return blob(_rs.pco_compress(x.view("u1"), x.dtype.str[1:], level, page_size))


def pack_array_tight(x: np.ndarray, page_size: int | None = None) -> bytes:
    return pack_array(x, NUMBERS_TIGHT, page_size)


def unpack_array(r, dtype) -> np.ndarray:
    data = read_blob(r)
    if not data:
        return np.empty(0, dtype=dtype)
    dt = np.dtype(dtype)
    if dt.itemsize == 1:
        return _rs.pco_decompress(data, "i2" if dt.kind == "i" else "u2").astype(dtype)
    return _rs.pco_decompress(data, dt.str[1:]).view(dtype)


def pack_smaller(x: np.ndarray) -> bytes:
    """Pcodec or byte-shuffled Zstandard, whichever is smaller."""
    x = np.ascontiguousarray(x.ravel())
    if x.size == 0:
        return b"0"
    plain = x.tobytes() if x.dtype.itemsize == 1 else raw_bytes(x.view("u1").reshape(-1, x.itemsize).T)
    shuffled = b"z" + pack_bytes_tight(plain)
    numbers = b"p" + pack_array(x)
    return numbers if len(numbers) < len(shuffled) else shuffled


def unpack_smaller(r, dtype) -> np.ndarray:
    kind = r.read(1)
    if kind == b"0":
        return np.empty(0, dtype=dtype)
    if kind == b"p":
        return unpack_array(r, dtype)
    assert kind == b"z", f"Unknown array kind {kind!r}"
    data = unpack_bytes(r)
    size = np.dtype(dtype).itemsize
    if size == 1:
        return np.frombuffer(data, dtype).copy()
    return np.frombuffer(_rs.byte_unshuffle(data, size), dtype=dtype).copy()


def pack_bools(b: np.ndarray) -> bytes:
    b = np.ascontiguousarray(b, dtype=np.bool_).ravel()
    if b.size == 0:
        return u32(0)
    return u32(b.size) + pack_bytes(np.packbits(b).tobytes())


def unpack_bools(r) -> np.ndarray:
    count = read_u32(r)
    if count == 0:
        return np.empty(0, dtype=np.bool_)
    return np.unpackbits(np.frombuffer(unpack_bytes(r), "u1"), count=count).view(np.bool_)


def pack_exceptions(actual: np.ndarray, expected: np.ndarray) -> bytes:
    """Position and value of every 32-bit word that differs from the expected one."""
    odd = np.flatnonzero(actual.ravel() != expected.ravel())
    if len(odd) == 0:
        return b"\x00"
    values = actual.ravel()[odd]
    return b"\x01" + pack_array_tight(odd.astype("u8")) + pack_array_tight(values.astype("u4"))


def unpack_exceptions(r, words: np.ndarray) -> None:
    """Apply the stored exceptions to the expected ``words`` in place."""
    flag = r.read(1)
    if flag == b"\x00":
        return
    assert flag == b"\x01"
    at = unpack_array(r, "u8").astype(np.intp)
    words.ravel()[at] = unpack_array(r, "u4")


def pack_odd_nans(a: np.ndarray, present: np.ndarray) -> bytes:
    """Words of the absent float64 values that are not the usual NaN."""
    odd = (~present) & (a.view("u8") != _NAN64)
    at = np.flatnonzero(odd.ravel()).astype("u4")
    if at.size == 0:
        return u32(0)
    return u32(at.size) + pack_array_tight(at) + pack_array_tight(a.view("u8").ravel()[at])


def unpack_odd_nans(r, a: np.ndarray) -> None:
    if read_u32(r) == 0:
        return
    at = unpack_array(r, "u4")
    a.view("u8").ravel()[at] = unpack_array(r, "u8")


# Adaptive coder -------------------------------------------------------------


def _contexts(columns) -> np.ndarray:
    return np.ascontiguousarray(np.stack([np.asarray(x).astype("u2") for x in columns], axis=1))


def pack_adaptive(d: np.ndarray, scale, *contexts) -> bytes:
    """Small integers, coded with probabilities learned per context while coding.

    ``scale`` is the expected size of each value in steps of 1/256 octave.
    """
    c = _contexts(contexts)
    s = np.ascontiguousarray(np.broadcast_to(np.asarray(scale, "i4"), len(d)))
    return blob(_rs.adaptive_encode(np.ascontiguousarray(d, dtype="i8"), s, c))


def unpack_adaptive(r, scale, *contexts) -> np.ndarray:
    c = _contexts(contexts)
    s = np.ascontiguousarray(np.broadcast_to(np.asarray(scale, "i4"), len(c)))
    return _rs.adaptive_decode(read_blob(r), s, c)


# Integer views --------------------------------------------------------------


def zigzag64(x: np.ndarray) -> np.ndarray:
    """Signed integers as unsigned ones, the smallest magnitudes first."""
    u = x.view("u8")
    return (u << 1) ^ (u.view("i8") >> 63).view("u8")


def unzigzag64(u: np.ndarray) -> np.ndarray:
    return ((u >> 1) ^ (-(u & 1))).view("i8")


def zigzag16(x: np.ndarray) -> np.ndarray:
    u = x.astype("i2")
    return ((u << 1) ^ (u >> 15)).view("u2")


def unzigzag16(u: np.ndarray) -> np.ndarray:
    u = u.astype("u2")
    return ((u >> 1) ^ (-(u & np.uint16(1)))).view("i2")


def float_order(x: np.ndarray) -> np.ndarray:
    """float32 words as integers in numerical order, so that a sign change is a small step."""
    i = x.view("i4").astype("i8")
    return np.where(i < 0, -(i & 0x7FFFFFFF), i)


def from_float_order(i: np.ndarray) -> np.ndarray:
    # Negative zero shares a value with zero. Callers list it as an exception.
    return np.where(i < 0, (-i) | 0x80000000, i).astype("u4").view("f4")
