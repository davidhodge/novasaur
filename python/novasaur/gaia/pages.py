"""Parquet pages of one column chunk, split into values and everything else.

ESA's files are written by parquet-mr: every page is one Zstandard frame of level
5. A column that the codec models is stored as a recipe: page headers, level
bytes and the plan of the dictionary indices, without the values. The bytes
between those columns are kept as they are, except that their frames are
unpacked so that they compress again together. Rebuilding the frames gives the
original bytes.
"""

from __future__ import annotations

import io

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from novasaur import _novasaur_rs as _rs

from .streams import NUMBERS_TIGHT, blob, read_blob, read_u32, u32
from .tasks import get_threads

# Dictionary pages of these columns between the modelled ones hold numbers.
NUMBER_DICTIONARIES = {1: "i8", 3: "f8", 4: "f8", 5: "f4", 14: "f4", 15: "f4", 30: "f4"}
_TYPES = ["i8", "f8", "f4"]
# Parquet's number for a page that holds its values themselves.
_PLAIN = 0


def without_block_splitter(parquet) -> bool:
    """Whether the file comes from the older of ESA's two writers.

    Both use level 5, but parquet-mr 1.14.0 predates the block splitter that later
    Zstandard releases apply by default. The packet header records the answer.
    """
    return (parquet.metadata.created_by or "").startswith("parquet-mr version 1.14.0 ")


def _dictionary(values: np.ndarray) -> bytes:
    # One dictionary key per physical value. Use integer views to retain each
    # float's payload, and never split a float64 into two 32-bit keys.
    words = values.reshape(-1).view(np.dtype(f"i{values.itemsize}"))
    return pc.dictionary_encode(pa.array(words)).dictionary.to_numpy().tobytes()


def split_column(chunk: bytes, meta, values: np.ndarray) -> bytes:
    """Recipe that turns ``values`` back into the bytes of their column chunk."""
    return _rs.split_column(
        bytes(chunk), np.ascontiguousarray(values).ravel().view("u1"), values.itemsize, values.ndim,
        _dictionary(values) if meta.has_dictionary_page else None, get_threads(),
    )


def join_column(recipe: bytes, values: np.ndarray, no_split: bool, threads: int) -> bytes:
    """Bytes of the column chunk that ``split_column`` took apart."""
    values = np.ascontiguousarray(values)
    return _rs.join_column(recipe, values.reshape(-1).view("u1"), values.itemsize, no_split, threads)


def unpack_frames(
    data: bytes, number_pages: list[tuple[int, int, str]], numbers: list[bytes], first: int = 0
) -> tuple[bytes, list[int]]:
    """Unpack every frame in ``data``. Returns the new bytes and the frame offsets.

    ``number_pages`` gives the byte ranges of dictionary pages and their types. Those
    pages are appended to ``numbers`` as compressed arrays, with indices from ``first``.
    """
    out = bytearray()
    at = 0
    offsets: list[int] = []
    for start, size, page in _rs.unpack_frames(data, get_threads()):
        offsets.append(start)
        out += blob(data[at:start])
        kind = None
        for low, high, dtype in number_pages:
            if low <= start < high:
                if len(page) > 0 and len(page) % np.dtype(dtype).itemsize == 0:
                    kind = dtype
                break
        if kind is None:
            out += b"Z" + blob(page)
        else:
            out += b"P" + u32(first + len(numbers)) + bytes([_TYPES.index(kind)])
            numbers.append(_rs.pco_compress(np.frombuffer(page, "u1"), kind, NUMBERS_TIGHT, None))
        at = start + size
    out += blob(data[at:]) + b"E"
    return bytes(out), offsets


def repack_frames(part: bytes, numbers: list[bytes], no_split: bool, threads: int) -> bytes:
    """Undo ``unpack_frames``."""
    return _rs.repack_frames(part, numbers, no_split, threads)


def frames(part: bytes, numbers: list[bytes]) -> list[tuple[bytes, bytes]]:
    """Each page of an unpacked part, behind the bytes that precede it."""
    r = io.BytesIO(part)
    out: list[tuple[bytes, bytes]] = []
    while True:
        prefix = read_blob(r)
        kind = r.read(1)
        if kind == b"E":
            return out
        if kind == b"P":
            page = numbers[read_u32(r)]
            r.read(1)
            out.append((prefix, page))
        else:
            assert kind == b"Z"
            out.append((prefix, read_blob(r)))


def dictionary_indices(data: bytes, count: int) -> np.ndarray:
    """Decode the run-length and bit-packed indices of a data page."""
    return _rs.decode_rle_bitpacked(data, count)


def read_flat_column(pages: list[tuple[bytes, bytes]], dtype: str, n: int, has_dictionary: bool) -> np.ndarray:
    """Values of a column without nulls or lists, from its unpacked pages."""
    dt = np.dtype(dtype)
    dictionary = np.frombuffer(pages[0][1], dtype=dt) if has_dictionary else None
    out = np.empty(n, dtype=dt)
    at = 0
    for prefix, page in pages[1:] if has_dictionary else pages:
        kind, uncompressed, _, count, encoding, header = _rs.parse_thrift_page_header(prefix, 0)
        if count < 0 or at + count > n:
            raise ValueError("Invalid catalogue page count")
        if kind == 0:
            # V1 stores a length-prefixed definition-level stream inside the frame.
            offset = 4 + int.from_bytes(page[:4], "little")
            if offset > len(page):
                raise ValueError("Invalid catalogue definition levels")
            data = page[offset:]
        elif kind == 3:
            # In V2 those levels are uncompressed, between the header and the frame.
            if uncompressed != len(prefix) - header + len(page):
                raise ValueError("Invalid catalogue DataPageV2 size")
            data = page
        else:
            raise ValueError("Expected a catalogue data page")
        # The length cannot tell indices from values: three 10-bit indices take 12 bytes, as three floats do.
        if dictionary is not None and encoding != _PLAIN:
            out[at : at + count] = dictionary[dictionary_indices(data, count)]
        else:
            if len(data) != count * dt.itemsize:
                raise ValueError("Invalid catalogue value length")
            out[at : at + count] = np.frombuffer(data, dtype=dt)
        at += count
    if at != n:
        raise ValueError(f"Column decode mismatch: {at} != {n}")
    return out
