"""An epoch file as arrays, and the page layout that turns the arrays back into the file.

The layout of a row group alternates between unpacked frames that pass through and
the recipes of the 19 measurement columns. It starts with a small table that
locates the catalogue columns among the frames, so that the decoder has them
before any measurement, and ``read_catalogue`` needs nothing else.
"""

from __future__ import annotations

import hashlib
import io
import struct
import threading
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from novasaur import _novasaur_rs as _rs

from . import pages
from .files import MEASUREMENTS, check_columns
from .streams import blob, read_blob, read_u32, u32
from .tasks import get_threads, pool_width, thread_pool

# Columns that hold a value only for transits with a valid scan angle.
VALID_ONLY = (7, 9, 10, 11)

# Catalogue columns that pass through and serve as predictors, with their types.
CATALOGUE = [(1, "i8"), (3, "f8"), (4, "f8"), (30, "f4"), (31, "i4")]
CATALOGUE_NAMES = ("source_id", "ra0", "dec0", "g_mag", "g_class")
COLOUR = (14, "f4")
WITH_COLOUR = CATALOGUE + [COLOUR]


class MissingReadingsError(ValueError):
    """Paired gaps in the CCD times and gates, which only the fallback can store."""


def column_array(table: pa.Table, index: int) -> np.ndarray:
    """A measurement column as an array, with ten slots per transit for detector lists."""
    a = table.column(index).combine_chunks()
    if not pa.types.is_list(a.type):
        return a.drop_null().to_numpy()
    if a.null_count or not np.all(np.diff(a.offsets.to_numpy()) == 10):
        raise ValueError(f"Expected ten detector slots per row in column {index}")
    if a.values.null_count:
        if index in (6, 32):
            raise MissingReadingsError("Missing CCD times or gates")
        raise ValueError(f"Unexpected missing detector values in column {index}")
    return a.values.to_numpy().reshape(-1, 10)


def chunk_start(chunk) -> int:
    return chunk.dictionary_page_offset or chunk.data_page_offset


def group_bounds(meta, size: int) -> list[int]:
    """File offsets at which the row groups are cut, with the magic and the footer included."""
    return [0] + [chunk_start(meta.row_group(j).column(0)) for j in range(1, meta.num_row_groups)] + [size]


# Encoder --------------------------------------------------------------------


@dataclass
class EpochFile:
    """Everything the encoder needs from a file, with the row groups joined."""

    columns: dict[int, np.ndarray]
    catalogue: dict[int, np.ndarray]
    lengths: list[int]
    controls: list[bytes]
    numbers: list[bytes]
    digest: bytes
    no_split: bool


def _number_pages(group, base: int) -> list[tuple[int, int, str]]:
    """Byte ranges of the numeric dictionary pages of a row group."""
    out = []
    for i, dtype in pages.NUMBER_DICTIONARIES.items():
        c = group.column(i)
        if c.has_dictionary_page and c.dictionary_page_offset is not None:
            out.append((c.dictionary_page_offset - base, c.data_page_offset - base, dtype))
    return out


def _split_group(table, group, data, base: int, catalogue, numbers: list[bytes], first: int):
    """Arrays and layout of one row group, whose bytes ``data`` start at offset ``base``."""
    columns = {i: column_array(table, i) for i in MEASUREMENTS}
    number_pages = _number_pages(group, base)
    spans = {}
    for i, _ in catalogue:
        c = group.column(i)
        start = chunk_start(c) - base
        spans[i] = start, start + c.total_compressed_size, c.has_dictionary_page

    def passed(low, high):
        inside = [(a - low, b - low, dtype) for a, b, dtype in number_pages if low <= a and b <= high]
        return pages.unpack_frames(bytes(data[low:high]), inside, numbers, first)

    places: dict[int, tuple[int, int, int, int]] = {}
    out = bytearray()
    at = 0
    for part, i in enumerate(MEASUREMENTS):
        c = group.column(i)
        start = chunk_start(c) - base
        end = start + c.total_compressed_size
        unpacked, offsets = passed(at, start)
        for k, (low, high, has_dictionary) in spans.items():
            if at <= low and high <= start:
                inside = [f for f, offset in enumerate(offsets) if low - at <= offset < high - at]
                places[k] = part, inside[0], inside[-1] + 1, int(has_dictionary)
        out += blob(unpacked)
        out += blob(pages.split_column(data[start:end], c, columns[i]))
        at = end
    out += passed(at, len(data))[0]
    table_of_places = b"".join(struct.pack("<HHHH", *places[i]) for i, _ in catalogue)
    return columns, table_of_places + bytes(out)


def load(data: bytes, catalogue) -> EpochFile:
    """Read every row group once into file-long arrays, one copy per column.

    Row groups are independent apart from the index of their dictionary pages.
    That index is predicted from the footer so they can load side by side. A
    file whose pages disagree with the prediction is loaded in order instead.
    """
    parquet = pq.ParquetFile(pa.BufferReader(data), page_checksum_verification=True)
    check_columns(parquet)
    meta = parquet.metadata
    count = meta.num_row_groups
    if not count:
        raise ValueError("Gaia file has no row groups")
    groups = [meta.row_group(j) for j in range(count)]
    lengths = [g.num_rows for g in groups]
    row0 = np.r_[0, np.cumsum(lengths)].tolist()
    bounds = group_bounds(meta, len(data))
    expected = [len(_number_pages(g, 0)) for g in groups]
    view = memoryview(data)
    joined: dict[int, np.ndarray] = {}
    lock = threading.Lock()

    def place(key: int, j: int, part: np.ndarray) -> None:
        with lock:
            if key not in joined:
                joined[key] = np.empty((row0[-1],) + part.shape[1:], part.dtype)
        if joined[key].dtype != part.dtype:
            raise ValueError("Gaia column type differs between row groups")
        joined[key][row0[j] : row0[j + 1]] = part

    def read(j: int, first: int):
        # Each task opens its own reader. A ParquetFile must not be shared between threads.
        reader = pq.ParquetFile(pa.BufferReader(data), metadata=meta, page_checksum_verification=True)
        table = reader.read_row_group(j, use_threads=False)
        numbers: list[bytes] = []
        columns, control = _split_group(
            table, groups[j], view[bounds[j] : bounds[j + 1]], bounds[j], catalogue, numbers, first
        )
        if COLOUR in catalogue and table[COLOUR[0]].null_count:
            raise ValueError("Unexpected missing colour")
        assert np.all(
            table[7].is_valid().to_numpy(zero_copy_only=False) == np.isfinite(columns[8]).any(1)
        )
        for i in MEASUREMENTS:
            if i not in VALID_ONLY:
                place(i, j, columns[i])
        for i, _ in catalogue:
            place(-i, j, table[i].to_numpy())
        # Copy these short columns so that no array keeps the Arrow table alive.
        return control, numbers, {i: np.array(columns[i]) for i in VALID_ONLY}

    first = np.r_[0, np.cumsum(expected)].tolist()
    width = min(pool_width(), count + 1)
    if width > 1:
        with thread_pool(width) as pool:
            parts = pool.map(read, range(count), first)
            sha = pool.submit(hashlib.sha256, data)
            parts = list(parts)
            digest = sha.result().digest()
    else:
        parts = [read(j, first[j]) for j in range(count)]
        digest = hashlib.sha256(data).digest()
    if [len(numbers) for _, numbers, _ in parts] != expected:
        parts, seen = [], 0
        for j in range(count):
            parts.append(read(j, seen))
            seen += len(parts[-1][1])

    columns = {
        i: np.concatenate([short[i] for _, _, short in parts]) if i in VALID_ONLY else joined[i]
        for i in MEASUREMENTS
    }
    file = EpochFile(
        columns, {i: joined[-i] for i, _ in catalogue}, lengths, [control for control, _, _ in parts],
        [b for _, numbers, _ in parts for b in numbers], digest, pages.without_block_splitter(parquet),
    )
    pa.default_memory_pool().release_unused()
    return file


def join_controls(lengths: list[int], controls: list[bytes]) -> bytes:
    """The layout stream before compression."""
    return u32(len(lengths)) + b"".join(u32(n) + blob(c) for n, c in zip(lengths, controls))


def pack_numbers(numbers: list[bytes]) -> bytes:
    """The table of dictionary pages that follows the layout stream."""
    return u32(len(numbers)) + b"".join(blob(b) for b in numbers)


# Decoder --------------------------------------------------------------------


@dataclass
class Layout:
    """The layout of a packet. Row group controls index ``numbers`` for dictionary pages."""

    lengths: list[int]
    controls: list[bytes]
    numbers: list[bytes]
    no_split: bool
    catalogue: list[tuple[int, str]]


def read_layout(r, unpack, no_split: bool, catalogue) -> Layout:
    """Read the layout stream and the dictionary pages. ``unpack`` decompresses the stream."""
    stream = io.BytesIO(unpack(read_blob(r)))
    lengths, controls = [], []
    for _ in range(read_u32(stream)):
        lengths.append(read_u32(stream))
        controls.append(read_blob(stream))
    packed = [read_blob(r) for _ in range(read_u32(r))]
    return Layout(lengths, controls, _rs.pco_decompress_batch(packed, get_threads()), no_split, catalogue)


def split_control(control: bytes, catalogue) -> tuple[list[tuple[int, bytes, bytes]], bytes]:
    """Column number, preceding part and recipe of every measurement, and the last part."""
    r = io.BytesIO(control)
    r.seek(8 * len(catalogue))
    columns = [(i, read_blob(r), read_blob(r)) for i in MEASUREMENTS]
    return columns, r.read()


def catalogue_columns(layout: Layout, j: int) -> list[np.ndarray]:
    """The catalogue columns of a row group, in the order of ``layout.catalogue``."""
    control, n = layout.controls[j], layout.lengths[j]
    places = list(struct.iter_unpack("<HHHH", control[: 8 * len(layout.catalogue)]))
    needed = {part for part, _, _, _ in places}
    columns, _ = split_control(control, layout.catalogue)
    parts = {k: pages.frames(columns[k][1], layout.numbers) for k in needed}
    return [
        pages.read_flat_column(parts[part][low:high], dtype, n, bool(has_dictionary))
        for (_, dtype), (part, low, high, has_dictionary) in zip(layout.catalogue, places)
    ]


def catalogue_table(layout: Layout, names: list[str]) -> pa.Table | None:
    """Rebuild catalogue columns with their Arrow fields and VO metadata.

    Returns ``None`` for a file whose schema or statistics do not allow it. The
    caller then uses the regular Parquet reader on the restored file.
    """
    if not layout.controls:
        return None
    # The part after the last measurement of the last row group holds the footer.
    _, tail = split_control(layout.controls[-1], layout.catalogue)
    tail = pages.repack_frames(tail, layout.numbers, layout.no_split, get_threads())
    if len(tail) < 8 or tail[-4:] != b"PAR1" or int.from_bytes(tail[-8:-4], "little") > len(tail) - 8:
        return None
    meta = pq.read_metadata(pa.BufferReader(b"PAR1" + tail))
    schema = meta.schema.to_arrow_schema()
    if meta.num_row_groups != len(layout.lengths) or len(schema) != meta.num_columns:
        return None
    for (i, dtype), name in zip(CATALOGUE, CATALOGUE_NAMES):
        if i >= len(schema) or schema.get_field_index(name) != i:
            return None
        if schema.field(i).type != pa.from_numpy_dtype(dtype):
            return None
        for j, n in enumerate(layout.lengths):
            chunk = meta.row_group(j).column(i)
            stats = chunk.statistics
            if chunk.num_values != n or stats is None or stats.null_count != 0:
                return None
    # The same checked column reader as in the full decoder.
    groups = [catalogue_columns(layout, j) for j in range(len(layout.lengths))]
    fields = [schema.field(name) for name in names]
    arrays = [pa.chunked_array([group[CATALOGUE_NAMES.index(name)] for group in groups]) for name in names]
    return pa.Table.from_arrays(arrays, schema=pa.schema(fields, metadata=schema.metadata))
