"""Codec for files with gaps in the CCD times and gates.

Each row group is coded on its own. One with gaps also stores where they are. The
predictors then see plausible values there, which the decoder removes again.
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .. import pages
from ..files import check_columns, missing_readings
from ..layout import MEASUREMENTS, chunk_start, column_array, group_bounds
from ..streams import blob, pack_bytes, read_u32, u32, unpack_bytes, zstd
from .row_group import pack_group, restore_group, unpack_group

# Compression level of the page layout of a row group.
_LAYOUT_LEVEL = 9
# Usual time from CCD to CCD in ns.
_CCD_STEP = 4_860_000_000


def _gaps(table):
    """The times and gates with 0 in the gaps, and the mask of the gaps."""
    values, masks = {}, []
    for i in (6, 32):
        column = table.column(i).combine_chunks()
        if column.null_count or not np.all(np.diff(column.offsets.to_numpy()) == 10):
            raise ValueError("Unsupported detector list length")
        masks.append(column.values.is_null().to_numpy(zero_copy_only=False).reshape(-1, 10))
        values[i] = column.values.fill_null(0).to_numpy().reshape(-1, 10)
    if not np.array_equal(*masks):
        raise ValueError("Clock and detector gate masks differ")
    return values, masks[0]


def _fill_gaps(a, missing):
    """Plausible inputs for the predictors. The decoder discards every filled slot."""
    out = dict(a)
    for i in (6, 35, 36):
        out[i] = a[i].copy()
    for i in (35, 36):
        out[i][missing] = 0
    # A gap at the start counts back from the first real time of the row. A later one
    # continues from the CCD before, which may itself be filled.
    t = out[6]
    rows = np.flatnonzero(missing[:, 0])
    if rows.size:
        first = (~missing[rows]).argmax(axis=1)
        if (first == 0).any():
            raise ValueError("No valid clock in detector row")
        t[rows, 0] = t[rows, first] - first * _CCD_STEP
    for c in range(1, 10):
        gap = missing[:, c]
        t[gap, c] = t[gap, c - 1] + _CCD_STEP
    # The low bits of the transit number are coded relative to the window at AF1.
    gap = missing[:, 1]
    out[36][gap, 1] = (a[2][gap] & 4095) + 1
    return out


def _load_group(table, group, data, base: int, sparse: bool):
    """Measurements, layout and, for a group with gaps, the stream that describes them."""
    a, missing = _gaps(table) if sparse else ({}, None)
    a |= {i: column_array(table, i) for i in MEASUREMENTS if i not in a}
    control = bytearray()
    at = 0
    for i in MEASUREMENTS:
        c = group.column(i)
        start = chunk_start(c) - base
        end = start + c.total_compressed_size
        chunk = data[start:end]
        if sparse and i == 32:
            # Gaps sit between the dictionary indices of this tiny column. Keep its pages.
            recipe = blob(chunk) + b"E"
        elif sparse and i == 6:
            if c.has_dictionary_page:
                raise ValueError("Unsupported dictionary-coded sparse timestamps")
            recipe = pages.split_column(chunk, c, a[i][~missing].reshape(-1, 1))
        else:
            recipe = pages.split_column(chunk, c, a[i])
        control += blob(data[at:start]) + blob(recipe)
        at = end
    control = zstd(bytes(control + data[at:]), _LAYOUT_LEVEL)
    if not sparse:
        return a, control, None
    # Pixel fractions and windows have values in the gaps, which are kept as they are.
    side = [np.packbits(missing).tobytes(), *(a[i][missing].tobytes() for i in (35, 36))]
    return _fill_gaps(a, missing), control, pack_bytes(b"".join(side))


def _reopen_gaps(a, side) -> None:
    size = (a[6].size + 7) // 8
    missing = np.unpackbits(np.frombuffer(side[:size], "u1"), count=a[6].size).view("?").reshape(a[6].shape)
    words = np.frombuffer(side[size:], "u4").reshape(2, int(missing.sum()))
    for i, value in zip((35, 36), words):
        a[i] = a[i].copy()
        a[i].view("u4")[missing] = value
    a[6] = a[6][~missing].reshape(-1, 1)


def encode(data: bytes) -> tuple[bool, list[bytes]]:
    """Whether the writer did not split Zstandard blocks, and the body of a packet."""
    parquet = pq.ParquetFile(pa.BufferReader(data), page_checksum_verification=True)
    check_columns(parquet)
    meta = parquet.metadata
    out = [u32(meta.num_row_groups)]
    bounds = group_bounds(meta, len(data))
    for j in range(meta.num_row_groups):
        sparse = missing_readings(parquet, j)
        table = parquet.read_row_group(j, use_threads=False)
        part = data[bounds[j] : bounds[j + 1]]
        a, control, side = _load_group(table, meta.row_group(j), part, bounds[j], sparse)
        out += [b"R"] if side is None else [b"S", side]
        out.append(pack_group(table, a, control))
    return pages.without_block_splitter(parquet), out


def decode(r, no_split: bool) -> bytes:
    """The original file from the body of a packet."""
    out = []
    for _ in range(read_u32(r)):
        kind = r.read(1)
        if kind not in (b"R", b"S"):
            raise ValueError("Unknown row group type")
        side = unpack_bytes(r) if kind == b"S" else None
        a, control = unpack_group(r)
        if side is not None:
            _reopen_gaps(a, side)
        out.append(restore_group(a, control, no_split))
    return b"".join(out)
