"""Catalogue columns are read without decoding the measurements."""

import io

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from epoch_files import epoch_file, epoch_table, esa_file

import novasaur
from novasaur.gaia import codec, pages

NAMES = ["g_mag", "source_id", "ra0", "dec0", "g_class"]


@pytest.fixture(scope="module", params=["standard", "max", "colour", "dictionary"])
def packed(request):
    if request.param == "dictionary":
        table = epoch_table().replace_schema_metadata({b"test": b"preserve"})
        data = esa_file(table, row_group_size=31)
    else:
        data = epoch_file(no_colour=4 if request.param == "colour" else 0)
    return data, codec.encode(data, "max" if request.param == "max" else "standard")


def test_catalogue_columns(monkeypatch, tmp_path, packed):
    data, packet = packed
    expected = pq.read_table(pa.BufferReader(data), columns=NAMES)
    path = tmp_path / "test.nvs"
    path.write_bytes(packet)
    monkeypatch.setattr(novasaur.api, "unpack", lambda *a, **kw: pytest.fail("full restoration"))
    for item in (packet, memoryview(packet), bytearray(packet), path):
        table = novasaur.read_table(item, columns=NAMES, threads=2)
        assert table.equals(expected, check_metadata=True)
    damaged = bytearray(packet)
    damaged[-34] ^= 1
    with pytest.raises(ValueError, match="checksum"):
        novasaur.read_table(damaged, columns=["source_id"])


def test_other_columns_restore_the_file(packed):
    data, packet = packed
    for names in (["source_id", "gates"], ["source_id", "source_id"], []):
        expected = pq.read_table(pa.BufferReader(data), columns=names)
        assert novasaur.read_table(packet, columns=names).equals(expected, check_metadata=True)
    assert novasaur.read_table(packet).num_columns == 37


def test_files_with_missing_readings_are_restored():
    data = epoch_file(holes=0.03)
    packet = codec.encode(data)
    assert codec.read_catalogue(packet, ["source_id"]) is None
    expected = pq.read_table(pa.BufferReader(data), columns=NAMES)
    assert novasaur.read_table(packet, columns=NAMES).equals(expected)


@pytest.mark.parametrize("version", ["1.0", "2.0"])
@pytest.mark.parametrize("dictionary", [False, True])
def test_page_versions(version, dictionary):
    values = np.arange(5000, dtype="f8") // 7
    buf = io.BytesIO()
    pq.write_table(
        pa.table({"x": values}), buf, compression="zstd", data_page_version=version, use_dictionary=dictionary,
        data_page_size=4096,
    )  # fmt: skip
    data = buf.getvalue()
    chunk = pq.ParquetFile(pa.BufferReader(data)).metadata.row_group(0).column(0)
    first = chunk.dictionary_page_offset if dictionary else chunk.data_page_offset
    part, _ = pages.unpack_frames(data[first : first + chunk.total_compressed_size], [], [])
    unpacked = pages.frames(part, [])
    assert np.array_equal(pages.read_flat_column(unpacked, "f8", 5000, dictionary), values)
    with pytest.raises(ValueError):
        pages.read_flat_column(unpacked, "f8", 4999, dictionary)
