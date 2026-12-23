"""Which files count as epoch astrometry, and which of them need a fallback codec."""

import io

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from novasaur import api
from novasaur.gaia import codec, files, layout


def example(gap=None):
    regular = list(range(10))
    sparse = regular[:6] + [None] + regular[7:]
    table = pa.table({
        files.COLUMNS.get(i, f"other_{i}"): (
            [regular, sparse if gap in ("readings", "both") else regular] if i in (6, 32) else [1, 2]
        )
        for i in range(37)
    })
    if gap in ("colour", "both"):
        table = table.set_column(14, table.schema.names[14], pa.array([1.5, None]))
    return table


def written(table, **options):
    buf = io.BytesIO()
    pq.write_table(table, buf, **options)
    return buf.getvalue()


@pytest.mark.parametrize("stats", [True, False])
@pytest.mark.parametrize("gap, expected", [
    (None, None), ("readings", "readings"), ("colour", "colour"), ("both", "readings"),
])  # fmt: skip
def test_gaps_are_found_in_every_row_group(stats, gap, expected):
    parquet = files.open_epoch_file(written(example(gap), row_group_size=1, write_statistics=stats))
    assert files.fallback_kind(parquet) == expected
    if gap == "readings":
        assert [files.missing_readings(parquet, i) for i in range(2)] == [False, True]
    if gap == "colour":
        assert [files.missing_colour(parquet, i) for i in range(2)] == [False, True]


def test_missing_readings_do_not_become_an_array():
    assert layout.column_array(example(), 6).shape == (2, 10)
    with pytest.raises(layout.MissingReadingsError):
        layout.column_array(example("readings"), 6)


@pytest.mark.parametrize("stats", [True, False])
def test_lists_need_ten_slots(stats):
    table = example().set_column(6, "obs_time_tcb", pa.array([list(range(10)), []]))
    with pytest.raises(ValueError, match="ten detector slots"):
        files.fallback_kind(files.open_epoch_file(written(table, write_statistics=stats)))


def test_other_files(tmp_path):
    path = tmp_path / "a.parquet"
    for data in (b"", b"not parquet", written(pa.table({"source_id": [1]}))):
        assert files.open_epoch_file(data) is None
        path.write_bytes(data)
        assert not files.is_epoch_file(path)
    assert not files.is_epoch_file(tmp_path / "missing.parquet")
    path.write_bytes(written(example()))
    assert files.is_epoch_file(path)


def test_unreadable_files_go_to_the_general_profiles(monkeypatch):
    def unsupported(*args, **kwargs):
        raise pa.ArrowNotImplementedError("Unsupported file")

    monkeypatch.setattr(pq, "ParquetFile", unsupported)
    assert files.open_epoch_file(b"unsupported") is None


def test_profiles():
    assert api.PROFILES == ("generic", "telemetry", "gaia-dr4")
    with pytest.raises(ValueError, match="Unknown profile"):
        api.pack_bytes(b"", profile="gaia")


def test_automatic_profile_uses_the_gaia_codec(monkeypatch):
    seen = []

    def encode(source, level, threads):
        seen.append(level)
        return b"NVSR-GAIA1vS" + bytes(64)

    monkeypatch.setattr(codec, "encode", encode)
    data = written(example())
    for profile in ("auto", "gaia-dr4"):
        _, receipt = api.pack_bytes(data, profile, verify=False, level="max")
        assert receipt["profile"] == "gaia-dr4" and receipt["level"] == "standard"
    assert seen == ["max", "max"]
