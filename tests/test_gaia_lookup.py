"""Index and lookup of single stars in a small packed directory."""
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import novasaur
from novasaur import gaia
from novasaur.gaia import lookup

BIG = (1 << 60) + 9  # adjacent IDs are indistinguishable as double precision


@pytest.fixture
def epoch_set(tmp_path):
    src, dst = tmp_path / "parquet", tmp_path / "packets"
    entries = []
    for i, values in enumerate(([BIG+2, BIG, BIG], [BIG+5, BIG+2], [BIG+30, BIG+40])):
        orig = f"field/{i}.parquet"
        packet = f"field/{i}.nvs"
        (src / orig).parent.mkdir(parents=True, exist_ok=True)
        (dst / packet).parent.mkdir(parents=True, exist_ok=True)
        fixture = pa.table({
            "source_id": pa.array(values, type=pa.int64()),
            "transit_id": pa.array([10*i+j for j in range(len(values))], type=pa.int64()),
            "obs_time_tcb": pa.array([[i*100+j]*9+[None] for j in range(len(values))],
                                     type=pa.list_(pa.int64())),
            "centroid_pos_al": pa.array([[1.25]*10 for _ in values],
                                        type=pa.list_(pa.float64())),
        })
        pq.write_table(fixture, src / orig, row_group_size=2, write_statistics=False)
        receipt = novasaur.pack(src / orig, dst / packet, profile="generic", threads=1)
        entries.append(dict(receipt, source_relpath=orig, packet_relpath=packet))
    (dst / "novasaur_manifest.json").write_text(json.dumps(
        {"files": entries, "manifest_version": 1, "file_count": len(entries)}))
    return src, dst


def test_lookup_and_pruning(epoch_set):
    src, dst = epoch_set
    index = gaia.index_epochs(dst, parquet_dir=src)
    assert str(BIG) in index.read_text()
    ds = gaia.EpochDataset(dst)
    plan = ds.plan(str(BIG+2))
    assert plan.packets == ("field/0.nvs", "field/1.nvs") and plan.total_packets == 3
    assert plan.packet_bytes == sum((dst / name).stat().st_size for name in plan.packets)
    (dst / "field/2.nvs").unlink()  # unrelated packets must never get opened
    table = ds.read_epochs([BIG+2, str(BIG+2)], columns=["transit_id", "obs_time_tcb"])
    assert table.column_names == ["transit_id", "obs_time_tcb"]
    assert table["transit_id"].to_pylist() == [0,11]
    assert table["obs_time_tcb"][1].as_py() == [101]*9+[None]
    assert len(ds.read_epochs(BIG)) == 2
    assert ds.read_epochs(pa.array([BIG+2, BIG+5]))["transit_id"].to_pylist() == [0,10,11]
    assert [len(batch) for batch in ds.iter_epochs([BIG+2])] == [1,1]


def test_false_positives_and_empty_projection(epoch_set):
    src, dst = epoch_set
    gaia.index_epochs(dst)  # test packet-only index when the original is absent
    ds = gaia.EpochDataset(dst)
    assert ds.plan(BIG+1).packets == ("field/0.nvs",)  # a hole inside a range
    assert not len(ds.read_epochs(BIG+1))
    assert ds.plan(BIG+19).packet_bytes == 0
    for item in dst.rglob("*.nvs"):
        item.unlink()
    for ids in [[], [BIG+19]]:
        empty = ds.read_epochs(ids, columns="source_id")
        assert not len(empty) and empty.schema == pa.schema([("source_id",pa.int64())])
    with pytest.raises(KeyError):
        ds.read_epochs([], columns=["nonexistent"])


def test_fail_closed(epoch_set):
    src, dst = epoch_set
    index = gaia.index_epochs(dst)
    packet = dst / "field/0.nvs"
    packet.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        gaia.EpochDataset(dst).read_epochs(BIG)
    doc = dst / "novasaur_manifest.json"
    doc.write_text(doc.read_text() + " ")
    with pytest.raises(ValueError, match="Stale"):
        gaia.EpochDataset(dst)
    index.write_bytes(index.read_bytes()[:-2])
    with pytest.raises(ValueError, match="Damaged"):
        gaia.EpochDataset(dst)
    (src / "field/0.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        gaia.index_epochs(dst,parquet_dir=src)


def test_reject_escape(epoch_set):
    src, dst = epoch_set
    path = dst / "novasaur_manifest.json"
    doc = json.loads(path.read_text())
    doc["files"][0]["source_relpath"] = "../parquet/field/0.parquet"
    path.write_text(json.dumps(doc))
    (src / "field/0.parquet").unlink()
    (src / "field/0.parquet").symlink_to(dst / "field/0.nvs")
    with pytest.raises(ValueError,match="escapes"):
        gaia.index_epochs(dst,parquet_dir=src)


@pytest.mark.parametrize("sid", [float(BIG), True, -1, 1<<63, "9.2e9", None,
                                  pa.scalar(None,pa.int64()), "+42", "42.0"])
def test_invalid_ids(sid):
    with pytest.raises((ValueError, TypeError)):
        lookup._source_id(sid)


def test_json_index_and_repair(epoch_set):
    src, dst = epoch_set
    with pytest.raises(FileNotFoundError, match="index_epochs"):
        gaia.EpochDataset(dst)
    path = gaia.index_epochs(dst, parquet_dir=src)
    doc = json.loads(path.read_text())
    assert doc["ranges"][0] == [str(BIG), str(BIG+2)]
    doc["ranges"][0][0] = str(BIG+1)
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="Damaged"):
        gaia.EpochDataset(dst)
    gaia.index_epochs(dst, parquet_dir=src)
    assert len(gaia.EpochDataset(dst).read_epochs(BIG)) == 2


def test_reject_wrong_identifier_type():
    for ids, message in [(pa.array([1.0]), "int64"), (pa.array([None], type=pa.int64()),"Null")]:
        raw = pa.BufferOutputStream()
        pq.write_table(pa.table({"source_id":ids, "transit_id":[1]}),raw)
        with pytest.raises(ValueError, match=message):
            lookup._summary(raw.getvalue().to_pybytes())
