"""The Python interface, and directories packed by several workers."""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from epoch_files import epoch_file

import novasaur
from novasaur import (
    dataset,
    pack,
    pack_dataset,
    read_table,
    unpack,
    unpack_dataset,
    verify_dataset,
)


def _sample_telemetry_table(n: int = 4_000, seed: int = 11) -> pa.Table:
    rng = np.random.default_rng(seed)
    n_veh = 4
    veh_ids = np.tile(np.arange(100, 100 + n_veh, dtype="i8"), n // n_veh)
    ts_ns = np.arange(n, dtype="i8") * 10_000_000 + 1_720_000_000_000_000_000
    speed = (20.0 + np.sin(np.linspace(0.0, 4.0 * np.pi, n)) * 3.0 + rng.normal(0, 1e-4, n)).astype("f8")
    temp_c = (32.5 + np.linspace(0.0, 1.5, n) + rng.normal(0, 1e-3, n)).astype("f4")
    # Include IEEE-754 signed zeros to verify sign-bit fidelity
    temp_c[0] = -0.0
    temp_c[1] = +0.0
    return pa.table(
        {
            "timestamp_ns": pa.array(ts_ns, type=pa.int64()),
            "vehicle_id": pa.array(veh_ids, type=pa.int64()),
            "speed_mps": pa.array(speed, type=pa.float64()),
            "pack_temp_c": pa.array(temp_c, type=pa.float32()),
            "route": pa.array(["SFO" if i % 2 == 0 else "SJC" for i in range(n)]),
        }
    )


def _table_to_parquet_bytes(tbl: pa.Table, compression: str = "snappy") -> bytes:
    buf = io.BytesIO()
    pq.write_table(tbl, buf, compression=compression, row_group_size=2_000)
    return buf.getvalue()


class _ArrowCapsuleFrame:
    """Lightweight DataFrame mock exposing the Arrow PyCapsule `__arrow_c_stream__` protocol
    (matching Polars, DuckDB, and Pandas 2.2+)."""

    def __init__(self, table: pa.Table) -> None:
        self._table = table

    def __arrow_c_stream__(self, requested_schema=None):
        return self._table.__arrow_c_stream__(requested_schema)


class _ToParquetFrame:
    """Lightweight DataFrame mock exposing `.to_parquet(buf)`."""

    def __init__(self, table: pa.Table) -> None:
        self._table = table

    def to_parquet(self, buf: io.BytesIO | None = None) -> bytes | None:
        if buf is None:
            out = io.BytesIO()
            pq.write_table(self._table, out, compression="snappy")
            return out.getvalue()
        pq.write_table(self._table, buf, compression="snappy")
        return None


def test_pack_unpack_bytes_bytearray_memoryview_and_sha256():
    tbl = _sample_telemetry_table(2_000)
    raw = _table_to_parquet_bytes(tbl, compression="snappy")
    raw_sha = hashlib.sha256(raw).hexdigest()

    for view in (raw, bytearray(raw), memoryview(raw)):
        pkt, receipt = pack(view, profile="auto", verify=True, threads=2)
        assert isinstance(pkt, bytes)
        assert receipt["byte_exact"] is True
        assert receipt["source_sha256"] == raw_sha
        assert len(pkt) < len(raw)

        restored = unpack(pkt, expected_sha256=raw_sha, threads=2)
        assert restored == raw

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        unpack(pkt, expected_sha256="0" * 64)


def test_pack_unpack_paths_and_read_table(tmp_path: Path):
    tbl = _sample_telemetry_table(3_200)
    raw = _table_to_parquet_bytes(tbl, compression="snappy")
    src_pq = tmp_path / "source.parquet"
    dst_nvs = tmp_path / "nested" / "source.nvs"
    restored_pq = tmp_path / "restored" / "source.parquet"
    src_pq.write_bytes(raw)

    # Path -> crash-atomic destination .nvs
    rec = pack(src_pq, dst_nvs, profile="telemetry", verify=True, threads=2)
    assert isinstance(rec, dict)
    assert rec["byte_exact"] is True
    assert dst_nvs.is_file()
    # Ensure no staging files remain
    assert not any(p.name.startswith(".") for p in dst_nvs.parent.iterdir())

    # Direct Arrow table read from .nvs path and bytes (full & projected columns)
    t_from_path = read_table(dst_nvs, threads=2)
    assert t_from_path.equals(tbl)
    # Check -0.0 vs +0.0 IEEE-754 sign bit preservation
    t_col = t_from_path["pack_temp_c"].to_numpy(zero_copy_only=False)
    assert np.copysign(1.0, t_col[0]) == -1.0
    assert np.copysign(1.0, t_col[1]) == +1.0

    t_proj = read_table(dst_nvs.read_bytes(), columns=["timestamp_ns", "speed_mps"], threads=2)
    assert t_proj.column_names == ["timestamp_ns", "speed_mps"]
    assert t_proj.num_rows == tbl.num_rows

    # Unpack .nvs path -> crash-atomic destination .parquet
    urec = unpack(dst_nvs, restored_pq, expected_sha256=rec["source_sha256"], threads=2)
    assert isinstance(urec, dict)
    assert urec["byte_exact"] is True
    assert restored_pq.read_bytes() == raw
    assert not any(p.name.startswith(".") for p in restored_pq.parent.iterdir())


def test_pack_pyarrow_table_and_dataframe_protocols(tmp_path: Path):
    tbl = _sample_telemetry_table(1_600)

    # 1. pyarrow.Table directly
    pkt_pa, rec_pa = pack(tbl, profile="auto", verify=True)
    assert rec_pa["byte_exact"] is True
    assert read_table(pkt_pa).equals(tbl)

    # 2. __arrow_c_stream__ DataFrame protocol (Polars / DuckDB / Pandas 2.2+)
    capsule_df = _ArrowCapsuleFrame(tbl)
    pkt_cap, rec_cap = pack(capsule_df, profile="auto", verify=True)
    assert rec_cap["byte_exact"] is True
    assert read_table(pkt_cap).equals(tbl)

    # 3. .to_parquet() DataFrame protocol -> destination file
    tp_df = _ToParquetFrame(tbl)
    out_nvs = tmp_path / "from_df.nvs"
    rec_tp = pack(tp_df, out_nvs, profile="generic", verify=True)
    assert rec_tp["byte_exact"] is True
    assert read_table(out_nvs).equals(tbl)


def test_multiworker_dataset_pack_verify_unpack_and_corruption_detection(tmp_path: Path):
    src_dir = tmp_path / "raw_dataset"
    (src_dir / "part=0").mkdir(parents=True)
    (src_dir / "part=1").mkdir(parents=True)

    originals: dict[str, bytes] = {}
    for idx, rel in enumerate(
        ["shard_a.parquet", "part=0/shard_b.parquet", "part=1/shard_c.parquet"]
    ):
        tbl = _sample_telemetry_table(2_400, seed=100 + idx)
        comp = "snappy" if idx % 2 == 0 else "zstd"
        raw = _table_to_parquet_bytes(tbl, compression=comp)
        f = src_dir / rel
        f.write_bytes(raw)
        originals[rel] = raw

    pkt_dir = tmp_path / "packed_dataset"
    manifest = pack_dataset(
        src_dir,
        pkt_dir,
        profile="auto",
        workers=2,
        threads_per_worker=1,
        fresh_process_verify=True,
    )

    manifest_file = pkt_dir / "novasaur_manifest.json"
    assert manifest_file.is_file()
    on_disk = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert on_disk == manifest
    assert manifest["file_count"] == 3
    assert manifest["byte_exact"] is True
    assert manifest["total_original_bytes"] == sum(len(b) for b in originals.values())
    assert manifest["total_packet_bytes"] > 0
    assert manifest["ratio"] > 1.0
    assert "saved_pct" in manifest
    assert manifest["wall_s"] >= 0.0
    assert manifest["throughput_mb_s"] > 0.0

    for entry in manifest["files"]:
        rel = entry["source_relpath"]
        raw = originals[rel]
        assert entry["source_md5"] == hashlib.md5(raw).hexdigest()
        assert entry["source_sha256"] == hashlib.sha256(raw).hexdigest()
        pkt_p = pkt_dir / entry["packet_relpath"]
        assert pkt_p.is_file()
        assert entry["packet_sha256"] == hashlib.sha256(pkt_p.read_bytes()).hexdigest()

    # Multi-worker verify_dataset
    vres = verify_dataset(pkt_dir, workers=2, threads_per_worker=1)
    assert vres["file_count"] == 3
    assert vres["byte_exact"] is True
    assert vres["manifest_verified"] is True
    assert vres["total_restored_bytes"] == manifest["total_original_bytes"]

    # Multi-worker unpack_dataset -> verify every file is 100% byte-identical
    out_dir = tmp_path / "restored_dataset"
    ures = unpack_dataset(pkt_dir, out_dir, workers=2, threads_per_worker=1)
    assert ures["file_count"] == 3
    assert ures["byte_exact"] is True
    for rel, orig_bytes in originals.items():
        restored_file = out_dir / rel
        assert restored_file.is_file()
        assert restored_file.read_bytes() == orig_bytes

    # Tamper with one byte of a packet and verify corruption detection
    victim = pkt_dir / manifest["files"][0]["packet_relpath"]
    tampered = bytearray(victim.read_bytes())
    tampered[len(tampered) // 2] ^= 0xFF
    victim.write_bytes(bytes(tampered))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_dataset(pkt_dir, workers=2, threads_per_worker=1)


def test_python_cli_pack_dir_verify_dir_unpack_dir(tmp_path: Path):
    src_dir = tmp_path / "cli_in"
    src_dir.mkdir()
    b0 = _table_to_parquet_bytes(_sample_telemetry_table(1_200, seed=1), compression="snappy")
    b1 = _table_to_parquet_bytes(_sample_telemetry_table(1_200, seed=2), compression="zstd")
    (src_dir / "one.parquet").write_bytes(b0)
    (src_dir / "two.parquet").write_bytes(b1)

    pkt_dir = tmp_path / "cli_pkts"
    out_dir = tmp_path / "cli_out"

    p1 = subprocess.run(
        [
            sys.executable,
            "-m",
            "novasaur.cli",
            "pack-dir",
            str(src_dir),
            str(pkt_dir),
            "-w",
            "2",
            "-j",
            "1",
            "--in-process-verify",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    m = json.loads(p1.stdout)
    assert m["file_count"] == 2
    assert m["byte_exact"] is True

    p2 = subprocess.run(
        [sys.executable, "-m", "novasaur.cli", "verify-dir", str(pkt_dir), "-w", "2", "-j", "1"],
        check=True,
        capture_output=True,
        text=True,
    )
    v = json.loads(p2.stdout)
    assert v["file_count"] == 2
    assert v["byte_exact"] is True

    p3 = subprocess.run(
        [
            sys.executable,
            "-m",
            "novasaur.cli",
            "unpack-dir",
            str(pkt_dir),
            str(out_dir),
            "-w",
            "2",
            "-j",
            "1",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    u = json.loads(p3.stdout)
    assert u["file_count"] == 2
    assert (out_dir / "one.parquet").read_bytes() == b0
    assert (out_dir / "two.parquet").read_bytes() == b1


def test_top_level_exports_present():
    for sym in (
        "pack",
        "unpack",
        "read_table",
        "pack_bytes",
        "unpack_bytes",
        "pack_file",
        "unpack_file",
        "verify_file",
        "pack_dataset",
        "unpack_dataset",
        "verify_dataset",
    ):
        assert hasattr(novasaur, sym), f"Missing top-level export novasaur.{sym}"


@pytest.mark.parametrize("workers", [0, 2])
def test_gaia_directory_records_the_level_of_every_file(tmp_path: Path, workers: int):
    (tmp_path / "in").mkdir()
    files = {"a.parquet": epoch_file(), "b.parquet": epoch_file(holes=0.03), "c.parquet": epoch_file((200, 5), "n")}
    for name, data in files.items():
        (tmp_path / "in" / name).write_bytes(data)
    out = tmp_path / "out"
    manifest = pack_dataset(tmp_path / "in", out, workers=workers, level="max")
    assert [f["level"] for f in manifest["files"]] == ["max", "fallback", "max"]
    assert manifest["byte_exact"] is True
    assert verify_dataset(out, workers=workers)["total_restored_bytes"] == sum(map(len, files.values()))
    unpack_dataset(out, tmp_path / "back", workers=workers)
    for name, data in files.items():
        assert (tmp_path / "back" / name).read_bytes() == data
    # The packets are enough. The manifest only adds the comparison with the originals.
    (out / "novasaur_manifest.json").unlink()
    assert verify_dataset(out, workers=workers)["manifest_verified"] is False


def test_workers_fit_into_memory():
    plan = dataset._plan_workers
    size, model = 300_000_000, (10.0, 2.0)
    assert plan(3, None, size, model, cores=8, physical=1) == (3, 1)
    assert plan(0, None, size, None, cores=8) == (8, 1)
    assert plan(0, None, size, model, cores=8, physical=10**12) == (8, 1)
    assert plan(0, None, size, model, cores=8, physical=8 * 10**9) == (1, 4)
    assert plan(0, 2, size, model, cores=8, physical=8 * 10**9) == (1, 2)


def test_command_line_on_a_gaia_file(tmp_path: Path):
    source, packet, restored = (tmp_path / n for n in ("a.parquet", "a.nvs", "b.parquet"))
    source.write_bytes(epoch_file())

    def run(*args):
        return subprocess.run([sys.executable, "-m", "novasaur.cli", *map(str, args)], capture_output=True, text=True)

    done = run("pack", source, packet, "--level", "max")
    receipt = json.loads(done.stdout)
    assert receipt["level"] == "max" and receipt["fresh_process_verified"] is True
    assert run("verify", packet, "--original", source, "--sha256", receipt["source_sha256"]).returncode == 0
    assert run("verify", packet, "--sha256", "0" * 64).returncode != 0
    assert run("unpack", packet, restored).returncode == 0
    assert restored.read_bytes() == source.read_bytes()
    # Nothing is overwritten, and unknown levels leave no file behind.
    assert "Refusing to overwrite" in run("pack", source, packet).stderr
    failed = run("pack", source, tmp_path / "c.nvs", "--level", "balanced")
    assert failed.returncode != 0 and "standard, max" in failed.stderr
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.nvs", "a.parquet", "b.parquet"]
