"""The generic and telemetry profiles on made-up tables."""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from novasaur import __version__, _novasaur_rs as rs, pack_bytes, pack_file, unpack_bytes, unpack_file, verify_file

def _make_fintech_orderbook_parquet(n: int = 25_000, compression: str = "zstd") -> bytes:
    """Order book ticks with dictionary symbols,
    monotonic nanosecond timestamps, float64 prices, and nullable spread fields."""
    rng = np.random.default_rng(42)
    syms = np.array(["AAPL", "NVDA", "MSFT", "TSLA", "GOOG"])[rng.integers(0, 5, size=n)]
    sym_ids = rng.integers(100, 105, size=n, dtype="i4")
    ts_ns = np.cumsum(rng.integers(500, 50_000, size=n, dtype="i8")) + 1_766_250_000_000_000_000
    mid = 185.0 + np.cumsum(rng.normal(0.0, 0.005, size=n))
    bid = np.round(mid - 0.01 * rng.integers(1, 4, size=n), 4)
    ask = np.round(mid + 0.01 * rng.integers(1, 4, size=n), 4)
    imb = rng.normal(0.0, 1.0, size=n).astype("f4")
    imb[10] = -0.0
    imb[11] = +0.0
    imb.view("u4")[12] = 0x7FC01234  # non-canonical NaN payload!
    imb.view("u4")[13] = 0xFFC05678  # negative signed NaN payload!

    tbl = pa.table(
        {
            "timestamp_ns": pa.array(ts_ns, type=pa.int64()),
            "symbol": pa.array(syms),
            "ticker_id": pa.array(sym_ids, type=pa.int32()),
            "bid_px": pa.array(bid, type=pa.float64()),
            "ask_px": pa.array(ask, type=pa.float64()),
            "order_imbalance": pa.array(imb, type=pa.float32()),
            "bid_sz": pa.array(rng.integers(1, 500, size=n, dtype="i4")),
        }
    )
    buf = io.BytesIO()
    pq.write_table(tbl, buf, compression=compression, row_group_size=10_000)
    return buf.getvalue()


def _make_fleet_telemetry_parquet(n: int = 24_000, compression: str = "snappy") -> bytes:
    """Autonomous/EV fleet CAN + GPS + IMU + battery Parquet log (Snappy compressed)."""
    rng = np.random.default_rng(7)
    n_veh = 12
    veh_ids = np.repeat(np.arange(1000, 1000 + n_veh, dtype="i8"), n // n_veh)
    t_grid = np.tile(np.arange(n // n_veh, dtype="i8") * 10_000_000, n_veh) + 1_766_000_000_000_000_000
    phase = np.linspace(0.0, 6.0 * np.pi, n)
    lat = 37.7749 + 0.05 * np.sin(phase) + rng.normal(0, 1e-6, size=n)
    lon = -122.4194 + 0.05 * np.cos(phase) + rng.normal(0, 1e-6, size=n)
    heading_deg = (np.rad2deg(phase) % 360.0).astype("f4")
    pack_voltage = (395.0 - 0.0005 * np.arange(n) % 25.0 + rng.normal(0, 0.002, size=n)).astype("f4")
    cell_mv = [rng.integers(3850, 4120, size=8, dtype="i4").tolist() for _ in range(2_000)] * (n // 2_000)

    tbl = pa.table(
        {
            "timestamp_ns": pa.array(t_grid, type=pa.int64()),
            "vehicle_id": pa.array(veh_ids, type=pa.int64()),
            "lat_deg": pa.array(lat, type=pa.float64()),
            "lon_deg": pa.array(lon, type=pa.float64()),
            "heading_deg": pa.array(heading_deg, type=pa.float32()),
            "pack_voltage_v": pa.array(pack_voltage, type=pa.float32()),
            "cell_mv_bank": pa.array(cell_mv, type=pa.list_(pa.int32())),
        }
    )
    buf = io.BytesIO()
    pq.write_table(tbl, buf, compression=compression, row_group_size=8_000)
    return buf.getvalue()


def _make_clinical_thrift_0x1c_parquet() -> bytes:
    """Clinical / genomic table explicitly sized at 1,850 dictionary list values
    (`2 * 1850 = 0x0e74 -> f4 1c` in Thrift LEB128!) to regression-test the 0x1c collision."""
    rng = np.random.default_rng(99)
    n_rows = 185  # 185 * 10 = 1,850 values -> triggers 15 f4 1c 15 04 Thrift header!
    readings = (rng.integers(0, 12, size=(n_rows, 10)) * 0.25).astype("f4")
    null_vals = [
        [None if (r == 3 and c == 0) else float(readings[r, c]) for c in range(10)]
        for r in range(n_rows)
    ]
    tbl = pa.table(
        {
            "patient_id": pa.array(np.arange(n_rows, dtype="i8") // 5 + 50_000),
            "assay_panel": pa.array(readings.tolist(), type=pa.list_(pa.float32())),
            "sparse_panel": pa.array(null_vals, type=pa.list_(pa.float32())),
            "cohort_tag": pa.array(["PHASE3_A" if i % 2 == 0 else "PHASE3_B" for i in range(n_rows)]),
        }
    )
    buf = io.BytesIO()
    pq.write_table(tbl, buf, compression="zstd", compression_level=5, write_page_checksum=True)
    return buf.getvalue()


def test_version_matches_rust_core():
    assert __version__ == "0.1.1"


@pytest.mark.parametrize("compression", ["zstd", "snappy", "NONE"])
def test_fintech_orderbook_byte_exact(compression: str):
    raw = _make_fintech_orderbook_parquet(n=20_000, compression=compression)
    pkt, receipt = pack_bytes(raw, profile="generic", verify=True)
    assert pkt.startswith(b"NVSR-GEN-v2\x00")
    assert receipt["byte_exact"] is True
    assert receipt["source_sha256"] == hashlib.sha256(raw).hexdigest()
    assert receipt["source_md5"] == hashlib.md5(raw).hexdigest()
    if compression != "zstd":
        assert len(pkt) < len(raw)
    restored = unpack_bytes(pkt)
    assert restored == raw


def test_fleet_telemetry_multithread_bit_identical_and_beats_snappy():
    raw = _make_fleet_telemetry_parquet(n=24_000, compression="snappy")
    pkt_gen, rec_gen = pack_bytes(raw, profile="generic", verify=True, threads=4)
    pkt_t1, rec_t1 = pack_bytes(
        raw,
        profile="telemetry",
        time_col="timestamp_ns",
        entity_col="vehicle_id",
        verify=True,
        threads=1,
    )
    pkt_t4, rec_t4 = pack_bytes(
        raw,
        profile="telemetry",
        time_col="timestamp_ns",
        entity_col="vehicle_id",
        verify=True,
        threads=4,
    )
    assert pkt_t1.startswith(b"NVSR-TLM-v2\x00")
    assert pkt_t1 == pkt_t4, "Multi-thread Rayon packet must be bit-identical to 1-thread packet"
    assert rec_gen["byte_exact"] and rec_t1["byte_exact"] and rec_t4["byte_exact"]
    assert len(pkt_t1) < len(pkt_gen) < len(raw)
    assert unpack_bytes(pkt_t4, threads=4) == raw


def test_clinical_thrift_0x1c_leb128_regression():
    tricky_hdr = bytes.fromhex("150015d43615f80515e4a0819c011c15f41c1504150615060000")
    ptype, uncomp, comp, nvals, encoding, end = rs.parse_thrift_page_header(tricky_hdr, 0)
    assert ptype == 0
    assert nvals == 1850
    assert encoding == 2
    assert end == len(tricky_hdr)

    raw = _make_clinical_thrift_0x1c_parquet()
    pkt, rec = pack_bytes(raw, profile="generic", verify=True)
    assert rec["byte_exact"] is True
    assert unpack_bytes(pkt) == raw


def test_pack_verify_and_unpack_in_a_new_process(tmp_path: Path):
    raw = _make_fintech_orderbook_parquet(n=6_000, compression="zstd")
    src = tmp_path / "ticks.parquet"
    pkt = tmp_path / "ticks.nvs"
    dst = tmp_path / "restored.parquet"
    src.write_bytes(raw)

    rec = pack_file(src, pkt, profile="telemetry", fresh_process_verify=True, threads=2)
    assert rec["byte_exact"] is True
    assert rec["fresh_process_verified"] is True

    v = verify_file(pkt, expected_sha256=rec["source_sha256"], original_path=src, subprocess_isolation=True, threads=2)
    assert v["byte_exact"] is True
    assert v["restored_md5"] == rec["source_md5"]

    u = unpack_file(pkt, dst, expected_sha256=rec["source_sha256"], threads=2)
    assert u["byte_exact"] is True
    assert dst.read_bytes() == raw
