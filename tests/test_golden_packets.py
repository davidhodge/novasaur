"""Packet hashes of ESA's 13 public Golden Sample files. They need no archive account.

Set NOVASAUR_GOLDEN to a flat directory with the files, or to ``download``. The hashes are
in benchmarks/golden-packets.csv, written by benchmarks/golden_packets.py. CI runs the
same files on x86-64 and arm64, so both have to write the same packets.
"""

import csv
import hashlib
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

import novasaur

HASHES = Path(__file__).resolve().parents[1] / "benchmarks" / "golden-packets.csv"
BASE = "https://cdn.gea.esac.esa.int/Gaia/gdr4/Golden_sample/EpochAstrometryGoldenSample/"
CASES = list(csv.DictReader(HASHES.open())) if HASHES.is_file() else []
LOCATION = os.environ.get("NOVASAUR_GOLDEN")
MEMORY = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")

pytestmark = [
    pytest.mark.skipif(not LOCATION, reason="set NOVASAUR_GOLDEN to a directory or to download"),
    pytest.mark.skipif(not CASES, reason="benchmarks/golden-packets.csv is missing"),
]


@pytest.fixture(scope="module")
def sources():
    """Read or download each file once."""
    kept = {}

    def read(case):
        if case["path"] not in kept:
            kept.clear()
            kept[case["path"]] = _read(case)
        return kept[case["path"]]

    return read


def _read(case):
    if LOCATION != "download":
        path = Path(LOCATION) / Path(case["path"]).name
        if not path.is_file():
            pytest.skip(f"{path.name} is not in NOVASAUR_GOLDEN")
        return path.read_bytes()
    for attempt in range(3):
        try:
            with urllib.request.urlopen(BASE + case["path"], timeout=90) as source:
                return source.read(int(case["bytes"]) + 1)
        except (urllib.error.URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


@pytest.mark.parametrize("level", ["standard", "max"])
@pytest.mark.parametrize("case", CASES, ids=lambda case: Path(case["path"]).stem.split("Sample_")[1])
def test_packet(case, level, sources, tmp_path):
    if level == "max" and int(case["bytes"]) > 100e6 and MEMORY < 15e9:
        pytest.skip("max needs about 10 GB for this file")
    data = sources(case)
    assert hashlib.sha256(data).hexdigest() == case["sha256"]
    packet, receipt = novasaur.pack_bytes(data, level=level, threads=2, verify=False)
    assert receipt["level"] == level
    (tmp_path / "a.nvs").write_bytes(packet)
    # The new process has only the packet.
    code = "import novasaur, sys; novasaur.unpack_file(sys.argv[1], sys.argv[2], threads=1)"
    subprocess.run([sys.executable, "-c", code, tmp_path / "a.nvs", tmp_path / "a.parquet"], check=True)
    assert (tmp_path / "a.parquet").read_bytes() == data
    assert receipt["packet_sha256"] == case[level]
