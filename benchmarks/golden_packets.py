"""Write golden-packets.csv: the packet hashes of ESA's public Golden Sample files.

    python benchmarks/golden_packets.py DIRECTORY

``DIRECTORY`` holds EpochAstrometryGoldenSample_*.parquet. Every packet is restored
before its hash is written. tests/test_golden_packets.py compares later builds with the file.
"""

import argparse
import csv
import hashlib
import sys
from pathlib import Path

import pyarrow.parquet as pq

import novasaur
from novasaur.gaia.packet import LEVELS

OUTPUT = Path(__file__).with_name("golden-packets.csv")


def archive_path(name: str) -> str:
    """Where ESA's server keeps the file."""
    region, sector, _ = Path(name).stem.removeprefix("EpochAstrometryGoldenSample_").split("_")
    return f"data/region={region}/sector_{sector}/{name}"


def describe(path: Path) -> dict:
    data = path.read_bytes()
    row = {
        "path": archive_path(path.name),
        "bytes": len(data),
        "rows": pq.read_metadata(path).num_rows,
        "md5": hashlib.md5(data).hexdigest(),
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    for level in LEVELS:
        _, receipt = novasaur.pack_bytes(data, level=level)
        if receipt["level"] != level:
            raise SystemExit(f"{path.name}: asked for {level}, written by {receipt['level']}")
        row[level] = receipt["packet_sha256"]
        print(path.name, level, receipt["packet_bytes"], file=sys.stderr, flush=True)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the packet hashes of the Golden Sample files.")
    parser.add_argument("directory", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    paths = sorted(args.directory.glob("EpochAstrometryGoldenSample_*.parquet"), key=lambda p: p.stat().st_size)
    if not paths:
        parser.error(f"No Golden Sample files in {args.directory}")
    rows = [describe(path) for path in paths]
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
