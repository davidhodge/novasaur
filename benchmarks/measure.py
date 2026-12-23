"""Measure packet sizes, times and peak memory of Gaia files, and write them to a CSV.

    python benchmarks/measure.py results.csv FILE... [--level max] [--threads 4] [--repeat 3]

Packing and restoring run in new processes. The time is that of the call alone, without
reading the file, and the median if repeated. Each packet is restored and compared.
"""

import argparse
import csv
import hashlib
import json
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import novasaur

LEVELS = ("standard", "max")


def work(task: str, source: str, target: str, level: str, threads: int) -> None:
    """One call in this process. Prints seconds, peak memory and the digest of the output."""
    data = [Path(source).read_bytes()]
    start = time.perf_counter()
    if task == "pack":
        from novasaur.api import pack_owned

        out, receipt = pack_owned(data, "gaia-dr4", False, threads, level=level)
        written = receipt["level"]
    else:
        out, written = novasaur.unpack_bytes(data.pop(), threads=threads), None
    seconds = time.perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    if task == "pack":
        Path(target).write_bytes(out)
    print(json.dumps({"s": seconds, "peak": peak, "sha256": hashlib.sha256(out).hexdigest(), "level": written}))


def run(*args) -> dict:
    command = [sys.executable, __file__, "--work", *map(str, args)]
    return json.loads(subprocess.run(command, stdout=subprocess.PIPE, text=True, check=True).stdout)


def measure(source: Path, level: str, threads: int, repeat: int) -> dict:
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory() as directory:
        packet = Path(directory) / "packet.nvs"
        packs = [run("pack", source, packet, level, threads) for _ in range(repeat)]
        restores = [run("restore", packet, "-", level, threads) for _ in range(repeat)]
        size = packet.stat().st_size
    if len({r["sha256"] for r in packs}) != 1 or {r["sha256"] for r in restores} != {digest}:
        raise SystemExit(f"{source}: the packet does not restore the file at level {level}")
    return {
        "file": source.name,
        "sha256": digest,
        "level": level,
        "written_level": packs[0]["level"],
        "threads": threads,
        "source_bytes": source.stat().st_size,
        "packet_bytes": size,
        "packet_sha256": packs[0]["sha256"],
        "ratio": round(source.stat().st_size / size, 4),
        "pack_s": round(statistics.median(r["s"] for r in packs), 3),
        "restore_s": round(statistics.median(r["s"] for r in restores), 3),
        "pack_peak_gb": round(max(r["peak"] for r in packs) / 1e9, 2),
        "restore_peak_gb": round(max(r["peak"] for r in restores) / 1e9, 2),
    }


def main() -> None:
    if sys.argv[1:2] == ["--work"]:
        task, source, target, level, threads = sys.argv[2:]
        return work(task, source, target, level, int(threads))
    parser = argparse.ArgumentParser(description="Measure sizes, times and memory of Gaia files.")
    parser.add_argument("output", type=Path)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--level", choices=LEVELS, action="append", help="Default: both levels")
    parser.add_argument("-j", "--threads", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    writer = None
    with args.output.open("w", newline="") as f:
        for source in args.files:
            for level in args.level or LEVELS:
                row = measure(source, level, args.threads, args.repeat)
                if writer is None:
                    writer = csv.DictWriter(f, list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
