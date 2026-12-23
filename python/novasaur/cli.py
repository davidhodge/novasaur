"""Command line: pack, unpack and verify single files or whole directories."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from novasaur.api import PROFILES, pack_file, unpack_file, verify_file
from novasaur.dataset import pack_dataset, unpack_dataset, verify_dataset

PROFILE_HELP = "Profile (default auto: gaia-dr4 for Gaia DR4 epoch astrometry, else generic or telemetry)"
LEVEL_HELP = (
    "standard (default) or max for Gaia files; "
    "fast, balanced (default) or max for the generic and telemetry profiles"
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="novasaur",
        description="Lossless compression of Gaia DR4 epoch astrometry and other Parquet files.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Pack a Parquet file into a .nvs packet")
    p_pack.add_argument("source", type=Path)
    p_pack.add_argument("destination", type=Path)
    p_pack.add_argument("--profile", default="auto", choices=["auto", *PROFILES], help=PROFILE_HELP)
    p_pack.add_argument("--level", default=None, help=LEVEL_HELP)
    p_pack.add_argument("-j", "--threads", type=int, default=0, help="Worker threads (0 = all CPU cores)")
    p_pack.add_argument("--time-col", default=None, help="Timestamp column name (telemetry profile)")
    p_pack.add_argument("--entity-col", default=None, help="Entity grouping column (telemetry profile)")
    p_pack.add_argument("--in-process-verify", action="store_true", help="Verify in-process instead of in a new process")

    p_unpack = sub.add_parser("unpack", help="Restore the exact original Parquet bytes from a .nvs packet")
    p_unpack.add_argument("packet", type=Path)
    p_unpack.add_argument("destination", type=Path)
    p_unpack.add_argument("-j", "--threads", type=int, default=0, help="Worker threads (0 = all CPU cores)")
    p_unpack.add_argument("--sha256", default=None, help="Expected original Parquet SHA-256")

    p_verify = sub.add_parser("verify", help="Verify packet integrity and exact restoration without writing output")
    p_verify.add_argument("packet", type=Path)
    p_verify.add_argument("-j", "--threads", type=int, default=0, help="Worker threads (0 = all CPU cores)")
    p_verify.add_argument("--sha256", default=None, help="Expected original Parquet SHA-256")
    p_verify.add_argument("--original", type=Path, default=None, help="Compare byte-for-byte against original file")

    p_pack_dir = sub.add_parser("pack-dir", help="Pack a directory of Parquet files in parallel")
    p_pack_dir.add_argument("source", type=Path)
    p_pack_dir.add_argument("destination", type=Path)
    p_pack_dir.add_argument("--profile", default="auto", choices=["auto", *PROFILES], help=PROFILE_HELP)
    p_pack_dir.add_argument("--level", default=None, help=LEVEL_HELP)
    p_pack_dir.add_argument("-w", "--workers", type=int, default=0, help="Worker processes (0 = as many as cores and, for Gaia files, memory allow)")
    p_pack_dir.add_argument("-j", "--threads-per-worker", type=int, default=None, help="Threads per worker process (default 1, or more if -w 0 leaves cores spare)")
    p_pack_dir.add_argument("--glob", default="*.parquet", help="Glob pattern for Parquet files (default *.parquet)")
    p_pack_dir.add_argument("--time-col", default=None, help="Timestamp column name (telemetry profile)")
    p_pack_dir.add_argument("--entity-col", default=None, help="Entity grouping column (telemetry profile)")
    p_pack_dir.add_argument("--in-process-verify", action="store_true", help="Verify inside worker process instead of in a new process")

    p_unpack_dir = sub.add_parser("unpack-dir", help="Restore a directory of .nvs packets in parallel")
    p_unpack_dir.add_argument("packet_dir", type=Path)
    p_unpack_dir.add_argument("destination", type=Path)
    p_unpack_dir.add_argument("-w", "--workers", type=int, default=0, help="Worker processes (0 = as many as cores and, for Gaia files, memory allow)")
    p_unpack_dir.add_argument("-j", "--threads-per-worker", type=int, default=None, help="Threads per worker process (default 1, or more if -w 0 leaves cores spare)")
    p_unpack_dir.add_argument("--manifest", type=Path, default=None, help="Explicit path to novasaur_manifest.json")

    p_verify_dir = sub.add_parser("verify-dir", help="Verify every .nvs packet in a directory against novasaur_manifest.json")
    p_verify_dir.add_argument("packet_dir", type=Path)
    p_verify_dir.add_argument("-w", "--workers", type=int, default=0, help="Worker processes (0 = as many as cores and, for Gaia files, memory allow)")
    p_verify_dir.add_argument("-j", "--threads-per-worker", type=int, default=None, help="Threads per worker process (default 1, or more if -w 0 leaves cores spare)")
    p_verify_dir.add_argument("--manifest", type=Path, default=None, help="Explicit path to novasaur_manifest.json")

    args = parser.parse_args(argv)
    if args.cmd == "pack":
        res = pack_file(
            args.source,
            args.destination,
            profile=args.profile,
            fresh_process_verify=not args.in_process_verify,
            threads=args.threads,
            time_col=args.time_col,
            entity_col=args.entity_col,
            level=args.level,
        )
    elif args.cmd == "unpack":
        res = unpack_file(args.packet, args.destination, expected_sha256=args.sha256, threads=args.threads)
    elif args.cmd == "verify":
        res = verify_file(
            args.packet,
            expected_sha256=args.sha256,
            original_path=args.original,
            threads=args.threads,
        )
    elif args.cmd == "pack-dir":
        res = pack_dataset(
            args.source,
            args.destination,
            profile=args.profile,
            workers=args.workers,
            threads_per_worker=args.threads_per_worker,
            fresh_process_verify=not args.in_process_verify,
            glob=args.glob,
            time_col=args.time_col,
            entity_col=args.entity_col,
            level=args.level,
        )
    elif args.cmd == "unpack-dir":
        res = unpack_dataset(
            args.packet_dir,
            args.destination,
            workers=args.workers,
            threads_per_worker=args.threads_per_worker,
            manifest_path=args.manifest,
        )
    else:
        res = verify_dataset(
            args.packet_dir,
            workers=args.workers,
            threads_per_worker=args.threads_per_worker,
            manifest_path=args.manifest,
        )

    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
