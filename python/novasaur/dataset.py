"""Pack, verify and restore whole directories with several worker processes.

``pack_dataset`` writes a manifest with the sizes and digests of every file. The other two
functions check the packets and the restored files against it.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from novasaur import _novasaur_rs as _rs
from novasaur.api import pack_owned, restore, save_packet, write_file
from novasaur.gaia import files as gaia_files
from novasaur.gaia import packet as gaia_packets

MANIFEST_FILENAME = "novasaur_manifest.json"

# Peak memory of one Gaia worker in multiples of the source size: a fixed part, then a
# part for each codec thread. Measured on macOS (M5 Max). Packing covers the worker
# together with its verify process, which is more than the encoder's own peak. macOS
# counts freed pages in these figures, so Linux should need less.
_PACK_MEMORY = {"standard": (12.5, 2.7), "max": (19.0, 5.5)}
_UNPACK_MEMORY = {"standard": (6.0, 1.3), "max": (16.0, 0.6)}
_PROCESS_BYTES = 200_000_000
# The rest is for the system, the file cache and other programs.
_MEMORY_SHARE = 0.75
# Speed of one worker with 1 to 4 codec threads, encode plus restore, at the standard
# level. Two threads were measured on an M5 Max. Three and four are interpolated
# towards the measured 3.0 at six threads.
_SPEEDUP = (1.0, 1.9, 2.2, 2.5)
# A packet without a manifest is taken to hold a file this many times its size.
_HIGHEST_RATIO = 5


# Workers --------------------------------------------------------------------


def _physical_memory() -> int | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return None


def _plan_workers(
    workers: int,
    threads: int | None,
    source_bytes: int,
    memory: tuple[float, float] | None,
    *,
    cores: int | None = None,
    physical: int | None = None,
) -> tuple[int, int]:
    """Choose worker processes and codec threads per worker.

    Values the caller sets are kept. Otherwise use as many cores as memory
    allows, with more workers preferred to more threads, because one thread per
    file does the least total work. Packets do not depend on either number.
    """
    cores = cores or os.cpu_count() or 1
    if workers > 0:
        return int(workers), 1 if threads is None else int(threads)
    physical = physical or _physical_memory()
    if memory is None or not physical:
        return cores, 1 if threads is None else int(threads)
    best = (1, 1 if threads is None else int(threads))
    fastest = 0.0
    for t in range(1, len(_SPEEDUP) + 1) if threads is None else (int(threads),):
        width = t if t > 0 else min(8, cores)
        need = source_bytes * (memory[0] + memory[1] * width) + _PROCESS_BYTES
        count = max(1, min(cores // width, int(physical * _MEMORY_SHARE // need)))
        speed = count * _SPEEDUP[min(width, len(_SPEEDUP)) - 1]
        if speed > fastest:
            fastest, best = speed, (count, t)
    return best


def _pack_memory(items: list[tuple[Path, str]], profile: str, level: str | None):
    """Memory model for a batch, or None if its first file is not Gaia astrometry."""
    if profile not in ("auto", "gaia-dr4") or not gaia_files.is_epoch_file(items[0][0]):
        return None
    return _PACK_MEMORY.get(gaia_packets.DEFAULT_LEVEL if level is None else level)


def _unpack_memory(root: Path, specs: list[dict[str, Any]]):
    """The largest memory model of all levels among the packets, or None without a Gaia packet."""
    found = []
    for spec in specs:
        try:
            with (root / spec["packet_relpath"]).open("rb") as f:
                found.append(_UNPACK_MEMORY.get(gaia_packets.level_of(f.read(12)), _UNPACK_MEMORY["standard"]))
        except (OSError, ValueError):
            pass  # The worker reports a packet that is missing or not readable.
    return max(found, default=None)


def _largest_source(root: Path, specs: list[dict[str, Any]]) -> int:
    known = [int(s["original_bytes"]) for s in specs if s.get("original_bytes")]
    if known:
        return max(known)
    sizes = [(root / s["packet_relpath"]).stat().st_size for s in specs]
    return _HIGHEST_RATIO * max(sizes, default=0)


def _run(workers: int, task, jobs: list[tuple]) -> list[dict[str, Any]]:
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(task, *job) for job in jobs]
        return [f.result() for f in futures]


def _pack_item(
    source: Path, relpath: str, root: Path, profile: str, threads: int, fresh: bool, options: dict[str, Any]
) -> dict[str, Any]:
    """Pack one file in a worker process. Returns its entry in the manifest."""
    packet_relpath = _packet_relpath(relpath)
    # The list hands the packet over, so that it is freed before the verifier starts.
    packed = [pack_owned([source.read_bytes()], profile, not fresh, threads, reread=source.read_bytes, **options)]
    receipt = save_packet(
        packed, root / packet_relpath, source, fresh, True, threads, source.read_bytes, options.get("level")
    )
    keys = (
        "profile", "level", "original_bytes", "packet_bytes", "ratio", "saved_pct", "source_md5",
        "source_sha256", "packet_sha256", "byte_exact", "encode_s", "verify_decode_s",
    )  # fmt: skip
    entry = {"source_relpath": relpath, "packet_relpath": packet_relpath}
    return entry | {key: receipt[key] for key in keys if key in receipt}


def _restore_item(root: Path, spec: dict[str, Any], destination: Path | None, threads: int) -> dict[str, Any]:
    """Restore one packet in a worker process and check it against its manifest entry."""
    relpath = spec["packet_relpath"]
    path = root / relpath
    if not path.is_file():
        raise FileNotFoundError(f"Missing novasaur packet: {path}")
    data, receipt = restore(path.read_bytes(), None, threads)
    for name, expected, actual in (
        ("Packet SHA-256", spec.get("packet_sha256"), receipt["packet_sha256"]),
        ("Restored SHA-256", spec.get("source_sha256"), receipt["restored_sha256"]),
        ("Restored MD5", spec.get("source_md5"), receipt["restored_md5"]),
        ("Restored byte length", spec.get("original_bytes"), receipt["restored_bytes"]),
    ):
        if expected not in (None, "") and str(expected).lower() != str(actual):
            raise ValueError(f"{name} mismatch for {relpath}: expected {expected}, got {actual}")
    entry = {"packet_relpath": relpath, **receipt}
    if destination is not None:
        entry["restored_relpath"] = spec.get("source_relpath") or _source_relpath(relpath)
        write_file(destination / entry["restored_relpath"], data)
    return entry


# Files ----------------------------------------------------------------------


def _packet_relpath(source_relpath: str) -> str:
    path = Path(source_relpath)
    if path.suffix.lower() == ".parquet":
        return path.with_suffix(".nvs").as_posix()
    return f"{path.as_posix()}.nvs"


def _source_relpath(packet_relpath: str) -> str:
    return Path(packet_relpath).with_suffix(".parquet").as_posix()


def _find_sources(source: Path | str | Sequence[Path | str], glob: str) -> list[tuple[Path, str]]:
    """Paths and the names they get in the manifest."""
    if isinstance(source, (str, os.PathLike)):
        root = Path(source)
        if not root.exists():
            raise FileNotFoundError(f"Source path does not exist: {root}")
        if root.is_file():
            return [(root, root.name)]
        # A plain pattern also matches in subdirectories, such as Hive partitions.
        found = root.glob(glob) if "/" in glob or "\\" in glob else root.rglob(glob)
        paths = sorted(p for p in found if p.is_file() and not p.name.startswith("."))
        return [(p, p.relative_to(root).as_posix()) for p in paths]
    paths = [Path(p).resolve() for p in source]
    if not paths:
        return []
    common = os.path.commonpath([str(p.parent) for p in paths])
    return sorted(((p, p.relative_to(common).as_posix()) for p in paths), key=lambda item: item[1])


def _packet_specs(root: Path, manifest_path: Path | str | None) -> tuple[list[dict[str, Any]], bool]:
    """The files of the manifest, or all packets found if there is none."""
    if not root.exists():
        raise FileNotFoundError(f"Packet directory does not exist: {root}")
    path = root / MANIFEST_FILENAME if manifest_path is None else Path(manifest_path)
    if manifest_path is not None and not path.is_file():
        raise FileNotFoundError(f"Manifest file does not exist: {path}")
    if path.is_file():
        files = json.loads(path.read_text(encoding="utf-8")).get("files")
        if not isinstance(files, list) or not files:
            raise ValueError(f"Manifest {path} contains no file entries")
        return files, True
    packets = sorted(p for p in root.rglob("*.nvs") if p.is_file() and not p.name.startswith("."))
    if not packets:
        raise FileNotFoundError(f"No .nvs files found in {root}")
    return [{"packet_relpath": p.relative_to(root).as_posix()} for p in packets], False


# Directories ----------------------------------------------------------------


def _speed(size: int, seconds: float) -> dict[str, float]:
    rate = size / (1024.0 * 1024.0) / max(1e-9, seconds)
    return {"wall_s": round(seconds, 4), "throughput_mb_s": round(rate, 2)}


def pack_dataset(
    source: Path | str | Sequence[Path | str],
    dest_dir: Path | str,
    *,
    profile: str = "auto",
    workers: int = 0,
    threads_per_worker: int | None = None,
    fresh_process_verify: bool = True,
    glob: str = "*.parquet",
    **options,
) -> dict[str, Any]:
    """Pack a directory or a list of Parquet files and write the manifest into ``dest_dir``.

    With ``workers=0``, Gaia batches start as many workers as cores and memory allow. If
    memory is the limit and ``threads_per_worker`` is not set, each worker gets the spare
    cores. ``options`` are those of ``pack_bytes``.
    """
    start = time.perf_counter()
    items = _find_sources(source, glob)
    if not items:
        raise FileNotFoundError(f"No Parquet files matching {glob!r} found in {source}")
    root = Path(dest_dir)
    root.mkdir(parents=True, exist_ok=True)
    workers, threads = _plan_workers(
        workers, threads_per_worker, max(path.stat().st_size for path, _ in items),
        _pack_memory(items, profile, options.get("level")) if workers <= 0 else None,
    )  # fmt: skip
    entries = _run(workers, _pack_item, [
        (path, relpath, root, profile, threads, fresh_process_verify, options) for path, relpath in items
    ])  # fmt: skip
    original = sum(e["original_bytes"] for e in entries)
    packed = sum(e["packet_bytes"] for e in entries)
    manifest = {
        "manifest_version": 1,
        "novasaur_version": _rs.__version__,
        "profile": profile,
        "file_count": len(entries),
        "workers": workers,
        "threads_per_worker": threads,
        "fresh_process_verify": bool(fresh_process_verify),
        "byte_exact": all(e["byte_exact"] for e in entries),
        "total_original_bytes": original,
        "total_packet_bytes": packed,
        "ratio": round(original / max(1, packed), 4),
        "saved_pct": round(100.0 * (1.0 - packed / max(1, original)), 2),
        **_speed(original, time.perf_counter() - start),
        "files": entries,
    }
    text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    write_file(root / MANIFEST_FILENAME, text.encode("utf-8"))
    return manifest


def _restore_all(packet_dir, dest_dir, workers, threads_per_worker, manifest_path) -> dict[str, Any]:
    start = time.perf_counter()
    root = Path(packet_dir)
    specs, used_manifest = _packet_specs(root, manifest_path)
    destination = None if dest_dir is None else Path(dest_dir)
    if destination is not None:
        destination.mkdir(parents=True, exist_ok=True)
    memory = _unpack_memory(root, specs) if workers <= 0 else None
    size = 0 if memory is None else _largest_source(root, specs)
    workers, threads = _plan_workers(workers, threads_per_worker, size, memory)
    entries = _run(workers, _restore_item, [(root, spec, destination, threads) for spec in specs])
    restored = sum(e["restored_bytes"] for e in entries)
    return {
        "file_count": len(entries),
        "workers": workers,
        "threads_per_worker": threads,
        "manifest_verified": used_manifest,
        "byte_exact": all(e["byte_exact"] for e in entries),
        "total_original_bytes": restored,
        "total_restored_bytes": restored,
        "total_packet_bytes": sum(e["packet_bytes"] for e in entries),
        **_speed(restored, time.perf_counter() - start),
        "files": entries,
    }


def verify_dataset(
    packet_dir: Path | str,
    *,
    workers: int = 0,
    threads_per_worker: int | None = None,
    manifest_path: Path | str | None = None,
) -> dict[str, Any]:
    """Restore every packet in memory and check it against the manifest."""
    return _restore_all(packet_dir, None, workers, threads_per_worker, manifest_path)


def unpack_dataset(
    packet_dir: Path | str,
    dest_dir: Path | str,
    *,
    workers: int = 0,
    threads_per_worker: int | None = None,
    manifest_path: Path | str | None = None,
) -> dict[str, Any]:
    """Restore every packet into ``dest_dir`` and check the files against the manifest."""
    return _restore_all(packet_dir, dest_dir, workers, threads_per_worker, manifest_path)
