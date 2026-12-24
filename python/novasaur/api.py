"""Pack and restore Parquet files, with a receipt that proves the result.

A receipt holds the SHA-256 and MD5 of the original file and the SHA-256 of the packet.
Files are written under a temporary name and renamed once they are complete and checked.
"""

from __future__ import annotations

import ctypes
import gc
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import warnings
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from novasaur import _novasaur_rs as _rs
from novasaur.gaia import files as gaia_files
from novasaur.gaia import packet as gaia_packets

GENERIC_MAGIC = b"NVSR-GEN-v2\x00"
TELEMETRY_MAGIC = b"NVSR-TLM-v2\x00"
PROFILES = ("generic", "telemetry", "gaia-dr4")


class NotRestored(ValueError):
    """The check of a new packet found that it does not restore its file."""


# Helpers --------------------------------------------------------------------


def release_free_memory() -> None:
    """Return freed heap pages to the system before a child process needs them."""
    pa.default_memory_pool().release_unused()
    try:
        libc = ctypes.CDLL(None)
        if sys.platform == "darwin":
            libc.malloc_zone_pressure_relief(None, ctypes.c_size_t(0))
        else:
            libc.malloc_trim(ctypes.c_size_t(0))
    except (AttributeError, OSError, TypeError):
        pass  # Other C libraries have no such call. Memory is reused either way.


def _digests(threads: int, *jobs: tuple[str, bytes]) -> list[str]:
    """Hex digests of ``(algorithm, data)`` pairs, side by side unless ``threads`` is 1."""

    def one(job):
        return hashlib.new(job[0], job[1]).hexdigest()

    if threads == 1:
        return [one(job) for job in jobs]
    with ThreadPoolExecutor(len(jobs)) as pool:
        return list(pool.map(one, jobs))


@contextmanager
def _staged(destination: Path):
    """A temporary path that replaces ``destination`` at the end, unless the block fails."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    token = os.urandom(4).hex()
    path = destination.with_name(f".{destination.name}.stage-{os.getpid()}-{token}")
    try:
        yield path
        os.replace(path, destination)
    finally:
        path.unlink(missing_ok=True)


def _refuse_existing(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")


def write_file(destination: Path, data: bytes) -> None:
    """Write a complete file or none."""
    with _staged(destination) as path:
        path.write_bytes(data)


def _table_bytes(table: pa.Table) -> bytes:
    out = io.BytesIO()
    pq.write_table(table, out, compression="zstd")
    return out.getvalue()


def _parquet_bytes(source: Any) -> bytes:
    """The bytes of a Parquet file from bytes, a path, or anything that holds a table."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        return bytes(source)
    if isinstance(source, (str, os.PathLike)):
        return Path(source).read_bytes()
    if isinstance(source, pa.Table):
        return _table_bytes(source)
    if isinstance(source, pa.RecordBatch):
        return _table_bytes(pa.Table.from_batches([source]))
    if hasattr(source, "__arrow_c_stream__") or hasattr(source, "__arrow_c_array__"):
        return _table_bytes(pa.table(source))
    if callable(getattr(source, "to_arrow", None)):
        table = source.to_arrow()
        return _table_bytes(table if isinstance(table, pa.Table) else pa.table(table))
    if callable(getattr(source, "to_parquet", None)):
        out = io.BytesIO()
        result = source.to_parquet(out)
        raw = bytes(result) if isinstance(result, (bytes, bytearray, memoryview)) else out.getvalue()
        if not raw:
            result = source.to_parquet()
            raw = bytes(result) if isinstance(result, (bytes, bytearray, memoryview)) else b""
        if not raw:
            raise ValueError("DataFrame.to_parquet() produced empty output")
        return _table_bytes(pq.read_table(pa.BufferReader(raw)))
    raise TypeError(
        f"Unsupported source type {type(source).__name__!r}. Expected bytes, a path, a "
        "pyarrow.Table, or a DataFrame with __arrow_c_stream__ or to_parquet()"
    )


# Bytes ----------------------------------------------------------------------


def detect_packet_profile(packet: bytes) -> str:
    """The profile that wrote ``packet``: generic, telemetry or gaia-dr4."""
    if packet.startswith(GENERIC_MAGIC):
        return "generic"
    if packet.startswith(TELEMETRY_MAGIC):
        return "telemetry"
    gaia_packets.codec_of(packet)  # Raises for unknown headers.
    return "gaia-dr4"


def pack_bytes(
    data: bytes,
    profile: str = "auto",
    verify: bool = True,
    threads: int = 0,
    time_col: str | None = None,
    entity_col: str | None = None,
    level: str | None = None,
) -> tuple[bytes, dict]:
    """Pack the bytes of a Parquet file. Returns the packet and its receipt.

    ``level`` is ``standard`` or ``max`` for Gaia files, and ``fast``, ``balanced`` or
    ``max`` for the other profiles. A Gaia file that its codecs cannot store is packed with
    the generic profile and a warning. The receipt names the profile that wrote the packet.
    ``verify`` restores the packet and compares. If that fails for a Gaia file, a simpler
    codec takes over. Without it nothing tells whether the packet restores the file.
    """
    source = [data if isinstance(data, bytes) else bytes(data)]
    return pack_owned(source, profile, verify, threads, time_col, entity_col, level)


def pack_owned(
    source: list[bytes],
    profile: str = "auto",
    verify: bool = True,
    threads: int = 0,
    time_col: str | None = None,
    entity_col: str | None = None,
    level: str | None = None,
    reread: Callable[[], bytes] | None = None,
) -> tuple[bytes, dict]:
    """``pack_bytes`` for the file in the one-item list ``source``.

    A Gaia file is freed once its columns are read, if ``reread`` can supply it again
    and the caller keeps no other reference.
    """
    if profile != "auto" and profile not in PROFILES:
        raise ValueError(f"Unknown profile {profile!r}. Choose from: auto, {', '.join(PROFILES)}")
    if profile == "gaia-dr4" or profile == "auto" and gaia_files.open_epoch_file(source[0]) is not None:
        return pack_epoch_file(source, verify, threads, level, reread)
    options = {} if level is None else {"level": level}
    packet, receipt = _rs.pack_bytes(
        source.pop(), profile, threads, time_col, entity_col, verify, **options
    )
    r = json.loads(receipt)
    return packet, {
        "profile": r["profile"],
        "original_bytes": r["original_bytes"],
        "packet_bytes": r["packet_bytes"],
        "ratio": round(r["ratio"], 4),
        "saved_pct": round(r["saved_pct"], 2),
        "source_md5": r["source_md5"],
        "source_sha256": r["source_sha256"],
        "packet_sha256": r["packet_sha256"],
        "byte_exact": bool(r["byte_exact"]),
        "threads_used": r["threads_used"],
        "encode_s": round(r["encode_ms"] / 1000.0, 4),
        "verify_decode_s": round(r["verify_decode_ms"] / 1000.0, 4) if verify else None,
    }


def pack_epoch_file(
    source: list[bytes], verify: bool, threads: int, level: str | None,
    reread: Callable[[], bytes] | None = None, failed: str | None = None, reason: str = "",
) -> tuple[bytes, dict]:  # fmt: skip
    """Pack a Gaia file. If its codec cannot, a simpler one takes over with a warning.

    ``standard`` follows on ``max``, and the generic profile on everything else. ``failed``
    is the level of an earlier packet that did not restore the file, and ``reason`` its error.
    """
    from novasaur.gaia.codec import CannotEncode

    kept = source[0] if reread is None else None
    while failed in (None, "max"):
        packet = None
        try:
            packet, receipt = _pack_gaia(source, threads, "standard" if failed else level)
            if verify:
                original = [reread() if kept is None else kept]
                receipt["verify_decode_s"] = _check_gaia(packet, original, threads)
                receipt["byte_exact"] = True
            if failed:
                _warn(f"The max level failed ({reason}). Packed as {receipt['level']} instead", receipt)
            return packet, receipt
        except (CannotEncode, NotRestored) as e:
            reason = str(e)
        failed = "none" if packet is None else receipt["level"]
        del packet
        gc.collect()
        source = [reread() if kept is None else kept]
    del kept
    packet, receipt = pack_owned(source, "generic", verify, threads, level="max" if level == "max" else None)
    _warn(f"The Gaia codec cannot store this file ({reason}). Packed with the generic profile instead", receipt)
    return packet, receipt


def _warn(text: str, receipt: dict) -> None:
    # The digest makes the text unique, so that Python shows the warning for every file.
    warnings.warn(f"{text}: file with SHA-256 {receipt['source_sha256']}", RuntimeWarning, stacklevel=5)


def _check_gaia(packet: bytes, original: list[bytes], threads: int) -> float:
    """Restore the packet and compare it with the file in a one-item list. Returns the seconds."""
    from novasaur.gaia import codec

    start = time.perf_counter()
    try:
        restored = codec.decode(packet, threads)
    except BaseException as e:
        restored, why = None, codec.reason(e)
    if restored is None:
        raise NotRestored(why)
    seconds = round(time.perf_counter() - start, 4)
    if restored != original.pop():
        raise NotRestored("The packet restores another file")
    return seconds


def _pack_gaia(source: list[bytes], threads: int, level: str | None) -> tuple[bytes, dict]:
    from novasaur.gaia import codec

    start = time.perf_counter()
    size = len(source[0])
    hashes = ("sha256", source[0]), ("md5", source[0])
    if threads == 1:
        sha256, md5 = _digests(1, *hashes)
        del hashes
        packet = codec.encode(source, level, threads)
    else:
        with ThreadPoolExecutor(1) as pool:
            digests = pool.submit(_digests, 1, *hashes)
            del hashes
            packet = codec.encode(source, level, threads)
            sha256, md5 = digests.result()
    encode_s = time.perf_counter() - start
    return packet, {
        "profile": "gaia-dr4",
        # What wrote the packet, which is not always the level that was asked for.
        "level": gaia_packets.level_of(packet),
        "original_bytes": size,
        "packet_bytes": len(packet),
        "ratio": round(size / len(packet), 4),
        "saved_pct": round(100.0 * (1.0 - len(packet) / size), 2),
        "source_md5": md5,
        "source_sha256": sha256,
        "packet_sha256": hashlib.sha256(packet).hexdigest(),
        "byte_exact": False,
        "threads_used": threads,
        "encode_s": round(encode_s, 4),
        "verify_decode_s": None,
    }


def unpack_bytes(packet: bytes, threads: int = 0) -> bytes:
    """The original bytes of the file in ``packet``."""
    packet = packet if isinstance(packet, bytes) else bytes(packet)
    if detect_packet_profile(packet) != "gaia-dr4":
        return _rs.unpack_bytes(packet, threads)
    from novasaur.gaia import codec

    return codec.decode(packet, threads)


def _check_digest(actual: str, expected: str | None) -> None:
    if expected and actual != expected.lower().strip():
        raise ValueError(f"Restored SHA-256 mismatch: expected {expected}, got {actual}")


def restore(packet: bytes, expected_sha256: str | None, threads: int) -> tuple[bytes, dict]:
    """The original file and a receipt with the digests of what was restored."""
    start = time.perf_counter()
    data = unpack_bytes(packet, threads=threads)
    decode_s = time.perf_counter() - start
    sha256, md5, packet_sha256 = _digests(threads, ("sha256", data), ("md5", data), ("sha256", packet))
    _check_digest(sha256, expected_sha256)
    return data, {
        "packet_bytes": len(packet),
        "restored_bytes": len(data),
        "restored_md5": md5,
        "restored_sha256": sha256,
        "packet_sha256": packet_sha256,
        "decode_s": round(decode_s, 4),
        "byte_exact": True,
    }


# Files, tables and bytes ----------------------------------------------------


def pack(
    source: Any,
    destination: Path | str | None = None,
    *,
    profile: str = "auto",
    verify: bool = True,
    threads: int = 0,
    fresh_process_verify: bool = False,
    **options,
) -> tuple[bytes, dict] | dict:
    """Pack a Parquet file given as bytes or a path, or a table or DataFrame.

    Returns the packet and its receipt, or writes ``destination`` and returns the receipt.
    ``options`` are those of ``pack_bytes``. A table is written to Parquet first, so the
    packet restores that new file and not the one that the table came from.
    """
    raw = _parquet_bytes(source)
    if destination is None:
        return pack_bytes(raw, profile, verify, threads, **options)
    packed = [pack_bytes(raw, profile, False, threads, **options)]
    original = Path(source) if isinstance(source, (str, os.PathLike)) else None
    return save_packet(
        packed, Path(destination), original, verify, fresh_process_verify, threads, lambda: raw,
        options.get("level"),
    )  # fmt: skip


def save_packet(
    packed: list[tuple[bytes, dict]], destination: Path, original: Path | None, verify: bool,
    fresh_process: bool, threads: int, reread: Callable[[], bytes], level: str | None = None,
) -> dict:  # fmt: skip
    """Write the packet of the pair in a one-item list. Returns its receipt.

    With ``verify``, the saved packet has to restore the file. If that of a Gaia file does
    not, the packet of a simpler codec takes its place.
    """
    while True:
        receipt = packed[0][1]
        packet = [packed.pop()[0]]  # No other reference, so that ``_save`` can free it.
        try:
            _save(packet, receipt, destination, original, verify, fresh_process, threads)
            return receipt
        except NotRestored as e:
            if receipt["profile"] != "gaia-dr4":
                raise
            reason = str(e)
        packed.append(pack_epoch_file([reread()], False, threads, level, reread, receipt["level"], reason))


def _save(
    packet: list[bytes], receipt: dict, destination: Path, original: Path | None, verify: bool,
    fresh_process: bool, threads: int,
) -> None:  # fmt: skip
    with _staged(destination) as path:
        path.write_bytes(packet.pop())
        # The verifier reads both files itself, so nothing else needs to stay in memory.
        release_free_memory()
        if verify:
            result = _check_saved(path, receipt["source_sha256"], original, fresh_process, threads)
            receipt["verify_decode_s"] = result["decode_s"]
            receipt["byte_exact"] = True
            if fresh_process:
                receipt["fresh_process_verified"] = True


def _check_saved(path: Path, sha256: str, original: Path | None, fresh_process: bool, threads: int) -> dict:
    """``verify_file`` that raises ``NotRestored`` if the packet is to blame."""
    from novasaur.gaia.codec import reason

    try:
        return verify_file(path, sha256, original, fresh_process, threads)
    except subprocess.CalledProcessError as e:
        # The last line of a Python traceback names the exception.
        why = (e.stderr.strip().splitlines() or [""])[-1]
        if e.returncode < 0 or "MemoryError" in why.split(":")[0] or why.startswith("KeyboardInterrupt"):
            raise
    except OSError:
        raise
    except BaseException as e:
        why = reason(e)
    raise NotRestored(why)


def unpack(
    packet: bytes | bytearray | memoryview | Path | str,
    destination: Path | str | None = None,
    *,
    expected_sha256: str | None = None,
    threads: int = 0,
) -> bytes | dict:
    """Restore a packet given as bytes or a path.

    Returns the original bytes, or writes ``destination`` and returns a receipt.
    """
    if isinstance(packet, (str, os.PathLike)):
        packet = Path(packet).read_bytes()
    elif not isinstance(packet, (bytes, bytearray, memoryview)):
        raise TypeError(f"Unsupported packet type {type(packet).__name__!r}. Expected bytes or a path")
    packet = bytes(packet)
    if destination is None:
        data = unpack_bytes(packet, threads)
        if expected_sha256:
            _check_digest(hashlib.sha256(data).hexdigest(), expected_sha256)
        return data
    data, receipt = restore(packet, expected_sha256, threads)
    write_file(Path(destination), data)
    return receipt


def read_table(
    packet: bytes | bytearray | memoryview | Path | str,
    *,
    columns: list[str] | None = None,
    threads: int = 0,
) -> pa.Table:
    """Read a packet as an Arrow table.

    Any of ``source_id``, ``ra0``, ``dec0``, ``g_mag`` and ``g_class`` are read from a Gaia
    packet without decoding the measurements. That shortcut checks the digest of the
    packet, not that of the original file. Use ``verify_file`` for the latter.
    """
    if isinstance(packet, (str, os.PathLike)):
        packet = Path(packet).read_bytes()
    if (
        isinstance(columns, (list, tuple)) and columns and all(isinstance(c, str) for c in columns)
        and isinstance(packet, (bytes, bytearray, memoryview))
    ):  # fmt: skip
        packet = bytes(packet)
        if packet.startswith((gaia_packets.FAMILY, b"GaiaDR4-")):
            from novasaur.gaia import codec

            table = codec.read_catalogue(packet, list(columns), threads)
            if table is not None:
                return table
    return pq.read_table(pa.BufferReader(unpack(packet, threads=threads)), columns=columns)


def pack_file(
    source: Path | str,
    destination: Path | str,
    profile: str = "auto",
    fresh_process_verify: bool = True,
    threads: int = 0,
    **options,
) -> dict:
    """Pack a file and compare the restored copy with it before the packet is saved.

    A new Python process restores the copy, unless ``fresh_process_verify`` is off.
    """
    source, destination = Path(source), Path(destination)
    _refuse_existing(destination)
    fresh = fresh_process_verify
    packed = [pack_owned([source.read_bytes()], profile, not fresh, threads, reread=source.read_bytes, **options)]
    return save_packet(packed, destination, source, fresh, True, threads, source.read_bytes, options.get("level"))


def unpack_file(
    packet_path: Path | str,
    destination: Path | str,
    expected_sha256: str | None = None,
    threads: int = 0,
) -> dict:
    """Restore the original file from a packet file."""
    _refuse_existing(Path(destination))
    return unpack(Path(packet_path), destination, expected_sha256=expected_sha256, threads=threads)


def verify_file(
    packet_path: Path | str,
    expected_sha256: str | None = None,
    original_path: Path | str | None = None,
    subprocess_isolation: bool = False,
    threads: int = 0,
) -> dict:
    """Restore a packet file in memory and check it against a digest or the original file."""
    if subprocess_isolation:
        command = [sys.executable, "-m", "novasaur.cli", "verify", str(packet_path), "-j", str(threads)]
        if expected_sha256:
            command += ["--sha256", expected_sha256]
        if original_path:
            command += ["--original", str(original_path)]
        return json.loads(subprocess.run(command, capture_output=True, text=True, check=True).stdout)
    data, receipt = restore(Path(packet_path).read_bytes(), expected_sha256, threads)
    if original_path is not None and data != Path(original_path).read_bytes():
        raise ValueError("Byte-for-byte comparison against original failed")
    return receipt
