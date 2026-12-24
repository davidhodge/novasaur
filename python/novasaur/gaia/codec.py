"""Pack and restore Gaia epoch files: choose the codec for a file, or for a packet."""

from __future__ import annotations

import gc
import warnings

import pyarrow as pa

from . import packet as packets
from .fallback import missing_colour, missing_readings
from .files import fallback_kind, open_epoch_file
from .layout import CATALOGUE_NAMES, catalogue_table, load, read_layout
from .max import codec as max_codec
from .packet import DEFAULT_LEVEL, LEVELS
from .standard import codec as standard_codec
from .streams import lzma_unpack, unzstd
from .tasks import use_threads

# Encoder, decoder, decompressor of the layout stream and stored catalogue columns. The
# codec for missing readings works row group by row group and shares none of these.
_CODECS = {
    "standard": (standard_codec.encode, standard_codec.StandardDecoder, unzstd, standard_codec.CATALOGUE),
    "max": (max_codec.encode, max_codec.MaxDecoder, lzma_unpack, max_codec.CATALOGUE),
    "missing-colour": (
        missing_colour.encode, missing_colour.MissingColourDecoder, unzstd, missing_colour.CATALOGUE,
    ),
}  # fmt: skip


class CannotEncode(Exception):
    """A Gaia epoch file holds something that its codecs have no code for."""


def _reason(e: BaseException) -> str:
    """Text for a failed encoder. Errors that say nothing about the file are raised again."""
    # A Rust panic arrives as a BaseException of its own type.
    if isinstance(e, MemoryError) or not isinstance(e, Exception) and type(e).__name__ != "PanicException":
        raise e
    return f"{type(e).__name__}: {e}" if str(e) else type(e).__name__


def _pack(source: list[bytes], codec: str) -> bytes:
    """Encode the file in a one-item list. It is taken out, so that its memory is free early."""
    encoder, _, _, catalogue = _CODECS[codec]
    file = load(source.pop(), catalogue)
    head = packets.header(codec, file.no_split) + file.digest
    return packets.seal(bytearray(b"".join((head, *encoder(file)))))


def _pack_missing_readings(source: list[bytes]) -> bytes:
    data = source.pop()
    no_split, parts = missing_readings.encode(data)
    head = packets.header("missing-readings", no_split) + packets.digest(data)
    return packets.seal(bytearray(b"".join((head, *parts))))


def _pack_max(source: list[bytes]) -> bytes:
    """Encode with ``max``, or with ``standard`` and a warning if ``max`` cannot take the file.

    The packet names the level that wrote it. The file stays in memory until ``max`` has
    succeeded.
    """
    kept = source[:]
    try:
        return _pack(source, "max")
    except BaseException as e:
        reason = _reason(e)
    # The exception and its traceback refer to each other and to every array of the attempt.
    gc.collect()
    packet = _pack(kept, "standard")
    # The digest makes the text unique, so that Python shows the warning for every file.
    digest = packets.source_digest(packet).hex()
    message = f"The max level failed ({reason}). Packed as standard instead: file with SHA-256 {digest}"
    warnings.warn(message, RuntimeWarning, stacklevel=3)
    return packet


def encode(data: bytes | list[bytes], level: str | None = None, threads: int = 0) -> bytes:
    """Pack a Gaia epoch file. In a one-item list, the file is handed over and freed once read.

    A file with missing readings or colours goes to its own codec at either level.
    Raises ``CannotEncode`` for an epoch file that its codec cannot store.
    """
    level = DEFAULT_LEVEL if level is None else level
    if level not in LEVELS:
        raise ValueError(f"Unknown level {level!r} for Gaia files. Choose from: {', '.join(LEVELS)}")
    source = data if isinstance(data, list) else [data]
    parquet = open_epoch_file(source[0])
    if parquet is None:
        raise ValueError("Expected a Gaia DR4 epoch_astrometry Parquet file")
    kind = fallback_kind(parquet)
    del parquet
    try:
        with use_threads(threads):
            if kind == "readings":
                return _pack_missing_readings(source)
            if kind == "colour":
                return _pack(source, "missing-colour")
            return _pack_max(source) if level == "max" else _pack(source, level)
    except BaseException as e:
        reason = _reason(e)
    # Raised here, so that it does not keep the arrays of the attempt in memory.
    raise CannotEncode(reason)


def decode(packet: bytes, threads: int = 0) -> bytes:
    """Restore the original bytes of the file, checked against their digest."""
    with use_threads(threads):
        codec = packets.codec_of(packet)
        r, no_split, digest = packets.open_packet(packet)
        end = packets.body_end(packet)
        if codec == "missing-readings":
            data = missing_readings.decode(r, no_split)
            if r.tell() != end or packets.digest(data) != digest:
                raise ValueError("Restored Parquet file SHA-256 mismatch")
            return data
        _, decoder, unpack, catalogue = _CODECS[codec]
        return decoder(read_layout(r, unpack, no_split, catalogue), r, end, digest).restore()


def read_catalogue(packet: bytes, columns: list[str], threads: int = 0) -> pa.Table | None:
    """Catalogue columns without decoding any measurement. Checks the digest of the packet.

    Returns ``None`` if the packet or the columns do not support this shortcut.
    """
    if len(set(columns)) != len(columns) or not set(columns).issubset(CATALOGUE_NAMES):
        return None
    codec = packets.codec_of(packet)
    if codec not in _CODECS:
        return None
    _, _, unpack, catalogue = _CODECS[codec]
    with use_threads(threads):
        r, no_split, _ = packets.open_packet(packet)
        return catalogue_table(read_layout(r, unpack, no_split, catalogue), list(columns))
