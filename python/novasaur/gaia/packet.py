"""Headers and seals of Gaia packets.

A packet starts with twelve bytes: ``NVSR-GAIA1``, one letter for the writer of
the Parquet file and one for the codec. The SHA-256 of the original file
follows, then the streams, then the SHA-256 of everything before it.
"""

from __future__ import annotations

import hashlib
import io

LEVELS = ("standard", "max")
DEFAULT_LEVEL = "standard"

FAMILY = b"NVSR-GAIA"
VERSION = b"1"
# ``v`` for current parquet-mr, ``n`` for 1.14.0, which does not split Zstandard blocks.
WRITERS = b"vn"
CODECS = {
    "standard": b"S",
    "max": b"M",
    "missing-readings": b"R",
    "missing-colour": b"C",
}
# Headers of the same length from before the first release: the writer and the codec.
# Their streams are the same, and a full archive of these packets exists.
EARLIER = {
    b"GaiaDR4-vW4B": (b"v", "standard"),
    b"GaiaDR4-nW4B": (b"n", "standard"),
    b"GaiaDR4-vW4M": (b"v", "max"),
    b"GaiaDR4-nW4M": (b"n", "max"),
    b"GaiaDR4-g2.7": (b"v", "missing-readings"),
    b"GaiaDR4-h2.7": (b"n", "missing-readings"),
}
_NAMES = {letter[0]: name for name, letter in CODECS.items()}
_HEADER = len(FAMILY) + 3
_DIGEST = 32


def header(codec: str, no_split: bool) -> bytes:
    return FAMILY + VERSION + (b"n" if no_split else b"v") + CODECS[codec]


def _writer_and_codec(packet: bytes) -> tuple[bytes, str]:
    head = bytes(packet[:_HEADER])
    if head in EARLIER:
        return EARLIER[head]
    if head.startswith(b"GaiaDR4-"):
        raise ValueError(
            "This Gaia packet was written by a development version of Novasaur. "
            "Restore it with that version and pack the file again."
        )
    if not head.startswith(FAMILY):
        raise ValueError("Not a Novasaur packet")
    if len(head) < _HEADER:
        raise ValueError("Truncated Gaia packet")
    version, writer, codec = head[-3:]
    if version != VERSION[0]:
        raise ValueError(f"Unsupported Gaia packet version {chr(version)!r}")
    if writer not in WRITERS or codec not in _NAMES:
        raise ValueError("Unsupported Gaia packet header")
    return bytes([writer]), _NAMES[codec]


def codec_of(packet: bytes) -> str:
    """The codec that wrote a packet. Raises ``ValueError`` for any other data."""
    return _writer_and_codec(packet)[1]


def level_of(packet: bytes) -> str:
    """The level that wrote a packet, or ``"fallback"`` for a file with missing values."""
    codec = codec_of(packet)
    return codec if codec in LEVELS else "fallback"


def digest(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def seal(parts: bytearray) -> bytes:
    parts += digest(parts)
    return bytes(parts)


def open_packet(packet: bytes) -> tuple[io.BytesIO, bool, bytes]:
    """Check a whole packet before any of it is used.

    Returns a reader at the first stream, whether the file's writer did not split
    Zstandard blocks, and the SHA-256 of the original file.
    """
    writer, _ = _writer_and_codec(packet)
    if digest(memoryview(packet)[:-_DIGEST]) != packet[-_DIGEST:]:
        raise ValueError("Gaia packet checksum mismatch")
    r = io.BytesIO(packet)
    r.seek(_HEADER)
    return r, writer == b"n", r.read(_DIGEST)


def source_digest(packet: bytes) -> bytes:
    """SHA-256 of the original file."""
    return packet[_HEADER : _HEADER + _DIGEST]


def body_end(packet: bytes) -> int:
    return len(packet) - _DIGEST
