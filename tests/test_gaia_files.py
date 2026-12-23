"""Whole epoch files, packed and restored byte for byte at both levels."""

import hashlib
import io
import warnings

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from epoch_files import epoch_file

import novasaur
from novasaur.gaia import codec, packet
from novasaur.gaia.max import codec as max_codec

LEVELS = ("standard", "max")
FALLBACK_FILES = {
    "readings": (dict(holes=0.03), "missing-readings"),
    "colour": (dict(no_colour=4), "missing-colour"),
    "both": (dict(holes=0.03, no_colour=4), "missing-readings"),
}


@pytest.fixture(autouse=True)
def no_warnings():
    """A test that expects a warning says so."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


def roundtrip(data, level):
    """The packet, equal at one and three threads and restored at both."""
    packets = [codec.encode(data, level, threads) for threads in (1, 3)]
    assert packets[0] == packets[1]
    assert all(codec.decode(packets[0], threads) == data for threads in (1, 3))
    return packets[0]


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("writer", ["v", "n"])
def test_regular_file(level, writer):
    head = roundtrip(epoch_file(writer=writer), level)[:12]
    assert head == b"NVSR-GAIA1" + writer.encode() + {"standard": b"S", "max": b"M"}[level]


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("sizes", [(1,), (2,), (5,), (200, 1, 2, 5, 6, 7, 12)])
def test_tiny_passages(level, sizes):
    assert packet.level_of(roundtrip(epoch_file(sizes), level)) == level


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("rows", [(5,), range(60)])
def test_stars_without_a_magnitude(level, rows):
    assert packet.level_of(roundtrip(epoch_file(no_magnitude=rows), level)) == level


@pytest.mark.parametrize("kind", FALLBACK_FILES)
def test_missing_values_use_the_same_codec_at_both_levels(kind):
    options, expected = FALLBACK_FILES[kind]
    data = epoch_file(**options)
    packets = {roundtrip(data, level) for level in LEVELS}
    assert len(packets) == 1
    assert packet.codec_of(packets.pop()) == expected


def test_receipt_reports_the_level_that_wrote_the_packet():
    for options, level, expected in (
        ({}, None, "standard"), ({}, "max", "max"), (dict(holes=0.03), "max", "fallback"),
    ):  # fmt: skip
        data = epoch_file(**options)
        _, receipt = novasaur.pack_bytes(data, level=level)
        assert receipt["level"] == expected
        assert receipt["source_sha256"] == hashlib.sha256(data).hexdigest()
        assert receipt["byte_exact"] is True


# max falls back to standard -------------------------------------------------


def test_file_without_any_angle_falls_back_to_standard():
    data = epoch_file(angles=False)
    with pytest.warns(RuntimeWarning, match="max level failed .*Packed as standard") as seen:
        packed, receipt = novasaur.pack_bytes(data, level="max")
    assert len(seen) == 1
    assert receipt["level"] == "standard"
    assert packed == codec.encode(data, "standard")


class PanicException(BaseException):
    """Stands for the exception of a Rust panic, which does not derive from Exception."""


@pytest.mark.parametrize("error", [ValueError("made up"), IndexError(), PanicException("rust")])
@pytest.mark.parametrize("handed_over", [False, True])
def test_any_failure_of_max_falls_back_to_standard(monkeypatch, error, handed_over):
    data = epoch_file()
    expected = codec.encode(data, "standard", 2)

    def fail(*args):
        raise error

    monkeypatch.setitem(codec._CODECS, "max", (fail, *codec._CODECS["max"][1:]))
    source = [data] if handed_over else data
    with pytest.warns(RuntimeWarning, match=type(error).__name__):
        assert codec.encode(source, "max", 2) == expected
    assert source == ([] if handed_over else data)


@pytest.mark.parametrize("error", [MemoryError, KeyboardInterrupt])
def test_memory_errors_and_interrupts_are_not_hidden(monkeypatch, error):
    def fail(*args):
        raise error

    monkeypatch.setitem(codec._CODECS, "max", (fail, *codec._CODECS["max"][1:]))
    with pytest.raises(error):
        codec.encode(epoch_file(), "max")


# Wrong input ----------------------------------------------------------------


@pytest.mark.parametrize("name", ["quick", "balanced", "archive", "deep", "", "Standard"])
def test_unknown_levels(name):
    with pytest.raises(ValueError, match="Choose from: standard, max"):
        codec.encode(epoch_file((5,)), name)


def test_files_that_are_not_epoch_astrometry():
    table = io.BytesIO()
    pq.write_table(pa.table({"a": [1]}), table)
    for data in (b"not parquet", table.getvalue()):
        for level in LEVELS:
            with pytest.raises(ValueError, match="Expected a Gaia DR4"):
                codec.encode(data, level)


@pytest.mark.parametrize("options", [{}, *(v for v, _ in FALLBACK_FILES.values())])
@pytest.mark.parametrize("level", LEVELS)
def test_damaged_packets_are_rejected(level, options):
    packed = codec.encode(epoch_file((60,), **options), level)
    size = len(packed)
    for at in (12, 43, 44, size // 3, size // 2, size - 33, size - 32, size - 1):
        damaged = bytearray(packed)
        damaged[at] ^= 4
        with pytest.raises(ValueError, match="checksum"):
            codec.decode(bytes(damaged))
    for cut in (0, 5, 11, 12, 40, 75, 76, size // 2, size - 1):
        with pytest.raises(ValueError):
            codec.decode(packed[:cut])
    with pytest.raises(ValueError, match="checksum"):
        codec.decode(packed + b"\0")


@pytest.mark.parametrize("level", LEVELS)
def test_wrong_source_digest_is_rejected(level):
    """A valid seal around a packet that restores something else."""
    packed = bytearray(codec.encode(epoch_file((60,)), level)[:-32])
    packed[20] ^= 1
    with pytest.raises(ValueError, match="mismatch"):
        codec.decode(packet.seal(packed))


# Headers --------------------------------------------------------------------


@pytest.mark.parametrize("old", ["vW4Q", "nW4B", "vW4L", "vW4M", "v3.0", "n3.0", "e2.7", "g2.7", "h2.7", "exp2"])
def test_older_packets_are_rejected_with_a_reason(old):
    data = b"GaiaDR4-" + old.encode() + bytes(96)
    for read in (novasaur.unpack_bytes, novasaur.read_table, codec.decode, packet.level_of):
        with pytest.raises(ValueError, match="development version of Novasaur"):
            read(data)


@pytest.mark.parametrize(
    "head, reason",
    [(b"", "Not a Novasaur packet"), (b"PAR1", "Not a Novasaur packet"), (b"NVSR-GAIA", "Truncated"),
     (b"NVSR-GAIA2vS", "version '2'"), (b"NVSR-GAIA1xS", "header"), (b"NVSR-GAIA1vQ", "header")],
)  # fmt: skip
def test_unknown_headers(head, reason):
    with pytest.raises(ValueError, match=reason):
        novasaur.unpack_bytes(head + bytes(96 if len(head) == 12 else 0))


def test_every_header_is_twelve_bytes_and_distinct():
    heads = {packet.header(name, no_split) for name in packet.CODECS for no_split in (False, True)}
    assert len(heads) == 8 and {len(h) for h in heads} == {12}
    assert {packet.codec_of(h) for h in heads} == set(packet.CODECS)
    assert max_codec.CATALOGUE  # Both levels list the catalogue columns they store.
