"""Files whose first packet does not restore them. Packing still ends with one that does."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from epoch_files import SECOND, epoch_file, epoch_table, esa_file

import novasaur
from novasaur import api
from novasaur.gaia import codec
from novasaur.gaia.packet import LEVELS, level_of

DAY = 86400 * SECOND


def edited(table, name, change):
    """``table`` after ``change`` was applied to the values of one column, in place."""
    i = table.schema.get_field_index(name)
    column = table.column(i).combine_chunks()
    values = column.flatten() if pa.types.is_list(column.type) else column
    missing = values.is_null().to_numpy(zero_copy_only=False)
    x = values.to_numpy(zero_copy_only=False).copy()
    if missing.any() and x.dtype.kind == "f" and pa.types.is_integer(values.type):
        x = np.where(missing, 0, x).astype("i8")
    change(x)
    x = pa.array(x, values.type, mask=missing)
    if pa.types.is_list(column.type):
        x = pa.ListArray.from_arrays(column.offsets, x, column.type)
    return table.set_column(i, table.schema.field(i), x)


def fast(x):
    """An across-scan rate that no window can follow."""
    x[3::7] = 1.5e8


def late(x):
    """Detectors of one transit that are 35 days apart."""
    x.reshape(-1, 10)[3::7, 6:] += 35 * DAY


def infinite(x):
    x.reshape(-1, 10)[3::7, 1:4] = np.inf


CASES = {
    "rate, missing readings": ("ac_rate", fast, {"holes": 0.05}),
    "gap, missing readings": ("obs_time_tcb", late, {"holes": 0.05}),
    "gap, missing colours": ("obs_time_tcb", late, {"no_colour": 5}),
}


def odd_file(case):
    name, change, options = CASES[case]
    return esa_file(edited(epoch_table(**options), name, change), row_group_size=31, use_dictionary=False)


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("case", CASES)
def test_absurd_values_go_to_the_generic_profile(case, level):
    data = odd_file(case)
    with pytest.warns(RuntimeWarning, match="Packed with the generic profile"):
        packet, receipt = novasaur.pack_bytes(data, level=level)
    assert receipt["profile"] == "generic" and receipt["byte_exact"] is True
    assert novasaur.unpack_bytes(packet) == data


def test_infinite_position_at_max():
    table = edited(epoch_table((600, 3)), "centroid_pos_al", infinite)
    data = esa_file(table, row_group_size=31, use_dictionary=False)
    with pytest.warns(RuntimeWarning, match="Packed as standard instead"):
        packet, receipt = novasaur.pack_bytes(data, level="max")
    assert receipt["level"] == level_of(packet) == "standard"
    assert novasaur.unpack_bytes(packet) == data


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("writer", "vn")
@pytest.mark.parametrize("options", [{}, {"holes": 0.05}, {"no_colour": 5}], ids=["plain", "readings", "colours"])
def test_index_pages_without_width(level, writer, options):
    """parquet-mr needs no bits for the indices of a dictionary with one value."""
    table = epoch_table(**options)
    names = ["gates.list.element", "mu.list.element"]
    wide, data = (esa_file(table, writer, z, row_group_size=31, use_dictionary=names) for z in (False, True))
    assert len(data) != len(wide)
    packet, receipt = novasaur.pack_bytes(data, level=level)
    assert receipt["profile"] == "gaia-dr4" and receipt["byte_exact"] is True
    assert novasaur.unpack_bytes(packet) == data


# A decoder that fails for another reason ----------------------------------------


@pytest.fixture
def broken(monkeypatch):
    """Let the packets of some levels restore another file, or none."""

    def set_levels(levels, error=None):
        decode = codec.decode

        def wrong(packet, threads=0):
            if level_of(packet) not in levels:
                return decode(packet, threads)
            if error is not None:
                raise error
            return b"another file"

        monkeypatch.setattr(codec, "decode", wrong)

    return set_levels


@pytest.mark.parametrize("error", [None, ValueError("mismatch")])
@pytest.mark.parametrize(
    "level, levels, expected",
    [("max", ("max",), "standard"), ("max", ("max", "standard"), "generic"), ("standard", ("standard",), "generic")],
)
@pytest.mark.parametrize("to_file", [False, True])
def test_simpler_codecs_take_over(tmp_path, broken, level, levels, expected, error, to_file):
    source, packed = tmp_path / "a.parquet", tmp_path / "a.nvs"
    data = epoch_file()
    source.write_bytes(data)
    broken(levels, error)
    with pytest.warns(RuntimeWarning, match="instead: file with SHA-256") as seen:
        if to_file:
            receipt = novasaur.pack(source, packed, level=level)
            packet = packed.read_bytes()
        else:
            packet, receipt = novasaur.pack_bytes(data, level=level)
    # The loop in memory warns once, and the one over saved packets for every packet.
    assert len(seen) == (len(levels) if to_file else 1)
    assert ("Packed as standard" if expected == "standard" else "generic profile") in str(seen[-1].message)
    assert receipt["profile"] == api.detect_packet_profile(packet)
    assert receipt.get("level", "generic") == expected and receipt["byte_exact"] is True
    assert receipt["packet_bytes"] == len(packet) and receipt["verify_decode_s"] is not None
    assert novasaur.unpack_bytes(packet) == data
    if expected == "generic":
        generic = novasaur.pack_bytes(data, "generic", level="max" if level == "max" else None)[0]
        assert packet == generic


@pytest.mark.parametrize("error", [MemoryError, KeyboardInterrupt])
def test_memory_errors_and_interrupts_are_not_hidden(broken, error):
    broken(LEVELS, error)
    with pytest.raises(error):
        novasaur.pack_bytes(epoch_file(), level="max")


def verifier(monkeypatch, fails):
    """Replace the new process that verifies: ``fails`` returns its exit status and errors."""
    run = subprocess.run

    def patched(command, **options):
        status, errors = fails(Path(command[4]).read_bytes()[:12])
        if status:
            raise subprocess.CalledProcessError(status, command, "", errors)
        return run(command, **options)

    monkeypatch.setattr(api.subprocess, "run", patched)


def test_check_in_a_new_process(tmp_path, monkeypatch):
    source, packed, restored = (tmp_path / name for name in ("a.parquet", "a.nvs", "b.parquet"))
    source.write_bytes(epoch_file())
    trace = "Traceback (most recent call last):\n  ...\nValueError: Restored Parquet file SHA-256 mismatch\n"
    verifier(monkeypatch, lambda head: (1, trace) if head.startswith(b"NVSR-GAIA1") else (0, ""))
    with pytest.warns(RuntimeWarning, match="SHA-256 mismatch") as seen:
        receipt = novasaur.pack_file(source, packed, level="max")
    assert [str(w.message).split(" (")[0] for w in seen] == [
        "The max level failed", "The Gaia codec cannot store this file",
    ]  # fmt: skip
    assert receipt["profile"] == "generic" and receipt["fresh_process_verified"] is True
    novasaur.unpack_file(packed, restored)
    assert restored.read_bytes() == source.read_bytes()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.nvs", "a.parquet", "b.parquet"]


@pytest.mark.parametrize("failure", [(-9, ""), (1, "numpy._core._exceptions._ArrayMemoryError: Unable to allocate\n")])
def test_a_verifier_without_memory_is_an_error(tmp_path, monkeypatch, failure):
    source, packed = tmp_path / "a.parquet", tmp_path / "a.nvs"
    source.write_bytes(epoch_file())
    verifier(monkeypatch, lambda head: failure)
    with pytest.raises(subprocess.CalledProcessError):
        novasaur.pack_file(source, packed)
    assert not packed.exists()


def test_generic_packet_that_does_not_restore(tmp_path, monkeypatch):
    source, packed = tmp_path / "a.parquet", tmp_path / "a.nvs"
    source.write_bytes(epoch_file())
    verifier(monkeypatch, lambda head: (1, "ValueError: mismatch\n"))
    with pytest.raises(api.NotRestored, match="mismatch"):
        novasaur.pack_file(source, packed, profile="generic")
    assert not packed.exists()


def test_command_line_falls_back(tmp_path):
    source, packed = tmp_path / "a.parquet", tmp_path / "a.nvs"
    source.write_bytes(odd_file("rate, missing readings"))
    command = [sys.executable, "-m", "novasaur.cli"]
    result = subprocess.run([*command, "pack", source, packed], capture_output=True, text=True, check=True)
    assert "Packed with the generic profile" in result.stderr and '"byte_exact": true' in result.stdout
    subprocess.run([*command, "verify", packed, "--original", source], capture_output=True, check=True)
