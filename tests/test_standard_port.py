"""The Rust parts of the default level against the NumPy code that defined its packets.

Each test feeds both the same made-up columns, with NaN, negative zero, missing values,
and empty and one-row cases, and asks for the same bytes and the same restored bits.
"""

import io

import numpy as np
import pytest
import dataclasses

from epoch_files import epoch_file, scan
from reference import scan_angles as ref_scan_angles
from reference import standard_positions as ref_positions

from novasaur.gaia import layout, scan_angles
from novasaur.gaia.standard import codec, positions


def same(a, b):
    """Same shape, type and bits, NaN payloads included."""
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape and a.dtype == b.dtype
    assert a.tobytes() == b.tobytes()


def odd_floats(rng, n, scale=1.0, dtype="f4"):
    """Values around ``scale`` with zeros of both signs, NaN and infinities among them."""
    x = (rng.normal(0, scale, n)).astype(dtype)
    special = np.array([0.0, -0.0, np.nan, np.inf, -np.inf, scale * 1e-30], dtype)
    pick = rng.random(n) < 0.08
    x[pick] = rng.choice(special, int(pick.sum()))
    return x


def sky(sizes, seed, gaps=0.0, ties=False):
    """Times, scan angles, positions and mask of made-up passages.

    ``gaps`` empties a share of the rows, and ``ties`` gives neighbours the same time.
    """
    t, ra, dec, m, angle = scan(sizes, seed)
    t, m, angle = t.reshape(-1, 10), m.reshape(-1, 10), angle.reshape(-1, 10)
    rng = np.random.default_rng(seed)
    if gaps:
        m[rng.random(len(m)) < gaps] = False
        angle[~m] = np.nan
    if ties and len(t) > 3:
        t[1::3] = t[0:-1:3][: len(t[1::3])]
    return t, angle, ra, dec, m


CASES = {
    "empty": ((0,), 0, 0.0, False),
    "one-row": ((1,), 1, 0.0, False),
    "no-angles": ((30,), 2, 1.0, False),
    "short": ((9, 3), 3, 0.2, False),
    "passes": ((1300, 7, 400), 4, 0.1, False),
    "ties": ((700,), 5, 0.05, True),
}


@pytest.fixture(params=list(CASES), ids=list(CASES))
def frame(request):
    sizes, seed, gaps, ties = CASES[request.param]
    t, angle, ra, dec, m = sky(sizes, seed, gaps, ties)
    return t, angle, ra, dec, m, np.random.default_rng(seed + 100)


# Scan angles ------------------------------------------------------------------


def test_field_angle(frame):
    t, angle, ra, dec, m, rng = frame
    valid = int(m.any(1).sum())
    zeta = odd_floats(rng, valid, 0.3)
    packed = scan_angles.pack_zeta(t, angle, ra, dec, m, zeta)
    assert packed == ref_scan_angles.pack_zeta(t, angle, ra, dec, m, zeta)
    restored = scan_angles.unpack_zeta(io.BytesIO(packed), t, angle, ra, dec, m)
    same(restored, ref_scan_angles.unpack_zeta(io.BytesIO(packed), t, angle, ra, dec, m))
    same(restored, zeta)


def test_observer(frame):
    t, angle, ra, dec, m, rng = frame
    valid = int(m.any(1).sum())
    values = np.stack([odd_floats(rng, valid, 4e11), odd_floats(rng, valid), odd_floats(rng, valid)], axis=1)
    error = scan_angles.observer_residuals(t, angle, ra, dec, m, values)
    same(error, ref_scan_angles.observer_residuals(t, angle, ra, dec, m, values))
    same(scan_angles.restore_observer(t, angle, ra, dec, m, error), values)
    restored = scan_angles.restore_observer(t, angle, ra, dec, m, error)
    same(restored, ref_scan_angles.restore_observer(t, angle, ra, dec, m, error))
    packed = scan_angles.pack_observer(t, angle, ra, dec, m, values)
    assert packed == ref_scan_angles.pack_observer(t, angle, ra, dec, m, values)
    for got, want in zip(
        scan_angles.unpack_observer(io.BytesIO(packed), t, angle, ra, dec, m),
        ref_scan_angles.unpack_observer(io.BytesIO(packed), t, angle, ra, dec, m),
    ):
        same(got, want)


def test_damaged_scan_angle_streams_raise():
    t, angle, ra, dec, m = sky((300,), 7)
    zeta = np.random.default_rng(0).normal(0, 0.3, int(m.any(1).sum())).astype("f4")
    packed = scan_angles.pack_zeta(t, angle, ra, dec, m, zeta)
    for cut in (3, len(packed) // 2, len(packed) - 1):
        with pytest.raises(ValueError):
            scan_angles.unpack_zeta(io.BytesIO(packed[:cut]), t, angle, ra, dec, m)
    with pytest.raises(ValueError):
        scan_angles.restore_observer(t, angle, ra, dec, m, np.zeros((3, 3), "i4"))


# Positions --------------------------------------------------------------------


def epoch_columns(sizes, row_group_size, **options):
    """Columns of a made-up file as the encoder loads them, and its row groups."""
    file = layout.load(epoch_file(sizes, row_group_size=row_group_size, **options), codec.CATALOGUE)
    valid = np.isfinite(file.columns[8]).any(1)
    return file, valid, codec.group_slices(file.lengths, valid)


def group_rows(file, valid, rows, short):
    """``positions.Rows`` of one row group, as ``standard.codec.encode`` builds them."""
    a = file.columns
    source, ra, dec, g_mag, g_class, colour = (file.catalogue[i] for i, _ in codec.CATALOGUE)
    part = {i: a[i][short if i in layout.VALID_ONLY else rows] for i in (2, 6, 7, 8, 9, 10, 11, 32, 34, 36)}
    return codec.position_rows(
        part, valid[rows], source=source[rows], ra=ra[rows], dec=dec[rows], g_mag=g_mag[rows],
        g_class=g_class[rows], colour=colour[rows],
    )


def odd_rows(rows, rng):
    """The same rows with missing colours and magnitudes, bright stars and a lone transit."""
    n = len(rows.t)
    colour, g_mag, g_class = rows.colour.copy(), rows.g_mag.copy(), rows.g_class.copy()
    colour[rng.random(n) < 0.1] = np.nan
    g_mag[rng.random(n) < 0.1] = np.nan
    g_class[rng.random(n) < 0.3] = 1
    source = rows.source.copy()
    source[n // 2:] += 1
    return dataclasses.replace(rows, colour=colour, g_mag=g_mag, g_class=g_class, source=source)


def odd_offsets(a, v, rng):
    """Offsets with zeros of both signs and NaN words that are not the usual NaN."""
    a = a.copy()
    a[v & (rng.random(a.shape) < 0.02)] = -0.0
    a[v & (rng.random(a.shape) < 0.02)] = 0.0
    words = a.view("u8")
    absent = ~v & (rng.random(a.shape) < 0.3)
    words[absent] = 0x7FF8_0000_0000_0000 | rng.integers(1, 1 << 40, int(absent.sum()), dtype="u8")
    return a


POSITION_CASES = {
    "groups": ((600,), 31, False),
    "one-row-groups": ((40,), 1, False),
    "odd-values": ((900,), 300, True),
    "few-angles": ((25, 4, 9), 7, True),
}


@pytest.mark.parametrize("case", list(POSITION_CASES))
def test_positions(case):
    sizes, size, odd = POSITION_CASES[case]
    file, valid, parts = epoch_columns(sizes, size)
    rng = np.random.default_rng(len(case))
    for rows, short in parts:
        inputs = group_rows(file, valid, rows, short)
        al, ac = file.columns[16][rows], file.columns[18][rows]
        if odd:
            inputs = odd_rows(inputs, rng)
            v = np.isfinite(inputs.angle)
            al, ac = odd_offsets(al, v, rng), odd_offsets(ac, v, rng)
        packed = positions.StandardPositions(inputs).pack(al, ac)
        assert packed == ref_positions.StandardPositions(inputs).pack(al, ac)
        got = positions.StandardPositions(inputs).unpack(packed)
        want = ref_positions.StandardPositions(inputs).unpack(packed)
        for g, w, original in zip(got, want, (al, ac)):
            same(g, w)
            same(g, original)


def test_damaged_positions_raise():
    file, valid, parts = epoch_columns((300,), 300)
    rows, short = parts[0]
    inputs = group_rows(file, valid, rows, short)
    packed = positions.StandardPositions(inputs).pack(file.columns[16][rows], file.columns[18][rows])
    codec_ = positions.StandardPositions(inputs)
    for damaged in (packed[:2], packed[:len(packed) // 2], packed[:-1], packed + b"\0", b"\x08" + packed[1:]):
        with pytest.raises(ValueError):
            codec_.unpack(damaged)


def test_flipped_position_bytes_never_crash():
    """Any byte of a packet may be damaged: the decoder either restores something or raises ValueError."""
    file, valid, parts = epoch_columns((200,), 200)
    rows, short = parts[0]
    inputs = group_rows(file, valid, rows, short)
    packed = bytearray(positions.StandardPositions(inputs).pack(file.columns[16][rows], file.columns[18][rows]))
    rng = np.random.default_rng(9)
    for _ in range(300):
        damaged = packed.copy()
        for at in rng.integers(0, len(damaged), int(rng.integers(1, 4))):
            damaged[at] ^= int(rng.integers(1, 256))
        try:
            positions.StandardPositions(inputs).unpack(bytes(damaged))
        except ValueError:
            pass


# Times ------------------------------------------------------------------------

from reference import standard_times as ref_times  # noqa: E402

from novasaur.gaia.focal_plane import sky_fields  # noqa: E402
from novasaur.gaia.standard import times as standard_times  # noqa: E402


def time_inputs(sizes, seed, lost=0.05):
    """Times, gates, fields, rows, positions and image errors of made-up transits."""
    rng = np.random.default_rng(seed)
    t, ra, dec, m, angle = scan(sizes, seed)
    t = t.reshape(-1, 10) + rng.integers(-3000, 3000, (len(ra), 10))
    n = len(ra)
    gates = rng.choice([0, 0, 0, 4, 7, 8, 9, 10, 11, 12], (n, 10)).astype("i4")
    gates[:, 0] = 0
    transit_id = rng.integers(0, 8, n) << 12
    f, row = sky_fields(transit_id, t)
    error = rng.uniform(0.02, 0.5, (n, 10)).astype("f4")
    error[rng.random((n, 10)) < lost] = np.nan
    error[rng.random((n, 10)) < 0.01] = -0.0
    error[rng.random((n, 10)) < 0.01] = np.inf
    return t, gates, f, row, ra, dec, error


TIME_CASES = {"one-row": ((1,), 1), "short": ((7,), 2), "passes": ((900, 300), 3), "many-lost": ((400,), 4)}


@pytest.mark.parametrize("case", list(TIME_CASES))
def test_times(case):
    sizes, seed = TIME_CASES[case]
    t, *columns = time_inputs(sizes, seed, 0.4 if case == "many-lost" else 0.05)
    packed = standard_times.pack_standard_times(t, *columns)
    assert packed == ref_times.pack_standard_times(t, *columns)
    r = io.BytesIO(packed + b"tail")
    got = standard_times.unpack_standard_times(r, *columns)
    assert r.read() == b"tail"
    want = ref_times.unpack_standard_times(io.BytesIO(packed), *columns)
    same(got, want)
    same(got, t)


def test_damaged_times_raise():
    t, *columns = time_inputs((300,), 5)
    packed = standard_times.pack_standard_times(t, *columns)
    for cut in (3, len(packed) // 3, len(packed) - 1):
        with pytest.raises(ValueError):
            standard_times.unpack_standard_times(io.BytesIO(packed[:cut]), *columns)
    rng = np.random.default_rng(1)
    for _ in range(200):
        damaged = bytearray(packed)
        damaged[int(rng.integers(len(damaged)))] ^= int(rng.integers(1, 256))
        try:
            standard_times.unpack_standard_times(io.BytesIO(bytes(damaged)), *columns)
        except ValueError:
            pass


# Colours ----------------------------------------------------------------------

from reference import standard_colours as ref_colours  # noqa: E402

from novasaur.gaia.decoder import valid_rows  # noqa: E402
from novasaur.gaia.standard import colours  # noqa: E402


@pytest.mark.parametrize("n", [0, 1, 39, 40, 41, 81, 4001])
def test_colour_blocks(n):
    rng = np.random.default_rng(n)
    x = np.rint(rng.standard_cauchy(n) * 40).clip(-(2.0**31), 2.0**31 - 1).astype("i4")
    x[: n // 3] = np.cumsum(rng.integers(-3, 4, n // 3)).astype("i4")
    if n:
        x[-1] = np.iinfo("i4").min
        x[0] = np.iinfo("i4").max
    packed = colours._pack_blocks(x)
    assert packed == ref_colours._pack_blocks(x)
    r = io.BytesIO(packed + b"tail")
    same(colours._unpack_blocks(r), x)
    assert r.read() == b"tail"
    same(colours._unpack_blocks(io.BytesIO(packed)), ref_colours._unpack_blocks(io.BytesIO(packed)))


def colour_columns(sizes, seed):
    file, valid, _ = epoch_columns(sizes, 10**6)
    a = file.columns
    rng = np.random.default_rng(seed)
    m = np.isfinite(a[8])
    error_al, error_ac = a[28].copy(), a[29].copy()
    error_al[rng.random(error_al.shape) < 0.1] = np.nan
    error_ac[rng.random(error_ac.shape) < 0.1] = np.nan
    g_class = file.catalogue[31].copy()
    g_class[rng.random(len(g_class)) < 0.3] = 1
    columns = m, a[32], a[2], a[6], valid_rows(a[9], valid), a[34], a[36], g_class
    first, second = a[12].copy(), a[13].copy()
    for factor, error in ((first, error_al), (second, error_ac)):
        words = factor.view("u4")
        odd = rng.random(factor.shape) < 0.03
        factor[odd & np.isfinite(error)] = np.nan
        factor[(rng.random(factor.shape) < 0.03) & np.isfinite(error)] = -0.0
        absent = ~np.isfinite(error)
        count = int(absent.sum())
        words[absent] = np.where(rng.random(count) < 0.5, 0x7FC00000, rng.integers(0, 2**32, count))
    return first, second, error_al, error_ac, columns


@pytest.mark.parametrize("sizes", [(1,), (30,), (1200, 40)], ids=["one-row", "short", "long"])
def test_colours(sizes):
    first, second, error_al, error_ac, columns = colour_columns(sizes, len(sizes))
    stream, shift = colours.pack_colours(first, error_al, *columns)
    want, want_shift = ref_colours.pack_colours(first, error_al, *columns)
    assert stream == want
    same(shift, want_shift)
    across, _ = colours.pack_colours(second, error_ac, *columns, shift=shift)
    assert across == ref_colours.pack_colours(second, error_ac, *columns, shift=shift)[0]
    got, got_shift = colours.unpack_colours(stream, error_al, *columns)
    same(got, first)
    same(got_shift, shift)
    same(got, ref_colours.unpack_colours(stream, error_al, *columns)[0])
    got, _ = colours.unpack_colours(across, error_ac, *columns, shift=shift)
    same(got, second)
    for damaged in (stream[:-1], stream + b"\0", across[: len(across) // 2]):
        with pytest.raises(ValueError):
            colours.unpack_colours(damaged, error_al, *columns)


# Errors -----------------------------------------------------------------------

from reference import standard_errors as ref_errors  # noqa: E402

from novasaur.gaia.focal_plane import UNFITTED  # noqa: E402
from novasaur.gaia.standard import errors  # noqa: E402


def error_columns(sizes, seed):
    file, valid, _ = epoch_columns(sizes, 10**6)
    a, cat = file.columns, file.catalogue
    rng = np.random.default_rng(seed)
    n = len(a[2])
    m = np.isfinite(a[8])
    error_al, error_ac = a[28].copy(), a[29].copy()
    error_al[rng.random((n, 10)) < 0.08] = np.nan
    error_al[rng.random(n) < 0.05, 0] = UNFITTED.view("f4")
    error_al[rng.random((n, 10)) < 0.01] = -0.0
    error_al[rng.random((n, 10)) < 0.01] = np.inf
    g_mag, colour, g_class = cat[30].copy(), cat[14].copy(), cat[31].copy()
    g_mag[rng.random(n) < 0.05] = np.nan
    bright = rng.random(n) < 0.1
    g_mag[bright] = rng.uniform(5, 13, int(bright.sum()))
    colour[rng.random(n) < 0.05] = np.nan
    g_class[rng.random(n) < 0.3] = rng.integers(0, 2)
    rate, fraction, zeta = a[34].copy(), a[35].copy(), valid_rows(a[9], valid)
    rate[rng.random(n) < 0.05] = np.nan
    fraction[rng.random((n, 10)) < 0.02] = np.nan
    kind = ref_errors.expected_kind(error_al, g_class)
    error_ac[kind == ref_errors.NAN32] = np.nan
    error_ac[kind == UNFITTED] = UNFITTED.view("f4")
    odd = rng.random((n, 10)) < 0.02
    error_ac[odd] = rng.choice(np.array([0.3, -0.0, np.inf, np.nan], "f4"), int(odd.sum()))
    f, row = sky_fields(a[2], a[6])
    group = f.astype("i4") * 8 + row
    inputs = errors.ErrorInputs(error_al, a[6], a[8], zeta, a[32], a[36], rate, fraction, a[2], g_mag, g_class, colour)
    reference = ref_errors.ErrorInputs(*(getattr(inputs, k) for k in errors.ErrorInputs.__dataclass_fields__))
    return error_al, error_ac, (m, a[32], group, g_mag, colour), inputs, reference


@pytest.mark.parametrize("sizes", [(1,), (25,), (2000, 300)], ids=["one-row", "short", "long"])
def test_errors(sizes):
    error_al, error_ac, along, inputs, reference = error_columns(sizes, len(sizes))
    packed = errors.pack_error_al(error_al, *along)
    assert packed == ref_errors.pack_error_al(error_al, *along)
    same(errors.unpack_error_al(packed, *along), error_al)
    same(errors.unpack_error_al(packed, *along), ref_errors.unpack_error_al(packed, *along))
    for damaged in (packed[:-1], packed + b"\0", packed[: len(packed) // 2]):
        with pytest.raises(ValueError):
            errors.unpack_error_al(damaged, *along)
    packed = errors.pack_error_ac(error_ac, inputs)
    assert packed == ref_errors.pack_error_ac(error_ac, reference)
    same(errors.unpack_error_ac(packed, inputs), error_ac)
    same(errors.unpack_error_ac(packed, inputs), ref_errors.unpack_error_ac(packed, reference))
    for damaged in (packed[:-1], packed + b"\0", b"\x03" + packed[1:]):
        with pytest.raises(ValueError):
            errors.unpack_error_ac(damaged, inputs)


# Centroid errors --------------------------------------------------------------

from reference import centroid_error as ref_centroid  # noqa: E402

from novasaur.gaia import centroid_error  # noqa: E402


def centroid_columns(sizes, seed):
    file, valid, _ = epoch_columns(sizes, 10**6)
    a, cat = file.columns, file.catalogue
    rng = np.random.default_rng(seed)
    n = len(a[2])
    m = np.isfinite(a[8])
    error, error_al = a[19].copy(), a[28].copy()
    error_al[rng.random((n, 10)) < 0.05] = np.nan
    error[rng.random((n, 10)) < 0.02] = -0.0
    absent = ~m & (rng.random((n, 10)) < 0.5)
    error.view("u4")[absent] = rng.integers(0, 2**32, int(absent.sum()), dtype="u4")
    error[~m & ~absent] = np.nan
    g_mag = cat[30].copy()
    g_mag[rng.random(n) < 0.05] = np.nan
    g_mag[rng.random(n) < 0.05] = rng.choice(np.array([3.0, 25.0, np.inf], "f4"))
    gates = a[32].copy()
    gates[rng.random((n, 10)) < 0.2] = rng.integers(0, 20)
    rate = a[34].copy()
    rate[rng.random(n) < 0.05] = np.nan
    return error, (error_al, m, gates, a[2], a[6], valid_rows(a[9], valid), g_mag, rate)


@pytest.mark.parametrize("sizes", [(1,), (40,), (3000, 200)], ids=["one-row", "short", "long"])
def test_centroid_errors(sizes):
    error, columns = centroid_columns(sizes, len(sizes))
    packed = centroid_error.pack_centroid_error(error, *columns)
    assert packed == ref_centroid.pack_centroid_error(error, *columns)
    same(centroid_error.unpack_centroid_error(packed, *columns), error)
    same(centroid_error.unpack_centroid_error(packed, *columns), ref_centroid.unpack_centroid_error(packed, *columns))
    for damaged in (packed[:-1], packed + b"\0", packed[: len(packed) // 2]):
        with pytest.raises(ValueError):
            centroid_error.unpack_centroid_error(damaged, *columns)


# Windows ----------------------------------------------------------------------

from reference import windows as ref_windows  # noqa: E402

from novasaur.gaia import windows  # noqa: E402


@pytest.mark.parametrize("n", [0, 1, 2, 129, 3000])
def test_rate(n):
    rng = np.random.default_rng(n)
    t = np.sort(rng.integers(0, 10**12, n)) + START
    t[1::7] = t[0:-1:7][: len(t[1::7])]
    row = rng.integers(0, 8, n).astype("i4")
    rate = (np.cumsum(rng.normal(0, 0.01, n)) + 0.2).astype("f4")
    rate[rng.random(n) < 0.05] = np.nan
    rate[rng.random(n) < 0.02] = -0.0
    rate[rng.random(n) < 0.01] = np.inf
    for mode in range(5):
        # Every mode, not only the shortest: the decoder repeats the predictions of the encoder.
        forced = bytes([mode]) + ref_windows.pack_rate_stream(t, rate, row, mode)
        same(windows.unpack_rate(io.BytesIO(forced), t, row), rate)
    packed = windows.pack_rate(t, rate, row)
    assert packed == ref_windows.pack_rate(t, rate, row)
    r = io.BytesIO(packed + b"tail")
    same(windows.unpack_rate(r, t, row), rate)
    assert r.read() == b"tail"
    same(windows.unpack_rate(io.BytesIO(packed), t, row), ref_windows.unpack_rate(io.BytesIO(packed), t, row))


START = 4 * 10**17


@pytest.mark.parametrize("sizes", [(1,), (12,), (700, 90)], ids=["one-row", "short", "long"])
def test_windows_and_transit_ids(sizes):
    file, valid, _ = epoch_columns(sizes, 10**6)
    a = file.columns
    rng = np.random.default_rng(len(sizes))
    m = np.isfinite(a[8])
    f, row = sky_fields(a[2], a[6])
    n = len(row)
    mu = np.rint(rng.normal(900, 40, (n, 10))).astype("f4")
    mu[:, 1] = ((a[2] & 4095) + 1) // 2 * 2 + rng.integers(-2, 3, n)
    zeta, rate = a[9].copy(), a[34].copy()
    zeta[rng.random(len(zeta)) < 0.05] = np.nan
    rate[rng.random(n) < 0.05] = np.nan
    transit_id = a[2].copy()
    columns = (a[6], f, row, zeta, rate, m)
    packed = windows.pack_windows(mu, *columns, transit_id)
    assert packed == ref_windows.pack_windows(mu, *columns, transit_id)
    r = io.BytesIO(packed + b"tail")
    got, low = windows.unpack_windows(r, *columns)
    assert r.read() == b"tail"
    same(got, mu)
    want, want_low = ref_windows.unpack_windows(io.BytesIO(packed), *columns)
    same(got, want)
    same(low, want_low)
    packed = windows.pack_transit_ids(transit_id, a[6], f, row)
    assert packed == ref_windows.pack_transit_ids(transit_id, a[6], f, row)
    r = io.BytesIO(packed + b"tail")
    same(windows.unpack_transit_ids(r, a[6], f, row, low), transit_id)
    assert r.read() == b"tail"
    with pytest.raises(ValueError):
        windows.unpack_transit_ids(io.BytesIO(packed[:-1]), a[6], f, row, low)
    with pytest.raises(ValueError):
        windows.pack_windows(mu + 0.5, *columns, transit_id)


# Charge injection -------------------------------------------------------------

from reference import pixel_clock as ref_pixel_clock  # noqa: E402

from novasaur.gaia import pixel_clock  # noqa: E402


@pytest.mark.parametrize("sizes", [(1,), (30,), (2500, 100)], ids=["one-row", "short", "long"])
def test_injection(sizes):
    file, _, _ = epoch_columns(sizes, 10**6)
    a = file.columns
    rng = np.random.default_rng(len(sizes))
    n = len(a[2])
    t, s = a[6], a[35]
    gates = rng.choice(np.array([0, 0, 4, 7, 9, 12], "i4"), (n, 10))
    error_al = a[28].copy()
    error_al[rng.random((n, 10)) < 0.1] = np.nan
    # Distances that follow the clock, with absent and odd values.
    phase = ref_pixel_clock._Injection(t, s, gates, a[2])
    distance = ((phase.pixels + rng.integers(0, 3, (n, 1))) % 2000 + phase.fraction).astype("f4")
    distance.view("i4")[:] += rng.integers(-2, 3, (n, 10)).astype("i4")
    distance[~np.isfinite(error_al)] = np.nan
    distance[:, 0] = np.nan
    odd = rng.random((n, 10)) < 0.02
    distance[odd] = rng.choice(np.array([np.nan, 5.0, -0.0], "f4"), int(odd.sum()))
    packed = pixel_clock.pack_injection(t, s, gates, a[2], distance, error_al)
    assert packed == ref_pixel_clock.pack_injection(t, s, gates, a[2], distance, error_al)
    r = io.BytesIO(packed + b"tail")
    got = pixel_clock.unpack_injection(r, t, s, gates, a[2], error_al)
    assert r.read() == b"tail"
    same(got, distance)
    same(got, ref_pixel_clock.unpack_injection(io.BytesIO(packed), t, s, gates, a[2], error_al))
    with pytest.raises(ValueError):
        pixel_clock.unpack_injection(io.BytesIO(packed[:-1]), t, s, gates, a[2], error_al)
