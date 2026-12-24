"""Epoch astrometry files with made-up values. The tests need no Gaia data."""

import io

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from novasaur.gaia import pages
from novasaur.gaia.streams import blob

WRITERS = {"v": "parquet-mr version 1.17.0 (build test)", "n": "parquet-mr version 1.14.0 (build test)"}


def _varint(r):
    n = shift = 0
    while True:
        b = r.read(1)[0]
        n |= (b & 127) << shift
        if b < 128:
            return n
        shift += 7


def _put_varint(n):
    out = bytearray()
    while n > 127:
        out.append(n & 127 | 128)
        n >>= 7
    return bytes(out) + bytes([n])


def _read(r, kind):
    """Read one value of the Thrift compact protocol. Structs become {field: [type, value]}."""
    if kind in (1, 2):
        return kind == 1
    if kind == 3:
        return r.read(1)
    if kind in (4, 5, 6):
        n = _varint(r)
        return n >> 1 ^ -(n & 1)
    if kind == 7:
        return r.read(8)
    if kind == 8:
        return r.read(_varint(r))
    if kind == 9:
        head = r.read(1)[0]
        size = head >> 4 if head >> 4 < 15 else _varint(r)
        return [head & 15, [_read(r, head & 15) for _ in range(size)]]
    assert kind == 12, kind
    fields, last = {}, 0
    while head := r.read(1)[0]:
        last = last + (head >> 4) if head >> 4 else _read(r, 4)
        fields[last] = [head & 15, _read(r, head & 15)]
    return fields


def _write(kind, value):
    if kind in (3, 7):
        return value
    if kind in (4, 5, 6):
        return _put_varint(value << 1 if value >= 0 else -value * 2 - 1)
    if kind == 8:
        return _put_varint(len(value)) + value
    if kind == 9:
        of, items = value
        head = bytes([len(items) << 4 | of]) if len(items) < 15 else bytes([240 | of]) + _put_varint(len(items))
        return head + b"".join(_write(of, v) for v in items)
    assert kind == 12, kind
    out, last = b"", 0
    for field, (of, v) in value.items():
        if of in (1, 2):
            of = 1 if v else 2
        assert 0 < field - last < 16
        out += bytes([field - last << 4 | of]) + (b"" if of in (1, 2) else _write(of, v))
        last = field
    return out + b"\0"


def _frame(page, no_split):
    """One page as the frame of ESA's writer. The restored file needs exactly these."""
    return pages.repack_frames(blob(b"") + b"Z" + blob(page) + blob(b"") + b"E", [], no_split, 1)


def _without_width(page, streams):
    """An index page of zeros as parquet-mr writes it, with 0 bits per index instead of 1."""
    p = 0
    for _ in range(streams):
        p += 4 + int.from_bytes(page[p:p + 4], "little")
    assert page[p] == 1
    out, r = bytearray(page[:p] + b"\0"), io.BytesIO(page[p + 1:])
    while r.tell() < len(page) - p - 1:
        head = _varint(r)
        assert not any(r.read(head >> 1 if head & 1 else 1))
        out += _put_varint(head)
    return bytes(out)


def esa_file(table, writer="v", zero_width=False, **options):
    """Bytes of ``table`` with the page frames and the writer name of ESA's files.

    Files that PyArrow writes have other frames, which Novasaur does not reproduce.
    ``zero_width`` writes the index pages of a dictionary with one value as parquet-mr does.
    """
    buf = io.BytesIO()
    # PyArrow 27 changed its default to version 2.
    pq.write_table(table, buf, compression="zstd", **{"data_page_version": "1.0", **options})
    data = buf.getvalue()
    size = int.from_bytes(data[-8:-4], "little")
    meta = _read(io.BytesIO(data[-8 - size:-8]), 12)
    meta[6][1] = WRITERS[writer].encode()
    out = bytearray(b"PAR1")
    for group in meta[4][1][1]:
        start = len(out)
        for chunk in group[1][1][1]:
            info = chunk[3][1]
            first = info[11][1] if 11 in info else info[9][1]
            r = io.BytesIO(data[first:first + info[7][1]])
            begin, dictionary, data_page = len(out), None, None
            streams, entries = 2 if len(info[3][1][1]) > 1 else 1, 0
            while r.tell() < info[7][1]:
                page = _read(r, 12)
                raw = pa.decompress(r.read(page[3][1]), decompressed_size=page[2][1], codec="zstd").to_pybytes()
                if page[1][1] == 2:
                    entries = page[7][1][1][1]
                elif zero_width and entries == 1 and page[5][1][2][1] in (2, 8):
                    raw = _without_width(raw, streams)
                    page[2][1] = len(raw)
                frame = _frame(raw, writer == "n")
                page[3][1] = len(frame)
                if page[1][1] == 2:
                    dictionary = len(out)
                elif data_page is None:
                    data_page = len(out)
                out += _write(12, page) + frame
            info[7][1], info[9][1] = len(out) - begin, data_page
            if dictionary is not None:
                info[11][1] = dictionary
        if 5 in group:
            group[5][1] = start
        if 6 in group:
            group[6][1] = len(out) - start
    foot = _write(12, meta)
    return bytes(out + foot + len(foot).to_bytes(4, "little") + b"PAR1")

SECOND = 10**9
START = 4 * 10**17
TURN = 2 * np.pi / 21600.0  # radians per second


def scan(sizes, seed=0, lift=None):
    """Transits of one star field: ``sizes`` lists the valid samples of every passage.

    The spin axis stays in place and the stars lie on its great circle, as in the
    field of view. ``lift`` moves the stars of a passage off the circle, in radians.
    Returns times, right ascensions, declinations, the mask of the samples and the angles.
    """
    rng = np.random.default_rng(seed)
    t, ra, dec, ang, m = [], [], [], [], []
    for k, size in enumerate(sizes):
        pole = np.deg2rad(rng.uniform(20, 70)), np.deg2rad(rng.uniform(0, 360))
        z = np.array([np.cos(pole[0]) * np.cos(pole[1]), np.cos(pole[0]) * np.sin(pole[1]), np.sin(pole[0])])
        e = np.cross(z, [0.0, 0.0, 1.0])
        e /= np.linalg.norm(e)
        f = np.cross(z, e)
        begin = START + k * 21600 * SECOND + int(rng.integers(SECOND))
        left = size
        for j in range(-(-size // 10)):
            when = begin + 7 * SECOND * j + np.arange(10) * 4_860_000_000
            phase = TURN * (when[5] - begin) * 1e-9
            up = (lift or {}).get(k, 0.0)
            s = np.cos(up) * (np.cos(phase) * e + np.sin(phase) * f) + np.sin(up) * z
            a = np.arctan2(s[1], s[0])
            d = np.arcsin(s[2])
            p = np.array([-np.sin(a), np.cos(a), 0.0])
            q = np.array([-np.sin(d) * np.cos(a), -np.sin(d) * np.sin(a), np.cos(d)])
            w = np.cross(z, s)
            y = np.full(10, np.rad2deg(np.arctan2(w @ p, w @ q)))
            ok = np.zeros(10, "?")
            ok[rng.permutation(10)[: min(left, 10)]] = True
            left -= int(ok.sum())
            t.append(when)
            ra.append(np.rad2deg(a) % 360)
            dec.append(np.rad2deg(d))
            ang.append(np.where(ok, y, np.nan))
            m.append(ok)
    return np.array(t, "i8"), np.array(ra), np.array(dec), np.array(m), np.array(ang)


def _lists(x, kind, mask=None):
    element = pa.field("element", kind, kind in (pa.int64(), pa.int32(), pa.bool_()))
    values = pa.array(np.ascontiguousarray(x).ravel(), kind, mask=None if mask is None else mask.ravel())
    offsets = pa.array(np.arange(len(x) + 1) * 10, pa.int32())
    return pa.ListArray.from_arrays(offsets, values, pa.list_(element))


def epoch_table(sizes=(600,), *, angles=True, holes=0.0, no_colour=0, no_magnitude=(), no_clock=()):
    """A table with the layout of the epoch astrometry files and made-up values.

    ``sizes`` are the samples of every passage. ``angles=False`` leaves out all scan
    angles. ``holes`` is the share of missing times and gates, ``no_colour`` the number
    of rows without a colour, and ``no_magnitude`` lists the rows with a NaN magnitude.
    ``no_clock`` lists the rows whose first time is zero, with a NaN pixel fraction. ESA has
    such a file, and the Gaia codecs cannot store it.
    """
    rng = np.random.default_rng(3)
    t, ra, dec, m, ang = scan(sizes)
    n = len(t)
    m &= angles
    ang = np.where(m, ang, np.nan)
    lost = rng.random((n, 10)) < holes if holes else None

    def row(lo, hi, valid=False):
        return pa.array(rng.uniform(lo, hi, n).astype("f4"), mask=~m.any(1) if valid else None)

    def noise(lo, hi, kind=pa.float32()):
        return _lists(rng.uniform(lo, hi, (n, 10)).astype("f4" if kind == pa.float32() else "f8"), kind)

    flags = pa.array(np.zeros(n, "i4"))
    colour = pa.array(rng.uniform(1.2, 1.8, n).astype("f4"), mask=np.arange(n) < no_colour)
    magnitude = rng.uniform(12, 19, n).astype("f4")
    magnitude[list(no_magnitude)] = np.nan
    zeta = rng.uniform(-0.28, 0.28, n)
    # The transit number holds the time, field of view, detector row and window position.
    view = t[:, 1] - t[:, 0] < 8 * SECOND
    detector = np.rint(4.0 + (view - 0.5) * 1.23 - zeta / 0.099).astype("i8") + 8 * view
    high = (t[:, 1] * 0.639999991 - 77239861200000000.0).astype("i8") >> 17
    transit = (high << 17) + (detector << 12) + 899 + rng.integers(0, 2, n)
    t = t.copy()
    fraction = rng.integers(0, 4096, (n, 10)).astype("f4") / 4096
    t[list(no_clock), 0], fraction[list(no_clock), 0] = 0, np.nan
    return pa.table({
        "solution_id": np.full(n, 7), "source_id": np.arange(n) * 4 // n + (1 << 45),
        "transit_id": transit, "ra0": ra, "dec0": dec, "agis_source_excess_noise": row(0, 1),
        "obs_time_tcb": _lists(t, pa.int64(), lost), "obs_time_bary_corr": row(-4e11, 4e11, True),
        "scan_pos_angle": _lists(ang, pa.float64()), "zeta": pa.array(zeta.astype("f4"), mask=~m.any(1)),
        "parallax_factor_al": row(-1, 1, True), "parallax_factor_ac": row(-1, 1, True),
        "colour_factor_al": noise(-1, 1), "colour_factor_ac": noise(-1, 1),
        "nu_eff_used_in_astrometry": colour, "nu_eff_error": row(0, 1),
        "centroid_pos_al": noise(-1, 1, pa.float64()), "centroid_pos_ac": noise(-1, 1, pa.float64()),
        "calculated_pos_ac": noise(-5, 5, pa.float64()), "centroid_pos_error_al": noise(0.05, 0.2),
        "centroid_pos_error_ac": noise(0.05, 0.2), "used_by_agis_al": _lists(m, pa.bool_()),
        "used_by_agis_ac": _lists(m, pa.bool_()), "transit_acq_flags": flags, "transit_proc_flags": flags,
        "ccd_proc_flags": _lists(np.zeros((n, 10), "i4"), pa.int32()), "multipeak": np.zeros(n, "?"),
        "blended": np.zeros(n, "?"), "ipd_error_al": noise(0.05, 0.2), "ipd_error_ac": noise(0.1, 0.4),
        "g_mag": magnitude, "g_class": pa.array(np.full(n, 2, "i4")),
        "gates": _lists(np.zeros((n, 10), "i4"), pa.int32(), lost), "source_dist_to_last_ci": noise(0, 2000),
        "ac_rate": row(-1, 1),
        "sub_pixel_coord": _lists(fraction, pa.float32()),
        "mu": _lists(np.full((n, 10), 900.0, "f4"), pa.float32()),
    })


def epoch_file(sizes=(600,), writer="v", row_group_size=31, **options):
    """``epoch_table`` as ESA would write it, in small row groups and without dictionaries."""
    table = epoch_table(sizes, **options)
    return esa_file(table, writer, row_group_size=row_group_size, use_dictionary=False)
