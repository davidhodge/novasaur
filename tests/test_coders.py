"""Streams, pages, column coders and the task scheduler of the Gaia codecs."""

import io
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from novasaur import _novasaur_rs as rs
from novasaur.gaia import pages, pixel_clock, scan_angles, streams
from novasaur.gaia.max import error_grid
from novasaur.gaia.standard import colours
from novasaur.gaia.streams import blob, u32
from novasaur.gaia.tasks import Graph, get_threads, set_threads, thread_pool, use_threads


def same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


# Number arrays --------------------------------------------------------------


@pytest.mark.parametrize("dtype", ["i4", "u4", "i8", "f4", "f8"])
@pytest.mark.parametrize("n", [0, 1, 4096])
def test_number_arrays(dtype, n):
    rng = np.random.default_rng(314)
    x = rng.normal(0, 1000, n).astype(dtype) if dtype != "u4" else rng.integers(0, 1000, n, "u4")
    for pack in (streams.pack_array, streams.pack_array_tight):
        r = io.BytesIO(pack(x))
        assert same(streams.unpack_array(r, dtype), x) and not r.read()
    r = io.BytesIO(streams.pack_smaller(x))
    assert same(streams.unpack_smaller(r, dtype), x) and not r.read()


def test_adaptive_coder():
    rng = np.random.default_rng(4)
    d = np.concatenate((rng.normal(0, 40, 5000).astype("i8"), [0, 1, -1, 1 << 40, -(1 << 59)]))
    context = rng.integers(0, 9, len(d))
    r = io.BytesIO(streams.pack_adaptive(d, 1280, context))
    assert np.array_equal(streams.unpack_adaptive(r, 1280, context), d)


@pytest.mark.parametrize("n", [1, 39, 40, 41, 4000, 60001])
def test_blocks(n):
    rng = np.random.default_rng(n)
    x = np.rint(rng.standard_cauchy(n) * 40).clip(-(2.0**31), 2.0**31 - 1).astype("i4")
    x[0] = np.iinfo("i4").min
    r = io.BytesIO(colours._pack_blocks(x))
    assert same(colours._unpack_blocks(r), x) and not r.read()


def test_zstandard():
    page = b"novasaur-synthetic-parquet-page-" * 4096 + bytes(range(256)) * 64
    frame = rs.zstd_compress(page, 5)
    assert rs.zstd_decompress(frame) == page
    assert rs.zstd_decompress_exact(frame, len(page)) == page
    with pytest.raises(ValueError):
        rs.zstd_decompress_exact(frame, len(page) - 1)


# The rounded image errors of the max level ----------------------------------


def test_error_lattice_and_network():
    rng = np.random.default_rng(3)
    for grid, scale in ((error_grid.AL, error_grid.AL_SCALE), (error_grid.AC, error_grid.AC_SCALE)):
        x = np.exp2(rng.uniform(-9, 3, 4000)).astype("f4")
        words = (x.astype("f8") * scale).astype("f4").view("u4").copy()
        assert np.array_equal(grid.from_ord(grid.to_ord(words)), words)
        o = np.unique(grid.to_ord(words))
        assert np.array_equal(grid.to_ord(grid.from_ord(o)), o)
        words[::97] += 1  # Words that the lattice cannot hold travel on the side.
        near, side = error_grid.snap(words, np.ones(len(words), "?"), grid)
        k, true = error_grid.read_escapes(io.BytesIO(side))
        back = near.copy()
        back[k] = true
        assert np.array_equal(back, words)
        # The network must accept every word that the lattice produces.
        z = np.log2(near.view("f4").astype("f8")) + rng.normal(0, 0.05, len(near))
        f = rng.normal(size=(len(near), 5)).astype("f4")
        g = rng.integers(0, 7, (len(near), 1)).astype("u4")
        c = rng.integers(0, 3, (len(near), 1)).astype("u2")

        def new(nets):
            return rs.ResidualNet(nets, 5, [3], [7], (0.003, 1e-6), (16, 8), grid.m)

        for nets in (1, 2):
            packed, late = new(nets).encode(near, z, f, g, c)
            # A new network starts from the same weights, so the stream need not hold any.
            assert new(nets).encode(near, z, f, g, c)[0] == packed
            word, seen = new(nets).decode(packed, z, f, g, c)
            assert np.array_equal(word, near) and np.array_equal(seen, late)
        # The same network codes integers around real-valued centres.
        v = near.astype("i8") - int(near[0])
        at = np.stack([v + rng.normal(0, 50, len(v)), np.full(len(v), 30.0), np.ones(len(v))], axis=1)
        packed = new(1).encode_int(v, at, f, g, c)
        assert np.array_equal(new(1).decode_int(packed, at, f, g, c), v)


# Columns --------------------------------------------------------------------


@pytest.mark.parametrize("n", (0, 1, 3, 40, 2000, 30000))
def test_scan_angles(n):
    rng = np.random.default_rng(n)
    t = np.sort(rng.integers(0, 10**16, n))[:, None] + np.arange(10) * 4_400_000_000
    ra, dec = rng.uniform(0, 360, n), rng.uniform(-80, 80, n)
    m = rng.random((n, 10)) < 0.9
    # Smooth angles, some repeated times and some values the model cannot predict.
    y = (t * 1e-13 * 57.0 + ra[:, None]) % 360.0
    y[rng.random(y.shape) < 0.01] = 0.0
    y[~m] = np.nan
    t[1::7] = t[::7][: len(t[1::7])]
    packets = []
    for threads in (1, 2):
        with use_threads(threads):
            packets.append(scan_angles.pack_angles(t, ra, dec, m, y))
            r = io.BytesIO(packets[-1])
            assert same(scan_angles.unpack_angles(r, t, ra, dec, m), y) and not r.read()
    assert packets[0] == packets[1]


@pytest.mark.parametrize("threads", (1, 2))
def test_pixel_fractions(threads):
    rng = np.random.default_rng(25)
    # Slots with one, few, repeated and more than 256 transits.
    slot = np.repeat(np.arange(307), 1 + np.arange(307) % 6)
    t0 = np.array([150, 170, 200, 280], "i8")[slot % 4] * 10**15 + (slot << 40)
    t0 += rng.integers(0, 3, len(slot)) * 982800
    rng.shuffle(t0)
    t = t0[:, None] + np.arange(10) * 4_860_000_000
    s = (rng.integers(0, 32768, t.shape) / 32768).astype("f4")
    s[::17, 0] = np.float32(1 / 262144)
    with use_threads(threads):
        r = io.BytesIO(pixel_clock.pack_fractions(t, s))
        assert same(pixel_clock.unpack_fractions(r, t), s) and not r.read()


@pytest.mark.parametrize("threads", (1, 2))
def test_colour_factors(threads):
    rng = np.random.default_rng(5)
    n = 5000
    t = (rng.integers(0, 40, n) * 10**13 + rng.integers(0, 10**12, n))[:, None] + np.arange(10) * 4_400_000_000
    m = rng.random((n, 10)) < 0.95
    error = np.where(m & (rng.random((n, 10)) < 0.95), 1.0, np.nan).astype("f4")
    zeta = rng.uniform(-0.3, 0.3, n).astype("f4")
    zeta[::9] = np.nan
    columns = (
        error, m, rng.integers(0, 3, (n, 10)), rng.integers(0, 16, n) << 12, t, zeta, rng.uniform(-1, 1, n),
        rng.uniform(0, 2000, (n, 10)), rng.integers(0, 4, n),
    )  # fmt: skip
    x = np.nan_to_num(zeta)[:, None].astype("f8") * 3600 / 0.1768
    al = (0.3 + x * 1e-3 + rng.normal(size=(n, 10)) * 1e-4).astype("f4")
    ac = (0.1 - x * 2e-3 + rng.normal(size=(n, 10)) * 1e-4).astype("f4")
    ac[np.isnan(error)] = np.nan
    with use_threads(threads):
        first, shift = colours.pack_colours(al, *columns)
        second, _ = colours.pack_colours(ac, *columns, shift=shift)
    with use_threads(3 - threads):  # Written with one number of threads, read with another.
        restored, again = colours.unpack_colours(first, *columns)
        assert same(restored, al) and same(again, shift)
        assert same(colours.unpack_colours(second, *columns, shift=shift)[0], ac)


# Pages ----------------------------------------------------------------------


@pytest.mark.parametrize("no_split", (False, True))
@pytest.mark.parametrize("threads", (1, 2))
def test_columns_become_pages_again(no_split, threads):
    """Dictionary indices, plain values and unpacked frames in one column, page by page."""
    rng = np.random.default_rng(4)
    values = rng.choice(rng.normal(size=300), 60000).astype("f4")
    buf = io.BytesIO()
    pq.write_table(
        pa.table({"x": pa.array(values)}), buf, compression="zstd", data_page_size=16384,
        dictionary_pagesize_limit=1 << 20, data_page_version="1.0",
    )  # fmt: skip
    data = buf.getvalue()
    chunk = pq.ParquetFile(pa.BufferReader(data)).metadata.row_group(0).column(0)
    first = chunk.dictionary_page_offset
    recipe = pages.split_column(data[first : first + chunk.total_compressed_size], chunk, values)
    restored = pages.join_column(recipe, values, no_split, threads)
    for _ in range(3):  # Recycled Zstandard memory must not change the frames.
        assert pages.join_column(recipe, values, no_split, 1) == restored

    def contents(part):
        at, found = 0, []
        for start, size, page in rs.unpack_frames(part, 1):
            found.append((part[at:start], page))
            at = start + size
        return found, part[at:]

    assert contents(restored) == contents(data[first : first + chunk.total_compressed_size])
    for bad in (recipe[:-1], recipe[:40], b""):
        with pytest.raises(ValueError):
            pages.join_column(bad, values, no_split, threads)


def test_frames_are_packed_again():
    rng = np.random.default_rng(6)
    numbers = [rng.normal(size=300).tobytes(), rng.bytes(5000), bytes(3_000_000)]
    control = b"".join(
        blob(name) + b"P" + u32(k) + b"\0" for k, name in enumerate((b"a", b"b", b"c"))
    ) + blob(b"d") + b"Z" + blob(b"page") + blob(b"end") + b"E"  # fmt: skip
    for no_split in (False, True):
        part = pages.repack_frames(control, numbers, no_split, 1)
        assert pages.repack_frames(control, numbers, no_split, 2) == part
        again, _ = pages.unpack_frames(part, [], [])
        assert pages.frames(again, []) == list(zip((b"a", b"b", b"c", b"d"), (*numbers, b"page")))
        assert pages.repack_frames(again, [], no_split, 1) == part
    for bad in (control[:-1], control[:7], control.replace(b"P" + u32(2), b"P" + u32(9))):
        with pytest.raises(ValueError):
            pages.repack_frames(bad, numbers, False, 1)


def _page_header(count, encoding):
    """A DataPageHeader inside a PageHeader, in the compact protocol of Thrift."""

    def number(x):
        return bytes([x << 1 & 127 | 128, x >> 6])

    page = b"\x15" + number(count) + b"\x15" + bytes([encoding << 1]) + b"\x15\x06\x15\x06\x00"
    return b"\x15\x00\x15" + number(18) + b"\x15" + number(30) + b"\x2c" + page + b"\x00"


def test_last_page_with_as_many_bytes_as_plain_values():
    """A real file ends with a page of three rows. Their 10-bit indices take 12 bytes, as three floats do."""
    levels = b"\x02\x00\x00\x00\x03\x07"
    dictionary = np.arange(1000, dtype="f4") + 0.5
    indices = b"\x0a\x03" + (684 | 685 << 10 | 7 << 20).to_bytes(10, "little")
    values = np.array([1.5, 2.5, 3.5], "f4")
    assert len(indices) == values.nbytes

    def read(encoding, page):
        parts = [(b"", dictionary.tobytes()), (_page_header(3, encoding), levels + page)]
        return pages.read_flat_column(parts, "f4", 3, True)

    for encoding in (2, 8):
        assert read(encoding, indices).tolist() == [684.5, 685.5, 7.5]
    # A writer may give up its dictionary half-way.
    assert same(read(0, values.tobytes()), values)
    with pytest.raises(ValueError):
        read(0, values.tobytes()[:-1])


# Threads --------------------------------------------------------------------


def test_workers_inherit_the_thread_count_of_their_call():
    previous = set_threads(3)
    try:
        # Another caller sets a different value before our workers start.
        with ThreadPoolExecutor(1) as other:
            assert other.submit(set_threads, 1).result() == 0
            assert other.submit(get_threads).result() == 1
            with thread_pool(1) as child:
                assert child.submit(get_threads).result() == 3
            with ThreadPoolExecutor(1) as fresh:
                assert fresh.submit(get_threads).result() == 0
        assert get_threads() == 3
    finally:
        set_threads(previous)


@pytest.mark.parametrize("threads", (1, 3))
def test_tasks_run_in_order_and_failures_stop_them(threads):
    seen, lock = [], threading.Lock()

    def note(name):
        with lock:
            seen.append(name)

    def fail():
        raise ValueError("bad stream")

    def graph():
        g = Graph(threads)
        g.add("a", lambda: note("a"))
        g.add("b", lambda: note("b"), ("a",))
        g.add("c", lambda: note("c"), ("a",), 5)
        g.add("d", lambda: note("d"), ("b", "c"))
        return g

    graph().run()
    assert seen[0] == "a" and seen[-1] == "d" and sorted(seen) == list("abcd")
    g = graph()
    g.add("e", fail, ("a",), 9)
    g.add("f", lambda: note("f"), ("e",))
    with pytest.raises(ValueError, match="bad stream"):
        g.run()
    assert "f" not in seen
    with pytest.raises(ValueError, match="Duplicate"):
        g.add("a", fail)
