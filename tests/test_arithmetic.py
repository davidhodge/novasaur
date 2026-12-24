"""The portable maths and the kernels against plain NumPy, bit for bit where the format needs it."""

import numpy as np
import pytest

from novasaur import _novasaur_rs as rs
from novasaur.gaia import arithmetic as am
from novasaur.gaia.tasks import use_threads

SIZES = [1, 2, 255, 256, 257, 5000, 60000]


def same(a, b):
    """Equal shape, type and bits. NaN equals NaN, and -0.0 equals 0.0."""
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape
    if a.dtype.kind == "f":
        assert a.dtype == b.dtype
        gaps = np.isnan(a) & np.isnan(b)
        a, b = (np.where(gaps, 0, x) + 0.0 for x in (a, b))
        a, b = (x.view(f"u{x.itemsize}") for x in (a, b))
    assert np.array_equal(a, b)


# Elementary functions -------------------------------------------------------


def test_accuracy_and_thread_independence():
    rng = np.random.default_rng(42)
    x, y, u = rng.uniform(0.05, 5.0, 10000), rng.uniform(-3.0, 3.0, 10000), rng.uniform(-0.99, 0.99, 10000)
    for ours, numpy, *args in (
        (am.exp2, np.exp2, x), (am.log2, np.log2, x), (am.pow10, lambda v: 10.0**v, x), (am.asin, np.arcsin, u),
        (am.hypot, np.hypot, x, y), (am.atan2, np.arctan2, y, x), (am.cos, np.cos, y),
        (lambda v: np.stack(am.sincos(v)), lambda v: np.stack((np.sin(v), np.cos(v))), y),
    ):  # fmt: skip
        with use_threads(1):
            one = ours(*args)
        with use_threads(4):
            assert np.array_equal(ours(*args).view("u8"), one.view("u8"))
        assert np.allclose(one, numpy(*args), rtol=1e-14, atol=1e-15)


def _sincos(x):
    """The algorithm of the extension in NumPy: reduction by pi/2, then two polynomials."""
    s = (-1.66666666666666324348e-01, 8.33333333332248946124e-03, -1.98412698298579493134e-04,
         2.75573137070700676789e-06, -2.50507602534068634195e-08, 1.58969099521155010221e-10)  # fmt: skip
    c = (4.16666666666666019037e-02, -1.38888888888741095749e-03, 2.48015872894767294178e-05,
         -2.75573143513906633035e-07, 2.08757232129817482790e-09, -1.13596475577881948265e-11)  # fmt: skip
    k = np.rint(x * 0.6366197723675814)
    t = x - k * float.fromhex("0x1.921fb54400000p+0")
    w = k * float.fromhex("0x1.0b4611a626331p-34")
    a = t - w
    b = (t - a) - w
    z = a * a
    v = z * a
    r = s[1] + z * (s[2] + z * (s[3] + z * (s[4] + z * s[5])))
    sine = a - ((z * (0.5 * b - v * r) - b) - v * s[0])
    r = z * (c[0] + z * (c[1] + z * (c[2] + z * (c[3] + z * (c[4] + z * c[5])))))
    half = 0.5 * z
    one = 1.0 - half
    cosine = one + (((1.0 - one) - half) + (z * r - a * b))
    q = k.astype("i8") & 3
    pick = lambda *values: np.select([q == 0, q == 1, q == 2], values[:3], values[3])  # noqa: E731
    return pick(sine, cosine, -sine, -cosine), pick(cosine, -sine, -cosine, sine)


@pytest.mark.parametrize("threads", [0, 1, 4])
def test_sines_follow_the_published_algorithm(threads):
    rng = np.random.default_rng(1)
    x = np.r_[rng.uniform(-700, 700, 60000), rng.normal(0, 1e-3, 1000), 0.0, -0.0]
    for got, want in zip(rs.det_sincos(x, threads), _sincos(x)):
        same(got, want)


def test_batches_match_single_values():
    """One value at a time takes the scalar path, the whole array the vector path."""
    rng = np.random.default_rng(0)
    special = np.array([0.0, -0.0, 1, -1, np.inf, -np.inf, np.nan, 5e-324, -5e-324, 2.2250738585072014e-308, 1.7e308])
    x = np.r_[special, rng.normal(size=20001) * 10.0 ** rng.integers(-9, 9, 20001), 2.0 ** np.arange(-1070, 1020),
              rng.integers(0, 2**63, 5000).view("f8"), rng.uniform(0.5, 2, 5000)]  # fmt: skip
    y = rng.permutation(x)
    y[: len(special)] = special[::-1]
    pick = np.r_[: len(special), rng.integers(0, len(x), 3000)]
    for f in (lambda a, b: rs.det_log2(a, 1), lambda a, b: np.stack(rs.det_sincos(a, 1)), lambda a, b: rs.det_atan2(a, b, 1)):
        single = np.stack([np.asarray(f(x[i : i + 1], y[i : i + 1]))[..., 0] for i in pick], axis=-1)
        same(np.asarray(f(x, y))[..., pick], single)


# Sorting and grouping -------------------------------------------------------


@pytest.mark.parametrize("n", [0, *SIZES])
def test_sorts_are_stable(n):
    rng = np.random.default_rng(n)
    floats = rng.normal(size=n).round(2)
    floats[: n // 50] = -0.0
    floats[n // 50 : n // 25] = np.nan
    odd = rng.choice([0.0, -0.0, np.nan, np.inf, -np.inf, 5e-324], n)
    ints = rng.integers(-(2**62), 2**62, n)
    for x in (floats, odd, floats.astype("f4"), ints, rng.integers(-5, 5, n).astype("i4"), rng.integers(0, 9, n) << 40):
        same(am.argsort(x), np.argsort(x, kind="stable"))
    same(am.lexsort(floats, ints % 7), np.lexsort((floats, ints % 7)))
    narrow, key = floats.astype("f4"), (ints % 4).astype("u1")
    for threads in (0, 1, 2):
        same(rs.argsort_f32(narrow, threads), np.argsort(narrow, kind="stable"))
        same(rs.lexsort_f32_u8(narrow, key, threads), np.lexsort((narrow, key)))


@pytest.mark.parametrize("n", SIZES)
def test_groups(n):
    rng = np.random.default_rng(n)
    for key in (rng.integers(-40, 40, n), rng.integers(-(2**62), 2**62, n) // 2**55 * 2**55, np.zeros(n, "i8")):
        want = np.unique(key, return_index=True, return_inverse=True, return_counts=True)
        for a, b in zip(am.groups(key), want):
            same(a, b)
        same(am.rank(key), want[2])
        ranks, count = rs.dense_rank(key)
        same(ranks, want[2])
        assert count == len(want[0])
    halves = rng.integers(0, 9, n) + 0.5
    same(am.rank(halves), np.unique(halves, return_inverse=True)[1])


def test_medians():
    rng = np.random.default_rng(11)
    y = rng.normal(size=2000)
    cuts = np.r_[0, np.sort(rng.choice(np.arange(1, 2000), 300, replace=False)), 2000]
    want = np.array([np.median(y[a:b]) for a, b in zip(cuts, cuts[1:])])
    table = rng.normal(size=(500, 9)).astype("f4")
    table[rng.random((500, 9)) < 0.25] = np.nan
    table[:, 0] = 1.0
    row = np.nanmedian(table, axis=1)
    table[7] = row[7] = np.nan
    for threads in (0, 1, 2):
        same(rs.segmented_median(y, cuts, threads), want)
        same(rs.row_nanmedian_f32(table, threads), row)


# Fits -----------------------------------------------------------------------


def test_solve():
    rng = np.random.default_rng(7)
    a, b = rng.normal(size=(512, 8, 8)) + np.eye(8) * 5.0, rng.normal(size=(512, 8))
    with use_threads(1):
        x = am.solve(a, b)
    same(x, am.solve(a, b))
    same(x[3], am.solve(a[3], b[3]))
    assert np.allclose(x, np.linalg.solve(a, b[:, :, None])[:, :, 0], atol=1e-12, rtol=1e-12)


def test_least_squares_adds_in_order():
    # Summing 2**54, 1, -2**54 in sequence loses the 1. Reassociation changes the fit.
    x, y = np.ones((3, 1)), np.array([2.0**54, 1.0, -(2.0**54)])
    assert am.least_squares(x, y, 1.0).tolist() == [0.0]
    rng = np.random.default_rng(376)
    x, y, w = rng.normal(size=(100, 9)), rng.normal(size=100), rng.uniform(size=100)
    got = am.least_squares(x, y, 0.5, w)
    want = np.linalg.solve((x.T * w) @ x + 0.5 * np.eye(9), (x.T * w) @ y)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-14)
    same(got, am.least_squares(x.copy(order="F"), y, 0.5, w))
    for args in [(x, y[1:], 0.5), (x, y, 0.5, w[1:]), (x, y, 0.0)]:
        with pytest.raises(ValueError):
            am.least_squares(*args)


@pytest.mark.parametrize("columns", [1, 5, 40, 72])
@pytest.mark.parametrize("n", [1, 3, 4, 5, 1000, 4003])
def test_normal_equations(n, columns):
    rng = np.random.default_rng(n + columns)
    x = rng.normal(size=(n, columns)) * 10.0 ** rng.integers(-6, 6, columns)
    for c in range(columns // 2, columns):  # Sparse columns, also between dense ones.
        x[:, c] *= rng.random(n) < 0.1
    x[rng.random((n, columns)) < 0.05] = -0.0
    x = np.ascontiguousarray(x[:, rng.permutation(columns)])
    y, w = rng.normal(size=n), rng.uniform(0, 1, n)

    def total(v):
        return np.bincount(np.zeros(n, "i8"), v)[0]  # Adds one by one, from the first to the last.

    for weights in (None, w):
        gram, right = np.zeros((columns, columns)), np.zeros(columns)
        for a in range(columns):
            va = x[:, a] * (np.ones(n) if weights is None else weights)
            right[a] = total(va * y)
            for b in range(a, columns):
                gram[a, b] = gram[b, a] = total(va * x[:, b])
        got = am.least_squares(x, y, 0.3, weights)
        same(got, am.solve(gram + np.diag(np.full(columns, 0.3)), right))
        sums = np.zeros(n)
        for c in range(columns):
            sums += x[:, c] * got[c]
        same(am.predict(x, got), sums)


@pytest.mark.parametrize("threads", (1, 2))
def test_weighted_sum(threads):
    rng = np.random.default_rng(3)
    n = 9001
    cols = [np.ones(n), rng.normal(size=n), rng.normal(size=n).astype("f4"), rng.random(n) < 0.3, np.arange(n) % 5]
    cols[1][[5, 6, 7]] = np.nan, np.inf, -np.inf
    w = np.array([3, -700, 512, 9, -11], "<i2")
    x = np.nan_to_num(np.column_stack(cols), nan=0.0, neginf=0.0, posinf=0.0)
    want = np.zeros(n)
    for k, v in enumerate(w):
        want += x[:, k] * float(v)
    with use_threads(threads):
        same(am.weighted_sum(cols, w), want)


@pytest.mark.parametrize("n", [1, 5, 60, 4000])
def test_householder_fit(n):
    rng = np.random.default_rng(n)
    a, b = rng.normal(size=(n + 7, 7)), rng.normal(size=n + 7)
    got = rs.det_qr(np.ascontiguousarray(a.T), b)
    assert np.allclose(got, np.linalg.lstsq(a, b, rcond=None)[0], atol=1e-9)


@pytest.mark.parametrize("n", SIZES)
def test_rounding_order(n):
    """Values close to a rounding boundary come first."""
    rng = np.random.default_rng(n)
    value = np.abs(rng.standard_cauchy(n)) * 10.0 ** rng.integers(-12, 6, n)
    value[rng.random(n) < 0.05] = 0.0
    source = np.where(rng.random(n) < 0.05, 0.0, value * rng.uniform(0.5, 1.0, n))
    narrow = value.astype("f4")
    with np.errstate(all="ignore"):
        side = np.where(value >= narrow, 1, -1).astype("i4")
        off = np.abs((value - narrow) / np.spacing(narrow))
        ratio = np.abs(np.spacing(source.astype("f4")) * source / (np.maximum(value, 1e-9) * np.spacing(narrow)))
        gap = (0.5 - off) / np.sqrt(np.clip(ratio, 0.01, 3.0) ** 2 + 0.085)
        order = np.argsort(np.rint(np.nan_to_num(gap) * 32).astype("i4"), kind="stable")
    for a, b in zip(rs.rounding_order(value, source, 0.085), (narrow, side, order)):
        same(a, b)


def test_bad_shapes_are_rejected():
    ones, zero = np.ones(4), np.zeros(4, "i8")
    with pytest.raises(ValueError):
        rs.robust_fit([(zero + 1, 1, None, np.ones(1))], ones, ones, [1.0])
    with pytest.raises(ValueError):
        rs.plane_fit(zero, ones, ones, ones[:3], zero, 1)
    with pytest.raises(ValueError):
        rs.split_groups(np.zeros(3, "i4"), np.full(3, 9, "i1"), 4)


# Sums and quantiles that used to come from NumPy ----------------------------


def test_sums_match_numpy():
    rng = np.random.default_rng(7)
    for n in SIZES:
        x = rng.normal(size=n) * 10.0 ** rng.uniform(-8, 8, n)
        group = rng.integers(0, max(1, n // 9), n)
        same(am.group_sum(group, x), np.bincount(group, x))
        same(am.group_sum(group, x, n + 3), np.bincount(group, x, n + 3))
        starts = np.r_[0, 1 + np.flatnonzero(rng.random(n - 1) < 0.02)]
        same(am.segment_sum(x, starts), np.add.reduceat(x, starts))
        rows = rng.normal(size=(n, 7)) * 10.0 ** rng.uniform(-8, 8, (n, 7))
        for k in (1, 3, 6, 7):
            same(am.row_sum(rows[:, :k]), np.ascontiguousarray(rows[:, :k]).sum(1))
        same(am.cross(rows[:, :3], rows[:, 3:6]), np.cross(rows[:, :3], rows[:, 3:6]))
        same(am.cross(rows[0, :3], rows[:, 3:6]), np.cross(rows[0, :3], rows[:, 3:6]))


def test_quantiles_match_numpy():
    rng = np.random.default_rng(8)
    for n in [1, 2, 3, 7, 11, 21, 41, 100, 101, *SIZES]:
        x = rng.normal(size=n).astype("f4")
        ours = am.quantiles_f32(x, (0.1, 0.25, 0.45, 0.7)).astype("f4")
        same(ours, np.percentile(x, [10.0, 25.0, 45.0, 70.0]).astype("f4"))
