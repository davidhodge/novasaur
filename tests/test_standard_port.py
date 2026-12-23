"""The Rust parts of the default level against the NumPy code that defined its packets.

Each test feeds both the same made-up columns, with NaN, negative zero, missing values,
and empty and one-row cases, and asks for the same bytes and the same restored bits.
"""

import io

import numpy as np
import pytest
from epoch_files import scan
from reference import scan_angles as ref_scan_angles

from novasaur.gaia import scan_angles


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
    same(scan_angles.restore_observer(t, angle, ra, dec, m, error), ref_scan_angles.restore_observer(t, angle, ra, dec, m, error))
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
