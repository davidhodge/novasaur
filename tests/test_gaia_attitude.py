"""The attitude spline of the max level on passages with very few samples."""

import io

import numpy as np
import pytest
from epoch_files import scan

from novasaur.gaia.max import attitude


def restored_angles(case):
    """Pack and restore the angles, and return what the packer keeps for later columns."""
    t, ra, dec, m, angle = case
    kept = {}
    head, body = attitude.pack(t, ra, dec, m, angle, kept)
    r = io.BytesIO(head + body)
    out = attitude.unpack(r, attitude.unpack_head(r, ra, dec), t, ra, dec, m)
    assert not r.read()
    assert np.array_equal(out.view("i8")[m], angle.view("i8")[m]) and np.isnan(out[~m]).all()
    return kept


@pytest.mark.parametrize("sizes", [(1,), (2,), (5,), (6,), (7,), (12,), (1, 2, 5), (200, 1, 2, 5, 6, 7, 12)])
def test_short_passages(sizes):
    kept = restored_angles(scan(sizes))
    n = np.diff(kept["ob"].cut)
    assert n.tolist() == list(sizes)
    # Fewer than six samples leave the spline undetermined.
    assert kept["bad"][n < 6].all()


def test_an_impossible_axis_is_not_used():
    # The angles fit a steady axis perfectly, but no telescope sees stars that far from its circle.
    kept = restored_angles(scan((200, 20, 30, 200), lift={1: 0.3, 2: -0.3, 3: 0.004}))
    assert kept["bad"].tolist() == [False, True, True, False]
