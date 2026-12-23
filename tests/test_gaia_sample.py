"""Unusual selections of rows from a real file, at the max level.

Set NOVASAUR_SAMPLE to the path of one ESA epoch astrometry file. Without it, or when
the file is not there, these tests are skipped.
"""

import os
import warnings
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from epoch_files import esa_file

from novasaur.gaia import codec, packet
from novasaur.gaia.layout import column_array

LOCATION = os.environ.get("NOVASAUR_SAMPLE")
pytestmark = pytest.mark.skipif(
    not LOCATION or not Path(LOCATION).is_file(), reason="set NOVASAUR_SAMPLE to an epoch astrometry file"
)


@pytest.fixture(scope="module")
def sample():
    table = pq.ParquetFile(LOCATION).read()
    # Transit identifiers, CCD times, image positions and image errors.
    a = {i: column_array(table, i) for i in (2, 6, 8, 28)}
    return table, a, table.column("source_id").to_numpy(), table.column("g_class").to_numpy()


def _passages(t, valid):
    """Rows of every passage, from the times at the fifth detector."""
    i = np.flatnonzero(valid)
    i = i[np.argsort(t[i, 5], kind="stable")]
    return np.split(i, np.flatnonzero(np.diff(t[i, 5]) > 30e9) + 1)


def _first(choose):
    return lambda a, source, g_class, m, rng: np.flatnonzero(choose(a, source, g_class, m))[:3000]


def _short(a, source, g_class, m, rng):
    p = _passages(a[6], m[:, 5])
    return np.concatenate([q[:n] for q, n in zip(p, rng.integers(1, 6, len(p)))])


def _dense_and_short(a, source, g_class, m, rng):
    p = sorted(_passages(a[6], m[:, 5]), key=len)
    return np.concatenate([p[-1][:4000]] + [q[:n] for q, n in zip(p, rng.integers(1, 6, len(p) - 1))])


def _idle_detector(a, source, g_class, m, rng):
    # In the second row group one detector row has transits but not one valid sample.
    first = rng.choice(len(source), 2000, replace=False)
    hit = (a[2] >> 12) & 15 == 3
    rest = np.flatnonzero(~hit | ~m.any(1))
    return np.r_[np.sort(first), np.r_[rest[~m[rest].any(1)][:200], rest[:1500]]]


CASES = {
    "one transit per star": lambda a, source, g_class, m, rng: np.flatnonzero(np.r_[True, source[1:] != source[:-1]]),
    "one star": _first(lambda a, source, g_class, m: source == source[len(source) // 2]),
    "one passage": lambda a, source, g_class, m, rng: max(_passages(a[6], m[:, 5]), key=len)[:3000],
    "one to five transits per passage": _short,
    "a dense passage among short ones": _dense_and_short,
    "no sample at the fifth detector": _first(lambda a, source, g_class, m: ~m[:, 5]),
    "no sample at the ninth detector": _first(lambda a, source, g_class, m: ~m[:, 9]),
    "no sample at the sky mapper": _first(lambda a, source, g_class, m: ~m[:, 0] & m.any(1)),
    "failed images": _first(lambda a, source, g_class, m: (~np.isfinite(a[28])).sum(1) > 1),
    "a detector without samples in a row group": _idle_detector,
    "mostly rows without attitude": lambda a, source, g_class, m, rng: np.r_[
        np.flatnonzero(~m.any(1))[:2000], np.flatnonzero(m.any(1))[:: max(len(source) // 300, 1)]
    ],
    "bright stars": _first(lambda a, source, g_class, m: g_class < 2),
    "faint stars": _first(lambda a, source, g_class, m: g_class >= 2),
    **{
        f"{n} transits": lambda a, source, g_class, m, rng, n=n: rng.choice(len(source), n, replace=False)
        for n in (1, 2, 5, 20, 200, 2000)
    },
}


@pytest.mark.parametrize("name", CASES)
def test_selection(sample, name):
    table, a, source, g_class = sample
    pick = CASES[name](a, source, g_class, np.isfinite(a[8]), np.random.default_rng(1))
    if "row group" not in name:
        pick = np.unique(pick)
    if not len(pick):
        pytest.skip("no such rows in this file")
    group = 2000 if "row group" in name else len(pick) // 2 + 1
    data = esa_file(table.take(pa.array(pick)), row_group_size=group, use_dictionary=False)
    with warnings.catch_warnings():
        # A warning would mean that the standard level took over.
        warnings.simplefilter("error", RuntimeWarning)
        packets = [codec.encode(data, "max", threads) for threads in (1, 3)]
    assert packets[0] == packets[1] and packet.level_of(packets[0]) == "max"
    assert codec.decode(packets[0], 2) == data
