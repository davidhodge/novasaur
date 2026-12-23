"""Exact pixel-unit parents of the image location errors.

``ipd_error_al`` is ``float32(x * AL_SCALE)`` where ``x`` is itself a float32 in
detector pixels, and ``ipd_error_ac`` likewise with ``AC_SCALE``. For a scale
``m * 2**k`` with ``1 < m < 2``, result mantissas in ``[m, 2)`` are ``m`` units
apart, so only ``1/m`` of those words can occur. ``to_ord`` numbers the words that
can occur; ``Grid`` in ``residual_net.rs`` holds the same map. ``refine`` recovers the
value before its final rounding, from which the catalogue computed
``centroid_pos_error_al``. One IEEE product or quotient plus rint throughout.
"""

from __future__ import annotations

import numpy as np

from ..streams import pack_array, unpack_array

AL_SCALE = 58.932801784649996
AC_SCALE = 176.798
H = 1 << 23


class Grid:
    def __init__(self, scale):
        m = float(scale)
        while m >= 2.0:
            m *= 0.5
        self.m = m
        self.start = int(np.rint(H * m))  # first word of the sparse zone
        p = int(np.ceil(2 * H / m)) - 2
        while np.rint(p * m) < 2 * H:
            p += 1
        self.dense = self.start - H
        self.size = self.dense + p - H  # possible words per binade

    def to_ord(self, words):
        """Return consecutive ordinals. Unreachable words map to a neighbour."""
        u = words.astype("i8")
        y = (u & (H - 1)) + H
        sparse = y >= self.start
        p = np.rint(y / self.m).astype("i8")
        return (u >> 23) * self.size + np.where(sparse, self.dense + np.maximum(p, H), y) - H

    def from_ord(self, o):
        e, k = np.divmod(o, self.size)
        sparse = k >= self.dense
        y = np.where(sparse, np.rint((k - self.dense + H) * self.m).astype("i8"), k + H)
        return ((e << 23) + y - H).astype("u4")

    def refine(self, a):
        """Double value before the final rounding, and a flag for two possible parents."""
        u = np.ascontiguousarray(a, dtype="f4").view("u4").astype("i8")
        y = (u & (H - 1)) + H
        half = np.where(y >= self.start, self.m, self.m * 0.5)
        p = np.rint(y / half)
        hits = np.zeros(y.shape, "i1")
        total = np.zeros(y.shape, "f8")
        for d in (-1.0, 0.0, 1.0):
            v = (p + d) * half
            ok = np.rint(v) == y
            hits += ok
            total += np.where(ok, v, 0.0)
        val = np.where(hits > 0, total / np.maximum(hits, 1), y)
        good = np.isfinite(a) & (a > 0)
        base = np.where(good, a, 1.0).astype("f8")
        return np.where(good, base * (val / y), a.astype("f8")), hits != 1


AL = Grid(AL_SCALE)
AC = Grid(AC_SCALE)


def snap(words, ok, grid):
    """Words moved onto the lattice where ``ok``, and the side stream that undoes it."""
    near = np.where(ok, grid.from_ord(grid.to_ord(words)), words)
    bad = np.flatnonzero((near != words).ravel())
    return near, pack_array(bad.astype("u4")) + pack_array(words.ravel()[bad])


def read_escapes(r):
    return unpack_array(r, "u4"), unpack_array(r, "u4")
