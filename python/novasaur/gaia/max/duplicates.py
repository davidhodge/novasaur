"""Transits that the catalogue lists under more than one source.

Two close sources can share one physical transit. Both rows then carry the same
image parameters, and their CCD times differ by one offset per row. Store such
a row as a link to the first row of its transit plus that offset.
"""

from __future__ import annotations

import numpy as np

from ..streams import pack_array, unpack_array


class Links:
    """``row`` repeats the transit first listed at ``root``."""

    def __init__(self, n, row, root):
        self.row, self.root = row, root
        keep = np.ones(n, "?")
        keep[row] = False
        self.keep = np.flatnonzero(keep)

    def spread(self, part):
        """Expand values of the kept rows to all rows by copying."""
        out = np.empty((len(self.keep) + len(self.row),) + part.shape[1:], part.dtype)
        out[self.keep] = part
        out[self.row] = out[self.root]
        return out


def _bits(a):
    return a.view(f"u{a.dtype.itemsize}").reshape(len(a), -1)


def find(tid, m, same, t):
    """Link rows whose transit and all arrays in ``same`` agree bit for bit."""
    _, first, inv = np.unique(tid, return_index=True, return_inverse=True)
    root = first[inv]
    row = np.flatnonzero(root != np.arange(len(tid)))
    root = root[row]
    ok = (m[row] == m[root]).all(1)
    for a in same:
        b = _bits(np.ascontiguousarray(a))
        ok &= (b[row] == b[root]).all(1)
    d = t[row] - t[root]
    ok &= (np.abs(d - d[:, 5:6]) < 1000).all(1)
    return Links(len(tid), row[ok], root[ok])


def pack(links):
    row, root = links.row.astype("i8"), links.root.astype("i8")
    return pack_array(np.diff(row, prepend=np.int64(0))) + pack_array(row - root)


def unpack(r, n):
    row = np.cumsum(unpack_array(r, "i8"))
    return Links(n, row, row - unpack_array(r, "i8"))


def pack_time(links, t):
    d = t[links.row] - t[links.root]
    move = (d != d[:, 5:6]).any(1) | (d[:, 5] != 0)
    return (
        pack_array(move.astype("i2"))
        + pack_array(d[move, 5])
        + pack_array((d[move] - d[move, 5:6]).astype("i4").ravel())
    )


def unpack_time(r, links, part):
    t = links.spread(part)
    move = unpack_array(r, "i2").astype("?")
    ref = unpack_array(r, "i8")
    rest = unpack_array(r, "i4").reshape(-1, 10)
    t[links.row[move]] += ref[:, None] + rest
    return t
