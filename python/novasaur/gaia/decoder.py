"""The decoder shared by all codecs that store a file as one stream per column.

Each column is a task that starts as soon as the columns it predicts from are
known, and each finished column is put back into Parquet pages at once instead
of waiting for the last one. With one thread the same tasks run in order.
"""

from __future__ import annotations

import hashlib
import io
import threading

import numpy as np

from novasaur import _novasaur_rs as _rs

from . import pages, windows
from .arithmetic import log2, quantiles_f32
from .layout import VALID_ONLY, Layout, catalogue_columns, split_control
from .streams import read_u32
from .tasks import Graph, get_threads


def valid_rows(column, valid) -> np.ndarray:
    """Spread a column of the transits with a scan angle over all rows, with NaN elsewhere."""
    out = np.full(len(valid), np.nan, "f4")
    out[valid] = column
    return out


def brightness_class(error_al, log2=log2) -> np.ndarray:
    """Class 0 to 4 of each row by the median error of its images, in a fixed share of rows."""
    median = _rs.row_nanmedian_f32(np.ascontiguousarray(error_al[:, 1:10], dtype=np.float32), get_threads())
    ok = np.isfinite(median) & (median > 0)
    x = np.where(ok, log2(np.where(ok, median, 1.0)), 0.0).astype("f4")
    return np.digitize(x, quantiles_f32(x, (0.1, 0.25, 0.45, 0.7)).astype("f4"))


class _Output:
    """Collect file pieces in any order and hash them in file order."""

    def __init__(self, count: int):
        self.pieces: list[bytes | None] = [None] * count
        self.sha = hashlib.sha256()
        self.next = 0
        self.lock = threading.Lock()

    def put(self, i: int, piece: bytes) -> None:
        self.pieces[i] = piece
        while self.next < len(self.pieces) and self.pieces[self.next] is not None:
            if not self.lock.acquire(blocking=False):
                return
            try:
                while self.next < len(self.pieces) and self.pieces[self.next] is not None:
                    self.sha.update(self.pieces[self.next])
                    self.next += 1
            finally:
                self.lock.release()

    def finish(self, expected: bytes) -> bytes:
        if self.next != len(self.pieces) or self.sha.digest() != expected:
            raise ValueError("Restored Parquet file SHA-256 mismatch")
        return b"".join(self.pieces)


def section(r: io.BytesIO, lead: int, blobs: int) -> io.BytesIO:
    """Copy ``lead`` raw bytes and ``blobs`` length-prefixed blobs out of the packet."""
    start = r.tell()
    r.seek(lead, 1)
    for _ in range(blobs):
        size = read_u32(r)
        r.seek(size, 1)
    end = r.tell()
    r.seek(start)
    return io.BytesIO(r.read(end - start))


def finished(stream: io.BytesIO) -> None:
    if stream.read(1):
        raise ValueError("Unexpected trailing bytes in a packet section")


class Decoder:
    """All tasks of one packet.

    ``a`` maps Parquet column numbers to arrays, ``x`` holds other values by name and
    ``s`` the streams that wait for their task. A codec adds its tasks in ``plan``.
    """

    # Columns that the tasks return by row group, through ``parts``.
    by_group: tuple[int, ...] = ()
    # Columns that a task of another name yields.
    owner: dict[int, object] = {}

    def __init__(self, layout: Layout, r, end: int, digest: bytes):
        self.layout, self.r, self.end, self.digest = layout, r, end, digest
        self.n = sum(layout.lengths)
        self.cuts = np.concatenate([[0], np.cumsum(layout.lengths)]).astype(int).tolist()
        self.a: dict[int, np.ndarray] = {}
        self.x: dict[str, object] = {}
        self.s: dict[object, io.BytesIO | bytes] = {}
        self.parts: dict[tuple, np.ndarray] = {}
        self.graph = Graph(get_threads())
        self.plan()

    def plan(self) -> None:
        raise NotImplementedError

    # Shared tasks.

    def read_catalogue(self) -> None:
        """The catalogue columns from the layout, and the mask of the valid scan angles."""
        x = self.x
        groups = [catalogue_columns(self.layout, j) for j in range(len(self.layout.lengths))]
        for name, parts in zip(("source", "ra", "dec", "g_mag", "g_class", "colour"), zip(*groups)):
            x[name] = np.concatenate(parts)
        m = x["m"] = windows.unpack_mask(self.r, self.n)
        x["valid"] = m.any(1)
        self.valid_cuts = [int(np.count_nonzero(x["valid"][:c])) for c in self.cuts]

    def windows(self) -> None:
        a, x, s = self.a, self.x, self.s.pop("windows")
        a[36], x["low"] = windows.unpack_windows(s, a[6], x["f"], x["row"], a[9], a[34], x["m"])
        finished(s)

    def transit_ids(self) -> None:
        a, x, s = self.a, self.x, self.s.pop("transit_ids")
        a[2] = windows.unpack_transit_ids(s, a[6], x["f"], x["row"], x.pop("low"))
        finished(s)

    def check_end(self) -> None:
        if self.r.tell() != self.end:
            raise ValueError("Packet sections do not end at the checksum")

    # File.

    def rows(self, i: int, j: int) -> np.ndarray:
        """Column i restricted to row group j."""
        k = self.valid_cuts if i in VALID_ONLY else self.cuts
        return self.a[i][k[j]:k[j + 1]]

    def _task_of(self, i: int, j: int):
        """The task that yields column i of row group j."""
        return ("group", j) if i in self.by_group else self.owner.get(i, i)

    def restore(self) -> bytes:
        """Run all tasks and return the original file, checked against its digest."""
        layout = self.layout
        jobs = []
        for j, control in enumerate(layout.controls):
            columns, tail = split_control(control, layout.catalogue)
            for i, passed, recipe in columns:
                jobs += (None, j, passed), (i, j, recipe)
            jobs.append((None, j, tail))
        out = _Output(len(jobs))

        def piece(k):
            i, j, control = jobs[k]
            jobs[k] = None
            threads = self.graph.threads if self.graph.spare else 1
            if i is None:
                out.put(k, pages.repack_frames(control, layout.numbers, layout.no_split, threads))
            else:
                values = self.parts.pop((i, j)) if i in self.by_group else self.rows(i, j)
                out.put(k, pages.join_column(control, values, layout.no_split, threads))

        for k, (i, j, _) in enumerate(jobs):
            needs = () if i is None else ("head", self._task_of(i, j))
            self.graph.add(("piece", k), lambda k=k: piece(k), needs)
        self.graph.run()
        return out.finish(self.digest)
