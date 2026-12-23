"""Threads of a call: the thread count, worker pools and a task scheduler.

Importing this module also fixes the process settings that the codec relies on.
"""

from __future__ import annotations

import heapq
import itertools
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

for _name in (
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
):
    os.environ[_name] = "1"

import numpy as np
import pyarrow as pa

# The decoder's checks are assertions, and the packets hold little-endian words.
if not __debug__ or sys.byteorder != "little":
    raise RuntimeError("Use normal, non-optimized Python on a little-endian machine")

pa.set_cpu_count(1)


def _quiet() -> None:
    """Missing values travel through the predictors as NaN. NumPy keeps this per thread."""
    np.seterr(invalid="ignore", over="ignore", divide="ignore")


_quiet()

_LOCAL = threading.local()


def get_threads() -> int:
    """Thread count of the current call. 0 lets each part choose."""
    return getattr(_LOCAL, "threads", 0)


def set_threads(threads: int) -> int:
    """Set the thread count for this thread and return the previous one."""
    previous = get_threads()
    _LOCAL.threads = int(threads)
    return previous


@contextmanager
def use_threads(threads: int):
    """Apply a thread count to everything this thread does inside the block."""
    previous = set_threads(threads)
    try:
        yield
    finally:
        set_threads(previous)


def pool_width() -> int:
    threads = get_threads()
    return threads if threads >= 1 else min(8, os.cpu_count() or 4)


def _start_worker(threads: int) -> None:
    set_threads(threads)
    _quiet()


def thread_pool(max_workers: int) -> ThreadPoolExecutor:
    """Bind workers to this call's thread count, even during other codec calls."""
    return ThreadPoolExecutor(
        max_workers=max_workers, initializer=_start_worker, initargs=(get_threads(),)
    )


def run_all(jobs: dict) -> dict:
    """Run independent jobs, started in the given order, and return their results by name."""
    width = pool_width()
    if width == 1:
        return {name: job() for name, job in jobs.items()}
    with thread_pool(width) as pool:
        pending = {name: pool.submit(job) for name, job in jobs.items()}
        return {name: job.result() for name, job in pending.items()}


class Graph:
    """Run tasks in dependency order, the most urgent ready task first."""

    def __init__(self, threads: int):
        self.threads = threads
        self.workers = threads if threads > 0 else min(8, os.cpu_count() or 4)
        self.tasks: dict[object, tuple] = {}
        self.spare = False

    def add(self, name, fn, needs=(), rank=0):
        """`rank` orders ready tasks. Give long dependent chains a high rank."""
        if name in self.tasks:
            raise ValueError(f"Duplicate task {name!r}")
        self.tasks[name] = (fn, tuple(needs), rank)

    def run(self):
        waiting = {k: len(set(needs)) for k, (_, needs, _) in self.tasks.items()}
        children: dict[object, list] = {k: [] for k in self.tasks}
        for k, (_, needs, _) in self.tasks.items():
            for d in set(needs):
                children[d].append(k)
        order = itertools.count()
        ready: list = []
        for k in self.tasks:
            if not waiting[k]:
                heapq.heappush(ready, (-self.tasks[k][2], next(order), k))
        lock = threading.Condition()
        left, active, failure = len(self.tasks), 0, None

        def work():
            nonlocal left, active, failure
            while True:
                with lock:
                    while not ready and left and failure is None:
                        lock.wait()
                    if failure is not None or not left:
                        return
                    _, _, name = heapq.heappop(ready)
                    active += 1
                    # A task splits its own loops only if cores would sit idle.
                    self.spare = active + len(ready) < self.workers
                try:
                    self.tasks[name][0]()
                except BaseException as exc:
                    with lock:
                        failure = failure or exc
                        lock.notify_all()
                    return
                with lock:
                    active -= 1
                    left -= 1
                    for c in children[name]:
                        waiting[c] -= 1
                        if not waiting[c]:
                            heapq.heappush(ready, (-self.tasks[c][2], next(order), c))
                    lock.notify_all()

        if self.workers == 1:
            work()
        else:
            threads = get_threads()

            def helper():
                _start_worker(threads)
                work()

            pool = [threading.Thread(target=helper) for _ in range(self.workers - 1)]
            for th in pool:
                th.start()
            work()
            for th in pool:
                th.join()
        if failure is not None:
            raise failure
