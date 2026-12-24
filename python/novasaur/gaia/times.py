"""Observation times, coded without knowledge of the attitude.

Two sources that are observed within a slot of nine minutes differ in time by an
almost linear function of their positions, because the scan rate is steady. So a
polynomial in the position predicts the time at one CCD, AF5. The times at the other
CCDs follow from it. A ``Chain`` codes both kinds of residual, and each codec brings
its own.
"""

from __future__ import annotations

import numpy as np

from .arithmetic import (
    DEG2RAD,
    argsort,
    atan2,
    cos,
    hypot,
    lexsort,
    mean,
    row_sum,
    sincos,
    solve,
)
from .focal_plane import GROUPS, PIXEL_TIME, SLOT_BITS, gate_delays
from .pixel_clock import GATE_PHASE
from .streams import (
    pack_array,
    pack_smaller,
    read_u32,
    u32,
    unpack_array,
    unpack_smaller,
)

AF5 = 5
# From the centre of the field outwards, so that a neighbour is known for each CCD.
CCD_ORDER = (4, 6, 3, 7, 2, 8, 1, 9, 0)


def position_basis(ra, dec):
    """Tangent-plane offsets from the mean position in degrees, and their quadratic basis."""
    x = (ra - mean(ra)) * cos(dec * DEG2RAD)
    y = dec - mean(dec)
    return x, y, np.column_stack((x, y, np.ones_like(x), x * x, x * y, y * y))


class Chain:
    """Coder of the residuals. The defaults code the AF5 residuals by brightness."""

    hypot = staticmethod(hypot)

    def __init__(self, brightness):
        # Class 0 to 4 of every row.
        self.brightness = brightness

    def pack_lead(self, frame, error) -> bytes:
        return b"".join(pack_array(error[self.brightness == b]) for b in range(5))

    def unpack_lead(self, frame, r) -> np.ndarray:
        error = np.empty(len(self.brightness), "i8")
        for b in range(5):
            error[self.brightness == b] = unpack_array(r, "i8")
        return error

    def pack(self, frame, d) -> bytes:
        """The times relative to AF5, less their calibration, in the order of the frame."""
        raise NotImplementedError

    def unpack(self, frame, r) -> np.ndarray:
        raise NotImplementedError


class Frame:
    """The model of the AF5 times and, once these are known, the order of the rows."""

    def __init__(self, gates, f, row, ra, dec):
        self.gates, self.ra, self.dec = gates, ra, dec
        self.group = f.astype("i4") * 8 + row
        self.x, self.y, self.basis = position_basis(ra, dec)

    def fit(self, t5):
        """Fit the polynomials. Returns the residuals."""
        self.slots, self.slot = np.unique(t5 >> SLOT_BITS, return_inverse=True)
        assert len(self.slots) < 65536
        low = t5 - (self.slots[self.slot] << SLOT_BITS)
        size = self.basis.shape[1]
        a = np.empty((len(self.slots), size, size), dtype="f8")
        b = np.empty((len(self.slots), size), dtype="f8")
        for i in range(size):
            b[:, i] = np.bincount(self.slot, weights=self.basis[:, i] * low)
            for j in range(i + 1):
                a[:, i, j] = a[:, j, i] = np.bincount(self.slot, weights=self.basis[:, i] * self.basis[:, j])
        self.coef = np.rint(solve(a + np.eye(size) * 1e-9, b)).astype("i8")
        error = low - self.polynomial()
        self.offset = np.zeros(GROUPS, dtype="i8")
        for g in range(GROUPS):
            rows = self.group == g
            if rows.any():
                self.offset[g] = np.rint(np.median(error[rows])).astype("i8")
                error[rows] -= self.offset[g]
        return error

    def polynomial(self):
        return np.rint(row_sum(self.basis * self.coef[self.slot])).astype("i8")

    def pack(self) -> bytes:
        return (
            u32(len(self.slots)) + pack_array(self.slots) + pack_array(self.coef) + self.offset.tobytes()
            + pack_smaller(self.slot.astype("u2"))
        )

    def read(self, r) -> None:
        count = read_u32(r)
        self.slots = unpack_array(r, "i8")
        self.coef = unpack_array(r, "i8").reshape(count, self.basis.shape[1])
        self.offset = np.frombuffer(r.read(GROUPS * 8), "i8")
        self.slot = unpack_smaller(r, "u2").astype("i8")

    def expected(self):
        """AF5 times without the residuals."""
        return (self.slots[self.slot] << SLOT_BITS) + self.polynomial() + self.offset[self.group]

    def gradient(self, hypot):
        """Change of the times along both tangent-plane axes, and its length."""
        a, b = self.coef[self.slot, 0].astype("f8"), self.coef[self.slot, 1].astype("f8")
        return a, b, np.maximum(hypot(a, b), 1.0)

    def arrange(self, t5, hypot) -> None:
        """Order the rows by group, slot and position across the scan."""
        self.t5 = t5
        a, b, norm = self.gradient(hypot)
        self.across = (-b * self.x + a * self.y) / norm
        slot = t5 >> SLOT_BITS
        order = lexsort(self.across, slot)
        self.order = order[argsort(self.group[order])]
        key = self.group[self.order].astype("i8") * (1 << 32) + (slot[self.order] - slot.min())
        cuts = np.flatnonzero(np.r_[True, key[1:] != key[:-1], True])
        self.start, self.stop = cuts[:-1], cuts[1:]
        self.segment = np.repeat(np.arange(len(cuts) - 1), np.diff(cuts))


def pack_times(t, gates, f, row, ra, dec, chain) -> bytes:
    tu = t - gate_delays(gates)
    frame = Frame(gates, f, row, ra, dec)
    error = frame.fit(tu[:, AF5])
    out = bytearray(frame.pack())
    out += chain.pack_lead(frame, error)
    t5 = tu[:, AF5].copy()
    d = tu - t5[:, None]
    del tu
    # Calibrate per group and CCD, then per CCD and gate.
    frame.centre = np.zeros((GROUPS, 10), dtype="i8")
    for g in range(GROUPS):
        rows = frame.group == g
        if rows.any():
            frame.centre[g] = np.rint(np.median(d[rows], axis=0)).astype("i8")
            frame.centre[g, AF5] = 0
            d[rows] -= frame.centre[g]
    frame.gate_centre = np.zeros((10, 13), dtype="i8")
    for c in (1, 2, 3, 4, 6, 7, 8, 9):
        for gate in range(1, 13):
            rows = gates[:, c] == gate
            if rows.sum() >= 5:
                frame.gate_centre[c, gate] = np.rint(np.median(d[rows, c])).astype("i8")
                d[rows, c] -= frame.gate_centre[c, gate]
    out += frame.centre.tobytes() + frame.gate_centre.tobytes()
    frame.arrange(t5, chain.hypot)
    d = d[frame.order]
    out += chain.pack(frame, d)
    return bytes(out)


def unpack_times(r, gates, f, row, ra, dec, chain) -> np.ndarray:
    frame = Frame(gates, f, row, ra, dec)
    frame.read(r)
    t5 = chain.unpack_lead(frame, r) + frame.expected()
    frame.centre = np.frombuffer(r.read(GROUPS * 10 * 8), "i8").reshape(GROUPS, 10)
    frame.gate_centre = np.frombuffer(r.read(10 * 13 * 8), "i8").reshape(10, 13)
    frame.arrange(t5, chain.hypot)
    d = np.empty((len(t5), 10), "i8")
    d[frame.order] = chain.unpack(frame, r)
    for c in (1, 2, 3, 4, 6, 7, 8, 9):
        d[:, c] += frame.gate_centre[c, gates[:, c]]
    d += frame.centre[frame.group]
    d[:, AF5] = 0
    return t5[:, None] + d + gate_delays(gates)


# Times of lost images -------------------------------------------------------
#
# Where the image fit failed, the file gives a time on a grid of a tenth of a pixel of
# the detector clock instead of a measured one.


def fit_clock(t, t5, gates, slot):
    """Origin and drift of the detector clock per slot, from times of lost images alone."""
    dt = (t - (t5 >> SLOT_BITS << SLOT_BITS)) / PIXEL_TIME
    phase = dt + GATE_PHASE[gates]
    s, c = sincos(2 * np.pi * (10 * phase))
    origin = atan2(np.bincount(slot, s), np.bincount(slot, c)) / (20 * np.pi)
    u = phase - origin[slot]
    u -= np.rint(10 * u) / 10
    x = dt * 1e-6
    drift = np.zeros_like(origin)
    for limit in (0.010, 0.001, 0.000020):
        w = abs(u) < limit

        def total(a):
            return np.bincount(slot, a * w)

        n = total(1) + 1.0e-10
        x_mean, u_mean = total(x) / n, total(u) / n
        v = x - x_mean[slot]
        gain = total(v * u) / (total(v * v) + 1.0e-10)
        origin += u_mean - gain * x_mean
        drift += gain
        u -= u_mean[slot] + gain[slot] * v
        u -= np.rint(10 * u) / 10
    return np.column_stack((origin, drift))


class _TenthGrid:
    """Grid point numbers of times and times of grid points."""

    def __init__(self, base, t5, gates, clock):
        self.origin = t5 >> SLOT_BITS << SLOT_BITS
        self.slope = 1.0 - clock[:, 1] * 1.0e-6
        self.offset = GATE_PHASE[gates] - clock[:, 0]
        self.centre = self.number(base)

    def number(self, t):
        return np.rint(10 * ((t - self.origin) / PIXEL_TIME * self.slope + self.offset)).astype("i8")

    def time(self, number, k=slice(None)):
        return np.rint((number * 0.1 - self.offset[k]) * PIXEL_TIME / self.slope[k]).astype("i8")


def pack_lost(base, t5, gates, clock, t) -> bytes:
    """Grid steps from the expected times ``base``, and plain differences for times off the grid."""
    grid = _TenthGrid(base, t5, gates, clock)
    number = grid.number(t)
    rest = t - grid.origin - grid.time(number)
    hit = abs(rest) < 12
    return b"".join((
        pack_array(hit.astype("i2")), pack_array((number - grid.centre)[hit]),
        pack_array(rest[hit]), pack_array((t - base)[~hit]),
    ))


def unpack_lost(r, base, t5, gates, clock) -> np.ndarray:
    grid = _TenthGrid(base, t5, gates, clock)
    hit = unpack_array(r, "i2").astype(bool)
    number = unpack_array(r, "i8") + grid.centre[hit]
    t = base.copy()
    t[hit] = grid.origin[hit] + grid.time(number, hit) + unpack_array(r, "i8")
    t[~hit] += unpack_array(r, "i8")
    return t
