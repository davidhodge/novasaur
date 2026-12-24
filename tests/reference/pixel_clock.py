"""``pixel_clock``: pixel fractions and injection distances, as NumPy coded them.

The charge advances one pixel per ``PIXEL_TIME``. So the fraction of a pixel at the
observation time, and the distance to the last charge injection, are linear functions
of time apart from the drift between barycentric time and the detector clock. That
drift is fitted per slot of nine minutes.
"""

from __future__ import annotations

import numpy as np

from novasaur import _novasaur_rs as _rs

from novasaur.gaia.arithmetic import groups
from novasaur.gaia.focal_plane import GRID_CHANGES, PIXEL_TIME, SLOT_BITS
from novasaur.gaia.streams import (
    blob,
    pack_array,
    pack_bytes_tight,
    read_blob,
    unpack_array,
    unpack_bytes,
)

# Rows per block. Blocks this size keep every temporary inside the CPU cache.
_BLOCK = 8192

# Fractional delay per gate in pixels, and the whole pixels it comes with.
GATE_PHASE = np.array(
    [-95736.0, 0, 0, 0, -29500.0, 0, 0, -119612.0, -107324.0, -101180.0, -98108.0, -96572.0, -96120.75]
) / 262144
_GATE_PIXELS = np.array([0, 0, 0, 0, -240, 0, 0, -183, -119, 9, 265, 777, -797])
# Offset in ns between the published fraction and the clock, per grid of the fractions.
_FRACTION_OFFSET = np.array([-1.0, -0.35, 1.6, 4.3])


# Pixel fractions ------------------------------------------------------------


def _grid(t):
    return 262144 >> np.searchsorted(GRID_CHANGES, t[:, 0])


def pack_fractions(t, s) -> bytes:
    """Column ``sub_pixel_coord``."""
    grid = _grid(t)
    t, s = np.ascontiguousarray(t), np.ascontiguousarray(s)
    steps = s * grid[:, None]
    fine = np.any(steps != np.rint(steps), axis=1)
    grid[fine] = 262144
    # One affine clock and five rounding corrections per slot are fitted in order,
    # each from the prediction that the ones before it leave.
    clock, codes, pred, side, zone = _rs.pixel_fractions(t, grid, PIXEL_TIME, s=s)
    residual = _rs.pixel_fraction_residual(s, grid, pred, side)
    assert residual is not None
    return b"".join((
        pack_bytes_tight(np.packbits(fine).tobytes()),
        blob(clock.astype("<f8").tobytes()),
        *(pack_array(code) for code in codes),
        *(pack_array(part) for part in _rs.split_groups(residual, zone.ravel(), 11)),
    ))


def unpack_fractions(r, t) -> np.ndarray:
    n, grid = len(t), _grid(t)
    grid[np.unpackbits(np.frombuffer(unpack_bytes(r), "u1"), count=n).view("?")] = 262144
    clock = np.frombuffer(read_blob(r), "<f8").reshape(-1, 2).astype("f8")
    codes = [unpack_array(r, "i2") for _ in range(5)]
    _, _, pred, side, zone = _rs.pixel_fractions(np.ascontiguousarray(t), grid, PIXEL_TIME, fit=(clock, *codes))
    parts = [unpack_array(r, "i4") for _ in range(11)]
    residual = _rs.join_groups(parts, zone.ravel()).reshape(n, 10)
    return (((pred + side * residual) % grid[:, None]) / grid[:, None]).astype("f4")


# Charge injection -----------------------------------------------------------


def _clock_phase(t, s):
    """Pixel phase of every time, from an affine fit per slot to the fractions ``s``."""
    slot = t[:, 0] >> SLOT_BITS
    _, first, inv, count = groups(slot)
    count = 10 * count

    def elapsed(k):
        dt = t[k] - (slot[k, None] << SLOT_BITS)
        return dt / PIXEL_TIME, dt * 1.0e-9

    # Unwrap each sample relative to the first observation of its slot. Only the row
    # totals span the file, so blocks give the same sums as a whole pass.
    start = (t[first, 0] - (slot[first] << SLOT_BITS)) / PIXEL_TIME - s[first, 0]
    a, b = np.empty(len(t)), np.empty(len(t))

    def wrapped(k):
        pixels, x = elapsed(k)
        y = pixels - s[k] - start[inv[k], None]
        y -= np.rint(y)
        return x, y

    blocks = [slice(i, min(i + _BLOCK, len(t))) for i in range(0, len(t), _BLOCK)]
    for k in blocks:
        x, y = wrapped(k)
        a[k], b[k] = x.sum(1), y.sum(1)
    x_mean, y_mean = np.bincount(inv, a) / count, np.bincount(inv, b) / count
    for k in blocks:
        x, y = wrapped(k)
        x -= x_mean[inv[k], None]
        a[k], b[k] = (x * y).sum(1), (x * x).sum(1)
    slope = np.bincount(inv, a) / np.maximum(np.bincount(inv, b), 1e-12)
    origin = (start + y_mean - slope * x_mean) % 1
    phase = np.empty(t.shape)
    for k in blocks:
        pixels, x = elapsed(k)
        phase[k] = pixels - origin[inv[k], None] - slope[inv[k], None] * x
    return phase


class _Injection:
    """Distances to the last charge injection, which recurs every 2000 pixels."""

    def __init__(self, t, s, gates, transit_id):
        # Substitute continuous clock phase for the noisy published pixel fraction.
        phase = _clock_phase(t, s)
        offset = _FRACTION_OFFSET[np.searchsorted(GRID_CHANGES, t[:, 0])]
        phase -= np.rint(phase - s)
        phase += offset[:, None] / PIXEL_TIME
        row = ((transit_id >> 12) & 7).astype("i4")
        slot = t[:, 1] >> SLOT_BITS
        self.pixels = np.rint((t - (slot[:, None] << SLOT_BITS)) / PIXEL_TIME - phase).astype("i8")
        self.pixels += _GATE_PIXELS[gates]
        self.fraction = phase + GATE_PHASE[gates]
        # One start per detector row and slot, and one column per CCD.
        _, self.first, self.group, _ = groups(slot * 8 + row)

    def expect(self, ok, base, correction):
        """Expected float32 distances, the side of the rounding, and how close it was."""
        x = self.fraction[ok]
        x = ((self.pixels[ok] + base[self.group][ok] + correction) % 2000 + x) % 2000
        centre = x.astype("f4")
        # A float far from its nearest rounding boundary needs a correction rarely.
        # Store signed ULP errors conditioned on that distance in ns.
        delta = (x - centre) * PIXEL_TIME
        margin = np.spacing(centre).astype("f8") * (PIXEL_TIME * 0.5) - abs(delta)
        zone = np.searchsorted([0.5, 1, 2, 4], margin)
        return centre.view("i4"), np.where(delta >= 0, 1, -1).astype("i4"), zone


def pack_injection(t, s, gates, transit_id, distance, error_al) -> bytes:
    """Column ``source_dist_to_last_ci``. It is absent where ``error_al`` is."""
    ok = np.isfinite(distance)
    expected = np.isfinite(error_al)
    expected[:, 0] = False
    out = pack_array(np.flatnonzero(ok ^ expected).astype("u4"))
    out += pack_array(distance[~ok].view("u4"))
    model = _Injection(t, s, gates, transit_id)
    # Calibrate once per row, CCD and slot. Encode every exception.
    rest = np.zeros_like(t)
    rest[ok] = (np.rint(distance[ok] - model.fraction[ok]).astype("i8") - model.pixels[ok]) % 2000
    n, count = len(t), len(model.first)
    base = np.zeros((count, 10), "i2")
    for c in range(10):
        a = np.full(count, n, "i8")
        np.minimum.at(a, model.group[ok[:, c]], np.flatnonzero(ok[:, c]))
        base[a < n, c] = rest[a[a < n], c]
    correction = ((rest[ok] - base[model.group][ok] + 1000) % 2000 - 1000).astype("i2")
    out += pack_array(base) + pack_array(correction)
    centre, side, zone = model.expect(ok, base, correction)
    error = (distance[ok].view("i4") - centre) * side
    return out + b"".join(pack_array(error[zone == j]) for j in range(5))


def unpack_injection(r, t, s, gates, transit_id, error_al) -> np.ndarray:
    ok = np.isfinite(error_al)
    ok[:, 0] = False
    ok.flat[unpack_array(r, "u4")] ^= True
    distance = np.empty_like(s)
    distance[~ok] = unpack_array(r, "u4").view("f4")
    model = _Injection(t, s, gates, transit_id)
    base = unpack_array(r, "i2").reshape(len(model.first), 10)
    centre, side, zone = model.expect(ok, base, unpack_array(r, "i2"))
    error = np.empty(len(centre), "i4")
    for j in range(5):
        error[zone == j] = unpack_array(r, "i4")
    distance[ok] = (centre + error * side).view("f4")
    return distance
