"""Constants of Gaia's focal plane.

A transit crosses the sky mapper (slot 0) and nine CCDs of the astrometric field
(slots 1 to 9). The charge moves with the image, one pixel per ``PIXEL_TIME``. Bright
stars use a gate that shortens the exposure and so moves its mean time.
"""

from __future__ import annotations

import numpy as np

# Charge transfer period in ns of barycentric coordinate time.
PIXEL_TIME = 982800.01378

# Change of the observation time per gate, in ns.
GATE_DELAY = 1000 * np.array(
    [0, 0, 0, 0, 2201100, 0, 0, 2145440, 2082530, 1956720, 1705130, 1201940, 783290], dtype="i8"
)

# Files count the fraction of a pixel in 2^-18 steps, and in steps twice as wide after
# each of these times.
GRID_CHANGES = [154456050000000000, 188224800000000000, 255762300000000000]

# Error word that the sky mapper holds for an image without a fit: 1000 radians in mas.
UNFITTED = np.float32(206264800).view("u4")

# Both fields of view times eight detector rows: ``8 * preceding + row``.
GROUPS = 16

# The clock of a detector is fitted per slot of 2^39 ns, about nine minutes.
SLOT_BITS = 39


def gate_delays(gates: np.ndarray) -> np.ndarray:
    """Time shift of every slot. The sky mapper has no gates."""
    delay = GATE_DELAY[gates]
    delay[:, 0] = 0
    return delay


def sky_fields(transit_id: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Field of view (true for the one with the shorter way from sky mapper to AF1) and row."""
    return (t[:, 1] - t[:, 0]) < 8_000_000_000, ((transit_id >> 12) & 7).astype("i4")
