"""How the apparent place of a star changes during a transit.

Gaia's own velocity, light deflection by the Sun and the parallax tilt the path of the
image across the field. All of it follows from the time, the scan angle, and the
barycentric correction and parallax factors, which give Gaia's position.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .arithmetic import DEG2RAD, argsort, cross, row_sum, runs, segment_sum, sincos
from .scan_angles import scan_frames
from .sky import MAS, central_ccd, forecast

YEAR_S = 365.25 * 86400
# Light travel time per astronomical unit in s.
AU_S = 499.0047838361564
# Nominal scan rate in mas per ns.
SCAN_RATE = 59955.65e-9


@dataclass
class SourceRows:
    """Transits in runs of the same source, with what the motion depends on.

    The last five columns are NaN for transits without a scan angle.
    """

    angle: np.ndarray
    t: np.ndarray
    source: np.ndarray
    ra: np.ndarray
    dec: np.ndarray
    factor_al: np.ndarray
    factor_ac: np.ndarray
    correction: np.ndarray
    zeta: np.ndarray
    rate: np.ndarray

    @property
    def sources(self):
        return self.angle, self.t, self.source, self.factor_al, self.factor_ac, self.correction


def _velocity(rows):
    """Gaia's velocity along the scan, across it and towards the star, in AU per s.

    The barycentric position is averaged in short clusters of transits and
    differentiated between neighbouring clusters. Without a neighbour, a circular orbit
    has to do.
    """
    i = np.arange(len(rows.t))
    k = central_ccd(np.isfinite(rows.angle))
    t = rows.t[i, k].astype("f8") * 1e-9
    frame = scan_frames(rows.angle[i, k], rows.ra, rows.dec)
    place = (
        frame[:, 0] * (rows.correction.astype("f8")[:, None] / (AU_S * 1e9))
        + frame[:, 1] * rows.factor_al[:, None] + frame[:, 2] * rows.factor_ac[:, None]
    )
    omega = 2 * np.pi / YEAR_S
    velocity = omega * cross(np.array([0.0, -0.397778, 0.917482]), place)
    good = np.flatnonzero(np.isfinite(place).all(1))
    if len(good) > 1:
        ix = good[argsort(t[good])]
        start = np.r_[0, 1 + np.flatnonzero(np.diff(t[ix]) > 500.0)]
        count = np.diff(np.r_[start, len(ix)])
        centre = np.column_stack([segment_sum(place[ix, a], start) for a in range(3)]) / count[:, None]
        epoch = segment_sum(t[ix], start) / count
        if len(start) > 1:
            dt = np.diff(epoch)
            j = np.arange(len(epoch)) + np.where(np.r_[np.inf, dt] < np.r_[dt, np.inf], -1, 1)
            d = (epoch[j] - epoch)[:, None]
            # The orbit bends between the clusters.
            bend = -(omega**2) * centre
            v = (centre[j] - centre) / d - bend * d * 0.5
            at = np.repeat(np.arange(len(start)), count)
            fine = v[at] + bend[at] * (t[ix] - epoch[at])[:, None]
            keep = np.abs(d[at, 0]) < 250000.0
            keep &= np.sqrt(row_sum((fine - velocity[ix]) ** 2)) < 0.2 * omega
            velocity[ix[keep]] = fine[keep]
    return tuple(np.nan_to_num(row_sum(velocity * frame[:, axis])) for axis in (1, 2, 0))


def transit_motion(rows) -> dict[str, np.ndarray]:
    """Terms per transit that do not depend on the source model."""
    zeta = np.nan_to_num(rows.zeta).astype("f8")
    along, across, radial = _velocity(rows)
    distance = rows.correction.astype("f8") / (AU_S * 1e9)
    r = np.sqrt(distance * distance + rows.factor_al.astype("f8") ** 2 + rows.factor_ac.astype("f8") ** 2)
    deflection = 1.974e-8 * rows.factor_al * rows.factor_ac / np.maximum(0.02, r * (r + distance) ** 2)
    degree = np.pi / 180
    return {
        "growth": 1 + radial * AU_S,
        "across": across,
        "tilt": -(zeta * degree * along * AU_S) + deflection - 0.5 * along * across * AU_S**2,
        "drift": np.nan_to_num(rows.rate).astype("f8") * (0.1768 / 3600) * degree,
        "speed": along * AU_S,
        "curve": 0.5 * zeta * degree / MAS,
    }


def distance_scale(rows, parallax):
    """Relative change of all offsets of a star because Gaia is closer to it or farther away."""
    return parallax * (rows.correction.astype("f8") / (AU_S * 1e9 * MAS))


def scaled_forecast(rows, model):
    """Across- and along-scan offsets of every CCD from the source model."""
    ac, al = forecast(*rows.sources, model)
    scale = distance_scale(rows, model[runs(rows.source)[1], 2])
    return ac * (1 + np.nan_to_num(scale[:, None])), al


def full_forecast(rows, model):
    """``scaled_forecast`` that also covers transits without a scan angle at AF5."""
    ac, al = forecast(*rows.sources, model)
    star = runs(rows.source)[1]
    scale = distance_scale(rows, model[star, 2])
    absent = ~np.isfinite(rows.angle[:, 5]) & np.isfinite(rows.angle[:, 1:]).any(axis=1)
    if np.any(absent):
        i = np.flatnonzero(absent)
        angle = rows.angle[i]
        first = 1 + np.argmax(np.isfinite(angle[:, 1:]), axis=1)
        k = np.arange(len(i))
        years = ((rows.t[i, first] + rows.correction[i]) / (365.25 * 86400e9)) - 7.5
        f = model[star[i]]
        s, c = sincos(angle[k, first] * DEG2RAD)
        b = (c * f[:, 0] + s * f[:, 1]) * years + f[:, 2] * rows.factor_ac[i]
        a = (c * f[:, 1] - s * f[:, 0]) * years + f[:, 2] * rows.factor_al[i]
        turn = np.nan_to_num((angle - angle[k, first, None]) * DEG2RAD)
        ac[i] = b[:, None] + turn * a[:, None]
        al[i] = a[:, None] - turn * b[:, None]
    return ac * (1 + np.nan_to_num(scale[:, None])), al
