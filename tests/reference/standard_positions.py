"""``standard.positions``: offsets of the default level, as NumPy computed them."""

from __future__ import annotations

import numpy as np

from novasaur import _novasaur_rs as _rs

from novasaur.gaia.arithmetic import RAD2DEG, argsort, log2, runs, solve
from novasaur.gaia.motion import SCAN_RATE, YEAR_S, distance_scale, scaled_forecast, transit_motion
from novasaur.gaia.positions import PositionCodec, anchors
from novasaur.gaia.sky import MAS, fit_sources, source_terms
from novasaur.gaia.streams import (
    pack_array_tight,
    unpack_array,
    unzigzag16,
    unzigzag64,
    zigzag16,
    zigzag64,
)

# Order of the primary coordinates: from AF5 to both ends of the field.
_CCDS = (5, 4, 3, 2, 1, 6, 7, 8, 9)


# Source model ---------------------------------------------------------------


def _refine(rows, ac, al, model, motion):
    """Correct the across-scan fits for the motion terms.

    Returns single-precision coefficients and further digits in units of 2^-26.
    """
    al_terms, terms, ok = source_terms(rows.angle, rows.t, rows.factor_al, rows.factor_ac, rows.correction)
    starts, star = runs(rows.source)
    model_al = np.sum(al_terms * model[star], axis=1)
    d = al[:, 5] - model_al
    tilt = motion["tilt"] - motion["drift"] * (rows.t[:, 5] - rows.t[:, 4]) * 1e-9 * motion["speed"]
    bend = (tilt + motion["curve"] * d) * d
    y = (ac[:, 5] - bend) * (1 - distance_scale(rows, model[star, 2].astype("f8")))
    good = ok & (rows.g_class >= 2) & np.isfinite(y)
    y[~good] = 0.0
    terms[~good] = 0.0
    r = y - np.sum(terms * model[star], axis=1)
    w = 1.0 / np.maximum(1.0, abs(r) / 2.0e-5)
    gram_terms = terms[:, :, None] * terms[:, None, :]
    rhs_terms = r[:, None] * terms
    for _ in range(3):
        gram = np.add.reduceat(gram_terms * w[:, None, None], starts, axis=0)
        rhs = np.add.reduceat(rhs_terms * w[:, None], starts, axis=0)
        change = solve(gram + 1.0e-9 * np.eye(3), rhs)
        rest = r - np.sum(terms * change[star], axis=1)
        w = 1.0 / np.maximum(1.0, abs(rest) / 1.2e-7)
    fine = model.astype("f8") + change
    coarse = fine.astype("f4")
    digits = np.rint((fine - coarse.astype("f8")) * 2.0**26)
    return coarse, np.clip(digits, -32768, 32767).astype("i2")


# Tags of the rotation --------------------------------------------------------


def _smooth(j, undo=False):
    """Differences to the mean of the previous six values, in blocks of 64.

    The first value of a block refers to the first value of the block before.
    """
    n = len(j)
    x = np.zeros(((n + 63) // 64, 64), "i2")
    x.ravel()[:n] = j
    if undo:
        x[:, 0] = np.cumsum(x[:, 0], dtype="i4")
        for h in range(1, min(64, n)):
            x[:, h] += np.rint(x[:, max(0, h - 6) : h].mean(axis=1)).astype("i2")
    else:
        p = np.cumsum(x, axis=1, dtype="i2")
        p[:, 6:] -= p[:, :-6].copy()
        x[:, 1:] -= np.rint(p[:, :-1] / np.minimum(np.arange(1, 64), 6)).astype("i2")
        x[1:, 0] -= x[:-1, 0].copy()
    return x.ravel()[:n]


def _possible_step(angle):
    """The neighbour of the angle in radians that gives the same angle in degrees, if any."""
    radians = angle / RAD2DEG
    up = np.nextafter(radians, np.inf) * RAD2DEG == angle
    down = np.nextafter(radians, -np.inf) * RAD2DEG == angle
    return np.where(up, 1, np.where(down, 2, 0)).astype("u1")


# Primary coordinate ---------------------------------------------------------


def _dense_rank(key):
    """Rank of each integer key among the distinct keys, and their number."""
    return _rs.dense_rank(np.ascontiguousarray(key, dtype="i8"))


def _cell_rank(row, x, step):
    """Rank of the detector row and the cell of ``step`` pixels that holds ``x``."""
    key = row * 4096 + x // step
    if np.isfinite(key).all() and (abs(key) < 2.0**62).all():
        return _dense_rank(key.astype("i8"))
    inv = np.unique(key, return_inverse=True)[1]
    return inv.astype("i8"), int(inv.max(initial=-1)) + 1


class _Distortion:
    """What displaces the images of one CCD against the CCD before it.

    A low-rank distortion per scan, the fixed response of each detector cell, and a
    slowly varying attitude correction. The coefficients are stored in steps of 1/64.
    """

    def __init__(self, t5, window, group, colour, g_mag):
        n = self.n = len(t5)
        x = window * 0.001 - 1
        terms = np.column_stack((np.ones(n), x, x * x, (colour - 1.45) * 4, (g_mag - 18.0) * 0.2))
        self.blocks = [
            (*_dense_rank((t5 >> 41) * 16 + group), terms, np.array([0.0001, 0.005, 0.1, 0.1, 0.1])),
            (*_cell_rank(group & 7, window, 12), None, np.array([0.1])),
            (*_dense_rank(t5 // 1800000000), None, np.array([0.1])),
        ]

    def _predict(self, coefs, centre):
        return _rs.group_predict(self.blocks, coefs, self.n, float(centre / 64.0))

    def fit(self, target, damping):
        """The stream of the coefficients and the predicted displacements."""
        centre = np.int64(np.rint(np.median(target) * 64.0)) if self.n else np.int64(0)
        y = np.clip(target - centre / 64.0, -400.0, 400.0)
        out = pack_array_tight(zigzag64(np.array([centre], "i8")))
        coefs = []
        for a in _rs.robust_fit(self.blocks, y, damping, [50.0, 0.32, 0.13, 0.08]):
            q = np.clip(np.rint(a * 64.0), -2147483647, 2147483647).astype("i4")
            out += pack_array_tight(q.T)
            coefs.append(q / 64.0)
        return out, self._predict(coefs, centre)

    def read(self, r):
        centre = unzigzag64(unpack_array(r, "u8"))[0]
        coefs = []
        for *_, ridge in self.blocks:
            q = unpack_array(r, "i4").astype("f8")
            coefs.append(np.ascontiguousarray(q.reshape(len(ridge), -1).T) / 64.0)
        return self._predict(coefs, centre)


# Codec ----------------------------------------------------------------------


class StandardPositions(PositionCodec):
    def fit(self, al, ac) -> bytes:
        rows = self.rows
        model = fit_sources(*rows.sources, ac)
        self.motion = transit_motion(rows)
        coarse, digits = _refine(rows, ac, al, model, self.motion)
        self._set_model(coarse, digits)
        return pack_array_tight(coarse.T.copy()) + pack_array_tight(zigzag16(digits.T.copy()))

    def read_model(self, r) -> None:
        coarse = unpack_array(r, "f4").reshape(3, -1).T.copy()
        digits = unzigzag16(unpack_array(r, "u2")).reshape(3, -1).T.copy()
        self._set_model(coarse, digits)
        self.motion = None

    def _set_model(self, coarse, digits):
        self.model = coarse.astype("f8") + digits * 2.0**-26
        self.forecast = scaled_forecast(self.rows, self.model)

    def pack_tags(self, divisor, step, angle) -> bytes:
        out = pack_array_tight(zigzag16(_smooth(divisor)))
        # The step is only free where both neighbours round to the same angle in
        # degrees. Files of another producer may not follow this.
        possible = _possible_step(angle)
        if np.all((step == 0) | (step == possible)):
            return out + b"\x01" + pack_array_tight((step[possible != 0] != 0).astype("u2"))
        return out + b"\x00" + pack_array_tight(step)

    def unpack_tags(self, r, angle):
        divisor = _smooth(unzigzag16(unpack_array(r, "u2")).astype("i1"), undo=True).astype("i1")
        plain = r.read(1) == b"\x00"
        step = unpack_array(r, "u2").astype("u1")
        if not plain:
            possible = _possible_step(angle)
            possible[possible != 0] *= step
            step = possible
        return divisor, step

    # Primary coordinate.

    def _primary(self, y, part):
        """Predict the CCDs one by one from the offsets of the CCD before.

        ``part`` codes the coefficients and residuals: it returns the displacements and
        completes ``y``.
        """
        rows, v, n = self.rows, self.v, len(self.v)
        window = rows.window.astype("f8")
        group = (rows.transit_id >> 12) & 15
        colour = np.nan_to_num(rows.colour.astype("f8"), nan=1.45)
        g_mag = np.nan_to_num(rows.g_mag.astype("f8"), nan=18.0)
        g_class, ungated = rows.g_class, self.geometry.ungated
        lattice = (*self.lattice, MAS)
        previous = np.full(n, -1, dtype="i4")
        known = at_af5 = np.zeros(n)
        for c in _CCDS:
            if c == 6:
                # Start again from AF5 for the other half of the field.
                previous = np.where(v[:, 5], 5, -1)
                known = at_af5
            i = np.flatnonzero(v[:, c])
            ref = c + 1 if c < 5 else c - 1
            chained = (previous[i] == ref) & (c != 5)
            j = i[chained]
            al = self.forecast[1][i, c].copy()
            if len(j):
                moved = SCAN_RATE * (ungated[j, c] - ungated[j, ref])
                model = _Distortion(rows.t[j, 5], window[j, c], group[j], colour[j], g_mag[j])

                def target():
                    return _rs.al_from_lattice(lattice, y, j, c) - known[j] - moved

                al[chained] = known[j] + moved + part.displacement(model, target, g_class[j])
            expected = _rs.lattice_from_al(lattice, al, i, c)
            # Group residuals by their expected precision. The order uses only the
            # reconstructed powers of two and existing detector data.
            scale = np.where(self.use[i, c], self.qy[i], self.qx[i])
            order = argsort(
                log2(scale) * 8 + (~chained) * 128 + (g_class[i] < 2) * 64
                + np.minimum(7, np.abs(g_mag[i] - 16))
            )
            part.residuals(y, i, c, expected, order)
            known[i] = _rs.al_from_lattice(lattice, y, i, c)
            previous[i] = c
            if c == 5:
                at_af5 = known.copy()

    def pack_primary(self, y) -> bytes:
        writer = _Writer()
        self._primary(y, writer)
        return bytes(writer.out)

    def unpack_primary(self, r) -> np.ndarray:
        y = np.zeros_like(self.rows.t)
        self._primary(y, _Reader(r))
        return y

    # Secondary coordinate.

    def predict_secondary(self, y, x, undo: bool) -> np.ndarray:
        """Follow the across-scan offsets with a running ridge line over the decoded CCDs."""
        rows = self.rows
        if self.motion is None:
            self.motion = transit_motion(rows)
        star = np.ascontiguousarray(self.model[runs(rows.source)[1]], dtype="f8")
        names = "growth", "across", "tilt", "drift", "speed", "curve"
        terms = (np.ascontiguousarray(self.motion[name], dtype="f8") for name in names)
        return _rs.position_centre(
            (*self.lattice, MAS), self.forecast[1], rows.t, self.v, y, x,
            (anchors(self.v)[0], star, *terms), YEAR_S, False, undo,
        )

    def secondary_streams(self):
        """Independent measurements in bright windows are much wider than calculated positions."""
        bright = (self.rows.g_class < 2)[:, None]
        anchor = np.arange(10) == anchors(self.v)[0][:, None]
        for part in (self.v & bright, self.v & ~bright & anchor, self.v & ~bright & ~anchor):
            part[:, 0] = False
            for use in (True, False):
                yield part & (self.use == use)


class _Writer:
    def __init__(self):
        self.out = bytearray()

    def displacement(self, model, target, g_class):
        stream, expected = model.fit(target(), np.where(g_class < 2, 0.02, 1.0))
        self.out += stream
        return expected

    def residuals(self, y, i, c, expected, order):
        self.out += pack_array_tight(zigzag64((y[i, c] - expected)[order]))


class _Reader:
    def __init__(self, r):
        self.r = r

    def displacement(self, model, target, g_class):
        return model.read(self.r)

    def residuals(self, y, i, c, expected, order):
        value = expected.copy()
        value[order] += unzigzag64(unpack_array(self.r, "u8"))
        y[i, c] = value
