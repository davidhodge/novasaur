"""Chain of CCD times for passages without a spline of the attitude.

The strongest level predicts times from the attitude. Transits in passages that lack
one use the polynomial frame of the default level, with more terms: the motion of
each source, a smooth motion of the image within short windows, and every residual
coded at its own scale.
"""

from __future__ import annotations

import numpy as np

from ..arithmetic import crossed_fit, group_sum, groups, log2, row_sum, sincos
from ..sky import EPOCH, YEAR, tangent_axes
from ..standard.times import (
    CCD_POSITION,
    DRIFT_RIDGE,
    PLANE_STEPS,
    VARIANCE_FLOOR,
    Rows,
)
from ..streams import pack_adaptive, pack_array, unpack_adaptive, unpack_array
from ..times import AF5, CCD_ORDER, Chain, pack_lost, unpack_lost

# Nanoseconds in which the image moves by a milliarcsecond along the scan.
NS_PER_MAS = 16667
_WINDOW = 8_000_000_000
_STEP = 2048


def coder_scale(sigma):
    """Scale of the adaptive coder, in 1/256 octaves of a nanosecond, for a sigma in mas."""
    return np.rint(log2(np.clip(sigma, 1e-3, 1e9) * NS_PER_MAS) * 256).astype("i4")


class SourceChain(Chain):
    def __init__(self, brightness, error_al, source):
        super().__init__(brightness)
        self.error_al, self.source = error_al, source

    # AF5 ----------------------------------------------------------------------

    def _lead_model(self, frame):
        """Terms per slot and group, terms per source, and the context of every residual."""
        _, _, scan, size = groups(frame.slot.astype("i8") * 16 + frame.group)
        _, _, star, self.transits = groups(self.source)
        a, b, norm = frame.gradient(self.hypot)
        a, b = a / norm, b / norm

        def centred(z):
            return z - group_sum(scan, z)[scan] / size[scan]

        u = centred(-b * frame.x + a * frame.y) * 20
        within = frame.polynomial() + frame.offset[frame.group]
        t = (frame.slots[frame.slot] << 39) + within
        v = centred(within * 1.0e-11)
        x = np.stack((np.ones(len(scan)), u, v, v * v, v * v * v, u * v, u * u), axis=1)
        p, q = tangent_axes(frame.ra, frame.dec)
        z = p * a[:, None] + q * b[:, None]
        # Direction of the Sun, for the parallax.
        s, c = sincos(2 * np.pi * (t / YEAR + 100.0 / 360.0))
        years = (t - EPOCH) / YEAR
        parallax = z[:, 0] * c + (z[:, 1] * 0.91748 + z[:, 2] * 0.39778) * s
        motion = np.stack((a * years, b * years, parallax), 1)
        error5 = np.nan_to_num(self.error_al[:, AF5], nan=1e5)
        zone = np.clip(np.floor(log2(error5 + 0.2)), -2, 5).astype("i4")
        self.transits = self.transits[star]
        scale = coder_scale(error5.astype("f8") * 0.7 + 0.3)
        return x, scan, motion, star, scale, (zone + 2, np.minimum(self.transits, 15))

    @staticmethod
    def _lead_pred(x, scan, motion, star, by_scan, by_star):
        shift = row_sum(x * by_scan[scan]) / 32 + row_sum(motion * by_star[star]) / 8
        return np.rint(shift / 0.00006).astype("i8")

    def pack_lead(self, frame, error) -> bytes:
        x, scan, motion, star, scale, contexts = self._lead_model(frame)
        by_scan, by_star = crossed_fit(
            error * 0.00006,
            x,
            scan,
            motion,
            star,
            np.bincount(star),
            [12, 6, 4, 3, 2, 1.5, 1, 0.8, 0.6, 0.5],
            2,
        )
        by_scan, by_star = np.rint(by_scan * 32).astype("i8"), np.rint(by_star * 8).astype("i4")
        self.lead = error - self._lead_pred(x, scan, motion, star, by_scan, by_star)
        return pack_array(by_scan) + pack_array(by_star) + pack_adaptive(self.lead, scale, *contexts)

    def unpack_lead(self, frame, r) -> np.ndarray:
        x, scan, motion, star, scale, contexts = self._lead_model(frame)
        by_scan = unpack_array(r, "i8").reshape(-1, x.shape[1])
        by_star = unpack_array(r, "i4").reshape(-1, motion.shape[1])
        self.lead = unpack_adaptive(r, scale, *contexts)
        return self._lead_pred(x, scan, motion, star, by_scan, by_star) + self.lead

    # The other CCDs -------------------------------------------------------------

    def _steps(self, frame, rows, field, d):
        """Expected residuals, their sigma and the contexts per CCD. ``d`` may fill up in between."""
        variance, n = rows.variance, len(rows.t5)
        lead, transits = self.lead[frame.order], self.transits[frame.order]
        # The AF5 residual is a noisy prior on the shift that all CCDs share.
        prior = np.where(
            transits < 5, 0, 1 / (0.75**2 + 0.04 * variance[:, AF5] + (0.2 * lead / 16667.0) ** 2)
        )
        sw = 1 / variance[:, AF5] + prior
        sx, sy, sxx, sxy = np.zeros(n), -lead * prior, np.zeros(n), np.zeros(n)
        surprise = np.minimum(np.abs(lead) / (NS_PER_MAS * np.sqrt(variance[:, AF5] + 0.3)), 8.0)
        for index, c in enumerate(CCD_ORDER):
            z = CCD_POSITION[c]
            x_mean, y_mean = sx / sw, sy / sw
            spread = sxx - sx * x_mean + DRIFT_RIDGE
            gain = (sxy - sx * y_mean) / np.maximum(spread, 1e-8)
            expected = field[:, c] + np.rint(y_mean + (z - x_mean) * gain).astype("i8")
            sigma = np.sqrt(variance[:, c] + 1 / sw + (z - x_mean) ** 2 / spread)
            zone = np.clip(np.floor(log2(sigma)), -2, 5).astype("i4")
            k = rows.seen[:, c]
            level = np.clip(np.floor(log2(surprise / (index + 1) + 0.02) * 2) + 12, 0, 20)
            contexts = np.full(k.sum(), c), zone[k] + 2, level[k], np.minimum(transits[k], 15)
            yield c, expected, coder_scale(sigma[k]), contexts
            error = d[:, c] - expected
            surprise += np.where(k, np.minimum(np.abs(error) / (NS_PER_MAS * sigma), 8.0), 0.7)
            w = 1 / (variance[:, c] * (1 + (error / (NS_PER_MAS * 4 * sigma)) ** 2))
            y = d[:, c] - field[:, c]
            sw += w
            sx += w * z
            sxx += w * z**2
            sy += w * y
            sxy += w * y * z

    def pack(self, frame, d) -> bytes:
        rows = Rows(frame, self.error_al)
        planes = rows.fit_planes(d)
        out = bytearray(pack_array(planes))
        stream, clock = rows.pack_clock(d)
        out += stream
        field = _plane_field(rows, planes)
        windows = _Windows(frame, rows)
        waves, bends = windows.fit(d - field, rows.variance)
        out += pack_array(waves) + pack_array(bends)
        field += windows.motion(waves, bends)
        for c, expected, scale, contexts in self._steps(frame, rows, field, d):
            k = rows.seen[:, c]
            out += pack_adaptive((d[:, c] - expected)[k], scale, *contexts)
            base = rows.base[~k, c] + expected[~k]
            t = base + (d[:, c] - expected)[~k]
            out += pack_lost(base, rows.t5[~k], rows.gates[~k, c], clock[~k], t)
        return bytes(out)

    def unpack(self, frame, r) -> np.ndarray:
        rows = Rows(frame, self.error_al)
        planes = unpack_array(r, "i8").reshape(len(CCD_ORDER), 3, -1)
        clock = rows.unpack_clock(r)
        windows = _Windows(frame, rows)
        waves = unpack_array(r, "i8").reshape(len(CCD_ORDER), -1)
        bends = unpack_array(r, "i8").reshape(len(CCD_ORDER), -1)
        field = _plane_field(rows, planes) + windows.motion(waves, bends)
        d = np.zeros((len(rows.t5), 10), "i8")
        for c, expected, scale, contexts in self._steps(frame, rows, field, d):
            k = rows.seen[:, c]
            d[k, c] = expected[k] + unpack_adaptive(r, scale, *contexts)
            base = rows.base[~k, c] + expected[~k]
            t = unpack_lost(r, base, rows.t5[~k], rows.gates[~k, c], clock[~k])
            d[~k, c] = expected[~k] + (t - base)
        return d


def _plane_field(rows, planes):
    field = np.zeros_like(rows.base)
    for plane, c in zip(planes, CCD_ORDER):
        a, b, h = plane * PLANE_STEPS[:, None]
        k = rows.segment
        field[:, c] = np.rint(a[k] + b[k] * rows.x + h[k] * rows.dt).astype("i8")
    return field


class _Windows:
    """Motion that all images share within eight seconds, and the curved field of each row."""

    def __init__(self, frame, rows):
        window = rows.t5 // _WINDOW
        keys, at = np.unique(window, return_inverse=True)
        self.at, self.offset = at, rows.t5 / _WINDOW - window - 0.5
        left, right = np.maximum(at - 1, 0), np.minimum(at + 1, len(keys) - 1)
        self.left = np.where(keys[left] == window - 1, left, at)
        self.right = np.where(keys[right] == window + 1, right, at)
        self.bend = (20 * rows.x) ** 2
        self.group = frame.group[frame.order]

    def _smooth(self, wave):
        """Interpolate linearly between the centres of the windows."""
        towards = np.where(self.offset > 0, wave[self.right], wave[self.left])
        return wave[self.at] + abs(self.offset) * (towards - wave[self.at])

    def fit(self, d, variance):
        waves, bends = [], []
        for c in CCD_ORDER:
            y = d[:, c].astype("f8")
            s = variance[:, c] + variance[:, AF5] - 2 * VARIANCE_FLOOR + 0.02
            pred = 0.0
            for _ in range(3):
                w = 1 / (s + ((y - pred) / 20000) ** 2)
                norm = np.bincount(self.group, w * self.bend * self.bend) + 1.0e-8
                beta = np.bincount(self.group, w * self.bend * (y - pred)) / norm
                profile = self.bend * beta[self.group]
                wave = np.bincount(self.at, w * (y - profile)) / (np.bincount(self.at, w) + 0.5)
                pred = self._smooth(wave) + profile
            waves.append(np.rint(wave / _STEP).astype("i8"))
            bends.append(np.rint(beta / (_STEP * 0.5)).astype("i8"))
        return np.stack(waves), np.stack(bends)

    def motion(self, waves, bends):
        out = np.zeros((len(self.at), 10), "i8")
        for wave, bend, c in zip(waves, bends, CCD_ORDER):
            shift = self._smooth(wave) + self.bend * bend[self.group] * 0.5
            out[:, c] = np.rint(_STEP * shift).astype("i8")
        return out
