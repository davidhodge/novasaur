"""``standard.errors``: the error streams of the default level, as NumPy computed them."""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np

from novasaur import _novasaur_rs as _rs

from novasaur.gaia.arithmetic import (
    argsort,
    cos,
    exp2,
    least_squares,
    log2,
    pow10,
    sincos,
    weighted_sum,
)
from novasaur.gaia.focal_plane import GATE_DELAY, UNFITTED
from novasaur.gaia.streams import (
    NAN32,
    pack_array_tight,
    pack_bools,
    unpack_array,
    unpack_bools,
)

_PAGE = 32768

# Along-scan errors ----------------------------------------------------------
#
# The error of an image with F photons follows width * sqrt(F + B) / F, with B for the
# background and the read noise. The width depends on colour, CCD, detector row and gate.
# A robust fit calibrates this, and the errors of the CCDs already known add what is
# particular to the transit.

_CCDS = (4, 3, 2, 1, 5, 6, 7, 8, 9, 0)


class _ErrorModel:
    def __init__(self, gates, group, g_mag, colour):
        self.gates = gates
        self.g_mag = np.clip(np.nan_to_num(g_mag.astype("f8"), nan=18.0), 8.0, 22.0)
        x = (self.g_mag - 18.0).clip(-5, 4)
        background = pow10(0.4 * (x - 0.5))
        self.prior = 0.6643856 * x + 0.5 * log2(1.0 + background) - 0.8
        width = 1.45 / np.clip(np.nan_to_num(colour.astype("f8"), nan=1.45), 0.9, 2.2) - 1.0
        sky = background / (1 + background)
        saturation = np.minimum(np.maximum(0.0, 13.0 - self.g_mag), 5.0)
        terms = [self.prior, x, sky, width, saturation, np.zeros(len(x))]
        self.terms = terms, self.g_mag < 13, group.astype("i4")
        self.known: dict[int, np.ndarray] = {}

    def _excess(self, words, rows=slice(None)):
        """Error against the prior in octaves. Clipping keeps outliers out of the next CCD."""
        x = np.nan_to_num(words.view("f4").astype("f8"), nan=1.0)
        return log2(np.clip(x, 0.001, 250.0)) - self.prior[rows]

    def predict(self, c, j, sample=None, stream=None):
        """Expected words for rows ``j`` of CCD ``c``, and the stored coefficients.

        The coefficients are fitted to the ``sample``, or read from the ``stream``.
        """
        near = sorted(self.known, key=lambda k: abs(k - c))
        gates = [np.ascontiguousarray(self.gates[:, k], dtype="i4") for k in (c, near[0] if near else c)]
        code = None
        if sample is None:
            count = 58 + {0: 0, 1: 5, 2: 8}.get(len(near), 11)
            code = np.frombuffer(stream.read(2 * count), "<i2").astype("i2")
        code, z = _rs.error_response(*self.terms, gates, [self.known[k] for k in near], [], sample=sample, code=code)
        return exp2(np.clip(z[j], -100.0, 100.0)).astype("f4").view("u4"), code

    def sample(self, words, j):
        rows = j[:: max(1, len(j) // 20000)].copy()
        return rows, self._excess(words[rows], rows).clip(-3.0, 5.0)

    def learn(self, c, words, present):
        self.known[c] = np.where(present, self._excess(words).clip(-3.0, 5.0), 0.0)


def pack_error_al(error, m, gates, group, g_mag, colour) -> bytes:
    """Column ``ipd_error_al``. ``group`` is the field of view and detector row."""
    words = error.view("u4")
    missing = words == NAN32
    out = bytearray(pack_bools(missing[~m]) + pack_array_tight(np.flatnonzero(missing & m).astype("u8")))
    placeholder = words[:, 0] == UNFITTED
    out += pack_bools(placeholder)
    missing[:, 0] |= placeholder
    model = _ErrorModel(gates, group, g_mag, colour)
    for c in _CCDS:
        present = ~missing[:, c]
        j = np.flatnonzero(present)
        if not len(j):
            continue
        expected, code = model.predict(c, j, sample=model.sample(words[:, c], j))
        out += code.astype("<i2").tobytes()
        difference = (words[j, c] - expected).view("i4")
        out += pack_array_tight(difference[argsort(model.g_mag[j])], page_size=_PAGE)
        model.learn(c, words[:, c], present)
    return bytes(out)


def unpack_error_al(data, m, gates, group, g_mag, colour) -> np.ndarray:
    r = io.BytesIO(data)
    missing = np.zeros(m.shape, dtype=bool)
    missing[~m] = unpack_bools(r)
    missing.ravel()[unpack_array(r, "u8").astype(np.intp)] = True
    words = np.full(m.shape, NAN32, "u4")
    placeholder = unpack_bools(r)
    words[placeholder, 0] = UNFITTED
    missing[:, 0] |= placeholder
    model = _ErrorModel(gates, group, g_mag, colour)
    for c in _CCDS:
        present = ~missing[:, c]
        j = np.flatnonzero(present)
        if not len(j):
            continue
        expected, _ = model.predict(c, j, stream=r)
        order = argsort(model.g_mag[j])
        words[j[order], c] = expected[order] + unpack_array(r, "i4").view("u4")
        model.learn(c, words[:, c], present)
    assert not r.read(1)
    return words.view("f4")


# Across-scan errors ---------------------------------------------------------
#
# The ratio of both errors depends on magnitude, exposure, position and the motion of
# the image across the scan during the exposure. A linear fit in octaves predicts it.

# Mode byte of the stream. Only the model with the full set of terms is in use.
_FULL_MODEL = 2


def reference_time(t, m):
    """Time at the valid CCD closest to AF5, or at AF5 for rows without one."""
    out = np.zeros(len(t), dtype="i8")
    found = np.zeros(len(t), dtype=np.bool_)
    for c in (5, 4, 6, 3, 7, 2, 8, 1, 9, 0):
        use = ~found & m[:, c]
        out[use] = t[use, c]
        found |= use
    out[~found] = t[~found, 5]
    return out


def _octaves(x):
    return log2(np.where(np.isfinite(x) & (x > 0) & (x < 1e8), x, 1.0).astype("f8"))


@dataclass
class ErrorInputs:
    """Columns that the across-scan errors are predicted from."""

    error_al: np.ndarray
    t: np.ndarray
    angle: np.ndarray
    zeta: np.ndarray
    gates: np.ndarray
    window: np.ndarray
    rate: np.ndarray
    fraction: np.ndarray
    transit_id: np.ndarray
    g_mag: np.ndarray
    g_class: np.ndarray
    colour: np.ndarray


def _window_phase(x, i):
    """Offset of the image from the centre of its sky mapper window in pixels, and where it is known.

    The offsets of each detector row are calibrated by a line across the window. The fits
    use only the field angle, times and window positions, never the errors themselves.
    """
    group = (x.transit_id[i] >> 12) & 15
    rate = np.clip(np.nan_to_num(x.rate[i].astype("f8")), -1.2, 1.2)
    place = np.clip((np.nan_to_num(x.window[i, 0].astype("f8")) - 1000.0) / 1000.0, -1.0, 1.0)
    dt = (x.t[i, 0] - reference_time(x.t, np.isfinite(x.angle))[i]).astype("f8") * 1e-9
    offset = x.zeta[i].astype("f8") * (3600.0 / 0.1768) + rate * dt - x.window[i, 0].astype("f8")
    valid = np.isfinite(offset)
    phase = np.zeros_like(offset)
    k = group * 10
    ix = np.flatnonzero(valid)
    if not len(ix):
        return phase, valid
    ix = ix[argsort(k[ix])]
    cuts = np.r_[0, np.flatnonzero(np.diff(k[ix])) + 1, len(ix)]
    for low, high in zip(cuts[:-1], cuts[1:]):
        rows = ix[low:high]
        y = offset[rows] - np.median(offset[rows])
        ok = np.abs(y) < 3
        if not ok.any():
            continue
        px = place[rows]
        dx = px[ok] - px[ok].mean()
        slope = (dx * y[ok]).sum() / (1.0 + (dx * dx).sum())
        rest = y - slope * px
        phase[rows] = rest - rest[ok].mean()
    return phase, valid


def _terms(x, i, c, phase):
    """Along-scan errors in octaves and the terms of the linear model.

    ``phase`` is given for the sky mapper only.
    """
    sky_mapper = phase is not None
    al = _octaves(x.error_al[i, c])
    bright = x.g_class[i] < 2
    slope = (np.clip(np.nan_to_num(x.g_mag[i].astype("f8"), nan=18.0), 4.0, 23.0) - 16.0) / 4.0
    group = (x.transit_id[i] >> 12) & 15
    exposure = 4.42 - 2e-9 * GATE_DELAY[np.clip(x.gates[i, c], 0, 12)]
    g_class = np.clip(x.g_class[i], 0, 3)
    size = np.clip(al, -6, 10)
    out = [np.ones(len(i)), slope, slope**2, size * 0.25]
    if sky_mapper:
        out += [(g_class == k).astype(float) for k in (0, 1, 2)]
        out += [(g_class == k) * slope for k in (0, 1, 2)]
        out += [bright * size * 0.25]
    else:
        out += [bright * 0.0 + (g_class == 0), log2(exposure) / 4.0]
        out += [(c == k).astype(float) for k in range(1, 9)]
    rate = np.clip(np.nan_to_num(x.rate[i].astype("f8")), -1.2, 1.2)
    # Constant motion broadens an image by (rate * exposure)^2 / 12 in pixel variance.
    blur = 0.5 * log2(1.0 + (rate * exposure) ** 2 / (12.0 * 0.6**2))
    fraction = np.nan_to_num(x.fraction[i, c].astype("f8"), nan=0.5) - 0.5
    place = np.clip((np.nan_to_num(x.window[i, c].astype("f8")) - 1000.0) / 1000.0, -1.0, 1.0)
    out += [blur, blur**2, rate, fraction, 4 * fraction**2, place]
    if sky_mapper:
        offset, valid = phase
        s, k = sincos(np.pi * 0.5 * offset)
        s = s * valid * (~bright)
        k = k * valid * (~bright)
        k2 = cos(np.pi * offset) * valid * (~bright)
        out += [k, s, k2, valid * 1.0, k * blur, k * slope, s * (g_class == 2), k * (g_class == 2), k2 * blur]
        out += [
            blur * bright, blur**2 * bright, blur * slope, rate * bright, fraction * bright,
            4 * fraction**2 * bright,
        ]
    else:
        out += [blur * (g_class == 0), blur * place]
    out += [(group == k).astype(float) for k in range(1, 16) if k != 8]
    return al, out


class _RatioModel:
    """The linear model for the sky mapper or for the other CCDs."""

    def __init__(self, inputs, i, c, sky_mapper):
        self.inputs, self.i, self.c = inputs, i, c
        self.phase = _window_phase(inputs, i) if sky_mapper else None

    def terms(self, k):
        phase = self.phase and tuple(p[k] for p in self.phase)
        return _terms(self.inputs, self.i[k], self.c[k], phase)

    def fit(self, error):
        """Coefficients in steps of 1/2048 from at most 50000 values."""
        ok = np.flatnonzero(np.isfinite(error) & (error > 0) & (error < 1e8))
        ok = ok[:: max(1, (len(ok) + 49999) // 50000)]
        al, terms = self.terms(ok)
        y = np.clip(_octaves(error[ok]) - al, -4.0, 6.0)
        fit = least_squares(np.column_stack(terms), y, 2.0)
        return np.clip(np.rint(fit * 2048.0), -32768, 32767).astype("<i2")

    def size(self):
        return len(self.terms(slice(0, 0))[1])

    def predict(self, coefs, block=32768):
        """Evaluate in blocks: all terms at once would need several hundred bytes per value."""
        out = np.empty(len(self.i), "u4")
        for start in range(0, len(out), block):
            k = slice(start, start + block)
            al, terms = self.terms(k)
            z = weighted_sum(terms, [float(b) / 2048.0 for b in coefs], al)
            out[k] = exp2(np.clip(z, -100.0, 100.0)).astype("f4").view("u4")
        return out


def expected_kind(error_al, g_class):
    """Zero where an ordinary value is expected, else the expected special word.

    An error across the scan was fitted for bright stars, and in the sky mapper. The
    unfitted placeholder comes in pairs.
    """
    out = np.full(error_al.shape, NAN32, dtype="u4")
    out[:, 0] = np.where(error_al[:, 0].view("u4") == UNFITTED, UNFITTED, 0)
    out[:, 1:] = np.where((g_class[:, None] < 2) & np.isfinite(error_al[:, 1:]), 0, NAN32)
    return out


def _selections(words):
    """Positions of ordinary values: first those of the sky mapper, then the others."""
    i = np.flatnonzero(words[:, 0] == 0)
    yield i, np.zeros_like(i), True
    i, c = np.nonzero(words[:, 1:] == 0)
    yield i, c + 1, False


def pack_error_ac(error, inputs) -> bytes:
    """Column ``ipd_error_ac``."""
    words = error.view("u4")
    kind = expected_kind(inputs.error_al, inputs.g_class)
    odd = np.flatnonzero((kind != 0) & (kind != words))
    kind.ravel()[odd] = 0
    out = bytearray([_FULL_MODEL]) + pack_array_tight(odd.astype("u8"))
    for i, c, sky_mapper in _selections(kind):
        model = _RatioModel(inputs, i, c, sky_mapper)
        coefs = model.fit(error[i, c])
        out += coefs.tobytes()
        difference = (words[i, c] - model.predict(coefs)).view("i4")
        out += pack_array_tight(difference[argsort(inputs.g_mag[i])])
    return bytes(out)


def unpack_error_ac(data, inputs) -> np.ndarray:
    r = io.BytesIO(data)
    if r.read(1)[0] != _FULL_MODEL:
        raise ValueError("Unsupported stream of across-scan errors")
    words = expected_kind(inputs.error_al, inputs.g_class)
    words.ravel()[unpack_array(r, "u8")] = 0
    for i, c, sky_mapper in list(_selections(words)):
        model = _RatioModel(inputs, i, c, sky_mapper)
        expected = model.predict(np.frombuffer(r.read(2 * model.size()), dtype="<i2"))
        order = argsort(inputs.g_mag[i])
        words[i[order], c[order]] = expected[order] + unpack_array(r, "i4").view("u4")
    if r.read(1):
        raise ValueError("Unexpected bytes after the across-scan errors")
    return words.view("f4")
