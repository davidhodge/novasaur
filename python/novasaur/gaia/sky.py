"""Directions on the sky and the five-parameter motion of a source."""

from __future__ import annotations

import numpy as np

from .arithmetic import DEG2RAD, RAD2DEG, runs, sincos, solve

# Julian year in ns, and the reference epoch J2017.5 in ns after J2010.
YEAR = 31557600000000000
EPOCH = 236682000000000000

# Milliarcseconds per radian.
MAS = 206264806.2470964


def tangent_axes(ra, dec) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors to the east and to the north at each position in degrees."""
    s, c = sincos(ra * DEG2RAD)
    sd, cd = sincos(dec * DEG2RAD)
    return np.column_stack((-s, c, np.zeros(len(s)))), np.column_stack((-c * sd, -s * sd, cd))


def central_ccd(m) -> np.ndarray:
    """The CCD nearest to the middle of the field that is valid in each row."""
    order = np.array([4, 3, 5, 2, 6, 1, 7, 8, 9, 0])
    return order[m[:, order].argmax(1)]


def scan_axes(angle):
    """Cosine and sine of the scan angle, and which of the two is larger."""
    s, c = sincos(angle / RAD2DEG)
    return c, s, np.abs(c) >= np.abs(s)


# Five-parameter motion ------------------------------------------------------


def source_inputs(a, valid, source):
    """First arguments of the functions below, from the columns ``a`` of a file.

    Parallax factors and the barycentric correction are NaN in rows without a scan angle.
    """
    p = np.full((3, len(valid)), np.nan, "f4")
    p[:, valid] = np.stack([a[10], a[11], a[7]])
    return a[8], a[6], source, *p


def source_terms(angle, t, factor_al, factor_ac, correction):
    """Along- and across-scan terms of proper motion and parallax for each transit.

    Also returns which rows have all of them. The others hold zeros.
    """
    years = ((t[:, 5] + correction) / (365.25 * 86400e9)) - 7.5
    s, c = sincos(angle[:, 5] * DEG2RAD)
    al = np.stack((-s * years, c * years, factor_al), axis=1)
    ac = np.stack((c * years, s * years, factor_ac), axis=1)
    ok = np.all(np.isfinite(al) & np.isfinite(ac), axis=1)
    al[~ok] = 0
    ac[~ok] = 0
    return al, ac, ok


def fit_sources(angle, t, source, factor_al, factor_ac, correction, ac):
    """Robust fit of the across-scan offsets at AF5 for every run of rows of one source."""
    _, terms, ok = source_terms(angle, t, factor_al, factor_ac, correction)
    starts, star = runs(source)
    offset = ac[:, 5]
    good = ok & np.isfinite(offset)
    terms[~good] = 0
    target = np.where(good, offset, 0)
    gram_terms = np.einsum("ij,ik->ijk", terms, terms)
    rhs_terms = terms * target[:, None]
    w = np.ones(len(terms))
    for _ in range(4):
        gram = np.add.reduceat(gram_terms * w[:, None, None], starts, axis=0)
        rhs = np.add.reduceat(rhs_terms * w[:, None], starts, axis=0)
        fit = solve(gram + 1e-12 * np.eye(3), rhs)
        residual = np.abs(target - np.sum(terms * fit[star], axis=1))
        w = 1.0 / np.maximum(1, residual / 3.0e-7)
    return fit.astype("f4")


def forecast(angle, t, source, factor_al, factor_ac, correction, fit):
    """Across- and along-scan offsets of every CCD from the fits of ``fit_sources``."""
    al, ac, _ = source_terms(angle, t, factor_al, factor_ac, correction)
    f = fit[runs(source)[1]]
    a = al[:, 0] * f[:, 0] + al[:, 1] * f[:, 1] + al[:, 2] * f[:, 2]
    b = ac[:, 0] * f[:, 0] + ac[:, 1] * f[:, 1] + ac[:, 2] * f[:, 2]
    turn = (angle - angle[:, 5:6]) * DEG2RAD
    turn[~np.isfinite(turn)] = 0.0
    return b[:, None] + turn * a[:, None], a[:, None] - turn * b[:, None]
