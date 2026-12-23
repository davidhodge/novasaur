"""Codec for files in which a source has no ``nu_eff_used_in_astrometry``."""

from __future__ import annotations

from functools import partial

import numpy as np

from .. import scan_angles, windows
from ..decoder import Decoder, brightness_class, valid_rows
from ..focal_plane import sky_fields
from ..layout import CATALOGUE, VALID_ONLY, EpochFile, join_controls, pack_numbers
from ..standard.codec import group_slices, position_rows
from ..streams import ZSTD_TIGHT, blob, read_blob, zstd
from ..tasks import run_all
from ..times import pack_times, unpack_times
from . import colours, detector, errors
from .positions import FallbackPositions
from .times import NeighbourChain

__all__ = ["CATALOGUE", "MissingColourDecoder", "encode"]


def _chain(error_al):
    # Part of the format: NumPy's logarithm, not the portable one.
    return NeighbourChain(brightness_class(error_al, np.log2))


def encode(file: EpochFile) -> list[bytes]:
    """The body of a packet."""
    a = file.columns
    source, ra, dec, g_mag, g_class = (file.catalogue[i] for i, _ in CATALOGUE)
    m = np.isfinite(a[8])
    valid = m.any(1)
    f, row = sky_fields(a[2], a[6])
    group = f.astype("i4") * 8 + row
    zeta = valid_rows(a[9], valid)
    t, gates, transit_id, rate, error_al = a[6], a[32], a[2], a[34], a[28]

    def pack_positions(rows, short):
        part = {i: a[i][short if i in VALID_ONLY else rows] for i in (2, 6, 7, 8, 9, 10, 11, 32, 34, 36)}
        inputs = position_rows(
            part, valid[rows], source=source[rows], ra=ra[rows], dec=dec[rows], g_mag=g_mag[rows],
            g_class=g_class[rows], colour=None,
        )
        return blob(FallbackPositions(inputs).pack(a[16][rows], a[18][rows]))

    def pack_colours():
        columns = m, gates, transit_id, t, zeta, rate, a[36], g_class
        first, shift = colours.pack_colours(a[12], error_al, *columns)
        second, _ = colours.pack_colours(a[13], a[29], *columns, shift=shift)
        return blob(first) + blob(second)

    def small():
        return b"".join((
            scan_angles.pack_zeta(t, a[8], ra, dec, m, a[9]),
            windows.pack_rate_stream(t[:, 0], rate),
            detector.pack_windows(a[36], t, f, row, a[9], rate, m),
            detector.pack_transit_ids(t, a[36], gates, f, row, transit_id),
            detector.pack_fractions(t, a[35]),
            detector.pack_injection(t, a[35], gates, transit_id, a[33], m),
            scan_angles.pack_observer(t, a[8], ra, dec, m, np.stack([a[7], a[10], a[11]], axis=1)),
        ))

    parts = group_slices(file.lengths, valid)
    jobs = {
        "layout": lambda: blob(zstd(join_controls(file.lengths, file.controls), ZSTD_TIGHT)),
        **{("positions", j): partial(pack_positions, *part) for j, part in enumerate(parts)},
        "error_al": lambda: blob(errors.pack_error_al(error_al, m, gates, group, g_mag, source)),
        "colours": pack_colours,
        "angles": lambda: scan_angles.pack_angles(t, ra, dec, m, a[8]),
        "times": lambda: pack_times(t, gates, f, row, ra, dec, _chain(error_al)),
        "centroid_error": lambda: blob(
            errors.pack_centroid_error(a[19], error_al, m, gates, transit_id, t, zeta, g_mag)
        ),
        "error_ac": lambda: blob(errors.pack_error_ac(a[29], error_al, transit_id, g_mag, g_class)),
        "small": small,
    }
    done = run_all(jobs)
    return [
        done["layout"], pack_numbers(file.numbers), windows.pack_mask(m), windows.pack_rows(f, row),
        windows.pack_gates(gates), *(done[name] for name in ("error_al", "times", "angles", "small")),
        *(done["positions", j] for j in range(len(parts))),
        *(done[name] for name in ("error_ac", "centroid_error", "colours")),
    ]


class MissingColourDecoder(Decoder):
    by_group = (16, 18)
    owner = {i: "geometry" for i in (2, 6, 7, 8, 9, 10, 11, 33, 34, 35, 36)} | {28: "head", 32: "head"}

    def plan(self) -> None:
        add, a, x, s, r = self.graph.add, self.a, self.x, self.s, self.r
        groups = range(len(self.layout.lengths))

        def head():
            self.read_catalogue()
            x["f"], x["row"] = windows.unpack_rows(r, self.n)
            a[32] = windows.unpack_gates(r, self.n)
            group = x["f"].astype("i4") * 8 + x["row"]
            a[28] = errors.unpack_error_al(read_blob(r), x["m"], a[32], group, x["g_mag"], x["source"])

        def geometry():
            sky, f, row, m = (x["ra"], x["dec"]), x["f"], x["row"], x["m"]
            t = a[6] = unpack_times(r, a[32], f, row, *sky, _chain(a[28]))
            a[8] = scan_angles.unpack_angles(r, t, *sky, m)
            a[9] = scan_angles.unpack_zeta(r, t, a[8], *sky, m)
            a[34] = windows.unpack_rate_stream(r, t[:, 0])
            a[36] = detector.unpack_windows(r, t, f, row, a[9], a[34], m)
            a[2] = detector.unpack_transit_ids(r, t, a[36], a[32], f, row)
            a[35] = detector.unpack_fractions(r, t)
            a[33] = detector.unpack_injection(r, t, a[35], a[32], a[2], m)
            a[7], a[10], a[11] = scan_angles.unpack_observer(r, t, a[8], *sky, m)
            x["zeta"] = valid_rows(a[9], x["valid"])
            for j in groups:
                s["positions", j] = read_blob(r)
            for name in ("error_ac", "centroid_error", "colour_al", "colour_ac"):
                s[name] = read_blob(r)
            self.check_end()

        def positions(j):
            rows = slice(self.cuts[j], self.cuts[j + 1])
            part = {i: self.rows(i, j) for i in (2, 6, 7, 8, 9, 10, 11, 32, 34, 36)}
            catalogue = {name: x[name][rows] for name in ("source", "ra", "dec", "g_mag", "g_class")}
            codec = FallbackPositions(position_rows(part, x["valid"][rows], colour=None, **catalogue))
            self.parts[16, j], self.parts[18, j] = codec.unpack(s.pop(("positions", j)))

        def error_ac():
            a[29] = errors.unpack_error_ac(s.pop("error_ac"), a[28], a[2], x["g_mag"], x["g_class"])

        def errors_of_centroid():
            a[19] = errors.unpack_centroid_error(
                s.pop("centroid_error"), a[28], x["m"], a[32], a[2], a[6], x["zeta"], x["g_mag"]
            )

        def columns():
            return x["m"], a[32], a[2], a[6], x["zeta"], a[34], a[36], x["g_class"]

        def colour_al():
            a[12], x["shift"] = colours.unpack_colours(s.pop("colour_al"), a[28], *columns())

        def colour_ac():
            a[13], _ = colours.unpack_colours(s.pop("colour_ac"), a[29], *columns(), shift=x.pop("shift"))

        add("head", head, (), 99)
        add("geometry", geometry, ("head",), 98)
        for j in groups:
            add(("group", j), partial(positions, j), ("geometry",), 80)
        add(29, error_ac, ("geometry",), 75)
        add(12, colour_al, ("geometry",), 74)
        add(13, colour_ac, (12, 29), 73)
        add(19, errors_of_centroid, ("geometry",), 72)
