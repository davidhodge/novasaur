"""The default level: every column is predicted from nearby rows and from other columns."""

from __future__ import annotations

from functools import partial

import numpy as np

from .. import centroid_error, pixel_clock, scan_angles, windows
from ..decoder import Decoder, brightness_class, finished, section, valid_rows
from ..focal_plane import sky_fields
from ..layout import VALID_ONLY, WITH_COLOUR, EpochFile, join_controls, pack_numbers
from ..positions import Rows
from ..sky import source_inputs
from ..streams import ZSTD_TIGHT, blob, read_blob, zstd
from ..tasks import run_all
from ..times import pack_times, unpack_times
from . import colours, errors
from .positions import StandardPositions
from .times import DriftChain

CATALOGUE = WITH_COLOUR


def position_rows(a, valid, **catalogue) -> Rows:
    """Inputs of the position codec for one row group. ``a`` maps columns to its rows."""
    angle, t, source, factor_al, factor_ac, correction = source_inputs(a, valid, catalogue.pop("source"))
    return Rows(
        angle=angle, t=t, source=source, factor_al=factor_al, factor_ac=factor_ac, correction=correction,
        zeta=valid_rows(a[9], valid), gates=a[32], window=a[36], rate=a[34], transit_id=a[2], **catalogue,
    )


def group_slices(lengths, valid) -> list[tuple[slice, slice]]:
    """Row range of each row group in full columns and in those of transits with a scan angle."""
    out, at, v = [], 0, 0
    for n in lengths:
        count = int(valid[at : at + n].sum())
        out.append((slice(at, at + n), slice(v, v + count)))
        at, v = at + n, v + count
    return out


def encode(file: EpochFile) -> list[bytes]:
    """The body of a packet."""
    a = file.columns
    source, ra, dec, g_mag, g_class, colour = (file.catalogue[i] for i, _ in CATALOGUE)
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
            g_class=g_class[rows], colour=colour[rows],
        )
        return blob(StandardPositions(inputs).pack(a[16][rows], a[18][rows]))

    def pack_colours():
        columns = m, gates, transit_id, t, zeta, rate, a[36], g_class
        first, shift = colours.pack_colours(a[12], error_al, *columns)
        second, _ = colours.pack_colours(a[13], a[29], *columns, shift=shift)
        return blob(first) + blob(second)

    def small():
        return {
            "mask": windows.pack_mask(m),
            "rows": windows.pack_rows(f, row),
            "gates": windows.pack_gates(gates),
            "windows": windows.pack_windows(a[36], t, f, row, a[9], rate, m, transit_id),
            "transit_ids": windows.pack_transit_ids(transit_id, t, f, row),
        }

    # Every stream depends only on input columns, so any order gives the same packet. The
    # longest go first: a long stream that starts last would leave the other threads idle.
    parts = group_slices(file.lengths, valid)
    longest_first = sorted(range(len(parts)), key=lambda j: -file.lengths[j])
    jobs = {("positions", j): partial(pack_positions, *parts[j]) for j in longest_first}
    jobs |= {
        "error_al": lambda: blob(errors.pack_error_al(error_al, m, gates, group, g_mag, colour)),
        "times": lambda: pack_times(t, gates, f, row, ra, dec, DriftChain(brightness_class(error_al), error_al)),
        "colours": pack_colours,
        "layout": lambda: blob(zstd(join_controls(file.lengths, file.controls), ZSTD_TIGHT)),
        "angles": lambda: scan_angles.pack_angles(t, ra, dec, m, a[8]),
        "fractions": lambda: pixel_clock.pack_fractions(t, a[35]),
        "centroid_error": lambda: blob(centroid_error.pack_centroid_error(
            a[19], error_al, m, gates, transit_id, t, zeta, g_mag, rate
        )),
        "error_ac": lambda: blob(errors.pack_error_ac(a[29], errors.ErrorInputs(
            error_al, t, a[8], zeta, gates, a[36], rate, a[35], transit_id, g_mag, g_class, colour
        ))),
        "small": small,
        "injection": lambda: pixel_clock.pack_injection(t, a[35], gates, transit_id, a[33], error_al),
        "zeta": lambda: scan_angles.pack_zeta(t, a[8], ra, dec, m, a[9]),
        "rate": lambda: windows.pack_rate(t[:, 0], rate, row),
        "observer": lambda: scan_angles.pack_observer(
            t, a[8], ra, dec, m, np.stack([a[7], a[10], a[11]], axis=1)
        ),
    }
    done = run_all(jobs)
    done |= done.pop("small")
    return [
        done["layout"], pack_numbers(file.numbers),
        *(done[name] for name in (
            "mask", "rows", "gates", "error_al", "times", "angles", "zeta", "rate", "windows",
            "transit_ids", "fractions", "injection", "observer",
        )),
        *(done["positions", j] for j in range(len(parts))),
        *(done[name] for name in ("error_ac", "centroid_error", "colours")),
    ]


class StandardDecoder(Decoder):
    by_group = (16, 18)
    owner = {32: "head", 10: 7, 11: 7}

    def plan(self) -> None:
        add, a, x, s, r = self.graph.add, self.a, self.x, self.s, self.r
        groups = range(len(self.layout.lengths))

        def head():
            self.read_catalogue()
            x["f"], x["row"] = windows.unpack_rows(r, self.n)
            x["group"] = x["f"].astype("i4") * 8 + x["row"]
            a[32] = windows.unpack_gates(r, self.n)
            s["error_al"] = read_blob(r)

        def error_al():
            a[28] = errors.unpack_error_al(
                s.pop("error_al"), x["m"], a[32], x["group"], x["g_mag"], x["colour"]
            )

        def times():
            chain = DriftChain(brightness_class(a[28]), a[28])
            a[6] = unpack_times(r, a[32], x["f"], x["row"], x["ra"], x["dec"], chain)

        def split():
            # Every stream after the scan angles has a fixed number of blobs,
            # so all of them can be located before any is decoded.
            x["angles"] = scan_angles.read_angle_streams(r)
            for name, lead, blobs in (
                ("zeta", 0, 8), ("rate", 1, 8), ("windows", 384, 4), ("transit_ids", 0, 6),
                ("fractions", 4, 18), ("injection", 0, 9), ("observer", 0, 3),
            ):
                s[name] = section(r, lead, blobs)
            for j in groups:
                s["positions", j] = read_blob(r)
            for name in ("error_ac", "centroid_error", "colour_al", "colour_ac"):
                s[name] = read_blob(r)
            self.check_end()

        def angles():
            a[8] = scan_angles.restore_angles(x.pop("angles"), a[6], x["ra"], x["dec"], x["m"])

        def zeta():
            stream = s.pop("zeta")
            a[9] = scan_angles.unpack_zeta(stream, a[6], a[8], x["ra"], x["dec"], x["m"])
            finished(stream)
            x["zeta"] = valid_rows(a[9], x["valid"])

        def rate():
            stream = s.pop("rate")
            a[34] = windows.unpack_rate(stream, a[6][:, 0], x["row"])
            finished(stream)

        def fractions():
            stream = s.pop("fractions")
            a[35] = pixel_clock.unpack_fractions(stream, a[6])
            finished(stream)

        def injection():
            stream = s.pop("injection")
            a[33] = pixel_clock.unpack_injection(stream, a[6], a[35], a[32], a[2], a[28])
            finished(stream)

        def observer():
            stream = s.pop("observer")
            a[7], a[10], a[11] = scan_angles.unpack_observer(stream, a[6], a[8], x["ra"], x["dec"], x["m"])
            finished(stream)

        def positions(j):
            rows = slice(self.cuts[j], self.cuts[j + 1])
            part = {i: self.rows(i, j) for i in (2, 6, 7, 8, 9, 10, 11, 32, 34, 36)}
            catalogue = {name: x[name][rows] for name in ("source", "ra", "dec", "g_mag", "g_class", "colour")}
            codec = StandardPositions(position_rows(part, x["valid"][rows], **catalogue))
            self.parts[16, j], self.parts[18, j] = codec.unpack(s.pop(("positions", j)))

        def error_ac():
            a[29] = errors.unpack_error_ac(s.pop("error_ac"), errors.ErrorInputs(
                a[28], a[6], a[8], x["zeta"], a[32], a[36], a[34], a[35], a[2], x["g_mag"], x["g_class"],
                x["colour"],
            ))

        def errors_of_centroid():
            a[19] = centroid_error.unpack_centroid_error(
                s.pop("centroid_error"), a[28], x["m"], a[32], a[2], a[6], x["zeta"], x["g_mag"], a[34]
            )

        def columns():
            return x["m"], a[32], a[2], a[6], x["zeta"], a[34], a[36], x["g_class"]

        def colour_al():
            a[12], x["shift"] = colours.unpack_colours(s.pop("colour_al"), a[28], *columns())

        def colour_ac():
            a[13], _ = colours.unpack_colours(s.pop("colour_ac"), a[29], *columns(), shift=x.pop("shift"))

        add("head", head, (), 99)
        add(28, error_al, ("head",), 98)
        add(6, times, (28,), 97)
        add("split", split, (6,), 96)
        add(8, angles, ("split",), 95)
        add(9, zeta, (8,), 94)
        add(34, rate, ("split",), 93)
        add(36, self.windows, (9, 34), 92)
        add(2, self.transit_ids, (36,), 91)
        add(7, observer, (8,), 90)
        add(35, fractions, ("split",), 89)
        add(33, injection, (2, 35), 60)
        for j in groups:
            add(("group", j), partial(positions, j), (2, 7), 80)
        add(29, error_ac, (2, 35), 75)
        add(12, colour_al, (2,), 74)
        add(13, colour_ac, (12, 29), 73)
        add(19, errors_of_centroid, (2,), 72)
