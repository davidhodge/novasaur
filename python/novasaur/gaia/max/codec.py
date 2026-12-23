"""The ``max`` level: the attitude comes first and predicts most other columns.

The spline of the attitude, the spin phase and the field angles list the transits and
predict their times, and the image errors follow after the geometry. Both directions run
as a graph of tasks, so that independent columns are coded at the same time.
"""

from __future__ import annotations

import io

import numpy as np

from .. import centroid_error, pixel_clock, windows
from ..decoder import Decoder, finished, section, valid_rows
from ..focal_plane import sky_fields
from ..layout import WITH_COLOUR, EpochFile, join_controls, pack_numbers
from ..scan_angles import ANGLE_STREAMS
from ..streams import blob, lzma_pack, pack_array, read_blob, unpack_array
from ..tasks import Graph, get_threads
from . import (
    attitude,
    barycentre,
    ccd_times,
    colours,
    directions,
    duplicates,
    error_grid,
    field_angle,
    image_errors,
    spin_phase,
    transit_list,
)
from .field_angle import PRIORITY

CATALOGUE = WITH_COLOUR
# Shape of the stored magnitude law of the image errors.
_LAW = 10, -1
# Streams in packet order. The attitude and the position model come first: they list the
# transits and predict the times.
_STREAMS = (
    "mask", "attitude", "motion", "spin", "rows", "gates", "duplicates", "error_mask", "times",
    "angles", "observer", "zeta", "rate", "windows", "transit_ids", "fractions", "injection",
    "error_al", "positions", "error_ac", "centroid_error", "colour_al", "colour_ac",
)


# Shared by both directions ----------------------------------------------------


def _field(kept, a, m, source):
    """Field angles from the decoded spline, times and parallax factors."""
    v = m.any(1)
    ref = PRIORITY[np.argmax(m[:, PRIORITY], axis=1)]
    when = a[6][np.arange(len(m)), ref].astype("f8")
    when[v] += a[7].astype("f8")
    return field_angle.Field(kept["sp"], kept["ob"], a[6], m, when, a[11], source)


def _scene(track, a, keep, source):
    """Image geometry of the kept rows from everything decoded before the image errors.

    The coder changes parts of a scene, so each error column needs its own.
    """
    x, v = track
    return image_errors.Scene(
        a[6][keep], a[35][keep], a[36][keep], a[34][keep], x[keep], v[keep], source[keep], a[33][keep]
    )


def _images(x, a, k, flags):
    flags = flags and tuple(y[k] for y in flags)
    return image_errors.Static(
        x["g_mag"][k], x["colour"][k], a[32][k], x["fr"][k], x["g_class"][k], x["m"][k], flags
    )


def _time_inputs(x, a, k, rough, qb):
    return ccd_times.Input(
        k, x["m"], x["fr"], a[32], x["f"], x["row"], x["ra"], x["dec"], x["source"], x["g_mag"],
        x["colour"], x["g_class"], rough, qb,
    )  # fmt: skip


def _places(field, qv, a, ac):
    """Across-scan position, passage and kind of every row for the colour factors."""
    raw, v = colours.position(field, qv, a[6], ac, a[2])
    return colours.add_pixels(raw, v, field.start, a[6], a[36])


def _bright(g_class):
    """1 for the stars whose windows keep the across-scan direction."""
    return (g_class < 2).astype("i8")


# Encoder --------------------------------------------------------------------------


def encode(file: EpochFile) -> list[bytes]:
    """The body of a packet."""
    a = file.columns
    source, ra, dec, g_mag, g_class, colour = (file.catalogue[i] for i, _ in CATALOGUE)
    m = np.isfinite(a[8])
    valid = m.any(1)
    f, row = sky_fields(a[2], a[6])
    fr = ((f.astype("i8") << 3) | row.astype("i8")) << 12
    zeta_rows = valid_rows(a[9], valid)
    x = {
        "source": source, "ra": ra, "dec": dec, "g_mag": g_mag, "g_class": g_class, "colour": colour,
        "m": m, "f": f, "row": row, "fr": fr,
    }  # fmt: skip
    # The quality flags come out of the page layout, which both sides know.
    mode, flags = image_errors.open_mode(file.controls, file.lengths, len(CATALOGUE))
    s, st = {}, {}

    def small():
        s["layout"] = blob(lzma_pack(join_controls(file.lengths, file.controls)))
        s["mask"] = windows.pack_mask(m)
        s["gates"] = windows.pack_gates(a[32])

    def law():
        links = st["links"] = duplicates.find(a[2], m, (a[28], a[29], a[32], a[34]), a[6])
        k = links.keep
        images = st["images"] = _images(x, a, k, flags)
        mask, st["miss"], st["hold"] = image_errors.pack_mask(a[28][k], m[k], fr[k])
        coef = image_errors.fit_law(images, a[28][k], st["miss"], st["hold"])
        st["z"] = image_errors.law(images, coef)
        st["rough"] = image_errors.rough(st["z"], st["miss"], st["hold"])
        s["duplicates"] = duplicates.pack(links)
        s["error_mask"] = blob(mode + mask + pack_array(coef.ravel()))

    def angles():
        kept = st["kept"] = {}
        s["attitude"], s["angles"] = attitude.pack(a[6], ra, dec, m, a[8], kept)

    def zeta():
        kept = st["kept"]
        fa = _field(kept, a, m, source)
        ref = PRIORITY[np.argmax(m[:, PRIORITY], axis=1)]
        ac = a[18][np.arange(len(m)), ref][fa.rows]
        sight = barycentre.Sight(kept["sp"], kept["ob"], a[6], m, a[8])
        views = np.stack([a[10], a[11], a[7]], axis=1)
        s["motion"], s["zeta"], qv, qr, qb = field_angle.pack(
            fa, a[9], ac, ~kept["bad"][fa.v], sight, views
        )
        s["observer"] = barycentre.pack(sight, qv, qr, views)
        st["field"] = fa, qv, qb

    def track():
        st["track"] = field_angle.track(*st["field"], a[6])

    def spin():
        kept = st["kept"]
        kept["keys"] = ccd_times.Keys()
        st["phase"], *st["spin"] = spin_phase.encode(kept, a, g_mag, colour, g_class)
        s["spin"] = blob(st["phase"])

    def head():
        kept, (fa, qv, _), phase = st["kept"], st["field"], st["phase"]
        hd = st["head"] = attitude.Head(kept["sp"], kept["bad"], ra, dec)
        hd.vel = field_angle.velocity(hd.sp, qv)
        v, t5 = np.full(len(m), -1, "i8"), np.zeros(len(m), "i8")
        v[fa.rows] = np.where(kept["bad"][fa.v] | (phase[:1] != b"\x01"), -1, fa.v)
        t5[fa.rows] = fa.t
        st["passage"], st["t5"] = v, t5

    def rows():
        s["rows"] = transit_list.pack(
            st["head"], st["phase"], source, valid, st["passage"], st["t5"], f, row, a[2],
            np.nan_to_num(g_mag, nan=18.0),
        )  # fmt: skip

    def times():
        kept, links = st["kept"], st["links"]
        inputs = _time_inputs(x, a, links.keep, st["rough"], st["field"][2])
        s["times"] = ccd_times.pack(
            a[6], st["passage"], st["head"], st["phase"], kept.get("knots"), kept["keys"], inputs,
            a[16], st["track"][0], a[36],
        ) + duplicates.pack_time(links, a[6])  # fmt: skip

    def errors(across_scan):
        k, images = st["links"].keep, st["images"]
        scene = _scene(st["track"], a, k, source)
        if across_scan:
            s["error_ac"] = blob(image_errors.encode_ac(images, scene, st["z"], a[28][k], a[29][k]))
        else:
            s["error_al"] = blob(
                image_errors.encode_al(images, scene, st["z"], a[28][k], st["miss"], st["hold"])
            )

    def colour_factors():
        fa, qv, _ = st["field"]
        place, *where = _places(fa, qv, a, a[18])
        bright = _bright(g_class)
        across = np.where(np.isfinite(a[29]), a[13], np.float32(np.nan))
        first, seen, blur = colours.encode(
            a[12], np.isfinite(a[28]), np.uint32(0), place, *where, a[2], a[32], bright,
            gmag=g_mag, other=across,
        )  # fmt: skip
        second, _, _ = colours.encode(
            a[13], np.isfinite(a[29]), colours.blank_ac(bright), seen, *where, a[2], a[32], bright, sx=blur
        )
        s["colour_al"], s["colour_ac"] = blob(first), blob(second)

    def positions():
        s["positions"] = blob(
            directions.encode(a, g_mag, colour, g_class, ra, dec, source, st["spin"])
        )

    def errors_of_centroid():
        s["centroid_error"] = blob(
            centroid_error.pack_centroid_error(
                a[19], a[28], m, a[32], a[2], a[6], zeta_rows, g_mag, a[34], grid=error_grid.AL
            )
        )

    def rate():
        k = st["links"].keep
        s["rate"] = windows.pack_rate(a[6][k, 0], a[34][k], row[k])

    def window_positions():
        s["windows"] = windows.pack_windows(a[36], a[6], f, row, a[9], a[34], m, a[2])
        s["transit_ids"] = windows.pack_transit_ids(a[2], a[6], f, row)

    def fractions():
        s["fractions"] = pixel_clock.pack_fractions(a[6], a[35])

    def injection():
        # Only the missing values of the image errors matter to the injection distances.
        rough = st["links"].spread(st["rough"])
        s["injection"] = pixel_clock.pack_injection(a[6], a[35], a[32], a[2], a[33], rough)

    g = Graph(get_threads())
    g.add("law", law, (), 99)
    g.add("angles", angles, (), 98)
    g.add("zeta", zeta, ("angles",), 97)
    g.add("track", track, ("zeta",), 96)
    g.add("error_al", lambda: errors(False), ("law", "track"), 95)
    g.add("error_ac", lambda: errors(True), ("law", "track"), 94)
    g.add("positions", positions, ("spin",), 94)
    g.add("spin", spin, ("angles",), 93)
    g.add("colour_factors", colour_factors, ("zeta",), 92)
    g.add("head", head, ("zeta", "spin"), 91)
    g.add("rows", rows, ("head",), 90)
    g.add("times", times, ("head", "track", "law"), 89)
    g.add("fractions", fractions, (), 50)
    g.add("errors_of_centroid", errors_of_centroid, (), 50)
    g.add("small", small, (), 50)
    g.add("window_positions", window_positions, (), 50)
    g.add("rate", rate, ("law",), 50)
    g.add("injection", injection, ("law",), 50)
    g.run()
    return [s["layout"], pack_numbers(file.numbers), *(s[name] for name in _STREAMS)]


# Decoder --------------------------------------------------------------------------


class MaxDecoder(Decoder):
    owner = {32: "head", 10: 7, 11: 7, 18: 16}

    def plan(self) -> None:
        add, a, x, s, r = self.graph.add, self.a, self.x, self.s, self.r

        def head():
            self.read_catalogue()
            m, source, ra, dec = x["m"], x["source"], x["ra"], x["dec"]
            hd = x["head"] = attitude.unpack_head(r, ra, dec)
            x["qv"], x["qr"], x["qb"] = field_angle.unpack_head(r)
            hd.vel = field_angle.velocity(hd.sp, x["qv"])
            x["phase"] = read_blob(r)
            x["passage"], x["f"], x["row"] = transit_list.unpack(
                r, hd, x["phase"], source, x["valid"], np.nan_to_num(x["g_mag"], nan=18.0)
            )
            a[32] = windows.unpack_gates(r, self.n)
            x["fr"] = ((x["f"].astype("i8") << 3) | x["row"].astype("i8")) << 12
            links = x["links"] = duplicates.unpack(r, self.n)
            k = links.keep
            mask = io.BytesIO(read_blob(r))
            layout = self.layout
            flags = image_errors.read_mode(mask, layout.controls, layout.lengths, len(layout.catalogue))
            images = x["images"] = _images(x, a, k, flags)
            x["miss"], x["hold"] = image_errors.unpack_mask(mask, m[k], x["fr"][k])
            x["z"] = image_errors.law(images, unpack_array(mask, "i2").reshape(_LAW))
            x["rough"] = image_errors.rough(x["z"], x["miss"], x["hold"])

        def times():
            links = x["links"]
            inputs = _time_inputs(x, a, links.keep, x["rough"], x["qb"])
            part = ccd_times.unpack(r, x.pop("passage"), x["head"], x["phase"], inputs)
            a[6] = duplicates.unpack_time(r, links, part)

        def split():
            # Every stream after the times has a known number of blobs.
            plain = ANGLE_STREAMS if x["head"].bad.any() else 0
            for name, lead, blobs in (
                ("angles", 0, 3 + plain), ("observer", 0, 9), ("zeta", 0, 4), ("rate", 1, 8),
                ("windows", 384, 4), ("transit_ids", 0, 6), ("fractions", 4, 18), ("injection", 0, 9),
            ):  # fmt: skip
                s[name] = section(r, lead, blobs)
            for name in ("error_al", "positions", "error_ac", "centroid_error", "colour_al", "colour_ac"):
                s[name] = read_blob(r)
            self.check_end()

        def angles():
            stream, kept = s.pop("angles"), {}
            a[8] = attitude.unpack(stream, x.pop("head"), a[6], x["ra"], x["dec"], x["m"], kept)
            finished(stream)
            x["kept"] = kept

        def observer():
            stream = s.pop("observer")
            sight = barycentre.Sight(x["kept"]["sp"], x["kept"]["ob"], a[6], x["m"], a[8])
            a[10], a[11], a[7] = barycentre.unpack(stream, sight, x["qv"], x["qr"])
            finished(stream)

        def field():
            x["field"] = _field(x["kept"], a, x["m"], x["source"])

        def track():
            x["track"] = field_angle.track(x["field"], x["qv"], x["qb"], a[6])

        def zeta():
            stream = s.pop("zeta")
            a[9] = field_angle.unpack(stream, x["field"], x["qv"], x["qb"])
            finished(stream)
            x["zeta"] = valid_rows(a[9], x["valid"])

        def rate():
            stream, links = s.pop("rate"), x["links"]
            k = links.keep
            a[34] = links.spread(windows.unpack_rate(stream, a[6][k, 0], x["row"][k]))
            finished(stream)

        def fractions():
            stream = s.pop("fractions")
            a[35] = pixel_clock.unpack_fractions(stream, a[6])
            finished(stream)

        def injection():
            stream = s.pop("injection")
            rough = x["links"].spread(x.pop("rough"))
            a[33] = pixel_clock.unpack_injection(stream, a[6], a[35], a[32], a[2], rough)
            finished(stream)

        def error_al():
            links = x["links"]
            scene = _scene(x["track"], a, links.keep, x["source"])
            stream = io.BytesIO(s.pop("error_al"))
            a[28] = links.spread(
                image_errors.decode_al(stream, x["images"], scene, x["z"], x.pop("miss"), x.pop("hold"))
            )

        def error_ac():
            links = x["links"]
            scene = _scene(x["track"], a, links.keep, x["source"])
            stream = io.BytesIO(s.pop("error_ac"))
            a[29] = links.spread(
                image_errors.decode_ac(stream, x["images"], scene, x["z"], a[28][links.keep])
            )

        def spin():
            stream = io.BytesIO(x.pop("phase"))
            x["spin"] = spin_phase.decode(stream, x["kept"], a, x["g_mag"], x["colour"], x["g_class"])

        def positions():
            a[16], a[18] = directions.decode(
                io.BytesIO(s.pop("positions")), a, x["g_mag"], x["colour"], x["g_class"], x["ra"], x["dec"],
                x["source"], x.pop("spin"),
            )  # fmt: skip

        def places():
            x["places"] = _places(x["field"], x["qv"], a, a[18])

        def colour_al():
            place, *where = x["places"]
            a[12], *x["seen"] = colours.decode(
                s.pop("colour_al"), np.isfinite(a[28]), np.uint32(0), place, *where, a[2], a[32],
                _bright(x["g_class"]), gmag=x["g_mag"],
            )  # fmt: skip

        def colour_ac():
            _, *where = x["places"]
            bright = _bright(x["g_class"])
            seen, blur = x.pop("seen")
            a[13], _, _ = colours.decode(
                s.pop("colour_ac"), np.isfinite(a[29]), colours.blank_ac(bright), seen, *where, a[2], a[32],
                bright, sx=blur,
            )  # fmt: skip

        def errors_of_centroid():
            a[19] = centroid_error.unpack_centroid_error(
                s.pop("centroid_error"), a[28], x["m"], a[32], a[2], a[6], x["zeta"], x["g_mag"], a[34],
                grid=error_grid.AL,
            )  # fmt: skip

        add("head", head, (), 99)
        add(6, times, ("head",), 98)
        add("split", split, (6,), 97)
        add(8, angles, ("split",), 96)
        add(7, observer, (8,), 95)
        add("field", field, (7,), 94)
        add(9, zeta, ("field",), 93)
        add(34, rate, ("split",), 92)
        add(36, self.windows, (9, 34), 91)
        add(2, self.transit_ids, (36,), 90)
        add(35, fractions, ("split",), 89)
        add(33, injection, (2, 35), 88)
        add("track", track, ("field",), 87)
        add(28, error_al, (33, 34, 36, "track"), 86)
        add(29, error_ac, (28,), 85)
        add("spin", spin, (33, 34), 84)
        add(16, positions, (29, "spin"), 80)
        add("places", places, (16,), 79)
        add(12, colour_al, ("places",), 78)
        add(13, colour_ac, (12,), 77)
        add(19, errors_of_centroid, (28,), 72)
