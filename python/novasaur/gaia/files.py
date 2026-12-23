"""Recognise ESA's Gaia DR4 epoch astrometry files and what they lack."""

from __future__ import annotations

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

# The measurement columns by their position in the file. The rest passes through.
COLUMNS = {
    2: "transit_id",
    6: "obs_time_tcb",
    7: "obs_time_bary_corr",
    8: "scan_pos_angle",
    9: "zeta",
    10: "parallax_factor_al",
    11: "parallax_factor_ac",
    12: "colour_factor_al",
    13: "colour_factor_ac",
    16: "centroid_pos_al",
    18: "calculated_pos_ac",
    19: "centroid_pos_error_al",
    28: "ipd_error_al",
    29: "ipd_error_ac",
    32: "gates",
    33: "source_dist_to_last_ci",
    34: "ac_rate",
    35: "sub_pixel_coord",
    36: "mu",
}
MEASUREMENTS = tuple(COLUMNS)
# nu_eff_used_in_astrometry, the colour of the source, is a predictor input.
_COLOUR = 14

_UNREADABLE = (pa.ArrowException, OSError, ValueError, TypeError, NotImplementedError)


def _has_columns(names: list[str]) -> bool:
    return len(names) > max(COLUMNS) and all(names[i] == name for i, name in COLUMNS.items())


def check_columns(parquet) -> None:
    if not _has_columns(parquet.schema_arrow.names):
        raise ValueError("Unsupported Gaia column layout")


def open_epoch_file(data: bytes) -> pq.ParquetFile | None:
    """A reader for the file, or ``None`` if it is not Gaia epoch astrometry."""
    try:
        parquet = pq.ParquetFile(pa.BufferReader(data), page_checksum_verification=True)
        names = parquet.schema_arrow.names
    except _UNREADABLE:
        return None
    return parquet if _has_columns(names) else None


def is_epoch_file(path) -> bool:
    """Whether the file at ``path`` is Gaia epoch astrometry. Reads only its footer."""
    try:
        return _has_columns(pq.read_schema(path).names)
    except _UNREADABLE:
        return False


def missing_readings(parquet, group: int) -> bool:
    """Whether a row group has gaps in its CCD times or gates."""
    meta = parquet.metadata.row_group(group)
    for i in (6, 32):
        stats = meta.column(i).statistics
        if stats is None or stats.null_count != 0:
            # A list may be null itself, or hold nulls. Look at the slots.
            name = parquet.schema_arrow.names[i]
            table = parquet.read_row_group(group, columns=[name], use_threads=False)
            a = table.column(0).combine_chunks()
            if (not pa.types.is_list(a.type) or a.null_count or
                    pc.any(pc.not_equal(pc.list_value_length(a), 10)).as_py()):
                raise ValueError(f"Expected ten detector slots per row in column {i}")
            if a.values.null_count:
                return True
    return False


def missing_colour(parquet, group: int) -> bool:
    """Whether a row group has a source without ``nu_eff_used_in_astrometry``."""
    stats = parquet.metadata.row_group(group).column(_COLOUR).statistics
    if stats is not None and stats.has_null_count:
        return stats.null_count != 0
    name = parquet.schema_arrow.names[_COLOUR]
    return parquet.read_row_group(group, columns=[name], use_threads=False).column(0).null_count != 0


def fallback_kind(parquet) -> str | None:
    """``"readings"`` or ``"colour"`` if a value is missing that both levels need."""
    groups = range(parquet.num_row_groups)
    if any(missing_readings(parquet, i) for i in groups):
        return "readings"
    if any(missing_colour(parquet, i) for i in groups):
        return "colour"
    return None
