"""Novasaur: lossless compression of Gaia DR4 epoch astrometry and other Parquet files."""

from novasaur import _novasaur_rs
from novasaur.api import (
    pack,
    pack_bytes,
    pack_file,
    read_table,
    unpack,
    unpack_bytes,
    unpack_file,
    verify_file,
)
from novasaur.dataset import pack_dataset, unpack_dataset, verify_dataset

__version__ = _novasaur_rs.__version__
__all__ = [
    "__version__",
    "pack",
    "unpack",
    "read_table",
    "pack_bytes",
    "unpack_bytes",
    "pack_file",
    "unpack_file",
    "verify_file",
    "pack_dataset",
    "unpack_dataset",
    "verify_dataset",
]
