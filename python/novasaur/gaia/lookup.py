"""Find the transits of single stars in a directory packed by ``pack_dataset``.

``index_epochs`` stores the range of source IDs of every packet next to the manifest.
``EpochDataset`` then reads only the packets that can hold a star. It returns the rows in
the order of the archive with their original Arrow types. Use it on trusted local files.
"""
from __future__ import annotations

import base64
import hashlib
import json
import operator
import os
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import novasaur

_INDEX = "novasaur_epochs.v1.json"
_MANIFEST = "novasaur_manifest.json"


def _canonical(doc):
    return json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf8")


def _manifest(root):
    raw = (root / _MANIFEST).read_bytes()
    doc = json.loads(raw)
    files = doc.get("files")
    if (doc.get("manifest_version") != 1 or not isinstance(files, list) or
            not files or len(files) != doc.get("file_count")):
        raise ValueError("Expected a nonempty Novasaur v1 dataset manifest")
    if len({row["packet_relpath"] for row in files}) != len(files):
        raise ValueError("Duplicate packet in manifest")
    return hashlib.sha256(raw).hexdigest(), files


def _checked(root, relpath, expected):
    path = (root / relpath).resolve()
    if Path(relpath).is_absolute() or not path.is_relative_to(root):
        raise ValueError("Manifest path escapes the dataset")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Manifest checksum mismatch for {relpath}")
    return raw


def _summary(raw):
    """Schema and range of source IDs of an epoch file."""
    pf = pq.ParquetFile(pa.BufferReader(raw))
    schema = pf.schema_arrow.remove_metadata()
    for name in ("source_id", "transit_id"):
        if schema.get_field_index(name) < 0 or schema.field(name).type != pa.int64():
            raise ValueError(f"Expected an int64 {name} column in the epoch table")
    ids = pf.read(columns=["source_id"], use_threads=False)["source_id"]
    if ids.null_count:
        raise ValueError("Null source_id in epoch table")
    if not len(ids):
        return schema, None
    # JSON numbers lose Gaia identifier precision in many downstream tools.
    bounds = pc.min_max(ids).as_py()
    return schema, [str(bounds["min"]), str(bounds["max"])]


def index_epochs(directory, *, parquet_dir=None, threads=1):
    """Build the index of a packed directory. The packets stay unchanged.

    Supply the corresponding Parquet directory to avoid restoring each packet.
    This standalone builder checks the original file digests in either case.
    """
    root = Path(directory).resolve()
    source = Path(parquet_dir).resolve() if parquet_dir is not None else None
    digest, files = _manifest(root)
    ranges, schema = [], None
    for entry in files:
        if source is not None:
            raw = _checked(source, entry["source_relpath"], entry["source_sha256"])
        else:
            blob = _checked(root, entry["packet_relpath"], entry["packet_sha256"])
            raw = novasaur.unpack(blob, expected_sha256=entry["source_sha256"], threads=threads)
            del blob
        current, limits = _summary(raw)
        del raw
        if schema is not None and current != schema:
            raise ValueError("Epoch files have incompatible schemas")
        schema = current
        ranges.append(limits)
    doc = {"version": 1, "manifest_sha256": digest, "ranges": ranges,
           "schema": base64.b64encode(schema.serialize().to_pybytes()).decode("ascii")}
    doc["index_sha256"] = hashlib.sha256(_canonical(doc)).hexdigest()
    target = root / _INDEX
    tmp = NamedTemporaryFile(dir=root, prefix=".epoch-index-", delete=False)
    staging = Path(tmp.name)
    try:
        with tmp:
            tmp.write(_canonical(doc))
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(staging, target)
    finally:
        staging.unlink(missing_ok=True)
    return target


def _source_id(value):
    if isinstance(value, pa.Scalar):
        value = value.as_py()
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if isinstance(value, bool):
        raise TypeError("Expected an integer source_id")
    try:
        n = operator.index(value)
    except TypeError:
        raise TypeError("Use integer source IDs or decimal strings. Floats can round IDs.") from None
    if not 0 <= n < 1 << 63:
        raise ValueError("Source ID outside the nonnegative int64 range")
    return n


@dataclass(frozen=True)
class Plan:
    packets: tuple[str, ...]
    packet_bytes: int
    total_packets: int


class EpochDataset:
    """Open a trusted indexed epoch archive. Reopen after updating the archive."""

    def __init__(self, directory):
        self.root = Path(directory).resolve()
        digest, files = _manifest(self.root)
        try:
            index = json.loads((self.root / _INDEX).read_bytes())
        except FileNotFoundError as exc:
            raise FileNotFoundError("Create the local source index with index_epochs() first.") from exc
        except ValueError as exc:
            raise ValueError("Damaged epoch index. Rebuild with index_epochs().") from exc
        if (not isinstance(index, dict) or
                index.pop("index_sha256", None) != hashlib.sha256(_canonical(index)).hexdigest()):
            raise ValueError("Damaged epoch index. Rebuild with index_epochs().")
        if (index["version"] != 1 or index["manifest_sha256"] != digest or
                len(index["ranges"]) != len(files)):
            raise ValueError("Stale epoch index. Rebuild with index_epochs().")
        self.schema = pa.ipc.read_schema(pa.BufferReader(base64.b64decode(index["schema"])))
        self._files = files
        self._ranges = [(int(lim[0]), int(lim[1]), row)
                        for row, lim in zip(files, index["ranges"]) if lim is not None]

    def _select(self, source_ids):
        if isinstance(source_ids, (str, bytes)) or not hasattr(source_ids, "__iter__"):
            source_ids = [source_ids]
        ids = sorted({_source_id(sid) for sid in source_ids})
        matches = []
        for low, high, row in self._ranges:
            first = bisect_left(ids, low)
            if first < len(ids) and ids[first] <= high:
                matches.append(row)
        return pa.array(ids, type=pa.int64()), matches

    def plan(self, source_ids):
        """Report candidate packets and their total bytes with no packet I/O."""
        _, matches = self._select(source_ids)
        return Plan(tuple(row["packet_relpath"] for row in matches),
                    sum(row["packet_bytes"] for row in matches), len(self._files))

    def _projection(self, columns):
        if isinstance(columns, str):
            columns = [columns]
        names = self.schema.names if columns is None else list(columns)
        if not names or len(set(names)) != len(names):
            raise ValueError("Choose one or more distinct epoch columns")
        return pa.schema([self.schema.field(name) for name in names])

    def iter_epochs(self, source_ids, *, columns=None, threads=1):
        """Yield nonempty filtered Arrow tables, one per candidate packet."""
        schema = self._projection(columns)
        ids, matches = self._select(source_ids)
        fields = list(dict.fromkeys(["source_id", *schema.names]))
        for row in matches:
            packet = _checked(self.root, row["packet_relpath"], row["packet_sha256"])
            table = novasaur.read_table(packet, columns=fields, threads=threads)
            del packet
            mask = pc.is_in(table["source_id"], value_set=ids)
            subset = table.select(schema.names).filter(mask)
            del table
            if subset.schema.types != schema.types:
                raise ValueError("Epoch projection differs from indexed schema")
            if len(subset):
                yield pa.Table.from_arrays(subset.columns, schema=schema)

    def read_epochs(self, source_ids, *, columns=None, threads=1):
        """Return every matching transit or a typed empty Arrow table."""
        schema = self._projection(columns)
        parts = list(self.iter_epochs(source_ids, columns=schema.names, threads=threads))
        return pa.concat_tables(parts) if parts else schema.empty_table()
