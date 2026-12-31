"""Immutable, local CPU training snapshots with read-only NumPy memory maps.

Every split has fixed-size board records and an unpadded action stream.
Each record points just past its last action. Little-endian dtypes and file
names are fixed here, never supplied by the input. Bump the format whenever
encoding or target semantics change. The digest returned by read() identifies
the original JSONL bytes, so model resume works across the two representations.

Checksums detect corruption, not authorship. Build snapshots from trusted
local labels and compare the source digest to the expected dataset when
switching runs. No paths, raw game identifiers, comments or PVs are retained.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from collections.abc import Sequence
from contextlib import ExitStack, closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO, overload

import numpy as np

from .fetch import digest, write_bytes, write_json
from .learn import _SOURCES, _SPLITS, _Example, _example
from .prepare import canonical
from .rules import Position
from .student import _FORMAT as _ENCODER
from .student import _PLANES

_FORMAT = "brilliantfish.packed.v1"
_FILES = tuple(f"{s}.{kind}" for s in _SPLITS for kind in ("rows", "moves"))
_ROW = np.dtype(
    [
        ("end", "<u8"),
        ("best", "<u2"),
        ("source", "<u2"),
        ("wdl", "<f4", (3,)),
        ("board", "u1", (_PLANES, 8, 8)),
    ]
)
_MOVE = np.dtype([("policy", "<f4"), ("action", "u1", (3,)), ("style", "i1")])
# Even a queen has at most 27 destinations. This generous bound also covers
# pawn promotions and castling, and limits allocations for corrupt records.
_MAX_MOVES = 16 * 27
_CHUNK = 256


def _owner(db: sqlite3.Connection, kind: str, value: str, split: str) -> None:
    key = hashlib.sha256(f"{kind}\0{value}".encode()).digest()
    inserted = db.execute("INSERT OR IGNORE INTO owners VALUES (?, ?)", (key, split))
    if not inserted.rowcount:
        (owner,) = db.execute("SELECT split FROM owners WHERE id = ?", (key,)).fetchone()
        if owner != split:
            raise ValueError(f"{kind} crosses splits")


def _parse(line: bytes, db: sqlite3.Connection) -> tuple[str, _Example]:
    row = json.loads(line)
    split, group = row["split"], row["group"]
    if split not in _SPLITS or row["source"] not in _SOURCES:
        raise ValueError("invalid split or source")
    if type(group) is not str or not group.strip():
        raise ValueError("empty group")
    pos = Position(row["fen"])
    if row["key"] != pos.key:
        raise ValueError("key does not match position")
    _owner(db, "group", group, split)
    _owner(db, "position", canonical(pos), split)
    return split, _example(row, pos)


def _build(source: Path, stage: Path, db: sqlite3.Connection) -> dict:
    db.execute("PRAGMA cache_size = -2048")
    db.execute("CREATE TABLE owners (id BLOB PRIMARY KEY, split TEXT NOT NULL) WITHOUT ROWID")
    counts = dict.fromkeys(_SPLITS, 0)
    moves = dict.fromkeys(_SPLITS, 0)
    original = hashlib.sha256()
    hashes = {name: hashlib.sha256() for name in _FILES}
    with ExitStack() as stack, source.open("rb") as stream:
        files = {k: stack.enter_context((stage / k).open("xb")) for k in _FILES}
        for number, line in enumerate(stream, 1):
            original.update(line)
            if not line.strip():
                continue
            try:
                split, item = _parse(line, db)
                length = len(item.moves)
                if not 1 <= length <= _MAX_MOVES:
                    raise ValueError("impossible legal move count")
                counts[split] += 1
                moves[split] += length
                record = np.array(
                    (
                        moves[split],
                        item.best,
                        _SOURCES.index(item.source),
                        item.wdl,
                        item.board,
                    ),
                    dtype=_ROW,
                )
                actions = np.empty(length, dtype=_MOVE)
                actions["action"], actions["policy"], actions["style"] = (
                    item.moves,
                    item.policy,
                    item.style,
                )
            except (ValueError, KeyError, TypeError, OverflowError) as exc:
                raise ValueError(f"invalid training row {number}: {exc}") from exc
            for kind, array in (("rows", record), ("moves", actions)):
                name = f"{split}.{kind}"
                payload = array.tobytes()
                files[name].write(payload)
                hashes[name].update(payload)
        if not any(counts.values()):
            raise ValueError("empty training source")
        for file in files.values():
            file.flush()
            os.fsync(file.fileno())
    if digest(source) != original.hexdigest():
        raise ValueError("source changed during packing")
    return {
        "format": _FORMAT,
        "encoder": _ENCODER,
        "sources": list(_SOURCES),
        "sha256": original.hexdigest(),
        "counts": counts,
        "moves": moves,
        "bytes": sum(counts.values()) * _ROW.itemsize + sum(moves.values()) * _MOVE.itemsize,
        "files": {k: h.hexdigest() for k, h in hashes.items()},
    }


def pack(source: Path, dest: Path) -> dict:
    """Stream all labeled splits into a new directory. Never replace a cache."""
    source, dest = Path(source), Path(dest)
    if os.path.lexists(dest):
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".bf-pack-", dir=dest.parent) as root:
        # A child of TemporaryDirectory on Windows inherits the producing
        # account's private ACL. A rename would keep that ACL permanently.
        # Create the publishable directory alongside its final destination.
        stage = dest.parent / (Path(root).name + "-cache")
        stage.mkdir()
        try:
            with closing(sqlite3.connect(Path(root) / "owners.sqlite")) as db, db:
                manifest = _build(source, stage, db)
            write_json(stage / "manifest.json", manifest)
            checksum = digest(stage / "manifest.json")
            write_bytes(stage / "manifest.sha256", (checksum + "\n").encode("ascii"))
            if os.path.lexists(dest):
                raise FileExistsError(dest)
            stage.rename(dest)
        except BaseException:
            # Only return the stage created here to our private scratch area.
            if stage.resolve().parent == dest.parent.resolve() and stage.is_dir():
                stage.rename(Path(root) / "partial")
            raise
    return manifest


def _file(dest: Path, name: str, size: int) -> Path:
    path = dest / name
    if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"missing or invalid packed file {name}")
    return path


def _manifest(dest: Path) -> dict:
    checksum = _file(dest, "manifest.sha256", 65).read_bytes()
    path = dest / "manifest.json"
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 16384:
        raise ValueError("invalid packed manifest")
    payload = path.read_bytes()
    if checksum != (hashlib.sha256(payload).hexdigest() + "\n").encode("ascii"):
        raise ValueError("packed manifest checksum mismatch")
    try:
        meta = json.loads(payload)
        if (
            meta["format"] != _FORMAT
            or meta["encoder"] != _ENCODER
            or meta["sources"] != list(_SOURCES)
        ):
            raise ValueError("incompatible packed format")
        if meta["files"].keys() != set(_FILES) or not all(
            re.fullmatch("[0-9a-f]{64}", h) for h in (meta["sha256"], *meta["files"].values())
        ):
            raise ValueError("invalid packed hashes")
        for sizes in (meta["counts"], meta["moves"]):
            if sizes.keys() != set(_SPLITS) or any(
                type(n) is not int or n < 0 for n in sizes.values()
            ):
                raise ValueError("invalid packed counts")
        expected = (
            sum(meta["counts"].values()) * _ROW.itemsize
            + sum(meta["moves"].values()) * _MOVE.itemsize
        )
        if not expected or meta["bytes"] != expected:
            raise ValueError("invalid packed size")
    except (KeyError, TypeError, AttributeError, RecursionError) as exc:
        raise ValueError("invalid packed manifest") from exc
    return meta


def _validate(split: str, meta: dict, rows: BinaryIO, moves: BinaryIO) -> None:
    """Validate bytes and offsets in bounded chunks before exposing any mapping."""
    row_hash, move_hash = hashlib.sha256(), hashlib.sha256()
    count, total = meta["counts"][split], meta["moves"][split]
    offset = 0
    for start in range(0, count, _CHUNK):
        size = min(_CHUNK, count - start)
        data = rows.read(size * _ROW.itemsize)
        row_hash.update(data)
        records = np.frombuffer(data, dtype=_ROW, count=size)
        ends = records["end"].astype(np.int64)
        lengths = np.diff(ends, prepend=offset)
        if (
            (lengths < 1).any()
            or (lengths > _MAX_MOVES).any()
            or (ends > total).any()
            or (ends < 0).any()
            or (records["best"] >= lengths).any()
            or (records["source"] >= len(_SOURCES)).any()
        ):
            raise ValueError(f"invalid {split} packed record bounds")
        wdl = records["wdl"]
        if (records["board"] > 100).any() or (wdl < 0).any() or not np.allclose(wdl.sum(1), 1):
            raise ValueError(f"invalid {split} packed board or WDL")
        n = int(ends[-1]) - offset
        data = moves.read(n * _MOVE.itemsize)
        move_hash.update(data)
        actions = np.frombuffer(data, dtype=_MOVE, count=n)
        src, dst, promo = actions["action"].T
        style, policy = actions["style"], actions["policy"]
        starts = ends - lengths - offset
        if (
            (src >= 64).any()
            or (dst >= 64).any()
            or (src == dst).any()
            or (promo > 4).any()
            or (style < -1).any()
            or (style > 1).any()
            or ((policy < 0) & ((policy != -1) | (style != -1))).any()
            or (policy[starts + records["best"]] < 0).any()
            or not np.allclose(np.add.reduceat(policy.clip(min=0), starts), 1)
        ):
            raise ValueError(f"invalid {split} packed actions")
        offset += n
    if offset != total:
        raise ValueError(f"unused {split} packed actions")
    for name, result in (("rows", row_hash), ("moves", move_hash)):
        if result.hexdigest() != meta["files"][f"{split}.{name}"]:
            raise ValueError(f"{split}.{name} checksum mismatch")


class _Packed(Sequence[_Example]):
    def __init__(self, rows: np.memmap, moves: np.memmap, indices: range):
        self._rows, self._moves, self._indices = rows, moves, indices

    def __len__(self) -> int:
        return len(self._indices)

    @overload
    def __getitem__(self, key: int) -> _Example: ...

    @overload
    def __getitem__(self, key: slice) -> _Packed: ...

    def __getitem__(self, key: int | slice) -> _Example | _Packed:
        index = self._indices[key]
        if isinstance(index, range):
            return _Packed(self._rows, self._moves, index)
        row = self._rows[index]
        start = int(self._rows[index - 1]["end"]) if index else 0
        actions = self._moves[start : int(row["end"])]
        return _Example(
            _SOURCES[int(row["source"])],
            row["board"],
            actions["action"],
            actions["policy"],
            int(row["best"]),
            row["wdl"],
            actions["style"],
        )


def read(dest: Path, selected: set[str]) -> tuple[str, dict, dict[str, Sequence[_Example]]]:
    """Check the entire snapshot, mapping only the requested nonempty splits."""
    if selected.difference(_SPLITS):
        raise ValueError("invalid packed split")
    dest = Path(dest)
    meta = _manifest(dest)
    counts = meta["counts"]
    for split in sorted(selected):
        if not counts[split]:
            raise ValueError(f"empty {split} split")
    data = {}
    with ExitStack() as stack:
        streams = {}
        for split in _SPLITS:
            n, m = counts[split], meta["moves"][split]
            rows = _file(dest, f"{split}.rows", n * _ROW.itemsize)
            moves = _file(dest, f"{split}.moves", m * _MOVE.itemsize)
            a = stack.enter_context(rows.open("rb"))
            b = stack.enter_context(moves.open("rb"))
            _validate(split, meta, a, b)
            streams[split] = a, b
        for split in sorted(selected):
            a, b = streams[split]
            data[split] = _Packed(
                np.memmap(a, mode="r", dtype=_ROW, shape=(counts[split],)),
                np.memmap(b, mode="r", dtype=_MOVE, shape=(meta["moves"][split],)),
                range(counts[split]),
            )
    return meta["sha256"], counts, data
