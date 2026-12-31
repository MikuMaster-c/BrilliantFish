"""Small synthetic label streams for the optional CPU disk cache."""

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from brilliantfish.rules import START_FEN, Position

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from brilliantfish import learn, packed  # noqa: E402
from brilliantfish.student import Student  # noqa: E402


def _row(pos: Position, split: str, group: str, source: str = "game") -> dict:
    return {
        "fen": pos.fen,
        "key": pos.key,
        "repetitions": pos.repetitions,
        "split": split,
        "source": source,
        "group": group,
        "unused": "EXTRA PRIVATE MARKER",
        "candidates": [
            {"move": pos.legal[-1], "cp": 80, "wdl": [600, 300, 100], "style": True},
            {"move": pos.legal[0], "cp": 34, "wdl": [120, 790, 90], "style": None},
            {"move": pos.legal[1], "mate": -2, "wdl": [0, 0, 1000], "style": False},
        ],
    }


def _rows() -> list[dict]:
    pos = Position()
    repetition = pos
    for move in ("g1f3", "g8f6", "f3g1", "f6g8"):
        repetition = repetition.play(move)
    return [
        _row(pos, "train", "PRIVATE GROUP"),
        _row(pos.play("e2e4"), "valid", "second"),
        _row(pos.play("g1f3"), "train", "PRIVATE GROUP", "puzzle"),
        _row(Position("r3k2r/8/8/3pP3/8/8/8/R3K2R w Kq d6 0 17"), "test", "third"),
        _row(Position("7k/P7/8/8/8/8/8/7K w - - 0 1"), "train", "fourth", "selfplay"),
        _row(repetition, "train", "PRIVATE GROUP"),
    ]


def _source(root: Path, rows: list[dict] | None = None) -> Path:
    path = root / "PRIVATE SOURCE.jsonl"
    records = _rows() if rows is None else rows
    path.write_bytes(b"\r\n" + b"\r\n".join(json.dumps(r).encode() for r in records))
    return path


def _write_manifest(dest: Path, manifest: dict) -> None:
    payload = json.dumps(manifest).encode()
    (dest / "manifest.json").write_bytes(payload)
    (dest / "manifest.sha256").write_bytes(hashlib.sha256(payload).hexdigest().encode() + b"\n")


def test_exact_rows_random_access_and_epoch(tmp_path: Path, monkeypatch) -> None:
    source, dest = _source(tmp_path), tmp_path / "cache"
    splits = {"train", "valid", "test"}
    sha, counts, expected = learn._read(source, splits)
    meta = packed.pack(source, dest)
    monkeypatch.setattr(packed, "_CHUNK", 2)
    actual_sha, actual_counts, data = packed.read(dest, splits)
    assert actual_sha == meta["sha256"] == sha
    assert actual_counts == meta["counts"] == counts
    assert meta["bytes"] == sum((dest / name).stat().st_size for name in meta["files"])
    assert data.keys() == splits
    for split in splits:
        examples = data[split]
        assert isinstance(examples, Sequence) and not isinstance(examples, list)
        assert meta["moves"][split] == sum(len(r.moves) for r in expected[split])
        for a, b in zip(examples, expected[split], strict=True):
            assert (a.source, a.best) == (b.source, b.best)
            for field in ("board", "wdl", "moves", "policy", "style"):
                left, right = getattr(a, field), getattr(b, field)
                assert not left.flags.writeable
                assert left.shape == right.shape and left.dtype == right.dtype
                assert left.tobytes() == right.tobytes()
    train = data["train"]
    assert np.shares_memory(train[0].board, train[0].board)
    assert train[np.int64(-2)].source == "selfplay"
    assert [r.source for r in train[::-2]] == [r.source for r in expected["train"][::-2]]
    with pytest.raises(IndexError):
        train[len(train)]
    with pytest.raises(ValueError):
        train[0].board[0, 0, 0] = 1
    original = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        try:
            torch.set_num_threads(1)
            a = learn._batch(list(train))
            b = learn._batch(expected["train"])
            assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True))
            config = learn.TrainConfig(width=4, blocks=0, batch_size=3, threads=1)
            model = Student(4, 0).eval()
            assert learn._epoch(model, train, config) == learn._epoch(
                model, expected["train"], config
            )
        finally:
            torch.set_num_threads(original)


def test_private_fields_absent_snapshot_independent_and_no_overwrite(tmp_path: Path) -> None:
    source, dest = _source(tmp_path), tmp_path / "nested" / "cache"
    meta = packed.pack(source, dest)
    assert meta == json.loads((dest / "manifest.json").read_bytes())
    assert {p.name for p in dest.iterdir()} == {
        "manifest.json",
        "manifest.sha256",
        *meta["files"],
    }
    assert all(b"PRIVATE" not in p.read_bytes() for p in dest.iterdir())
    source.write_bytes(b"changed")
    with pytest.raises(FileExistsError):
        packed.pack(source, dest)
    with pytest.raises(FileExistsError):
        packed.pack(source, source)
    sha, counts, data = packed.read(dest, {"valid"})
    assert sha == meta["sha256"] and counts == meta["counts"]
    assert data.keys() == {"valid"}


def test_empty_sources_and_splits(tmp_path: Path) -> None:
    dest = tmp_path / "cache"
    with pytest.raises(ValueError, match="empty"):
        packed.pack(_source(tmp_path, []), dest)
    assert not dest.exists()
    packed.pack(_source(tmp_path, _rows()[:1]), dest)
    assert packed.read(dest, set())[2] == {}
    assert len(packed.read(dest, {"train"})[2]["train"]) == 1
    with pytest.raises(ValueError, match="empty test split"):
        packed.read(dest, {"test"})
    with pytest.raises(ValueError, match="invalid packed split"):
        packed.read(dest, {"other"})


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("group", "group crosses"),
        ("clock", "position crosses"),
        ("mirror", "position crosses"),
        ("key", "key does not match"),
        ("move", "illegal teacher move"),
    ],
)
def test_reject_same_bad_records_as_training(tmp_path: Path, fault: str, reason: str) -> None:
    rows = _rows()
    if fault == "group":
        rows[1]["group"] = rows[0]["group"]
    if fault == "clock":
        rows[1] = _row(Position(START_FEN.replace("0 1", "12 20")), "valid", "another")
    if fault == "mirror":
        rows[1] = _row(Position(START_FEN.replace(" w ", " b ")), "valid", "another")
    if fault == "key":
        rows[1]["key"] = "fabricated"
    if fault == "move":
        rows[1]["candidates"][0]["move"] = "0000"
    source, dest = _source(tmp_path, rows), tmp_path / "cache"
    with pytest.raises(ValueError, match=reason):
        learn._read(source, {"train", "valid", "test"})
    with pytest.raises(ValueError, match=reason):
        packed.pack(source, dest)
    assert list(tmp_path.iterdir()) == [source]


def test_failed_or_mutating_input_never_publishes(tmp_path: Path, monkeypatch) -> None:
    source, dest = _source(tmp_path), tmp_path / "cache"
    original = packed._example

    def stop(row, pos):
        if row["split"] == "valid":
            raise KeyboardInterrupt
        return original(row, pos)

    def change(row, pos):
        if row["split"] == "valid":
            with source.open("r+b") as other:
                other.write(b" ")
        return original(row, pos)

    monkeypatch.setattr(packed, "_example", stop)
    with pytest.raises(KeyboardInterrupt):
        packed.pack(source, dest)
    assert list(tmp_path.iterdir()) == [source]
    monkeypatch.setattr(packed, "_example", change)
    with pytest.raises(ValueError, match="source changed"):
        packed.pack(source, dest)
    assert list(tmp_path.iterdir()) == [source]


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("stale", "incompatible"),
        ("manifest", "checksum"),
        ("unselected", "checksum"),
        ("truncated", "invalid packed file"),
        ("offset", "bounds"),
        ("action", "actions"),
        ("wdl", "WDL"),
    ],
)
def test_corruption_and_invalid_shapes_fail_closed(
    tmp_path: Path, fault: str, reason: str
) -> None:
    dest = tmp_path / "cache"
    meta = packed.pack(_source(tmp_path), dest)
    if fault == "stale":
        _write_manifest(dest, {**meta, "encoder": "obsolete"})
    elif fault == "manifest":
        (dest / "manifest.json").write_bytes(b"{}")
    elif fault == "truncated":
        (dest / "valid.rows").write_bytes(b"")
    elif fault == "unselected":
        path = dest / "test.rows"
        blob = bytearray(path.read_bytes())
        blob[-1] ^= 1
        path.write_bytes(blob)
    else:
        # Even correctly hashed data must respect the format's structural bounds.
        path = dest / ("train.moves" if fault == "action" else "train.rows")
        blob = bytearray(path.read_bytes())
        if fault == "offset":
            np.frombuffer(blob, packed._ROW)["end"][0] = 0
        if fault == "action":
            np.frombuffer(blob, packed._MOVE)["action"][0, 0] = 64
        if fault == "wdl":
            np.frombuffer(blob, packed._ROW)["wdl"][0, 0] = np.nan
        path.write_bytes(blob)
        meta["files"][path.name] = hashlib.sha256(blob).hexdigest()
        _write_manifest(dest, meta)
    with pytest.raises(ValueError, match=reason):
        packed.read(dest, {"train"})


def test_published_stage_inherits_the_destination_parent(tmp_path, monkeypatch):
    dest = tmp_path / "shared" / "snapshot"
    source = _source(tmp_path)
    original = packed._build

    def check(source, stage, db):
        assert stage.parent.resolve() == dest.parent.resolve()
        assert stage != dest and not dest.exists()
        return original(source, stage, db)

    monkeypatch.setattr(packed, "_build", check)
    packed.pack(source, dest)
    assert list(dest.parent.iterdir()) == [dest]
