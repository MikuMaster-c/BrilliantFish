"""Offline checks of the pinned-data, deterministic sampling and teacher pipeline."""

import hashlib
import io
import json
import struct

import pytest
import zstandard

from brilliantfish import fetch, label, prepare
from brilliantfish.rules import START_FEN, Position
from brilliantfish.sources import Sample
from brilliantfish.teacher import Line


def _sha(data):
    return hashlib.sha256(data).hexdigest()


class _Response(io.BytesIO):
    def __init__(self, data, status, span):
        super().__init__(data)
        self.status = status
        self.headers = {"Content-Range": span}

    def read(self, n=-1):
        assert n == 5  # Never read an unbounded response, even on errors.
        return super().read(n)


def _mock_server(monkeypatch, data=b"abcd", status=206, span="bytes 0-3/555"):
    def open_range(req, timeout):
        assert timeout > 0
        headers = {k.lower(): v for k, v in req.header_items()}
        assert headers["range"] == "bytes=0-3"
        assert headers["accept-encoding"] == "identity"
        return _Response(data, status, span)

    monkeypatch.setattr(fetch, "SIZE", 4)
    monkeypatch.setattr(fetch, "SOURCES", {"test": ("https://example.invalid", _sha(b"abcd"))})
    monkeypatch.setattr(fetch, "urlopen", open_range)


def test_download_is_pinned_cacheable_and_never_replaces_bad_local_data(tmp_path, monkeypatch):
    _mock_server(monkeypatch)
    manifest = fetch.fetch_samples(tmp_path)
    metadata = json.loads((tmp_path / "manifest.json").read_bytes())
    assert metadata == manifest
    path = tmp_path / metadata["test"]["file"]
    assert path.read_bytes() == b"abcd"
    assert metadata["test"]["sha256"] == _sha(b"abcd")
    monkeypatch.setattr(fetch, "urlopen", lambda *a, **kw: pytest.fail("unexpected request"))
    assert fetch.fetch_samples(tmp_path) == manifest
    path.write_bytes(b"abce")
    with pytest.raises(ValueError):
        fetch.fetch_samples(tmp_path)
    assert path.read_bytes() == b"abce"


@pytest.mark.parametrize(
    "options",
    [
        {"status": 200},
        {"span": "bytes 4-7/555"},
        {"data": b"abc"},
        {"data": b"abcde"},
        {"data": b"ABCD"},
    ],
)
def test_reject_wrong_range_size_or_pin(tmp_path, monkeypatch, options):
    _mock_server(monkeypatch, **options)
    with pytest.raises(ValueError):
        fetch.fetch_samples(tmp_path)
    assert not list(tmp_path.iterdir())


def test_failed_write_preserves_target_and_removes_tempfile(tmp_path, monkeypatch):
    path = tmp_path / "old"
    path.write_bytes(b"complete")

    def disk_full(_fd):
        raise OSError("full")

    monkeypatch.setattr(fetch.os, "fsync", disk_full)
    with pytest.raises(OSError):
        fetch.write_bytes(path, b"uncommitted")
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == b"complete"


@pytest.fixture
def prefixes(tmp_path, monkeypatch):
    # The 1,000th row has two usable plies. Neither should enter the pilot.
    url = "https://lichess.org/Abcd1234"
    csv = (
        "FEN,Moves,Themes,GameUrl\n"
        + "bad\n" * 999
        + f"{START_FEN},e2e4 e7e5 g1f3 b8c6,sacrifice,{url}\n"
        + f"{START_FEN},d2d4 d7d5 g1f3 g8f6,sacrifice,{url}\n"
        + f"{START_FEN},d2d4 e7e6 e2e4 d7d5,fork,{url}\n"
    )
    pgn = (
        f'[Event "Test"]\n[Site "{url}"]\n[White "PrivateName"]\n[Result "1-0"]\n\n'
        "1. d4 d5 2. Nf3 Nf6 3. e3 e6 4. Bd3 Bd6 5. O-O O-O 6. c4 c5 1-0\n\n"
    )
    pins = {}
    for name, payload in (("puzzles", csv), ("standard", pgn)):
        frame = zstandard.ZstdCompressor().compress(payload.encode())
        pad = 512 - len(frame) - 8
        data = frame + struct.pack("<II", 0x184D2A50, pad) + bytes(pad)
        (tmp_path / f"{name}.part.zst").write_bytes(data)
        pins[name] = ("https://example.invalid", _sha(data))
    monkeypatch.setattr(prepare, "SIZE", 512)
    monkeypatch.setattr(prepare, "SOURCES", pins)
    return tmp_path


def test_preparation_reserves_records_groups_games_and_deduplicates(prefixes):
    output = prefixes / "sample.jsonl"
    report = prepare.prepare(prefixes, output)
    original = output.read_bytes()
    assert prepare.prepare(prefixes, output) == report
    assert original == output.read_bytes()
    assert _sha(original) == report["sha256"]
    assert json.loads(output.with_suffix(".manifest.json").read_bytes()) == report
    assert report["eligible"] == {"game": 1, "theme": 2, "other": 2}
    assert report["duplicates_removed"] == 1
    assert report["groups"] == 1
    assert b"PrivateName" not in original and b"Abcd1234" not in original
    rows = list(map(json.loads, original.splitlines()))
    assert len(rows) == 4
    assert len({r["split"] for r in rows}) == 1
    assert len({prepare.canonical(prepare.restore(r)) for r in rows}) == 4
    assert {r["history"][0] for r in rows} == {"d2d4"}
    assert sum(r["sacrifice_theme"] for r in rows) == 2
    cap = prepare.Budget(games=0, sacrifices=1, other_puzzles=0)
    sampled, _ = prepare.select(prefixes, cap)
    assert len(sampled) == 1 and sampled[0]["sacrifice_theme"]


def test_prepare_verifies_input_before_sampling(prefixes):
    path = prefixes / "standard.part.zst"
    content = path.read_bytes()
    path.write_bytes(content[:-1] + b"!")
    with pytest.raises(ValueError):
        prepare.select(prefixes, prepare.Budget())


@pytest.mark.parametrize("name", ["standard", "puzzles"])
def test_prepare_protects_raw_prefixes(prefixes, name):
    path = prefixes / f"{name}.part.zst"
    original = path.read_bytes()
    with pytest.raises(ValueError):
        prepare.prepare(prefixes, path)
    assert path.read_bytes() == original


def test_canonical_normalizes_counters_and_only_irrelevant_ep_rights():
    position = Position("r3k2r/8/8/8/3pP3/8/8/R3K2R b Kq e3 0 24")
    reflected = Position("r3k2r/8/8/3Pp3/8/8/8/R3K2R w Qk e6 0 18")
    normalized = prepare.canonical(position)
    assert normalized == prepare.canonical(reflected)
    assert normalized != prepare.canonical(Position(position.fen.replace("e3", "-")))
    assert normalized != prepare.canonical(Position(position.fen.replace("Kq", "K")))
    phantom = Position().play("e2e4")
    assert prepare.canonical(phantom) == prepare.canonical(
        Position(phantom.fen.replace("e3", "-"))
    )


def _row(position, move="e7e5", group="group"):
    return prepare.to_record(Sample(group, "game", position, move), seed=3701)


def test_restore_replays_history_and_rejects_inconsistent_rows():
    position = Position()
    for move in ("g1f3", "g8f6", "f3g1", "f6g8"):
        position = position.play(move)
    row = _row(position, "e2e4")
    restored = prepare.restore(row)
    assert restored.moves == position.moves and restored.repetitions == 2
    for k, v in (("repetitions", 1), ("history", []), ("key", ""), ("played", "e2e5")):
        with pytest.raises(ValueError):
            prepare.restore({**row, k: v})


def _line(move, depth, cp=0):
    return Line(move, cp, None, (50, 900, 50), (move,), depth, 42)


class _Teacher:
    name = "Synthetic"
    hash_mb = 16

    def __init__(self, path):
        self.path = path
        self.path.write_bytes(b"teacher")
        self.calls = []

    def analyse(self, pos, *, depth, multipv=3, moves=None):
        self.calls.append(pos.moves)
        return [_line(m, depth) for m in sorted(pos.legal)[:multipv]]


@pytest.fixture
def job(tmp_path):
    source = tmp_path / "input.jsonl"
    output = tmp_path / "labels.jsonl"
    rows = [_row(Position().play(m), group=m) for m in ("a2a3", "b2b3", "c2c3")]
    source.write_bytes(b"".join(json.dumps(r).encode() + b"\n" for r in rows))
    return source, output, _Teacher(tmp_path / "teacher")


def test_resume_publishes_only_complete_labels_and_reuses_finished_chunks(job):
    source, output, engine = job
    output.write_bytes(b"previous")
    manifest = output.with_suffix(".manifest.json")
    manifest.write_bytes(b"previous metadata")

    def interrupt(i, n):
        assert (i, n) == (2, 3)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        label.annotate(*job, chunk=2, progress=interrupt)
    assert output.read_bytes() == b"previous"
    assert manifest.read_bytes() == b"previous metadata"
    assert not list(output.parent.rglob("*.tmp"))
    report = label.annotate(*job, chunk=2)
    assert engine.calls == [("a2a3",), ("b2b3",), ("c2c3",)]
    assert report["sha256"] == fetch.digest(output)
    assert report["source_sha256"] == fetch.digest(source)
    assert report["rows"] == 3 and report["reasons"] == {"no_offer": 9}
    assert json.loads(manifest.read_bytes()) == report
    clean = output.parent / "clean" / output.name
    assert report == label.annotate(source, clean, engine, chunk=2)
    assert output.read_bytes() == clean.read_bytes()


@pytest.mark.parametrize("target", ["jsonl", "sha256"])
def test_only_damaged_shard_is_recomputed(job, target):
    _, output, engine = job
    expected = label.annotate(*job, chunk=2)
    damaged = next((output.parent / ".shards").glob(f"*/000000000.{target}"))
    damaged.write_bytes(b"\xff")
    engine.calls.clear()
    assert label.annotate(*job, chunk=2) == expected
    assert engine.calls == [("a2a3",), ("b2b3",)]


def test_matching_digest_cannot_substitute_another_position(job):
    _, output, _ = job
    label.annotate(*job, chunk=1)
    previous = output.read_bytes()
    first, second, _ = sorted((output.parent / ".shards").glob("*/*.jsonl"))
    # A misplaced pair of files has the right checksum for the wrong history.
    first.write_bytes(second.read_bytes())
    first.with_suffix(".sha256").write_bytes(second.with_suffix(".sha256").read_bytes())
    with pytest.raises(ValueError, match="different sample"):
        label.annotate(*job, chunk=1)
    assert output.read_bytes() == previous


def test_missing_teacher_result_cannot_commit_an_incomplete_batch(job, monkeypatch):
    _, output, engine = job
    original = engine.analyse

    def fail_second(pos, **kwargs):
        return [] if pos.moves == ("b2b3",) else original(pos, **kwargs)

    monkeypatch.setattr(engine, "analyse", fail_second)
    with pytest.raises(ValueError, match="no teacher candidates"):
        label.annotate(*job, chunk=2)
    assert not output.exists()
    assert not list((output.parent / ".shards").glob("*/*.jsonl"))
    monkeypatch.setattr(engine, "analyse", original)
    label.annotate(*job, chunk=2)
    assert engine.calls == [("a2a3",), ("a2a3",), ("b2b3",), ("c2c3",)]


def test_cache_separates_depth_engine_input_and_protocol(job, monkeypatch):
    source, _, engine = job
    label.annotate(*job)
    label.annotate(*job)
    assert len(engine.calls) == 3
    label.annotate(*job, verify=13)
    assert len(engine.calls) == 6
    engine.path.write_bytes(b"new teacher")
    label.annotate(*job, verify=13)
    assert len(engine.calls) == 9
    source.write_bytes(source.read_bytes().replace(b'"a2a3"', b'"a2a3" ', 1))
    label.annotate(*job, verify=13)
    assert len(engine.calls) == 12
    monkeypatch.setattr(label, "VERSION", "new protocol")
    label.annotate(*job, verify=13)
    assert len(engine.calls) == 15


def test_source_change_during_labeling_does_not_publish(job):
    source, output, _ = job

    def mutate(i, n):
        if i == n:
            source.write_bytes(b"changed")

    with pytest.raises(ValueError):
        label.annotate(*job, progress=mutate)
    assert not output.exists()
    assert not output.with_suffix(".manifest.json").exists()


@pytest.mark.parametrize("asset", ["source", "teacher"])
@pytest.mark.parametrize("via_manifest", [False, True])
def test_annotate_protects_inputs(job, asset, via_manifest):
    source, output, engine = job
    target = source if asset == "source" else engine.path
    original = target.read_bytes()
    if via_manifest:
        target = target.rename(output.with_suffix(".manifest.json"))
        if asset == "source":
            source = target
        else:
            engine.path = target
    else:
        output = target
    with pytest.raises(ValueError):
        label.annotate(source, output, engine)
    assert target.read_bytes() == original


def test_prepare_preserves_download_metadata(prefixes):
    manifest = prefixes / "manifest.json"
    manifest.write_bytes(b"download metadata")
    with pytest.raises(ValueError):
        prepare.prepare(prefixes, manifest)
    assert manifest.read_bytes() == b"download metadata"


@pytest.mark.parametrize("name", ["input.csv", "input.manifest.json"])
def test_label_preserves_preparation_metadata(job, name):
    source, _, engine = job
    manifest = source.with_suffix(".manifest.json")
    manifest.write_bytes(b"preparation metadata")
    with pytest.raises(ValueError):
        label.annotate(source, source.with_name(name), engine)
    assert manifest.read_bytes() == b"preparation metadata"


def test_independent_outputs_can_share_a_shard_cache(job):
    source, output, engine = job
    other = output.with_name("other.jsonl")

    def overlap(i, n):
        if i == 2:
            label.annotate(source, other, engine, chunk=2)

    label.annotate(*job, chunk=2, progress=overlap)
    assert other.read_bytes() == output.read_bytes()


@pytest.mark.parametrize("refutation", [False, True])
def test_verification_reopens_all_root_moves_and_checks_both_defences(refutation):
    pos = Position("7k/5b2/8/8/2N5/3B4/8/7K w - - 0 1")
    after = pos.play("d3e4")
    seen = []

    class Engine:
        def analyse(self, board, *, depth, multipv=3, moves=None):
            seen.append((depth, moves))
            if board.fen == pos.fen:
                assert moves is None and multipv == 3
                roots = ("c4a3", "d3e4", "c4a5") if depth == 9 else ("d3e4", "c4b2", "c4a3")
                return [_line(m, depth) for m in roots]
            assert board.fen == after.fen and depth == 12 and multipv == 1
            return [_line(moves[0], depth, 80 if refutation and "f7c4" not in moves else 0)]

    data = label.label_one(Engine(), _row(pos, "c4a3"), depth=9, verify=12)
    assert seen[:2] == [(9, None), (12, None)]
    assert seen[2:] == [(12, ["f7c4"]), (12, sorted(set(after.legal) - {"f7c4"}))]
    assert data["initial"] == ["c4a3", "d3e4", "c4a5"]
    candidate, second, third = data["candidates"]
    assert candidate["move"] == "d3e4" and second["move"] == "c4b2"
    assert candidate["style"] is (None if refutation else True)
    assert candidate["reason"] == ("defence_disagrees" if refutation else "sound_offer")
    assert candidate["accepted"]["move"] == "f7c4" and candidate["declined"] is not None
    assert second["style"] is third["style"] is False


def test_inconclusive_material_does_not_become_a_negative():
    pos = Position("7k/3b4/8/6p1/8/3R4/7B/6K1 w - - 0 1")

    class Engine:
        def analyse(self, board, *, depth):
            return [_line(m, depth) for m in ("h2f4", "d3d7", "g1f1")]

    data = label.label_one(Engine(), _row(pos, "h2f4"), depth=9, verify=12)
    top = data["candidates"][0]
    assert top["reason"] == "uncertain_exchange" and top["style"] is None
