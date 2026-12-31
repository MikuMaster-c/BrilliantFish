"""Holdout sampling and teacher handoff use only synthetic inputs here."""

import hashlib
import importlib.util
import json
import random
from itertools import chain
from pathlib import Path
from unittest.mock import Mock

import pytest

from brilliantfish.prepare import canonical, restore
from brilliantfish.rules import Position
from brilliantfish.sources import Sample

_spec = importlib.util.spec_from_file_location(
    "curve_data", Path(__file__).parents[1] / "experiments" / "curve_data.py"
)
curve = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(curve)


def game(group, seed):
    rng = random.Random(seed)
    pos = Position()
    samples = []
    for ply in range(18):
        move = rng.choice(sorted(pos.legal))
        if ply in (8, 11, 12, 16, 17):
            samples.append(Sample(group, "game", pos, move))
        pos = pos.play(move)
    return samples


def test_natural_draw_ignores_recorded_outcome_and_offer_filter(monkeypatch):
    groups = [game(f"key{i}", i) for i in range(24)]
    games = curve.eligible(chain.from_iterable(groups), set(), set())
    monkeypatch.setattr(curve, "offers", Mock(side_effect=AssertionError("consulted offers")))
    a, totals = curve.draw(games, natural=12, offer=0)
    b, _ = curve.draw(dict(reversed(list(games.items()))), natural=12, offer=0)
    assert a == b and totals == {"natural": 12}
    assert len({r["group"] for r in a}) == 12
    assert all(r["stratum"] == "natural" and r["split"] == "test" for r in a)
    assert all(len(restore(r).moves) in (12, 16, 17) for r in a)
    curve.validate(a, set(), set())


def test_enrichment_only_sees_remaining_groups(monkeypatch):
    groups = [game(f"key{i}", i) for i in range(18)]
    games = curve.eligible(chain.from_iterable(groups), set(), set())
    fixed, _ = curve.draw(games, natural=7, offer=0)
    excluded = {games[r["group"]][0][:12] for r in fixed}
    visited = set()

    def filter_move(pos, move):
        assert move in pos.legal
        assert pos.moves[:12] not in excluded
        visited.add(pos.moves[:12])
        return [Mock(credible=len(pos.moves) == 16)]

    monkeypatch.setattr(curve, "offers", filter_move)
    rows, totals = curve.draw(games, natural=7, offer=5)
    assert totals == {"natural": 7, "offer": 5, "offer_games_screened": 5}
    assert len(visited) == 5
    assert {r["group"] for r in rows if r["stratum"] == "natural"} == {
        r["group"] for r in fixed
    }
    assert all(len(r["history"]) == 16 for r in rows if r["stratum"] == "offer")
    curve.validate(rows, set(), set())


def test_rerun_does_not_accept_missing_decisions_or_conflicting_history():
    first, second = game("a", 1), game("b", 2)
    games = curve.eligible(first + second, {"a"}, {canonical(second[2].position)})
    assert set(games) == {"b"} and [p for p, k in games["b"][1]] == [16, 17]
    history, _ = games["b"]
    with pytest.raises(ValueError, match="history"):
        list(curve.extract("b", history, {16: "wrong diagram"}))
    rows, _ = curve.draw(games, natural=1, offer=0)
    assert restore(rows[0]).moves == tuple(rows[0]["history"])
    with pytest.raises(ValueError, match="duplicate"):
        curve.validate(rows + rows, set(), set())
    with pytest.raises(ValueError, match="duplicate"):
        curve.validate(rows, {"b"}, set())
    with pytest.raises(ValueError, match="duplicate"):
        curve.validate(rows, set(), {canonical(restore(rows[0]))})


def test_group_and_position_deduplication_precedes_offer_count(monkeypatch):
    first = game("a", 8)[-1:]
    second = game("b", 8)[-1:]
    games = curve.eligible(first + second + game("a", 12), set(), set())
    assert len(games) == 2
    monkeypatch.setattr(curve, "offers", Mock(side_effect=AssertionError("reused position")))
    rows, counts = curve.draw(games, natural=1, offer=1)
    assert len(rows) == 1
    assert counts == {"natural": 1, "duplicates_only": 1}


def test_shortfall_is_retained_when_no_more_offers(monkeypatch):
    games = curve.eligible(game("a", 1) + game("b", 2), set(), set())
    monkeypatch.setattr(curve, "offers", lambda pos, move: [Mock(credible=False)])
    rows, counts = curve.draw(games, natural=1, offer=2)
    assert len(rows) == 1 and counts == {"natural": 1, "offer_games_screened": 1}


def test_bounded_prefix_fetch_and_mismatch(tmp_path, monkeypatch):
    data = b"abcd"
    monkeypatch.setattr(curve, "SIZE", len(data))
    monkeypatch.setattr(curve, "PIN", hashlib.sha256(data).hexdigest())

    class Reply:
        status = 200
        headers = {"Content-Range": "bytes 0-3/100"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, n):
            assert n == 5
            return data

    def open_prefix(req, *, timeout):
        assert req.get_header("Range") == "bytes=0-3"
        return Reply()

    monkeypatch.setattr(curve, "urlopen", open_prefix)
    with pytest.raises(ValueError, match="partial"):
        curve.source(tmp_path)
    Reply.status = 206
    path = curve.source(tmp_path)
    assert path.read_bytes() == data
    path.write_bytes(b"bad!")
    with pytest.raises(ValueError, match="changed"):
        curve.source(tmp_path)
    assert path.read_bytes() == b"bad!"


def test_teacher_handoff_returns_only_provenance(tmp_path, monkeypatch):
    folder = tmp_path / "curve"
    folder.mkdir()
    source = folder / "panel.jsonl"
    source.write_bytes(b"test\n")
    meta = dict(
        input_sha256=curve.PIN,
        seed=curve.SEED,
        sha256=curve.digest(source),
        by_source={"game": 1},
    )
    curve.write_json(source.with_suffix(".manifest.json"), meta)
    fake_engine = Mock()
    fake_engine.return_value.__enter__ = Mock(
        return_value=type("Teacher", (), {"name": "Stockfish 19"})()
    )
    fake_engine.return_value.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(curve, "Stockfish", fake_engine)

    def fake_annotate(src, dest, engine, *, depth, verify, progress):
        assert (depth, verify) == (12, 12)
        assert src == source
        dest.write_bytes(b"unspecified\n")
        return {
            "rows": 1,
            "by_source": {"game": 1},
            "sha256": curve.digest(dest),
            "source_sha256": curve.digest(src),
            "executable_sha256": "digest",
            "positive_moves": "hidden",
            "reasons": "hidden",
        }

    monkeypatch.setattr(curve, "annotate", fake_annotate)
    summary = curve.label(tmp_path, Path("sf"))
    assert "hidden" not in json.dumps(summary)
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        curve.label(tmp_path, Path("sf"))
