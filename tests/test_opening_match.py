"""Synthetic tests of opening lookup, audit attribution and resumable paired games."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from brilliantfish import arena
from brilliantfish.certified import Extension
from brilliantfish.judge import Review
from brilliantfish.player import MATE, Decision
from brilliantfish.rules import Position

_spec = importlib.util.spec_from_file_location(
    "opening_match", Path(__file__).parents[1] / "experiments" / "opening_match.py"
)
om = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(om)


def route(history="", move="e2e4", base="d2d4", kind="setup"):
    return dict(history=history.split(), move=move, base=base, kind=kind)


def trial(move, cp=0, reason="search"):
    return Extension(Decision(move, 2, 100, cp, (move,), reason), 10)


def position(history):
    p = Position()
    for m in history.split():
        p = p.play(m)
    return p


@pytest.mark.parametrize(
    "items",
    [
        [route(), route()],
        [route("e2e5")],
        [route(move="e2e5")],
        [route(base="a2a7")],
        [route(kind="open")],
        [route() | {"history": "e2e4"}],
        [route("f2f3 e7e5 g2g4 d8h4")],
    ],
)
def test_bad_books(items):
    with pytest.raises(ValueError):
        om._book({"entries": items})


def test_full_history_target_stop_and_reset():
    history = "e2e4 e7e5 g1f3 b8c6"
    prefix = history + " f1c4 g8f6"
    book = om._book(
        {"entries": [route(history, "f1c4", "d2d4", "target"), route(prefix, "b1c3", "e1g1")]}
    )
    p = position(history)
    alt = position("g1f3 b8c6 e2e4 e7e5")
    assert p.key == alt.key and p.moves != alt.moves
    proof = Mock()
    proof.decide.side_effect = [
        trial("d2d4"),
        trial("d2d4"),
        trial("e1g1"),
        trial("b1c3"),
        trial("e1g1"),
    ]
    player = om.RoutePlayer(None, proof, book, True)
    assert player(alt) == "d2d4"
    assert player(p) == "f1c4"
    assert player(position(prefix)) == "e1g1"
    assert player.used
    player.reset()
    assert not player.log and not player.used
    assert player(p) == "b1c3"
    assert player.log[-1]["status"] == "base_mismatch"
    last = position(prefix)
    assert player(last) == "b1c3"
    proof.decide.assert_called_with(last, model=None, depth=2, nodes=6000, shared_limit=True)
    assert proof.reset.call_count == 2


@pytest.mark.parametrize(
    "cp,reason", [(MATE - 5, "search"), (MATE - 5, "proved_offer"), (0, "proof_continuation")]
)
def test_book_never_overrides_mate(cp, reason):
    proof = Mock()
    proof.decide.return_value = trial("d2d4", cp, reason)
    player = om.RoutePlayer(None, proof, om._book({"entries": [route()]}), True)
    assert player(Position()) == "d2d4"
    assert player.log[0]["status"] == "mate_protected"


def test_unchanged_target_counts_as_used():
    proof = Mock()
    proof.decide.return_value = trial("d2d4")
    book = om._book({"entries": [route(move="d2d4", kind="target")]})
    player = om.RoutePlayer(None, proof, book, True)
    assert player(Position()) == "d2d4"
    assert player.used and player.log[0]["status"] == "unchanged"


def test_schedule_trace_and_audit_without_an_engine(monkeypatch):
    monkeypatch.setattr(om, "LIMIT", 4)
    proof = Mock()
    line = "d2d4 d7d5 g1f3 g8f6".split()
    proof.decide.side_effect = lambda pos, **k: trial(line[len(pos.moves)])
    monkeypatch.setattr(om, "ProofPlayer", lambda *args: proof)
    opponent = Mock(return_value=lambda p: line[len(p.moves)])
    book = om._book({"entries": [route()]})
    seed = 123
    rows = om._games(seed, book, None, None, opponent)
    assert opponent.call_count == 4 and all(c.args == (seed,) for c in opponent.call_args_list)
    reports = [om._inspect(g, None, ({}, {})) for g in rows]
    summary = om._describe(rows, reports)
    assert summary["unique_games"] == 2
    assert summary["actions"]["control"]["changed_games"] == 0
    assert summary["actions"]["style"]["changed_games"] == 1
    assert summary["termination"] == {"max_plies": 4}
    assert summary["d16"]["paired"]["changed_pairs"] == 1
    assert summary["d16"]["variants"]["style"]["style"]["win_and_proxy_rate"] is None
    with pytest.raises(ValueError, match="incomplete"):
        om._check_games(rows[:-1], seed, book)
    # An unlogged difference of the underlying selectors must not count as a book gain.
    first = next(g["trace"][0] for g in rows if g["variant"] == "style" and g["color"] == "w")
    first.update(base="e2e4", status="base_mismatch")
    with pytest.raises(ValueError, match="different base"):
        om._check_games(rows, seed, book)
    first.update(base="d2d4", status="changed")
    rows[0]["trace"][0]["nodes"] = 6001
    with pytest.raises(ValueError, match="trace"):
        om._check_games(rows, seed, book)


def test_discard_failed_games(monkeypatch):
    proof = Mock()
    proof.decide.side_effect = RuntimeError("inference")
    monkeypatch.setattr(om, "ProofPlayer", lambda *args: proof)
    with pytest.raises(ValueError, match="failed game"):
        om._games(1, {}, None, None, Mock(return_value=lambda p: p.legal[0]))


def test_shard_verification(tmp_path):
    path = tmp_path / "seed.json"
    om._save(path, "model-a", [{"id": 1}])
    assert om._load(path, "model-a") == [{"id": 1}]
    with pytest.raises(ValueError, match="stale"):
        om._load(path, "model-b")
    content = json.loads(path.read_bytes())
    content["data"][0]["id"] = 2
    path.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="corrupt"):
        om._load(path, "model-a")


def test_strict_deduplication_restarts_after_a_veto():
    events = [
        dict(
            verdict="sound_offer",
            strict="mating_exchange",
            ply=3,
            key="a",
            ids=["d1"],
            known=False,
        ),
        dict(
            verdict="sound_offer", strict="sound_offer", ply=7, key="b", ids=["d1"], known=True
        ),
        dict(
            verdict="sound_offer", strict="sound_offer", ply=9, key="c", ids=["d1"], known=False
        ),
        dict(
            verdict="sound_offer",
            strict="sound_offer",
            ply=15,
            key="c",
            ids=["a1"],
            known=False,
        ),
    ]
    assert om._score_events(events, "verdict") == events[:1]
    assert om._score_events(events, "strict") == events[1:2]
    assert om._score_events(events, "strict", True) == events[2:3]


def test_selective_deeper_review_and_deduplication(monkeypatch):
    line = "e2e4 e7e5 g1f3 d7d6 f1c4 c8g4 b1c3 g7g6 f3e5 g4d1 c4f7 e8e7 c3d5".split()

    def choose(pos):
        return line[len(pos.moves)]

    rows = list(
        arena.paired_games(
            {"control": choose, "style": choose},
            openings=arena.OPENINGS[:1],
            opponents={"synthetic": lambda seed: choose},
        )
    )

    def fake(engine, pos, move, depth, **kwargs):
        verdict = (
            "sound_offer"
            if depth == 20
            else "defence_disagrees"
            if move == "f3e5"
            else "no_offer"
        )
        return Review(move, verdict, (), ())

    monkeypatch.setattr(om.matches, "review", fake)
    deep = Mock(side_effect=fake)
    monkeypatch.setattr(om, "review", deep)
    monkeypatch.setattr(om, "strict_screen", lambda pos, review: review.verdict)
    caches = ({}, {})
    for g in rows:
        g["trace"] = []
    reports = [om._inspect(g, None, caches) for g in rows]
    results = om._describe(rows, reports)
    assert deep.call_count == results["unique_d20"] == 1
    assert results["d20_transitions"] == {"defence_disagrees->sound_offer": 1}
    for v in ("control", "style"):
        assert results["d16"]["variants"][v]["winning_events"] == 0
        assert results["strict_d16_partial_d20"]["variants"][v]["winning_events"] == 1


def test_invalid_match_configuration(tmp_path):
    for command in (None, ["example", "--seed", "{seed}"]):
        with pytest.raises(ValueError):
            om._configuration(SimpleNamespace(command=command, output=tmp_path))
