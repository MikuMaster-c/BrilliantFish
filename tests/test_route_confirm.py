"""Check the second diagnostic without invoking an external opponent."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import Mock

import pytest

from brilliantfish.certified import Extension
from brilliantfish.conversion import Rescue
from brilliantfish.player import MATE, Decision
from brilliantfish.rules import Position


def load(name):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).parents[1] / "experiments" / (name + ".py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


confirm = load("route_confirm")


def position(history=""):
    p = Position()
    for move in history.split():
        p = p.play(move)
    return p


def decision(move, cp=0, reason="search", depth=2):
    return Decision(move, depth, 52, cp, (move,), reason)


def trial(move, **kwargs):
    return Extension(decision(move, **kwargs), 10)


TARGET = dict(history=[], move="e2e4", base="d2d4", kind="target")
FOLLOW = dict(history=["e2e4", "e7e5"], move="g1f3", base="f1c4", kind="follow")
LATER = dict(history="e2e4 e7e5 g1f3 b8c6".split(), move="b1c3", base="d2d4", kind="setup")


def test_private_runner_and_input_fingerprints():
    original = load("opening_match")
    assert original.SEEDS == tuple(range(11101, 11125))
    assert original.ROOT == Path("runs/route")
    assert confirm.runner.SEEDS == tuple(range(12001, 12097))
    assert confirm.runner.ROOT == Path("runs/route-confirm")
    assert original.RoutePlayer is not confirm.runner.RoutePlayer
    assert {"opening_match.py", "route_confirm.py", "conversion.py"} <= confirm._code().keys()


@pytest.mark.parametrize(
    "entries",
    [
        [FOLLOW],
        [TARGET | {"kind": "setup"}, FOLLOW],
        [TARGET, FOLLOW, FOLLOW],
        [TARGET, FOLLOW | {"move": "a2a8"}],
        [TARGET, FOLLOW | {"history": ["d2d4", "e7e5"]}],
        [TARGET, FOLLOW | {"history": ["e2e4"]}],
        [TARGET, FOLLOW | {"history": ["e2e4", "e7e5", "g1f3", "b8c6"]}],
    ],
)
def test_reject_unattached_or_illegal_follow(entries):
    with pytest.raises(ValueError):
        confirm._book({"entries": entries})


def test_only_one_follow_after_actual_target():
    proof = Mock()
    proof.decide.side_effect = [trial("d2d4"), trial("f1c4"), trial("d2d4"), trial("f1c4")]
    book = confirm._book({"entries": [FOLLOW, TARGET, LATER]})
    player = confirm.ConfirmPlayer(None, proof, book, True)
    assert player(Position()) == "e2e4"
    assert player(position("e2e4 e7e5")) == "g1f3"
    assert player(position("e2e4 e7e5 g1f3 b8c6")) == "d2d4"
    assert [d["kind"] for d in player.log] == ["target", "follow", None]
    player.reset()
    assert player(position("e2e4 e7e5")) == "f1c4"
    assert player.log[0]["kind"] is None
    assert proof.reset.call_count == 2


@pytest.mark.parametrize(
    "reason,cp,status",
    [
        ("search", MATE - 3, "mate_protected"),
        ("proved_offer", MATE - 5, "mate_protected"),
        ("proof_continuation", MATE - 1, "mate_protected"),
        ("search", 0, "base_mismatch"),
    ],
)
def test_do_not_override_proof_or_mismatch_on_follow(reason, cp, status):
    proof = Mock()
    proof.decide.side_effect = [trial("d2d4"), trial("b1c3", cp=cp, reason=reason)]
    book = confirm._book({"entries": [TARGET, FOLLOW]})
    player = confirm.ConfirmPlayer(None, proof, book, True)
    assert player(Position()) == "e2e4"
    assert player(position("e2e4 e7e5")) == "b1c3"
    assert player.log[-1]["status"] == status


def test_no_late_reentry_if_immediate_reply_is_outside_the_table():
    proof = Mock()
    proof.decide.side_effect = [trial("d2d4"), trial("f1c4"), trial("d2d4")]
    late = LATER | {"history": "e2e4 c7c5 f1c4 d7d6".split()}
    book = confirm._book({"entries": [TARGET, FOLLOW, late]})
    player = confirm.ConfirmPlayer(None, proof, book, True)
    assert player(Position()) == "e2e4"
    assert player(position("e2e4 c7c5")) == "f1c4"
    assert player(position("e2e4 c7c5 f1c4 d7d6")) == "d2d4"
    assert [d["kind"] for d in player.log] == ["target", None, None]


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("change", [True, False])
def test_same_conversion_check_in_both_arms(enabled, change, monkeypatch):
    pos = position("g1f3 g8f6 f3g1 f6g8")
    proof = Mock()
    proof.decide.return_value = trial("g1f3")
    original = proof.decide.return_value.selected
    choice = decision("e2e4", 122, "conversion", 3) if change else original
    guard = Mock(return_value=Rescue(choice, True, 1234))
    monkeypatch.setattr(confirm, "protect", guard)
    player = confirm.ConfirmPlayer(None, proof, {}, enabled)
    assert player(pos) == choice.move
    guard.assert_called_once_with(pos, original, model=None)
    d = player.log[0]
    assert d["original"] == original.as_dict() and d["extra_nodes"] == 1234
    assert d["nodes"] == 62 and d["tried"]
    confirm._check_conversion(pos, d)
    for edited in ({"extra_nodes": 18001}, {"tried": False}, {"nodes": 6001}):
        with pytest.raises(ValueError):
            confirm._check_conversion(pos, d | edited)


def test_pairing_preserves_first_search_and_both_budgets(monkeypatch):
    r = confirm.runner
    monkeypatch.setattr(r, "LIMIT", 4)
    line = "d2d4 e7e5 f1c4 g8f6".split()

    def move(pos):
        if pos.moves == ("d2d4", "e7e5"):
            return "g1f3"
        return line[len(pos.moves)]

    proof = Mock()
    proof.decide.side_effect = lambda pos, **kw: trial(move(pos))
    monkeypatch.setattr(r, "ProofPlayer", lambda *args: proof)
    guards = Mock(wraps=confirm.conversion.protect)
    monkeypatch.setattr(confirm, "protect", guards)
    opponent = Mock(return_value=move)
    book = confirm._book({"entries": [TARGET, FOLLOW]})
    rows = r._games(12001, book, None, None, opponent)
    assert guards.call_count == sum(g["decisions"] for g in rows)
    reviews = [r._inspect(g, None, ({}, {})) for g in rows]
    summary = r._describe(rows, reviews)
    assert summary["actions"]["style"]["book_lookups"] == {
        "target.changed": 1,
        "follow.changed": 1,
    }
    for v in ("control", "style"):
        x = summary["actions"][v]["conversion"]
        assert x["tried"] == x["changed"] == x["extra_nodes"] == 0
        assert x["base_plus_proof_nodes"] == 4 * 62
    rows[0]["trace"][0]["original"]["nodes"] += 1
    with pytest.raises(ValueError, match="budget"):
        confirm._check_games(rows, 12001, book)
