"""Synthetic exact-prefix and transposition checks without a model or teacher."""

import importlib.util
import json
from pathlib import Path

import pytest

from brilliantfish.certified import Extension
from brilliantfish.player import Decision
from brilliantfish.repertoire import Repertoire
from brilliantfish.rules import Position

_spec = importlib.util.spec_from_file_location(
    "reachability", Path(__file__).parents[1] / "experiments/reachability.py"
)
reach = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reach)


def position(history):
    p = Position()
    for move in history:
        p = p.play(move)
    return p


@pytest.fixture
def sample(monkeypatch):
    # Three white histories lead to exactly the same board. Two use White's
    # selected move order. When the engine is Black, White can play e4.
    prefixes = [
        ("g1f3 b8c6 b1c3 g8f6".split(), "e2e4", "d2d4"),
        ("b1c3 b8c6 g1f3 g8f6".split(), "e2e4", "d2d4"),
        ("g1f3 g8f6 b1c3 b8c6".split(), "e2e4", "d2d4"),
        (["e2e4"], "c7c5", "e7e5"),
    ]
    assert len({position(h).fen for h, _, _ in prefixes[:3]}) == 1
    entries = [dict(history=[], kind="setup", base="b1c3", move="g1f3")]
    responses = {}
    for history, target, base in prefixes:
        entries.append(dict(history=history, kind="target", base=base, move=target))
        root = position(history)
        after = root.play(target)
        for i, reply in enumerate(after.legal):
            branch = after.play(reply)
            student = branch.legal[0]
            move = branch.legal[1] if i == 0 else student
            status = "follow" if i == 0 else "uncovered" if i == 1 else "unchanged"
            if i == 0:
                entries.append(
                    dict(history=list(branch.moves), kind="follow", base=student, move=move)
                )
            row = dict(
                target=root.key, offer=target, reply=reply, fen=branch.fen, student=student
            )
            responses[root.key, target, reply] = dict(row=row, status=status, move=move)
    table = Repertoire(entries)

    def decide(self, pos, *, model, depth, nodes, shared_limit):
        assert model is None and (depth, nodes, shared_limit) == (2, 6000, True)
        entry = table.entries.get(pos.moves)
        if pos.moves in (("g1f3", "b8c6"), ("g1f3", "g8f6")):
            move = "b1c3"  # Required move on a prefix without a table entry.
        else:
            move = entry.base if entry else pos.legal[0]
        return Extension(Decision(move, 2, 1, 0, (move,), "search"), 0)

    monkeypatch.setattr(reach.ProofPlayer, "decide", decide)
    return table, list(responses.values())


def test_real_turn_requires_own_moves_but_allows_any_opponent(sample):
    table, responses = sample
    result = reach.analyze(table, None, object(), responses)
    assert result["setup"]["reachable"] == 1
    assert result["target"]["registered"] == 4
    assert result["target"]["reachable"] == 3
    assert result["target"]["by_color"] == {
        "w": {"registered": 3, "reachable": 2},
        "b": {"registered": 1, "reachable": 1},
    }
    assert result["follow"]["registered"] == 4
    assert result["follow"]["reachable"] == 3
    assert result["reachable_target_positions"] == 2
    replies = result["reachable_replies"]
    extra = sum(r["row"]["offer"] == "e2e4" for r in responses)
    assert replies["histories"] == len(responses) + extra
    assert replies["distinct"] == len(responses)
    assert replies["by_status"] == {
        "follow": 3,
        "uncovered": 3,
        "unchanged": len(responses) + extra - 6,
    }
    assert replies["distinct_by_status"] == {
        "follow": 2,
        "uncovered": 2,
        "unchanged": len(responses) - 4,
    }
    assert "g1f3" not in json.dumps(result)


@pytest.mark.parametrize("problem", ["missing", "duplicate", "fen", "move", "status"])
def test_incomplete_or_stale_follow_checks_fail(sample, problem):
    table, responses = sample
    if problem == "missing":
        responses.pop()
    elif problem == "duplicate":
        responses.append(responses[0])
    elif problem == "fen":
        responses[0]["row"]["fen"] = Position().fen
    elif problem == "move":
        responses[0]["move"] = responses[0]["row"]["student"]
    else:
        responses[0]["status"] = "unchanged"
    with pytest.raises(ValueError, match="reply|continuation"):
        reach.analyze(table, None, object(), responses)


def test_coincidental_choice_does_not_count_as_a_book_override(sample, monkeypatch):
    table, responses = sample
    original = reach._turn

    def plain_search(*args):
        data = original(*args)
        data["decision"]["reason"] = "search"
        return data

    monkeypatch.setattr(reach, "_turn", plain_search)
    with pytest.raises(ValueError, match="did not trigger"):
        reach.analyze(table, None, object(), responses)
