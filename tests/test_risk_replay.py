"""Exercise real paired histories, the budget ledger and replay without Maia or files."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from brilliantfish import arena, practice
from brilliantfish.certified import ProofPlayer
from experiments import risk_games as games
from experiments import risk_replay as rerun
from experiments import risk_studies as studies


def fixed_game(level):
    example = studies.cases()["knight"]
    opening = studies.opening("knight", example)
    # One actual CPU move, a legal human reply and one more CPU move. Build a
    # bounded arena transcript instead of injecting an artificial terminal result.
    group = arena._group(opening, "maia3-5m-500", 42, 3)
    pos = opening.position()
    note = []
    proof = ProofPlayer("forcing")

    def engine(p):
        decision = practice._turn(
            dict(
                human="w",
                mode="control",
                play=True,
                moves=list(p.moves),
                brilliance_risk=level,
            ),
            None,
            proof,
        )["decision"]
        note.append(decision)
        return decision["move"]

    def opponent(p):
        return example["reply"] if example["reply"] in p.legal else p.legal[0]

    game = arena._play(group, "style" if level else "control", "b", pos, engine, opponent)
    game.update(level=level, trace=note)
    games.validate(game)
    return game


def test_rejects_inconsistent_comparisons():
    original = fixed_game(3)
    assert original["trace"][0]["reason"] == "risk_offer"
    for key, value in [
        ("budget_pp", 2),
        ("required_pp", 2),
        ("loss_pp", 0),
        ("nodes", 25000),
        ("status", "incomplete"),
        ("base_move", "f6d5"),
        ("comparisons", []),
    ]:
        data = deepcopy(original)
        data["trace"][0]["risk"][key] = value
        with pytest.raises(ValueError):
            games.validate(data)
    data = deepcopy(original)
    data["trace"][0]["risk"]["comparisons"][1]["offer_cp"] += 1
    with pytest.raises(ValueError):
        games.validate(data)


def test_rematch_checks_the_first_divergence(monkeypatch):
    # Keep a real 200-ply limit, ending after the actual game reaches a result.
    monkeypatch.setattr(
        games,
        "server",
        SimpleNamespace(model=None, proof=ProofPlayer("forcing")),
        raising=False,
    )

    def opponent(pos):
        return pos.legal[0]

    original = games.play_game(0, 500, 42, "w", opponent)
    restarting = Mock(side_effect=AssertionError)
    assert rerun.recompute(original, arena.OPENINGS[0], 500, restarting) == (original, 0)
    altered = deepcopy(original)
    altered["moves"] = [*original["moves"], "a1a2"]
    with pytest.raises(ValueError):
        games.first_change(original, altered)
    with pytest.raises(ValueError):
        rerun.recompute(original, arena.OPENINGS[0], 1500, restarting)
