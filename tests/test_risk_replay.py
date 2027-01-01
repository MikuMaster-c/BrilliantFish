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
from experiments import risk_verify as live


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


def test_live_replay_checks_prices_even_when_the_move_is_unchanged(monkeypatch):
    game = fixed_game(3)
    server = SimpleNamespace(model=None, proof=ProofPlayer("forcing"), book=None)
    monkeypatch.setattr(games, "server", server, raising=False)
    result = live.check_game(game, "control")
    assert result["games"] == 1 and result["switches"] == 1
    assert result["decisions"] == game["decisions"] and not result["setup"]
    game["trace"][0]["risk"]["base_win_pct"] += 0.1
    with pytest.raises(ValueError, match="changed decision"):
        live.check_game(game, "control")


def test_prepared_game_trace_distinguishes_setup_from_a_risk_offer(monkeypatch):
    start = arena.OPENINGS[0]
    position = start.position()
    proof = ProofPlayer("forcing")
    base = proof.decide(position, model=None, depth=2, nodes=6000, shared_limit=True).selected
    # A one-ply schedule only needs one setup entry. Use a known base when
    # running the pure search so the test does not require the student model.
    book = practice.Repertoire([dict(history=[], base=base.move, move="e2e4", kind="setup")])
    server = SimpleNamespace(model=None, proof=proof, book=book)
    monkeypatch.setattr(games, "server", server, raising=False)
    note = []

    def select(pos):
        decision = practice._turn(
            dict(
                human="b", mode="prepare", play=True, moves=list(pos.moves), brilliance_risk=20
            ),
            None,
            proof,
            book,
        )["decision"]
        note.append(decision)
        return decision["move"]

    group = arena._group(start, "maia3-5m-500", 18101, 1)
    game = arena._play(group, "style", "w", position, select, Mock(side_effect=AssertionError))
    game.update(level=20, trace=note)
    games.validate(game, prepare=True)
    checked = live.check_game(game, "prepare")
    assert checked["setup"] == 1 and checked["switches"] == 0
    with pytest.raises(ValueError, match="opening override"):
        games.validate(game)
    for kind in ("book_target", "book_follow"):
        altered = deepcopy(game)
        altered["trace"][0]["reason"] = kind
        with pytest.raises(ValueError, match="opening override"):
            games.validate(altered, prepare=True)
