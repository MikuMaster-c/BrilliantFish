"""Synthetic CPU search positions. No weights, teacher or network required."""

import json
from threading import Event

import pytest

from brilliantfish.player import MATE, choose
from brilliantfish.rules import Position
from brilliantfish.tactics import offers

TIE = "2r3k1/3p1ppp/4QQ2/8/8/8/1q4PP/4R2K w - - 0 34"
PROMOTION = "8/6Pp/p4K1k/R7/8/8/8/8 w - - 0 58"


class FixedModel:
    def __init__(self, policy: str, style: str):
        self.policy = policy
        self.style = style
        self.calls = 0

    def predict(self, pos: Position):
        self.calls += 1
        assert self.policy in pos.legal and self.style in pos.legal
        return {self.policy: 1.0}, (0.0, 0.0, 1.0), {self.style: 1.0}


@pytest.mark.parametrize(
    ("fen", "move"),
    [
        ("4r1k1/3Q1ppp/8/8/8/8/5PPP/6K1 b - - 0 42", "e8e1"),
        ("8/4N3/7p/R3Pp1k/5K1p/8/8/8 w - f6 0 30", "e5f6"),
        ("2r3k1/3p1ppp/4Q3/8/8/8/1q4PP/4R2K w - - 0 34", "e6e8"),
        ("2r3k1/3p1pp1/4Q2p/8/8/8/1q4PP/4R2K w - - 0 34", "e6d7"),
        ("3r2k1/5ppp/8/1n6/8/N6Q/1q4PP/4R2K w - - 0 34", "h3d7"),
        ("3r2k1/q4ppp/8/8/3N4/3Q4/b5PP/4R2K w - - 0 36", "d4c6"),
        ("3q2k1/p4pp1/3N4/8/8/7R/5PPP/6K1 w - - 0 40", "h3h8"),
    ],
)
def test_tactical_search(fen: str, move: str):
    pos = Position(fen)
    decision = choose(pos)
    assert decision.move == decision.pv[0] == move
    assert decision.depth == 2 and decision.nodes >= len(pos.legal) * 2
    assert pos.fen == fen
    for step in decision.pv:
        pos = pos.play(step)


def test_style_changes_only_an_exact_tie_after_examining_defenses():
    pos = Position(TIE)
    ordinary, styled = choose(pos), choose(pos, style=True)
    assert ordinary.move == "e6f7"
    assert styled.reason == "style"
    assert styled.pv == ("e6e8", "c8e8", "e1e8")
    assert ordinary.cp == styled.cp == MATE - 3
    assert ordinary.nodes == styled.nodes
    assert choose(pos, style=True, depth=1).move == ordinary.move
    assert json.loads(json.dumps(styled.as_dict()))["pv"] == list(styled.pv)


def test_learned_style_can_rank_equally_fast_credible_mates():
    pos = Position("2r3k1/3R1ppp/4QQ2/8/8/8/1q4PP/4R2K w - - 0 34")
    for preference in ("d7d8", "f6d8"):
        model = FixedModel("e6f7", preference)
        decision = choose(pos, model=model, style=True)
        assert decision.move == preference and decision.reason == "style"
        assert decision.cp == MATE - 3


def test_bound_is_not_a_tie_even_if_first_acceptance_loses_by_mate():
    pos = Position("r2r2k1/5p2/8/6N1/4Q2R/8/1q4PP/7K w - - 0 34")
    # ...Kxh8 allows Qh7#, apparently equalling the real best line.
    # ...Qxh8 refutes the rook sacrifice. A cutoff at equality misses it.
    assert any(o.credible for o in offers(pos, "h4h8"))
    model = FixedModel("e4h7", "h4h8")
    decision = choose(pos, style=True, model=model)
    assert decision.pv == ("e4h7", "g8f8", "h7f7")
    assert decision.cp == MATE - 3


def test_policy_breaks_ties_but_style_requires_a_credible_offer():
    model = FixedModel("e2e4", "d2d4")
    decision = choose(Position(), model=model, style=True)
    assert model.calls == 1
    assert decision.reason == "policy" and decision.move == "e2e4"


def test_policy_cannot_prefer_stalemate_to_underpromotion_mate():
    pos = Position(PROMOTION)
    decision = choose(pos, model=FixedModel("g7g8q", "g7g8q"), style=True)
    assert decision.move == "g7g8n" and decision.cp == MATE - 1
    for move, cp in [("g7g8q", 0), ("g7g8n", -MATE)]:
        terminal = choose(pos.play(move))
        assert terminal.move == "0000" and terminal.cp == cp
        assert terminal.nodes == terminal.depth == 0 and not terminal.pv


def test_style_cannot_claim_credit_for_offer_after_draw():
    pos = Position("4k3/8/8/2q5/8/8/8/R3K3 w - - 99 1")
    assert any(o.credible for o in offers(pos, "a1a3"))
    model = FixedModel("a1a8", "a1a3")
    result = choose(pos, style=True, model=model)
    assert result.pv == ("a1a8",) and result.cp == 0
    assert result.reason != "style"


def test_forced_loss_encodes_mate_distance():
    pos = Position("6k1/8/7B/8/8/8/6PP/r6K w - - 1 46")
    result = choose(pos, style=True)
    assert result.pv == ("h6c1", "a1c1") and result.cp == 2 - MATE


def test_search_tracks_repetitions_and_root_plays_until_automatic_draw():
    pos = Position("6nk/8/8/8/8/8/8/1Q4NK w - - 0 1")
    loop = ("g1f3", "g8f6", "f3g1", "f6g8")
    for move in loop + loop[:-1]:
        pos = pos.play(move)
    assert choose(Position(pos.fen)).cp < 0
    result = choose(pos)
    assert result.pv == ("f6g8",) and result.cp == 0
    pos = pos.play(result.move)
    assert pos.repetitions == 3 and choose(pos).move in pos.legal
    for move in loop * 2:
        pos = pos.play(move)
    assert pos.repetitions == 5 and choose(pos).move == "0000"


def test_budget_discards_partial_iterations():
    pos = Position(TIE)
    first = choose(pos, depth=1)
    result = choose(pos, style=True, depth=3, nodes=first.nodes + 1)
    assert result.nodes == first.nodes + 1
    assert result.depth == 1 and result.pv == first.pv and result.cp == first.cp
    assert choose(pos, nodes=1).depth == 0


def test_stop_and_expired_clock_skip_inference_and_play_legal_fallback():
    stop = Event()
    stop.set()
    model = FixedModel("e2e4", "d2d4")
    pos = Position()
    result = choose(pos, stop=stop, model=model)
    assert result == choose(pos, movetime_ms=0, model=model)
    assert result.nodes == result.depth == model.calls == 0
    assert result.reason == "fallback" and result.move in pos.legal


def test_inference_time_counts_against_budget(monkeypatch):
    now = 0.0
    monkeypatch.setattr("brilliantfish.player.perf_counter", lambda: now)

    class SlowModel(FixedModel):
        def predict(self, pos: Position):
            nonlocal now
            now += 0.01
            return super().predict(pos)

    model = SlowModel("e2e4", "d2d4")
    result = choose(Position(), model=model, movetime_ms=5)
    assert model.calls == 1 and result.nodes == 0 and result.reason == "fallback"


@pytest.mark.parametrize("limits", [{"nodes": 0}, {"depth": 0}, {"movetime_ms": -1}])
def test_invalid_limits(limits):
    with pytest.raises(ValueError):
        choose(Position(), **limits)
