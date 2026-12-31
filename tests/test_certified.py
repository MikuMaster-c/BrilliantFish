from threading import Event

import pytest

from brilliantfish.certified import Continuation, ProofPlayer, improve, make_player, propose
from brilliantfish.player import MATE, Decision
from brilliantfish.proof import prove, verify
from brilliantfish.rules import Position

START = Position("2r3k1/3p1ppp/4Q3/8/8/8/1q4PP/4R2K w - - 0 34")
MOVE = "e6e8"
BASE = Decision("e6d7", 2, 45, -41, ("e6d7",), "search")


def test_replay_all_defences_across_player_calls():
    pos = Position("7k/5Q2/7K/8/8/8/pR6/8 w - - 0 1")
    player = ProofPlayer("forcing")
    result = prove(pos, "b2b1")
    assert result.certificate
    player.plan.remember(pos, result.certificate)
    after = pos.play("b2b1")
    for defence in after.legal:
        child = after.play(defence)
        forced = player.decide(child, model=None, depth=2, nodes=1)
        assert forced.selected.reason == "proof_continuation"
        assert child.play(forced.selected.move).outcome() == "1-0"
        assert player.plan.follow(Position(child.fen)) is None
    player.reset()
    assert player.plan.follow(pos) is None


def test_invalid_plan_rejected():
    with pytest.raises(ValueError):
        Continuation().remember(START, {"move": MOVE, "replies": {}})


def test_improvement_needs_a_whole_certificate():
    candidates = [o for o in propose(START, None) if o.move == MOVE]
    assert len(candidates) == 1
    result = improve(START, BASE, candidates, method="forcing")
    assert result.selected.move == MOVE and result.selected.cp == MATE - 3
    assert result.certificate and verify(START, result.certificate)
    assert result.spent <= 3000
    assert improve(START, BASE, candidates, nodes=1).selected == BASE
    assert improve(START, BASE, candidates, stop=lambda: True).selected == BASE
    assert not propose(START, None, stop=lambda: True)
    for depth, cp in [(1, 0), (2, MATE - 5)]:
        known = Decision("e6d7", depth, 20, cp, (), "search")
        assert improve(START, known, candidates).selected == known


def test_shared_budget_and_stop():
    player = ProofPlayer("forcing")
    for limit in (1, 10, 400, 6000):
        result = player.decide(START, model=None, depth=2, nodes=limit, shared_limit=True)
        assert result.spent + result.selected.nodes <= limit
    stop = Event()
    stop.set()
    r = player.decide(Position(), model=None, depth=2, nodes=6000, stop=stop)
    assert r.selected.move in Position().legal and r.spent == 0


def test_configuration():
    with pytest.raises(ValueError):
        make_player("joint", None, None)
    with pytest.raises(ValueError):
        ProofPlayer("learned")
    with pytest.raises(ValueError):
        ProofPlayer("unknown")
    assert make_player(None, None, None) is None
    assert make_player("forcing", None, None)


@pytest.mark.parametrize(
    "fen,first,reply,continuation",
    [
        ("7k/2r5/7p/4P1p1/1Q3p2/5P1r/PPq2PR1/KR6 b - - 4 48", "c2b1", "a1b1", "h3h1"),
        (
            "1nkr1qnr/1pp5/p2b1p2/3N2p1/2B1P1p1/4B3/PPPNQPP1/R3R1K1 b - - 1 15",
            "h8h1",
            "g1h1",
            "f8h6",
        ),
    ],
)
def test_verified_continuation_survives_zero_time_and_stop(fen, first, reply, continuation):
    root = Position(fen)
    player = ProofPlayer("forcing")
    trial = player.decide(root, model=None, depth=2, nodes=6000, shared_limit=True)
    assert trial.certificate and trial.selected.move == first
    pos = root.play(first).play(reply)
    stop = Event()
    stop.set()
    for limits in ({"movetime_ms": 0}, {"stop": stop}):
        result = player.decide(pos, model=None, depth=2, nodes=1, shared_limit=True, **limits)
        assert result.selected.reason == "proof_continuation"
        assert result.selected.move == continuation
        assert result.spent == result.selected.nodes == 0
