"""Small composed positions with explicit defending alternatives."""

import json

import pytest

from brilliantfish.proof import prove, verify
from brilliantfish.rules import Position

SAC = "2r3k1/3p1ppp/4Q3/8/8/8/1q4PP/4R2K w - - 0 34"
QUIET = "7k/5Q2/7K/8/8/8/pR6/8 w - - 0 1"
TRAP = "r2r2k1/5p2/8/6N1/4Q2R/8/1q4PP/7K w - - 0 34"
PROMOTION = "8/6Pp/p4K1k/R7/8/8/8/8 w - - 0 58"


@pytest.mark.parametrize(
    ("fen", "move"),
    [
        (PROMOTION, "g7g8n"),
        ("8/4N3/7p/R3Pp1k/5K1p/8/8/8 w - f6 0 30", "e5f6"),
        ("5k2/4p1pB/8/1B6/8/8/8/4K2R w K - 0 1", "e1g1"),
        ("4r1k1/3Q1ppp/8/8/8/8/5PPP/6K1 b - - 99 42", "e8e1"),
    ],
)
def test_root_mates_including_special_moves(fen, move):
    pos = Position(fen)
    result = prove(pos, move, nodes=1, max_moves=1)
    assert result.nodes == result.distance == 1
    assert result.pv == (move,)
    assert result.certificate == {"move": move, "replies": {}}
    assert verify(pos, result.certificate)


def test_stalemate_is_not_checkmate():
    pos = Position(PROMOTION)
    assert prove(pos, "g7g8q").certificate is None
    assert not verify(pos, {"move": "g7g8q", "replies": {}})


def test_quiet_offer_requires_every_promotion_with_and_without_capture():
    pos = Position(QUIET)
    assert not pos.play("b2b1").in_check
    result = prove(pos, "b2b1", max_moves=2)
    data = json.loads(json.dumps(result.as_dict()))
    assert data["distance"] == 3 and data["pv"] == list(result.pv)
    proof = data["certificate"]
    assert set(proof["replies"]) == {f"a2{file}1{kind}" for file in "ab" for kind in "qrbn"}
    assert verify(pos, proof)
    del proof["replies"]["a2b1n"]
    assert not verify(pos, proof)
    proof["replies"]["a2b1k"] = {"move": "f7e8", "replies": {}}
    assert not verify(pos, proof)


@pytest.mark.parametrize(
    ("fen", "move", "special"),
    [
        ("7k/5Q2/7K/8/1p6/8/P7/8 w - - 0 1", "a2a4", "b4a3"),
        ("4k2r/7p/1R6/8/7Q/8/8/2K5 w k - 0 1", "b6b7", "e8g8"),
    ],
)
def test_en_passant_and_castling_are_mandatory_defenses(fen, move, special):
    pos = Position(fen)
    proof = prove(pos, move).certificate
    assert verify(pos, proof)
    del proof["replies"][special]
    assert not verify(pos, proof)


def test_longest_pv_records_the_defense_that_delays_mate():
    pos = Position("7k/5Q2/6K1/8/8/8/p7/8 w - - 0 1")
    assert prove(pos, "f7f2", max_moves=2).certificate is None
    result = prove(pos, "f7f2")
    assert result == prove(pos, "f7f2")
    assert verify(pos, result.certificate)
    assert result.distance == 5
    assert result.pv[:2] == ("f7f2", "h8g8")
    assert not result.certificate["replies"]["a2a1q"]["replies"]
    for move in result.pv:
        pos = pos.play(move)
    assert pos.in_check and not pos.legal


def test_one_losing_acceptance_is_insufficient():
    pos = Position(TRAP)
    # Capturing the rook with the king allows mate. The queen can also take.
    forged = {"move": "h4h8", "replies": {"g8h8": {"move": "e4h7", "replies": {}}}}
    assert not verify(pos, forged)
    assert prove(pos, "h4h8").certificate is None


def test_defender_can_announce_a_fifty_move_claim_before_escaping_check():
    proof = prove(Position(TRAP), "e4h7").certificate
    live = Position(TRAP.replace("0 34", "97 34"))
    assert verify(live, proof)
    pos = Position(TRAP.replace("0 34", "98 34"))
    checked = pos.play("e4h7")
    assert checked.outcome() is None and checked.play("g8f8").halfmove == 100
    assert prove(pos, "e4h7").certificate is None
    assert not verify(pos, proof)


def test_defender_can_already_claim_a_draw_when_checked():
    proof = prove(Position(TRAP), "e4h7").certificate
    pos = Position(TRAP.replace("0 34", "99 34"))
    assert pos.outcome() is None and pos.play("e4h7").outcome() == "1/2-1/2"
    assert prove(pos, "e4h7").certificate is None
    assert not verify(pos, proof)


def test_defender_can_announce_threefold_before_the_reply():
    start = Position(TRAP).play("e4h7").play("g8f8")
    pos = Position(start.fen)
    for move in ("h7e4", "f8g8", "e4h7", "g8f8", "h7e4", "f8g8"):
        pos = pos.play(move)
    checked = pos.play("e4h7")
    assert checked.repetitions == 2 and checked.play("g8f8").repetitions == 3
    fresh = Position(pos.fen)
    proof = prove(fresh, "e4h7").certificate
    assert verify(fresh, proof)
    assert not verify(pos, proof)
    assert prove(pos, "e4h7").certificate is None


def test_no_partial_certificate_under_budget_or_cancellation():
    pos = Position(QUIET)
    full = prove(pos, "b2b1")
    assert full.certificate and prove(pos, "b2b1", nodes=full.nodes) == full
    for limit in (0, 1, full.nodes - 1):
        result = prove(pos, "b2b1", nodes=limit)
        assert result.nodes == limit
        assert result.certificate is None and result.distance is None and not result.pv
    stop = iter([False] * 7 + [True])
    aborted = prove(pos, "b2b1", stop=lambda: next(stop))
    assert aborted.nodes == 7 and aborted.certificate is None
    assert prove(pos, "b2b1", stop=lambda: True).nodes == 0


def test_verifier_rejects_malformed_and_cyclic_objects():
    pos = Position(SAC)
    proof = prove(pos, "e6e8").certificate
    assert verify(pos, proof)
    for bad in (
        None,
        [],
        {},
        {"move": False, "replies": {}},
        {"move": "0000", "replies": {}},
        {"move": "e6e8", "replies": []},
        {"move": "e6e8", "replies": {"c8e8": None}},
        {**proof, "unused": True},
    ):
        assert not verify(pos, bad)
    proof["replies"]["c8e8"] = proof
    assert not verify(pos, proof)


@pytest.mark.parametrize("limits", [{"nodes": -1}, {"max_moves": 0}, {"max_moves": 6}])
def test_invalid_inputs(limits):
    with pytest.raises(ValueError):
        prove(Position(), "e2e4", **limits)


def test_illegal_move_is_rejected():
    with pytest.raises(ValueError):
        prove(Position(), "e2e5")
