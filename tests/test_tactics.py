"""Material evidence checks, independent of engine quality and game labels."""

import json
from pathlib import Path

import pytest

from brilliantfish import tactics
from brilliantfish.rules import Position
from brilliantfish.tactics import Offer, may_offer, offers

_EXAMPLES = Path(__file__).parents[1] / "examples" / "diagnostics.jsonl"
_CASES = {
    row["case"]: row
    for row in map(json.loads, _EXAMPLES.read_text(encoding="utf-8").splitlines())
}
_REFLECT = str.maketrans("12345678", "87654321")

# Expected kind, immediate loss, settled loss and mating move by acceptance.
_EXPECTED = {
    # Both d7 and f7 pawns already attack e6. Relocation creates a fresh offer.
    "forced_queen_sacrifice": {"c8e8": ("direct", 9, 4, "e1e8")},
    "unsound_queen_sacrifice": {"c8e8": ("direct", 9, 4, None)},
    "quiet_queen_offer": {
        "b2a3": ("existing", 3, 3, None),
        "b5a3": ("existing", 3, 3, "d7d8"),
        "d8d7": ("direct", 9, 9, "e1e8"),
    },
    "offer_of_unmoved_queen": {"d8d3": ("exposed", 9, 9, "e1e8")},
    "delayed_material_recovery": {"g8h8": ("direct", 5, 5, None)},
    "declined_rook_perpetual": {"g8h8": ("direct", 5, 5, "e4h7")},
    "wrong_taker_masks_refutation": {
        "b2h8": ("direct", 5, 5, None),
        "g8h8": ("direct", 5, 5, "e4h7"),
    },
    "equal_rook_trade": {},
    "unnecessary_sacrifice_still_winning": {"g8h7": ("direct", 4, 4, None)},
    "only_winning_move_no_sacrifice": {},
    "only_legal_interposition": {"a1c1": ("direct", 3, 3, None)},
    "knight_underpromotion_mate": {},
    "queen_promotion_stalemate": {},
    "en_passant_discovered_mate": {},
}


def _material(pos: Position, side: str) -> int:
    placement = pos.fen.split()[0]
    white = sum(
        (placement.count(piece) - placement.count(piece.lower())) * value
        for piece, value in zip("PNBRQ", [1, 3, 3, 5, 9], strict=True)
    )
    return white if side == "w" else -white


def _check_witnesses(start: Position, move: str, offer: Offer) -> None:
    material = _material(start, start.turn)
    after = start.play(move)
    assert after.capture_square(offer.reply) == offer.square
    assert after.piece(offer.square) == offer.victim
    accepted = after.play(offer.reply)
    assert material - _material(accepted, start.turn) == offer.initial_loss
    for sequence, loss in [
        (offer.recaptures, offer.local_loss),
        (offer.recovery, offer.recovery_loss),
    ]:
        pos = accepted
        for action in sequence:
            pos = pos.play(action)
        if loss is not None:
            assert material - _material(pos, start.turn) == loss
    assert offer.immediate_mate == bool(offer.mate_move)
    if offer.mate_move:
        final = accepted.play(offer.mate_move)
        assert final.in_check and not final.legal
    data = offer.as_dict()
    assert data["credible"] is offer.credible
    assert json.loads(json.dumps(data)) == data


@pytest.mark.parametrize("name", _EXPECTED)
@pytest.mark.parametrize("mirror", [False, True])
def test_diagnostics(name: str, mirror: bool) -> None:
    row = _CASES[name]
    pos = Position(row["fen"])
    move = row["uci"]
    expected = _EXPECTED[name]
    if mirror:
        pos = Position(pos.board.mirror().fen())
        move = move.translate(_REFLECT)
        expected = {
            r.translate(_REFLECT): (k, i, loss, mate and mate.translate(_REFLECT))
            for r, (k, i, loss, mate) in expected.items()
        }
    found = offers(pos, move)
    assert may_offer(pos, move) == bool(found)
    assert [o.reply for o in found] == sorted(expected)
    for o in found:
        assert (o.kind, o.initial_loss, o.local_loss, o.mate_move) == expected[o.reply]
        # Soundness and forced-move exclusions belong to the assessor.
        assert o.credible == (o.kind != "existing")
        _check_witnesses(pos, move, o)


def _offer(fen: str, move: str, reply: str) -> Offer:
    start = Position(fen)
    result = {o.reply: o for o in offers(start, move)}[reply]
    _check_witnesses(start, move, result)
    return result


@pytest.mark.parametrize(
    ("fen", "move", "reply", "kind", "loss"),
    [
        ("7k/8/8/8/1p6/2n5/8/2R4K w - - 0 1", "c1c3", "b4c3", "direct", 2),
        ("7k/8/8/rPp4N/8/8/8/7K w - c6 0 2", "b5c6", "a5h5", "exposed", 2),
        ("7k/5b2/8/8/2N5/3B4/8/7K w - - 0 1", "d3e4", "f7c4", "exposed", 3),
        ("1k6/8/8/6b1/8/8/3N4/4K2R w K - 0 1", "e1g1", "g5d2", "exposed", 3),
        ("7k/5b2/8/8/2N5/8/P7/7K w - - 0 1", "a2a3", "f7c4", "existing", 3),
        ("1k5r/5b2/8/8/2N5/3B4/8/7K w - - 0 1", "d3h7", "f7c4", "uncertain", 3),
    ],
)
def test_prior_threats_and_first_capture(
    fen: str, move: str, reply: str, kind: str, loss: int
) -> None:
    offer = _offer(fen, move, reply)
    assert offer.kind == kind
    assert offer.initial_loss == offer.local_loss == loss
    assert offer.prior_risk == {"exposed": 0, "existing": 3}.get(kind)
    assert offer.credible == (kind in ("direct", "exposed"))
    assert offer.uncertain == (kind == "uncertain")


@pytest.mark.parametrize(
    ("fen", "move", "forbidden"),
    [
        ("6k1/8/6n1/8/3B4/8/8/6RK w - - 0 1", "d4e5", "g6e5"),  # pinned
        ("7k/8/8/8/5p2/8/4P3/7K w - - 0 1", "e2e4", None),  # pawn only
        ("1k6/6P1/8/8/8/8/K7/6r1 w - - 0 1", "g7g8q", None),  # net one
    ],
)
def test_exclusions(fen: str, move: str, forbidden: str | None) -> None:
    pos = Position(fen)
    if forbidden:
        assert forbidden not in pos.play(move).legal
    assert not may_offer(pos, move)
    assert not offers(pos, move)


def test_recaptures_respect_pins_and_new_slider_lines() -> None:
    free = _offer("1k6/8/3b4/8/3B4/5N2/8/5K2 w - - 0 1", "d4e5", "d6e5")
    pin = _offer("1k3r2/8/3b4/8/3B4/5N2/8/5K2 w - - 0 1", "d4e5", "d6e5")
    ray = _offer("2R5/2r4k/8/8/8/4B3/8/6K1 w - - 0 1", "e3c5", "c7c5")
    assert (free.local_loss, free.recaptures, free.credible) == (0, ("f3e5",), False)
    assert (pin.local_loss, pin.recaptures, pin.credible) == (3, (), True)
    assert (ray.local_loss, ray.recaptures, ray.credible) == (-2, ("c8c5",), False)


def test_two_targets_are_separate_choices() -> None:
    pos = Position("7k/5b2/8/5p2/2N5/3B4/8/7K w - - 0 1")
    targets = offers(pos, "d3e4")
    assert [(o.square, o.kind, o.initial_loss, o.credible) for o in targets] == [
        ("e4", "direct", 3, True),
        ("c4", "exposed", 3, True),
    ]


def test_best_legal_recapture_depends_on_the_continuation() -> None:
    # Qxe5 drops the queen to the f6 pawn. The knight should go first.
    offer = _offer("2k5/8/3b1p2/Q7/3B4/5N2/8/5K2 w - - 0 1", "d4e5", "d6e5")
    assert offer.recaptures == ("f3e5", "f6e5", "a5e5")
    assert offer.local_loss == 2 and offer.credible


def test_forced_recapture_may_lose_more_than_the_offered_piece() -> None:
    # The knight on e2 removes the king's escape on g1, forcing Qxg2.
    forced = _offer("2k3r1/8/8/8/8/4Nb2/4nQ1P/7K w - - 0 1", "e3g2", "f3g2")
    optional = _offer("2k3r1/8/8/8/8/4Nb2/5Q1P/7K w - - 0 1", "e3g2", "f3g2")
    assert forced.initial_loss == optional.initial_loss == 3
    assert (forced.local_loss, forced.recaptures) == (4, ("f2g2", "g8g2", "h1g2"))
    assert (optional.local_loss, optional.recaptures) == (3, ())


def test_forced_capture_elsewhere_is_unresolved() -> None:
    offer = _offer("7r/7b/4R3/8/8/5k2/8/6nK w - - 0 1", "e6g6", "h7g6")
    assert offer.local_loss is None and offer.uncertain and not offer.credible


def test_recovery_elsewhere_must_survive_recapture() -> None:
    open_file = _offer("7k/3b4/8/6p1/8/3R4/7B/6K1 w - - 0 1", "h2f4", "g5f4")
    defended = _offer("3r3k/3b4/8/6p1/8/3R4/7B/6K1 w - - 0 1", "h2f4", "g5f4")
    assert open_file.local_loss == defended.local_loss == 3
    assert open_file.recovery == ("d3d7",) and open_file.recovery_loss == 0
    assert open_file.uncertain and not open_file.credible
    assert not defended.recovery and defended.credible


def test_quiet_promotion_can_recover_material() -> None:
    offer = _offer("7k/P7/8/6p1/8/8/7B/6K1 w - - 0 1", "h2f4", "g5f4")
    assert offer.recovery == ("a7a8q",) and offer.recovery_loss == -5
    assert offer.uncertain and not offer.credible


def test_mate_overrides_equal_local_exchange() -> None:
    offer = _offer("2r3k1/3p1ppp/4R3/8/8/8/1q4PP/4R2K w - - 0 34", "e6e8", "c8e8")
    assert offer.local_loss == 0 and offer.mate_move == "e1e8" and offer.credible


def test_promotion_on_acceptance_and_recapture() -> None:
    pos = Position("7k/8/8/8/8/8/1pN5/4K3 w - - 0 1")
    results = offers(pos, "c2a1")
    assert {o.reply: o.initial_loss for o in results} == {
        "b2a1n": 5,
        "b2a1b": 5,
        "b2a1r": 7,
        "b2a1q": 11,
    }
    for o in results:
        _check_witnesses(pos, "c2a1", o)
    recapture = _offer("r6k/2P5/1Q6/8/8/8/8/5K2 w - - 0 1", "b6b8", "a8b8")
    assert recapture.recaptures == ("c7b8q",) and recapture.local_loss == -4


def test_exhausted_exchange_budget_preserves_the_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tactics, "_EXCHANGE_NODES", 1)
    offer = _offer("1k6/8/3b4/8/3B4/5N2/8/5K2 w - - 0 1", "d4e5", "d6e5")
    assert offer.local_loss is None and offer.uncertain and not offer.credible


def test_illegal_moves_rejected() -> None:
    for function in (offers, may_offer):
        with pytest.raises(ValueError):
            function(Position(), "e2e5")
