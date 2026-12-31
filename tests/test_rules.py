"""Rules API, legal move counts and standard-chess edge cases."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from random import Random

import pytest

from brilliantfish import rules
from brilliantfish.rules import START_FEN, Position, index, square

DRAW = "1/2-1/2"
CASTLES = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"
KIWIPETE = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
PROMOTION = "8/6Pp/p4K1k/R7/8/8/8/8 w - - 0 58"
CYCLE = ("g1f3", "g8f6", "f3g1", "f6g8")


def _play(pos: Position, *moves: str) -> Position:
    for move in moves:
        pos = pos.play(move)
    return pos


def _perft(pos: Position, depth: int) -> int:
    if depth == 1:
        return len(pos.legal)
    return sum(_perft(pos.play(m), depth - 1) for m in pos.legal)


@pytest.mark.parametrize(
    ("fen", "depth", "nodes"),
    [
        (START_FEN, 4, 197281),
        (KIWIPETE, 3, 97862),
        ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 3, 2812),
        ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 3, 9467),
        ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 3, 62379),
        ("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 3, 89890),
    ],
)
def test_perft(fen, depth, nodes):
    assert _perft(Position(fen), depth) == nodes


def test_move_and_fen_roundtrips_on_seeded_walks():
    rng = Random(557)
    for _ in range(4):
        pos = Position()
        seen = Counter([pos.key])
        for _ in range(120):
            if pos.outcome(claim=False):
                break
            move = rng.choice(pos.legal)
            assert pos.parse_san(pos.san(move)) == move
            pos = pos.play(move)
            fresh = Position(pos.fen)
            assert fresh.key == pos.key and fresh.in_check == pos.in_check
            assert set(fresh.legal) == set(pos.legal)
            seen[fresh.key] += 1
            assert pos.repetitions == seen[fresh.key]


def test_squares_and_piece_lookup():
    pos = Position()
    for i in range(64):
        assert index(square(i)) == i
    assert (index("a1"), index("b2"), index("h8")) == (0, 9, 63)
    assert (pos.piece("h1"), pos.piece("e7"), pos.piece("c4")) == ("R", "p", None)
    for bad in ("", "0", "A1", "a0", "h9", "i1", "a1\n", "a１", None, 0):
        with pytest.raises(ValueError):
            pos.piece(bad)
    for bad in (-1, 64, True, 3.0, "a1"):
        with pytest.raises(ValueError):
            square(bad)


@pytest.mark.parametrize(
    "fen",
    [
        None,
        "",
        START_FEN.rsplit(" ", 1)[0],
        START_FEN + " moves e2e4",
        START_FEN + "\n",
        START_FEN.replace(" w ", "  w "),
        START_FEN.replace(" w ", " x "),
        START_FEN.replace("8/8", "8"),
        START_FEN.replace("8/", "7/", 1),
        START_FEN.replace("8/", "8p/", 1),
        START_FEN.replace("8/", "17/", 1),
        START_FEN.replace("8/", "9/", 1),
        START_FEN.replace("8/", "８/", 1),
        START_FEN.replace("P", "z"),
        START_FEN.replace("P", "\0"),
        START_FEN.replace("KQkq", "KKQkq"),
        START_FEN.replace("KQkq", "QK"),
        START_FEN.replace("KQkq", ""),
        START_FEN.replace("KQkq", "A"),
        START_FEN.replace("0 1", "0 0"),
        START_FEN.replace("0 1", "-1 1"),
        START_FEN.replace("0 1", "+1 1"),
        START_FEN.replace("0 1", "1 1" + "0" * 10),
        "8/8/8/8/8/8/8/8 w - - 0 1",  # missing kings
        "4k3/8/8/8/8/8/8/K3K3 w - - 0 1",
        "4k3/8/8/8/8/8/8/4K3 w K - 0 1",  # no rook
        "r2k4/8/8/8/8/8/8/4K3 w q - 0 1",  # displaced king
        "4k3/8/8/8/8/8/8/P3K3 w - - 0 1",
        "4k3/8/8/8/8/P7/PPPPPPPP/4K3 w - - 0 1",  # ninth pawn
        "4k3/8/8/8/8/N7/PPPPPPPP/RNBQKBNR w - - 0 1",
        "4k3/8/8/8/8/8/PPPPPPPP/QQ2K3 w - - 0 1",
        "4k3/8/8/8/8/8/PPPPPPPP/B1B1K3 w - - 0 1",  # two dark bishops
        "8/8/8/8/8/8/3k4/4K3 w - - 0 1",  # adjacent kings
        "4k3/8/8/8/8/8/8/K3R3 w - - 0 1",  # side that just moved in check
        "4k3/3P4/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/8/5n2/8/4K3 b - - 0 1",
        "4k3/8/8/b7/8/8/8/4K3 b - - 0 1",
        "4k3/8/8/8/8/3n1n2/8/4K3 w - - 0 1",  # impossible double check
        "4r2k/8/8/8/4K3/8/8/4r3 w - - 1 14",  # checks from opposite directions
        "4r2k/8/8/8/8/5n2/8/r3K3 w - - 1 14",  # triple check
        "4k3/8/8/3pP3/8/8/8/4K3 w - i6 0 1",
        "4k3/8/8/3pP3/8/8/8/4K3 b - d6 0 1",
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 1 2",
        "4k3/8/8/4P3/8/8/8/4K3 w - d6 0 2",  # no pushed pawn
        "4k3/3n4/8/3pP3/8/8/8/4K3 w - d6 0 2",  # origin occupied
        "4k3/8/3n4/3pP3/8/8/8/4K3 w - d6 0 2",  # target occupied
        "4r1k1/8/8/3p4/8/8/8/4K3 w - d6 0 2",  # king already in check before d5
    ],
)
def test_rejects_invalid_fen_before_native_constructor(fen, monkeypatch):
    def unexpected(*args):
        pytest.fail("invalid FEN reached the native constructor")

    monkeypatch.setattr(rules.fastchess, "Board", unexpected)
    with pytest.raises(ValueError):
        Position(fen)


def test_immutable_branches_share_no_mutable_board(monkeypatch):
    root = Position()
    snapshot = root.board
    snapshot.push_uci("d2d4")
    assert root.fen == root.start_fen == START_FEN
    assert root.moves == ()
    assert root.position_command() == "position startpos"
    with pytest.raises(AttributeError):
        root.moves = ("e2e4",)
    with pytest.raises(AttributeError):
        root.legal = ()

    def unexpected(*args):
        pytest.fail("play must copy the existing board")

    monkeypatch.setattr(rules.fastchess, "Board", unexpected)
    with ThreadPoolExecutor(max_workers=4) as pool:
        children = list(pool.map(root.play, root.legal))
    assert len({child.key for child in children}) == 20
    for child in children:
        assert len(child.moves) == 1
        assert child.turn == "b" and child.fullmove == 1
    assert root.fen == START_FEN and root.turn == "w"
    assert _play(root, "e2e4", "e7e5").position_command() == "position startpos moves e2e4 e7e5"


def test_rejects_illegal_uci_and_noncanonical_san():
    pos = Position()
    for bad in (None, "0000", "e2e5", "e7e5", "e2e4q", "e2e4\0", "e2e4\nquit", "a" * 1024):
        for method in (pos.play, pos.san, pos.capture_square):
            with pytest.raises(ValueError):
                method(bad)
    for bad in (
        None,
        "",
        "--",
        "0000",
        "Z0",
        "e2e4",
        "e5",
        "e4+",
        "e4!",
        "exd3",
        "Ng1f3",
        "Nxf3",
        "O-O",
        "e4\0",
        "e4" * 1024,
    ):
        with pytest.raises(ValueError):
            pos.parse_san(bad)
    assert pos.fen == START_FEN


def test_san_disambiguation_by_file_rank_both_or_pin():
    pos = Position("7k/8/8/8/8/1N6/8/1N3N1K w - - 0 1")
    for move, san in (("b1d2", "Nb1d2"), ("b3d2", "N3d2"), ("f1d2", "Nfd2")):
        assert pos.san(move) == san
        assert pos.parse_san(san) == move
    with pytest.raises(ValueError):
        pos.parse_san("Nd2")
    pinned = Position("4r2k/8/8/8/8/8/4N1N1/4K3 w - - 0 4")
    assert pinned.san("g2f4") == "Nf4"
    assert pinned.parse_san("Nf4") == "g2f4"


def test_castling_rights_and_commands():
    pos = Position(CASTLES)
    assert pos.san("e1g1") == "O-O"
    assert pos.parse_san("O-O-O") == "e1c1"
    assert pos.capture_square("e1c1") is None
    after = pos.play("e1c1")
    assert after.piece("c1") == "K" and after.piece("d1") == "R"
    assert after.key.endswith(" b kq -")
    assert pos.play("a1a8").key.endswith(" b Kk -")
    assert after.position_command() == f"position fen {CASTLES} moves e1c1"
    cycled = _play(pos, "h1h2", "h8h7", "h2h1", "h7h8")
    assert cycled.key.endswith(" w Qq -")
    assert cycled.repetitions == 1
    assert "e1g1" not in cycled.legal
    blocked = Position("4kr2/8/8/8/8/8/8/4K2R w K - 0 5")
    assert "e1g1" not in blocked.legal  # f1 attacked
    check = Position("5k2/8/8/8/8/8/8/4K2R w K - 0 1")
    assert check.parse_san("O-O+") == "e1g1"
    with pytest.raises(ValueError):
        check.parse_san("O-O")


def test_discovered_double_check_and_ep_evasion():
    pos = Position("4r2k/8/8/4n3/8/8/8/4K3 b - - 0 9")
    double = Position(pos.play("e5f3").fen)
    assert double.in_check and set(double.legal) == {"e1d1", "e1f1", "e1f2"}
    ep = Position("4k3/8/8/2Pp4/4K3/8/8/8 w - d6 0 5")
    assert ep.in_check and ep.key.endswith(" d6") and "c5d6" in ep.legal


def test_ep_capture_and_repetition_identity():
    e4 = Position().play("e2e4")
    assert e4.fen.endswith(" b KQkq e3 0 1")
    assert e4.key.endswith(" b KQkq -")
    assert _play(e4, "g8f6", "g1f3", "f6g8", "f3g1").repetitions == 2
    pos = Position("4k3/8/8/3pP3/2N5/8/8/K7 w - d6 0 5")
    assert pos.key.endswith(" d6")
    assert pos.capture_square("c4d6") is None
    assert pos.capture_square("e5d6") == "d5"
    assert pos.play("e5d6").piece("d5") is None
    black = Position("4k3/8/8/8/3Pp3/8/8/4K3 b - d3 0 7")
    assert black.capture_square("e4d3") == "d4"
    assert black.play("e4d3").fen == "4k3/8/8/8/8/3p4/8/4K3 w - - 0 8"
    pin = Position("4r1k1/8/8/3pP3/8/8/8/4K3 w - d6 0 5")
    assert pin.key.endswith(" -") and "e5d6" not in pin.legal
    horizontal = Position("8/8/8/r4pPK/8/8/8/4k3 w - f6 0 4")
    assert horizontal.key.endswith(" -") and "g5f6" not in horizontal.legal
    other = Position(pin.fen.replace("3pP3", "2PpP3"))
    assert other.key.endswith(" d6") and "c5d6" in other.legal
    expires = Position("4k1n1/8/8/3pP3/8/8/8/4K1N1 w - d6 0 5")
    assert _play(expires, *CYCLE).repetitions == 1
    assert _play(expires, *CYCLE, *CYCLE).repetitions == 2
    mate = Position("8/4N3/7p/R3Pp1k/5K1p/8/8/8 w - f6 0 30")
    assert mate.san("e5f6") == "exf6#"
    assert mate.play("e5f6").outcome() == "1-0"


def test_promotions_change_the_result():
    pos = Position(PROMOTION)
    assert pos.parse_san("g8=N#") == "g7g8n"
    assert pos.play("g7g8n").outcome() == "1-0"
    assert pos.san("g7g8q") == "g8=Q"
    stale = pos.play("g7g8q")
    assert not stale.in_check and not stale.legal and stale.outcome(False) == DRAW
    with pytest.raises(ValueError):
        pos.parse_san("g8=N")
    capture = Position("1r5k/P7/8/8/8/8/8/K7 w - - 0 40")
    assert capture.capture_square("a7b8q") == "b8"
    assert capture.parse_san("axb8=Q+") == "a7b8q"
    for root in (capture, pos, Position(KIWIPETE)):
        for move in root.legal:
            assert root.parse_san(root.san(move)) == move


def test_repetition_claims_apply_only_to_current_position():
    pos = _play(Position(), *CYCLE, *CYCLE[:-1])
    assert pos.repetitions == 2 and pos.outcome() is None
    pos = pos.play(CYCLE[-1])
    assert pos.repetitions == 3 and pos.outcome() == DRAW
    assert pos.outcome(claim=False) is None
    assert Position(pos.fen).repetitions == 1
    assert pos.play("e2e4").repetitions == 1
    pos = _play(pos, *CYCLE, *CYCLE)
    assert pos.repetitions == 5 and pos.outcome(False) == DRAW
    assert pos.halfmove == 16 and pos.fullmove == 9
    assert pos.moves == CYCLE * 4


def test_clock_thresholds_and_mate_priority():
    almost = Position("4k3/8/8/8/8/8/8/4K2R w - - 99 51")
    assert almost.outcome() is None
    claim = almost.play("h1h2")
    assert claim.halfmove == 100 and claim.outcome() == DRAW and claim.outcome(False) is None
    automatic = Position(almost.fen.replace("99 51", "149 83")).play("h1h2")
    assert automatic.outcome(False) == DRAW
    mate = Position("4r1k1/3Q1ppp/8/8/8/8/5PPP/6K1 b - - 149 83").play("e8e1")
    assert mate.halfmove == 150 and mate.in_check and mate.outcome(False) == "0-1"


@pytest.mark.parametrize(
    ("pieces", "dead"),
    [
        ("4K3", True),
        ("B3K3", True),
        ("1N2K3", True),
        ("B1b1K3", True),
        ("B1B1K3", True),
        ("Bb2K3", False),
        ("BN2K3", False),
        ("N1N1K3", False),
        ("N1n1K3", False),
    ],
)
def test_basic_insufficient_material(pieces, dead):
    pos = Position(f"6k1/8/8/8/8/8/8/{pieces} w - - 0 8")
    assert pos.outcome(False) == (DRAW if dead else None)
