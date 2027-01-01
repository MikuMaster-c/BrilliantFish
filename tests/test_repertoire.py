"""Opening assistance is explicit and never applied on an unmatched history."""

from dataclasses import replace

import pytest

from brilliantfish.certified import ProofPlayer
from brilliantfish.fetch import digest, write_json
from brilliantfish.player import MATE, Decision
from brilliantfish.practice import _turn, make_server
from brilliantfish.repertoire import Repertoire
from brilliantfish.rules import Position

EXAMPLE = [
    dict(history=[], base="d2d4", move="e2e4", kind="setup"),
    dict(history=["e2e4", "e7e5"], base="b1c3", move="g1f3", kind="target"),
    dict(history=["e2e4", "e7e5", "g1f3", "b8c6"], base="d2d4", move="b1c3", kind="follow"),
]


def test_lookup_protects_the_base_and_full_history():
    table = Repertoire(EXAMPLE)
    d = Decision("b1c3", 2, 48, 20, ("b1c3",), "search")
    root = Position().play("e2e4").play("e7e5")
    assert table.lookup(root, d).move == "g1f3"
    assert not table.lookup(Position(root.fen), d)
    for changed in [
        dict(cp=MATE - 1),
        dict(move="d2d4"),
        dict(reason="proof_continuation"),
        dict(reason="proved_offer"),
    ]:
        assert table.lookup(root, replace(d, **changed)) is None


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [EXAMPLE[0], EXAMPLE[0]],
        [EXAMPLE[-1]],
        [{**EXAMPLE[0], "kind": "unknown"}],
        [{**EXAMPLE[0], "base": "0000"}],
        [{**EXAMPLE[0], "history": ["e2e4", "e2e3"]}],
        [*EXAMPLE[:2], {**EXAMPLE[2], "kind": "target"}],
    ],
)
def test_bad_repertoire(rows):
    with pytest.raises(ValueError):
        Repertoire(rows)


def test_model_identity(tmp_path):
    fake = tmp_path / "weights"
    fake.write_bytes(b"study")
    path = tmp_path / "openings.json"
    write_json(
        path,
        {
            "protocol": "opening-confirmation-1",
            "entries": EXAMPLE,
            "model_sha256": digest(fake),
        },
    )
    assert len(Repertoire.load(path, fake, fake).entries) == 3
    fake.write_bytes(b"other")
    with pytest.raises(ValueError, match="does not match"):
        Repertoire.load(path, fake, fake)
    with pytest.raises(ValueError, match="requires"):
        make_server(None, book_path=path)


def test_explicit_practice_only():
    args = {"human": "b", "mode": "opening", "moves": [], "play": True}
    proof = ProofPlayer("forcing")
    with pytest.raises(ValueError, match="repertoire"):
        _turn(args, None, proof)
    base = _turn({**args, "mode": "proof"}, None, proof)
    initial = base["moves"][0]
    target = "e2e4" if initial != "e2e4" else "d2d4"
    book = Repertoire([dict(history=[], base=initial, move=target, kind="setup")])
    assert _turn({**args, "mode": "proof"}, None, proof, book) == base
    override = _turn(args, None, proof, book)
    assert override["moves"] == [target] and override["decision"]["reason"] == "book_setup"
    assert override["decision"]["depth"] == 0
    assert (
        _turn(args | {"mode": "prepare", "brilliance_risk": 20}, None, proof, book) == override
    )


def test_practice_proof_modes_share_the_same_repetition_check():
    moves = "e2e4 e7e5 d1h5 b8c6 h5d1 d7d5 e4d5 d8d5 d2d4 c6d4 c2c3 d5e4 e1d2 e4f4 d2e1 f4e4 e1d2".split()
    args = {"human": "w", "moves": moves, "play": True}
    turns = [
        _turn({**args, "mode": mode}, None, ProofPlayer("forcing"), Repertoire(EXAMPLE))[
            "decision"
        ]
        for mode in ("control", "proof", "opening", "prepare")
    ]
    assert turns[0]["move"] == "e4f4"
    assert turns[1] == turns[2] == turns[3]
    assert turns[1]["move"] == "c8f5"
    assert turns[1]["reason"] == "conversion"
    assert 0 < turns[1]["nodes"] <= 24000


def test_preparation_keeps_setup_but_the_slider_decides_the_sacrifice():
    moves = "e2e4 e7e5 g1f3 b8c6 b1c3 g8f6 f1c4".split()
    base = dict(moves=moves, human="w", mode="prepare", play=True)
    proof = ProofPlayer("forcing")
    with pytest.raises(ValueError, match="repertoire"):
        _turn(base, None, proof)
    book = Repertoire(
        [
            dict(history=moves, base="d7d6", move="f6e4", kind="target"),
            # This test deliberately disagrees with the live d5 continuation.
            dict(history=[*moves, "f6e4", "c3e4"], base="d7d5", move="d7d6", kind="follow"),
        ]
    )

    def decide(**changes):
        return _turn(base | changes, None, proof, book)["decision"]

    assert decide(mode="opening")["reason"] == "book_target"
    assert decide()["move"] == "d7d6"
    below = decide(brilliance_risk=15)
    above = decide(brilliance_risk=16)
    assert below["move"] == "d7d6" and below["risk"]["status"] == "over_budget"
    assert above["move"] == "f6e4" and above["reason"] == "risk_offer"
    assert above["risk"]["comparisons"] == below["risk"]["comparisons"]
    after = [*moves, "f6e4", "c3e4"]
    assert decide(moves=after, mode="opening")["reason"] == "book_follow"
    assert decide(moves=after, brilliance_risk=16)["move"] == "d7d5"
    assert decide(moves=after, brilliance_risk=16) == decide(
        moves=after, brilliance_risk=16, mode="proof"
    )
