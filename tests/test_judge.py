"""Tests keep our original metric distinct from the stricter diagnostic overlay."""

import json
import os
from pathlib import Path

import pytest

from brilliantfish.judge import (
    Review,
    compare,
    explain_move,
    guard,
    is_winning,
    review,
    screen,
    strict_screen,
)
from brilliantfish.rules import Position
from brilliantfish.tactics import offers
from brilliantfish.teacher import Line, Stockfish

SF = os.getenv("BRILLIANTFISH_STOCKFISH")
CASES = [
    json.loads(line)
    for line in (Path(__file__).parents[1] / "examples" / "diagnostics.jsonl")
    .read_text(encoding="utf8")
    .splitlines()
]
QUEEN = Position(CASES[0]["fen"])
Q = "e6e8"


def line(cp=0, *, move=Q, wdl=(0, 1000, 0), mate=None):
    return Line(move, cp if mate is None else None, mate, wdl, (move,), 12, 123)


@pytest.mark.parametrize(
    "best,candidate,reason",
    [
        (line(35), line(), None),
        (line(36), line(), "cp_loss"),
        (line(-56), line(-71), "bad_position"),
        (line(), line(wdl=(0, 698, 302)), "bad_position"),
        (line(wdl=(80, 920, 0)), line(), None),
        (line(wdl=(82, 918, 0)), line(), "score_loss"),
        (line(mate=2), line(1500), "misses_mate"),
        (line(mate=2), line(mate=4), "slower_mate"),
        (line(mate=3), line(mate=3), None),
        (line(), line(mate=-9), "gets_mated"),
    ],
)
def test_root_price_boundaries(best, candidate, reason):
    assert guard(best, candidate) == reason


def test_winning_alternative_requires_both_measures_or_mate():
    assert not is_winning(line(179, wdl=(1000, 0, 0)))
    assert not is_winning(line(180, wdl=(799, 200, 1)))
    assert is_winning(line(180, wdl=(800, 200, 0)))
    assert not is_winning(line(mate=-1))
    assert is_winning(line(mate=20))
    assert screen(QUEEN, Q, [line(mate=2)]).reason == "incomplete"
    assert (
        screen(QUEEN, Q, [line(mate=2), line(mate=2, move="e6d7")]).reason
        == "winning_alternative"
    )


class Replies:
    name = "checking"

    def __init__(self, answer):
        self.answer = answer

    def analyse(self, pos, *, multipv, depth, moves):
        assert list(moves) == ["c8e8"]
        return [self.answer]


def test_accepted_mate_opponent_view_and_incomplete_decline():
    lines = [line(mate=2), line(-150, move="e6d7")]
    for mate, reason in [
        (-1, "sound_offer"),
        (1, "defence_disagrees"),
        (None, "defence_disagrees"),
    ]:
        r = review(Replies(line(move="c8e8", mate=mate)), QUEEN, Q, lines=lines)
        assert r.verdict == reason
        assert r.as_dict()["reply_pov"] == "opponent"
        assert r.declined is None
    r = review(Replies(line(move="c8e8", mate=-2)), QUEEN, Q, lines=lines)
    assert r.passed
    assert strict_screen(QUEEN, r) == "mate_distance_unstable"


def test_comparison_researches_missing_move_at_common_root():
    moves = list(Position().legal[:4])

    class Engine:
        def analyse(self, pos, *, multipv, depth, moves=None):
            allowed = list(pos.legal[:3]) if moves is None else moves
            assert len(allowed) == multipv
            return [line(i, move=m) for i, m in enumerate(allowed)]

    out = compare(Engine(), Position(), moves[-1], 12)
    assert [o.move for o in out] == moves[::-1]


@pytest.mark.parametrize(
    "fen,move,reason",
    [
        ("7k/8/8/3b4/8/8/3N4/4K3 w - - 0 1", "d2e4", "immediate_draw"),
        ("1q4k1/4Rppp/8/8/8/8/2r5/K3R3 w - - 0 1", "e7e8", "mating_exchange"),
        (QUEEN.fen, Q, "sound_offer"),
    ],
)
def test_strict_screen_never_relabels_training(fen, move, reason):
    pos = Position(fen)
    result = Review(move, "sound_offer", (line(move=move),), offers(pos, move))
    assert strict_screen(pos, result) == reason
    assert result.passed


def test_all_examples_replay_to_legal_positions():
    assert len(CASES) == 14
    for case in CASES:
        start = Position(case["fen"])
        assert start.san(case["uci"]) == case["san"]
        for moves in case["lines"].values():
            pos = start
            for m in moves:
                pos = pos.play(m)


@pytest.mark.skipif(not SF, reason="set BRILLIANTFISH_STOCKFISH for engine diagnostics")
def test_teacher_confirms_mate_and_escape():
    with Stockfish(SF) as sf:
        a, b = (explain_move(sf, Position(c["fen"]), c["uci"]) for c in CASES[:2])
        assert a["passed"] and a["accepted"]["mate"] == -1
        assert not b["passed"] and b["accepted"]["cp"] > 0
