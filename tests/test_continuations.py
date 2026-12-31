"""Full legal reply coverage and a common reference for follow-through costs."""

from unittest.mock import Mock

import pytest

from brilliantfish.teacher import Line
from experiments.continuations import combine, summarize_line
from experiments.opening_scan import position
from experiments.prepare_routes import alternatives, replacement, screen


def line(m, cp=10, wdl=(10, 980, 10)):
    return Line(m, cp, None, wdl, (m,), 20, 1000)


def test_same_fen_permutations_preserve_counters():
    h = "e2e4 e7e5 b1c3 b8c6 g1f3 g8f6 f1c4".split()
    paths = alternatives(h)
    assert tuple(h) in paths and len(paths) > 1
    for seq in paths:
        assert position(seq).fen == position(h).fen
        assert position(seq).repetitions == 1
    with pytest.raises(ValueError):
        alternatives(h + ["f6e4"])


def test_followup_deduplication_keeps_differences():
    row = dict(target="t", offer="of", reply="r", student="e2e4", fen="f")
    assert combine([row, row]) == ([row], 0)
    other = {**row, "student": "d2d4"}
    assert combine([row, other]) == ([row, other], 1)
    with pytest.raises(ValueError):
        combine([row, {**row, "fen": "another"}])


def test_selection_includes_original_reference_and_known_win():
    winner = line("d2d4", 195, (900, 60, 40))
    candidate = line("e2e4", 177, (900, 60, 40))
    assert (
        screen(
            {"global": winner.as_dict(), "best": winner.as_dict()}, winner.as_dict(), candidate
        )
        == "preserve_win"
    )
    weak = line("b2b4", -96)
    v = summarize_line([winner], [line("e2e4", 25), weak], "b2b4")
    assert v["veto"] == "bad_position" and v["below_floor"] and v["lost_winning_score"]


def test_no_extra_computation_for_two_depth_agreement():
    r = dict(
        history=[],
        offer="e2e4",
        reply="e7e5",
        student="g1f3",
        fen=position(["e2e4", "e7e5"]).fen,
    )
    best = line("g1f3")
    check = summarize_line([best], [best], "g1f3")
    sf = Mock()
    assert (
        replacement(dict(checks={"16": check, "20": check}, case=r), sf)["status"]
        == "unchanged"
    )
    best = line("b1c3", 210, (970, 20, 10))
    bad = line("g1f3", -90)
    check = summarize_line([best], [best, bad], "g1f3")
    choice = replacement(dict(checks={"16": check, "20": check}, case=r), sf)
    assert choice["status"] == "follow" and choice["move"] == "b1c3"
    sf.analyse.assert_not_called()
