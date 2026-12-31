"""Separate modeled opening exposure from verified moves and actual wins."""

from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from brilliantfish.player import MATE
from brilliantfish.rules import Position
from brilliantfish.teacher import Line
from experiments.opening_book import coverage, eligible, evaluate_root, routes, solve
from experiments.opening_data import count_replies
from experiments.opening_scan import assess, position


def line(m, cp=10):
    return Line(m, cp, None, (10, 980, 10), (m,), 16, 1000)


def test_reconstruct_missing_decisions_and_deduplicate():
    seq = ("e2e4", "e7e5", "g1f3", "b8c6")
    record = SimpleNamespace(group="A", position=position(seq), move="f1c4")
    excluded = SimpleNamespace(group="Z", position=Position(), move="c2c4")
    raw = [
        SimpleNamespace(group="A", position=Position(), move="e2e4"),
        record,
        excluded,
        record,
    ]
    counts, groups = count_replies(iter(raw), {"Z"})
    assert groups == {"A"}
    assert counts[()] == {"e2e4": 1}
    assert counts[seq[:2]] == {"g1f3": 1}
    assert counts[seq] == {"f1c4": 1}


def test_proposals_only_on_intersection_with_root_search():
    sf = Mock()
    sf.analyse.return_value = [line("e2e4"), line("d2d4"), line("g1f3")]
    case = assess(sf, dict(history=[], first="a2a4", seen=["a2a4", "e2e4"]))
    assert case["judged"] == {"e2e4": {"v1": "no_offer", "strict": "no_offer"}}


def test_trace_only_same_side():
    cases = [
        dict(
            history=["e2e4", "e7e5", "g1f3"],
            judged={"d7d6": {"strict": "sound_offer"}, "b8c6": {"strict": "cp_loss"}},
        )
    ]
    assert routes(cases) == {
        ("e2e4", "e7e5", "g1f3"): {"d7d6": "target"},
        ("e2e4",): {"e7e5": "setup"},
    }


def test_book_requires_both_depths_and_preserves_mate():
    histories = [[], ["e2e4", "e7e5"], ["c2c4", "e7e5"]]
    actions = {"g1f3": "setup"}

    def sample(h, cp, reason):
        return {
            "request": {
                "history": h,
                "actions": actions,
                "base": {"move": "b1c3", "reason": "search", "cp": cp},
            },
            "audits": {
                str(d): {"checks": {"g1f3": {"veto": reason if d == 20 else None}}}
                for d in [16, 20]
            },
        }

    base, options, reasons = eligible(
        [
            sample(histories[0], 0, None),
            sample(histories[1], 20, "cp_loss"),
            sample(histories[2], MATE - 3, None),
        ]
    )
    assert len(base) == 3 and options == {(): actions}
    assert reasons == {"setup.passed": 1, "setup.cp_loss": 1, "setup.base_mates": 1}


def test_guard_uses_unrestricted_as_well_as_joint_best():
    sf = Mock()
    sf.analyse.side_effect = [
        [line("e2e4", 90), line("d2d4", 50), line("g1f3", 40)],
        [line("d2d4", 30), line("e2e4", 25), line("g1f3", 20), line("g2g4", 15)],
    ]
    audit = evaluate_root(sf, Position(), "g1f3", {"g2g4": "setup"}, 16)
    assert audit["checks"]["g2g4"]["veto"] == "cp_loss"
    assert sf.analyse.call_args.kwargs["moves"] == ["e2e4", "d2d4", "g1f3", "g2g4"]


def test_weighted_response_coverage_and_target_only_control():
    h = ("e2e4", "e7e5")
    data = {h[:1]: Counter({"e7e5": 5, "c7c5": 5})}
    base = {(): "d2d4", h: "b1c3"}
    rows = solve(data, base, {(): {"e2e4": "setup"}, h: {"g1f3": "target"}})
    assert rows[0]["move"] == "e2e4" and rows[0]["planning_mass"] == pytest.approx(5 / 14)
    for name in ["base", "target"]:
        assert coverage(data, base, rows, "w", name)["mass"] == 0
    assert coverage(data, base, rows, "w", "route")["mass"] == 0.5
    assert coverage({}, base, rows, "w", "route")["mass"] == 0
    assert coverage(data, base, rows, "b", "route")["mass"] == 0
    with pytest.raises(ValueError):
        coverage(data, {(): "g2g4"}, rows, "w", "route")


def test_avoid_overwriting_base_when_equal_and_count_only_first_target():
    root = ("e2e4", "c7c5")
    other = ("d2d4", "d7d5")
    counts = {root[:1]: Counter(c7c5=3), other[:1]: Counter(d7d5=3)}
    base = {(): "d2d4", root: "g1f3", other: "c2c4"}
    options = {(): {"e2e4": "setup"}, root: {"g1f3": "target"}, other: {"c2c4": "target"}}
    rows = solve(counts, base, options)
    assert len(rows) == 2 and all(row["kind"] == "target" for row in rows)
    assert coverage(counts, base, rows, "w", "base")["mass"] == 1
    assert coverage(counts, base, rows, "w", "route")["targets"] == 1
