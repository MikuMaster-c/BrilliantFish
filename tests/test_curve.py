"""Small deterministic checks of sampling, proposal accounting and deep comparisons."""

from dataclasses import replace

import pytest

from brilliantfish.rules import Position
from brilliantfish.teacher import Line
from experiments.curve_audit import moves_for
from experiments.curve_predict import METHODS, AtRoot, decisions
from experiments.curve_score import changes, compare, distribution, grouped, summary
from experiments.curve_train import FRACTIONS, SEEDS, bucket, include


def test_groups_nested_and_out_of_sample():
    for i in range(120):
        row = dict(split="train", group=str(i))
        value = bucket(row["group"])
        assert 0 <= value < 2**32
        levels = [include(row, t) for t in FRACTIONS.values()]
        assert levels == sorted(levels) and levels[-1]
        for bound in FRACTIONS.values():
            assert include(row | {"split": "valid"}, bound)
            assert not include(row | {"split": "test"}, bound)
            assert include(row, bound) == include(row | {"ply": 5}, bound)
    with pytest.raises(ValueError):
        include({"split": "confirm", "group": "42"}, 2**32)


class Demo:
    def __init__(self):
        self.calls = 0

    def predict(self, pos):
        self.calls += 1
        entries = {m: float(m == "e2e4") for m in pos.legal}
        return entries, (0.5, 0.3, 0.2), entries


def test_root_only_and_complete_legal_coverage():
    net = Demo()
    p = Position()
    pred = decisions(p, {"search": None, "original": net})
    assert net.calls == 1
    learner = pred["trials"]["original"]
    assert learner["top"][0] == "e2e4"
    assert set(pred["legal"]) == set(p.legal)
    assert learner["expected"] == 0.65
    assert learner["style"][pred["legal"].index("e2e4")] == 1
    with pytest.raises(ValueError):
        AtRoot(p, net).predict(p.play("e2e4"))
    with pytest.raises(ValueError):
        moves_for(pred)
    pred["trials"] = {tag: learner for tag in METHODS}
    assert moves_for(pred) == [learner["move"]]


def make_line(move, cp, depth=12):
    return Line(move, cp, None, (500, 300, 200), (move,), depth, 100)


def test_no_mate_to_cp_conversion():
    line = make_line("e2e4", 120)
    won = replace(line, cp=None, mate=3)
    lost = replace(won, mate=-3)
    assert compare(won, line) == ("mates->cp", None)
    assert compare(line, lost) == ("cp->gets_mated", None)
    assert compare(lost, won) == ("gets_mated->mates", None)
    assert changes([compare(line, lost)])["cp_only"]["median"] is None


def test_only_changed_choices_contribute_to_strict_difference():
    p1 = make_line("e2e4", 60)
    p2 = make_line("g1f3", 40)
    labels = [p1.as_dict() | {"style": True}, p2.as_dict() | {"style": False}]
    old = dict(move=p2.move, nodes=19, depth=2)
    rec = {
        "legal": [p1.move, p2.move],
        "trials": {
            "search": old,
            "original": dict(
                move=p1.move,
                nodes=17,
                depth=2,
                top=[p1.move, p2.move],
                style=[0.6, 0.1],
                expected=0.65,
            ),
        },
    }
    review = {
        "root": [replace(v, depth=16).as_dict() for v in (p1, p2)],
        "audits": {p1.move: {"strict": "sound_offer"}, p2.move: {"strict": "no_offer"}},
    }
    rows = [(rec, labels, review)]
    result = summary(rows, "original")
    assert result["changes_vs_search"]["cp_only"]["median"] == 20
    assert result["strict_added"] == result["final_hits"] == result["style_ap"] == 1
    assert result["expected_mae"] == 0 and result["strict_lost"] == 0
    assert summary(rows, "search")["changes_vs_search"]["n"] == 0
    with pytest.raises(ValueError):
        summary([(rec, labels, None)], "original")
    trials = {f"{tag}-{seed}": result for seed in SEEDS for tag in ("full", "quarter")}
    assert grouped(trials, "full", "quarter")["top3"] == distribution([0])
