"""Script the teacher scores while exercising the real rules and offer judge."""

import json

import pytest

from brilliantfish.opportunity import analyse_opportunities
from brilliantfish.rules import Position
from brilliantfish.teacher import EngineError, Line

# CC0 Lichess puzzle 002e5. The setup Qc4+ has three legal responses.
ROOT = Position("r2q4/pp1n1kbp/3P2b1/6N1/6Q1/P3P3/6P1/4K2R b K - 1 21").play("f7g8")
SETUP = "f7g8 g4c4"
OFFER = SETUP + " g8h8"


def line(move, cp=0, *, mate=None, wdl=(0, 1000, 0)):
    if mate is not None:
        cp = None
        wdl = (1000, 0, 0) if mate > 0 else (0, 0, 1000)
    return Line(move, cp, mate, wdl, (move,), 10, 100)


class Script:
    name = "Scripted teacher"

    def __init__(self, plan=None):
        self.plan = plan or {}
        self.calls = []

    def analyse(self, pos, *, depth, multipv, moves=None):
        assert not pos.outcome()
        key = (" ".join(pos.moves), multipv)
        self.calls.append((*key, moves))
        batch = self.plan[key]
        if isinstance(batch, Exception):
            raise batch
        allowed = pos.legal if moves is None else moves
        assert len(batch) == min(multipv, len(allowed))
        assert all(item.move in allowed and item.depth == depth for item in batch)
        return batch


def probe(engine, pos=ROOT, *, replies=1):
    return analyse_opportunities(engine, pos, roots=2, replies=replies, continuations=2)


@pytest.mark.parametrize("best", ["g8h8", "g8f8"])
def test_separate_single_pv_defence_and_alternatives(best):
    # In one run the independent best reply isn't even in the MultiPV list.
    other = "g8f8" if best == "g8h8" else "g6f7"
    engine = Script(
        {
            ("f7g8", 1): [line("g4c4")],
            ("f7g8", 2): [line("g4c4"), line("g4e6", -90)],
            (SETUP, 1): [line(best)],
            (SETUP, 2): [line("g8h8"), line(other)],
            (OFFER, 2): [line("h1h7"), line("g5h7", -90)],
            (OFFER + " h1h7", 1): [line("g6h7")],
            (SETUP + " g8f8", 2): [line("g5e6"), line("e1g1")],
        }
    )
    data = probe(engine, replies=2)
    assert json.loads(json.dumps(data, allow_nan=False)) == data
    assert data["baseline"] == "g4c4" and data["moves"] == ["f7g8"]
    assert engine.calls[:4] == [
        ("f7g8", 1, None),
        ("f7g8", 2, None),
        (SETUP, 1, None),
        (SETUP, 2, None),
    ]
    assert (OFFER + " h1h7", 1, ["g6h7"]) in engine.calls
    root, skipped = data["candidates"]
    assert skipped["rejection"] == "bad_position" and skipped["found_after_best"] is None
    assert root["best_reply"] == best and root["multipv_best_reply"] == "g8h8"
    assert root["inspected_replies"] == 2 and root["legal_replies"] == 3
    assert root["found_after_best"] == (best == "g8h8")
    assert root["alternative_hits"] == ([] if best == "g8h8" else ["g8h8"])
    branches = root["branches"]
    assert [b["best"] for b in branches] == [True, False]
    assert {b["reply"] for b in branches} == {"g8h8", "g8f8"}
    branch = next(b for b in branches if b["reply"] == "g8h8")
    assert branch["inspected_continuations"] == 2 < branch["legal_continuations"]
    (hit,) = branch["offers"]
    assert hit["uci"] == ["g4c4", "g8h8", "h1h7"]
    assert hit["review"]["accepted"]["move"] == "g6h7"
    assert hit["review"]["verdict"] == "sound_offer"


@pytest.mark.parametrize("fresh_mate", [False, True])
def test_competing_safe_setups_do_not_change_the_baseline(fresh_mate):
    # The baseline is second in MultiPV. An independent child search can
    # discover a mate the original search missed, ruling out both alternatives.
    engine = Script(
        {
            ("f7g8", 1): [line("g4e6", 9)],
            ("f7g8", 3): [line("g4c4", 10), line("g4e6", 9), line("e1g1", -20)],
            ("f7g8 g4e6", 1): [line("g8f8", mate=-4 if fresh_mate else None)],
            ("f7g8 g4e6 g8f8", 2): [line("g5f3"), line("g5h3")],
            (SETUP, 1): [line("g8h8")],
            (OFFER, 2): [line("h1h7"), line("g5h7", -90)],
            (OFFER + " h1h7", 1): [line("g6h7")],
            ("f7g8 e1g1", 1): [line("d7f6")],
            ("f7g8 e1g1 d7f6", 2): [line("g4e6"), line("g4h3")],
        }
    )
    data = analyse_opportunities(engine, ROOT, replies=1, continuations=2)
    first, second, third = data["candidates"]
    assert first["move"] == data["baseline"] == "g4e6"
    assert second["move"] == "g4c4"
    if fresh_mate:
        assert second["rejection"] == third["rejection"] == "misses_mate"
    else:
        assert [row["found_after_best"] for row in data["candidates"]] == [False, True, False]
        assert all(row["inspected_replies"] == 1 for row in data["candidates"])


@pytest.mark.parametrize("target_cp", [0, 25])
def test_the_offer_and_its_acceptance_must_both_keep_the_root_score(target_cp):
    # Two smaller losses can pass a local test yet exceed the root allowance.
    best = line("g4c4", 50)
    engine = Script(
        {
            ("f7g8", 1): [best],
            ("f7g8", 2): [best, line("g4e6", -90)],
            (SETUP, 1): [line("g8h8", -50)],
            (OFFER, 2): [line("g5f3", 25), line("h1h7", target_cp)],
            (OFFER + " h1h7", 1): [line("g6h7")],
        }
    )
    root = probe(engine)["candidates"][0]
    assert root["found_after_best"] is False
    assert root["branches"][0]["verdicts"]["h1h7"] == "cp_loss"


@pytest.mark.parametrize(
    ("defence", "rejection"),
    [
        (line("g8f8", 36), "cp_loss"),
        (line("g8f8", wdl=(100, 900, 0)), "score_loss"),
        (line("g8f8", mate=2), "gets_mated"),
    ],
)
def test_refutation_in_other_search_vetoes_root_even_if_baseline_absent_from_multipv(
    defence, rejection
):
    engine = Script(
        {
            ("f7g8", 1): [line("g4c4")],
            ("f7g8", 2): [line("g4e6", -50), line("e1g1", -60)],
            (SETUP, 1): [line("g8h8")],
            (SETUP, 2): [defence, line("g8h8")],
        }
    )
    data = probe(engine, replies=2)
    root, other = data["candidates"]
    assert root["move"] == data["baseline"] == "g4c4"
    assert root["rejection"] == rejection and root["refutation"] == defence.as_dict()
    assert root["inspected_replies"] == 0 and root["branches"] == []
    assert other["rejection"] == "cp_loss"


@pytest.mark.parametrize(
    ("defence", "next_mate", "accepted", "reason"),
    [
        (-2, 2, -1, "sound_offer"),
        (-2, None, None, "misses_mate"),
        (-2, 3, -2, "slower_mate"),
        (-2, 2, -2, "slower_mate"),
        (-2, 2, None, "defence_disagrees"),
        (-3, 2, -1, "slower_mate"),
        (None, 2, -1, "misses_mate"),
    ],
)
def test_preserve_root_mate_across_all_searches(defence, next_mate, accepted, reason):
    best = line("g4c4", mate=3)
    engine = Script(
        {
            ("f7g8", 1): [best],
            ("f7g8", 2): [best, line("g4e6", 900, wdl=(1000, 0, 0))],
            (SETUP, 1): [line("g8h8", mate=defence)],
            (OFFER, 2): [line("h1h7", mate=next_mate), line("g5h7", -90)],
            (OFFER + " h1h7", 1): [line("g6h7", mate=accepted)],
        }
    )
    root, other = probe(engine)["candidates"]
    assert other["rejection"] == "misses_mate"
    if defence != -2:
        assert root["rejection"] == reason and root["found_after_best"] is None
    else:
        assert root["branches"][0]["verdicts"]["h1h7"] == reason
        assert root["found_after_best"] == (reason == "sound_offer")


def test_terminal_states_and_no_search_after_a_draw():
    pos = Position("2r5/3k4/8/8/8/8/3K4/2R5 b - - 0 47")
    engine = Script(
        {
            ("", 1): [line("c8c1")],
            ("", 2): [line("c8c1"), line("c8h8", -400)],
            ("c8c1", 1): [line("d2c1")],
        }
    )
    root = probe(engine, pos)["candidates"][0]
    (branch,) = root["branches"]
    assert branch["outcome"] == "1/2-1/2"
    assert branch["inspected_continuations"] == 0 and not branch["offers"]
    final = pos.play("c8c1").play("d2c1")
    assert probe(Script(), final)["baseline"] is None

    pos = Position("8/6Pp/p4K1k/R7/8/8/8/8 w - - 0 58")
    best = line("g7g8n", mate=1)
    engine = Script({("", 1): [best], ("", 2): [best, line("g7g8q")]})
    win, stalemate = probe(engine, pos)["candidates"]
    assert win["outcome"] == "1-0" and not win["branches"]
    assert stalemate["rejection"] == "misses_mate"


def test_failed_search_is_not_negative_evidence():
    engine = Script(
        {
            ("f7g8", 1): [line("g4c4")],
            ("f7g8", 2): [line("g4c4"), line("g4e6", -90)],
            (SETUP, 1): [line("g8h8")],
            (OFFER, 2): EngineError("incomplete"),
        }
    )
    with pytest.raises(EngineError, match="incomplete"):
        probe(engine)


@pytest.mark.parametrize(
    "bad",
    [
        {"depth": 1},
        {"depth": 246},
        {"roots": 1},
        {"roots": 4},
        {"replies": True},
        {"replies": 6},
        {"continuations": 1},
        {"continuations": 3.0},
    ],
)
def test_invalid_budgets_are_rejected_before_search(bad):
    with pytest.raises(ValueError):
        analyse_opportunities(Script(), ROOT, **bad)
