"""Deterministic, teacher-free checks of price, switch, and fail-closed behavior."""

from dataclasses import replace
from threading import Event
from unittest.mock import Mock

import pytest

from brilliantfish import risk
from brilliantfish.player import MATE, Decision, _Search, choose
from brilliantfish.risk import Candidate, Comparison, Price
from brilliantfish.rules import Position

# White and Black to play, reached by transposing two short opening sequences.
BLACK = "r1bqk2r/pppp2pp/5n2/2bNppB1/1PB1P3/3P4/P1P3PP/R2Q1K1R b kq b3 0 10"
WHITE = "r1bqk2r/ppppbppp/2n5/4P3/2BPn3/8/PP3PPP/RNBQK1NR w KQkq - 1 7"


@pytest.mark.parametrize("bad", [True, False, None, -1, 21, 1.0, "2", float("nan")])
def test_invalid_risk(bad):
    with pytest.raises(ValueError):
        risk.validate_risk(bad)


@pytest.mark.parametrize("depth", [2, 3, 4])
def test_win_curve(depth):
    estimates = [risk.win_percent(cp, depth) for cp in (-28000, -200, 0, 200, 28000)]
    assert 0 < estimates[0] < estimates[1] < estimates[2] < estimates[3] < estimates[4] < 100
    for score, d in [(MATE, depth), (-MATE, depth), (None, depth), (0, 1), (0, 2.0)]:
        with pytest.raises(ValueError):
            risk.win_percent(score, d)


def test_zero_does_not_generate_any_candidate(monkeypatch):
    pos = Position(WHITE)
    base = choose(pos)
    monkeypatch.setattr(risk, "compare_offers", Mock(side_effect=AssertionError))
    action, report = risk.apply_risk(pos, base, 0)
    assert action is base and report is None


@pytest.mark.parametrize(
    "fen,original,alternative,minimum,loss,line",
    [
        (BLACK, "Bd4", "Nxd5", 3, 2.1778, ("Bxd8", "Ne3+")),
        (WHITE, "f3", "Bxf7+", 8, 7.9751, ("Kxf7", "Qf3+")),
    ],
)
def test_same_position_all_prices(fen, original, alternative, minimum, loss, line):
    pos = Position(fen)
    base = choose(pos, nodes=6000)
    assert pos.san(base.move) == original
    panel = risk.compare_offers(pos, base)
    assert panel.status == "compared" and 0 < panel.probes <= risk.EXTRA_NODES
    assert panel.pick(pos, 0) == (base, None)
    for limit in range(1, 21):
        choice, report = panel.pick(pos, limit)
        assert report["budget_pp"] == limit
        assert report["required_pp"] == minimum and report["loss_pp"] == loss
        assert report["base_san"] == original and report["offer_san"] == alternative
        assert (report["acceptance"], report["follow"]) == line
        assert [d["depth"] for d in report["comparisons"]] == [2, 3, 4]
        assert report["depth"] == 2 and report["comparisons"][-1]["loss_pp"] < loss
        assert choice.nodes == base.nodes + panel.probes
        if limit < minimum:
            assert report["status"] == "over_budget"
            assert replace(choice, nodes=base.nodes) == base
        else:
            assert report["status"] == "selected" and choice.reason == "risk_offer"
            assert pos.san(choice.move) == alternative
            assert choice.cp == report["comparisons"][-1]["offer_cp"]
            assert choice.pv[0] == choice.move
            current = pos
            for move in choice.pv:
                current = current.play(move)

    # Check the search window against a full search at and just beyond the boundary.
    move = panel.candidates[0].move
    search = _Search(6000, None, None)
    exact, _ = risk._line(search, pos, move, 2)
    assert risk._viable(search, pos, move, exact + 300) == exact
    assert risk._viable(search, pos, move, exact + 301) is None


def test_hard_cap_uses_unrounded_price_and_fixed_priority():
    # 13.000000859... rounds to 13.0000 for display but must not pass a 13 pp cap.
    pos = Position()
    base = Decision("e2e4", 2, 10, 0, ("e2e4",), "search")
    expensive = Candidate(
        "d2d4",
        ("d2d4",),
        (Price(2, 0, 0), Price(3, 0, 0), Price(4, 50, -100)),
        "e7e6",
        "g1f3",
        "N",
    )
    assert expensive.cost > 13 and round(expensive.cost, 4) == 13
    _, detail = Comparison(base, 1, "compared", (expensive,)).pick(pos, 13)
    assert detail["status"] == "over_budget" and detail["required_pp"] == 14
    cheap = replace(
        expensive, move="c2c4", pv=("c2c4",), prices=tuple(Price(d, 0, 15) for d in (2, 3, 4))
    )
    assert cheap.cost == 0
    panel = Comparison(base, 99, "compared", (expensive, cheap))
    for limit in range(21):
        action, details = panel.pick(pos, limit)
        assert action.move == (
            base.move if not limit else cheap.move if limit < 14 else expensive.move
        )
        if details:
            assert details["loss_pp"] <= limit
    with pytest.raises(ValueError):
        replace(expensive, prices=expensive.prices[:2])
    with pytest.raises(ValueError):
        replace(expensive, pv=("e2e4",))


def test_preserve_finished_base_on_node_timeout_or_stop():
    pos = Position(BLACK)
    base = choose(pos)
    complete = risk.compare_offers(pos, base)
    stop = Event()
    stop.set()
    for params in (
        {"nodes": 0},
        {"nodes": complete.probes - 1},
        {"deadline": 0},
        {"stop": stop},
    ):
        choice, report = risk.apply_risk(pos, base, 20, **params)
        assert choice == replace(base, nodes=base.nodes + report["nodes"])
        assert report["status"] == "incomplete" and "offer_move" not in report
        assert report["nodes"] <= params.get("nodes", 0)
    with pytest.raises(ValueError):
        risk.compare_offers(pos, base, nodes=-1)


def test_protected_choices_do_not_start_search(monkeypatch):
    pos = Position(BLACK)
    base = choose(pos)
    monkeypatch.setattr(risk, "propose", Mock(side_effect=AssertionError))
    for opts in (
        {"cp": MATE - 3},
        {"cp": 5 - MATE},
        {"depth": 1},
        {"depth": 5},
        {"reason": "proved_offer"},
        {"reason": "proof_continuation"},
        {"reason": "conversion"},
    ):
        action = replace(base, **opts)
        assert risk.apply_risk(pos, action, 20) == (
            action,
            {"status": "protected", "budget_pp": 20, "nodes": 0},
        )
    rep = Position()
    for move in ("g1f3", "g8f6", "f3g1", "f6g8"):
        rep = rep.play(move)
    assert rep.repetitions == 2 and risk.compare_offers(rep, choose(rep)).status == "protected"
    mate = Position("4r1k1/3Q1ppp/8/8/8/8/5PPP/6K1 b - - 0 42")
    assert risk.compare_offers(mate, choose(mate)).status == "protected"
    done = mate.play("e8e1")
    assert risk.compare_offers(done, choose(done)).status == "protected"


def test_danger_and_uncompensated_losses():
    search = _Search(6000, None, None)
    # White cannot choose a move permitting Fool's Mate on the next ply.
    pos = Position().play("f2f3").play("e7e5")
    assert risk._viable(search, pos, "g2g4", -200) is None
    assert search.nodes == 0
    # The knight gives check but the line must actually recover the queen.
    assert not risk._counterplay(Position(BLACK), ("f6d5", "g5d8", "d5e3"))
    assert risk._counterplay(Position(BLACK), ("f6d5", "g5d8", "d5e3", "f1g1", "e3d1"))
    loose = Position().play("e2e4").play("e7e5")
    assert not risk._counterplay(Position(BLACK), ("f6d5", "g5d8", "e8g8"))
    assert risk._plan(search, loose, "g1f3") is None
    assert risk._repeat_or_draw(Position(), ("g1f3", "g8f6", "f3g1", "f6g8"))
    drawn = Position("8/8/2k5/8/8/8/R7/K7 w - - 99 75")
    assert risk._viable(search, drawn, "a2b2", 0) is None


def test_high_cap_can_afford_a_delayed_fork_without_disabling_the_price():
    pos = Position()
    for move in "e2e4 e7e5 g1f3 b8c6 b1c3 g8f6 f1c4".split():
        pos = pos.play(move)
    base = choose(pos, nodes=6000)
    panel = risk.compare_offers(pos, base)
    assert panel.pick(pos, 15)[0].move == base.move == "d7d6"
    pick, info = panel.pick(pos, 16)
    assert pick.move == "f6e4"
    assert info["required_pp"] == 16 and info["loss_pp"] == 15.9132
    assert info["acceptance"] == "Nxe4" and info["follow"] == "d5"
    assert info["comparisons"][0]["offer_cp"] < -150
    assert info["comparisons"][-1]["offer_cp"] > info["comparisons"][-1]["base_cp"]


def test_refusal_capture_can_refute_an_apparent_mate_trap():
    # A selected CC0 test diagram. Taking the bishop allows mate in one.
    # Black can decline with Rxe1 instead, which the four-ply search missed.
    pos = Position("3rr1k1/pp3ppp/8/2p5/5BqP/P4bP1/2P2P2/RN2RQK1 w - - 3 21")
    base = choose(pos, nodes=6000)
    assert base.move == "b1c3"
    trap = "f4d6"
    after = pos.play(trap)
    assert after.play("d8d6").san("e1e8") == "Rxe8#"
    # Mimic the learned ordering without loading weights or an external engine.
    student = Mock()
    student.predict.return_value = ({trap: 1.0}, (0, 0, 1), {trap: 1.0})
    choice, report = risk.apply_risk(pos, base, 20, model=student)
    assert choice.move == base.move
    assert report["status"] == "refuted"
    scan = _Search(24000, None, None)
    assert not risk._survives_forcing_replies(scan, pos, trap)
    assert scan.nodes > 0
    full, _ = risk._line(_Search(24000, None, None), pos, trap, 5)
    assert full < -120
    assert risk._survives_forcing_replies(scan, pos, base.move)


def test_survival_search_is_a_veto_not_a_price():
    # Check that every forcing reply receives the same mover-relative null window.
    pos = Position(BLACK)
    candidate = "f6d5"
    after = pos.play(candidate)
    expected = {
        after.play(m).moves
        for m in after.legal
        if after.capture_square(m) or len(m) == 5 or after.play(m).in_check
    }
    scan = Mock()
    scan.visit.return_value = (-120, ())
    assert risk._survives_forcing_replies(scan, pos, candidate)
    assert {call.args[0].moves for call in scan.visit.call_args_list} == expected
    assert all(call.args[1:] == (3, 2, -121, -120) for call in scan.visit.call_args_list)
    scan.visit.return_value = (-121, ())
    assert not risk._survives_forcing_replies(scan, pos, candidate)
