"""A draw can be the best available result. Do not categorically ban repeats."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from brilliantfish import conversion
from brilliantfish.conversion import protect
from brilliantfish.player import MATE, choose
from brilliantfish.rules import Position

PREFIX = "e2e4 e7e5 d1h5 b8c6 h5d1 d7d5 e4d5 d8d5 d2d4 c6d4 c2c3 d5e4 e1d2 e4f4 d2e1 f4e4 e1d2".split()


def setup():
    p = Position()
    for m in PREFIX:
        p = p.play(m)
    assert p.repetitions == 2
    return p, choose(p, depth=2, nodes=6000)


def test_converting_a_repeat_instead_of_a_forced_draw():
    p, d = setup()
    r = protect(p, d)
    assert d.move == "e4f4" and r.choice.move == "c8f5"
    assert r.choice.reason == "conversion"
    assert r.choice.nodes == d.nodes and 0 < r.extra_nodes <= 18000
    q = p.play(d.move).play("d2e1")
    only_draw = choose(q, depth=2, nodes=6000)
    second = protect(q, only_draw)
    assert second.tried and second.choice == only_draw
    assert q.play(only_draw.move).play("e1d2").outcome() == "1/2-1/2"


@pytest.mark.parametrize(
    "change",
    [
        {"reason": "proof_continuation"},
        {"reason": "proved_offer"},
        {"cp": MATE - 1},
        {"cp": -1},
        {"depth": 1},
        {"move": "c8f5"},
    ],
)
def test_protected_or_ineligible_lines_do_not_trigger(change, monkeypatch):
    pos, d = setup()
    pick = replace(d, **change)
    spy = Mock(side_effect=AssertionError("unexpected search"))
    monkeypatch.setattr(conversion, "choose", spy)
    result = protect(pos, pick)
    assert result.choice == pick and not result.tried and not result.extra_nodes
    spy.assert_not_called()


@pytest.mark.parametrize("cp,depth", [(99, 3), (135, 2)])
def test_incomplete_and_marginal_rechecks_keep_the_old_move(cp, depth, monkeypatch):
    pos, d = setup()
    extra = replace(d, depth=depth, cp=cp, move="c8f5", nodes=7000)
    monkeypatch.setattr(conversion, "choose", lambda *a, **kw: extra)
    result = protect(pos, d)
    assert result.choice == d and result.tried and result.extra_nodes == 7000
