"""The cross-check records full variations and discards intermediate bounds."""

import pytest

from brilliantfish.rules import Position
from experiments.patricia import parse_info


def test_independent_pv():
    p = Position()
    tokens = "info depth 20 multipv 1 score cp 12 pv e2e4 c7c5".split()
    assert parse_info(p, tokens, 20) == {
        "rank": 1,
        "move": "e2e4",
        "pv": ["e2e4", "c7c5"],
        "cp": 12,
    }
    assert parse_info(p, tokens, 16) is None
    assert parse_info(p, tokens + ["upperbound"], 20) is None
    assert parse_info(p, ["info", "string", "unused"], 20) is None
    with pytest.raises(ValueError):
        parse_info(p, [*tokens[:-1], "c2c4"], 20)
    with pytest.raises(ValueError, match="MultiPV"):
        parse_info(p, tokens[:4] + ["4"] + tokens[5:], 20)
