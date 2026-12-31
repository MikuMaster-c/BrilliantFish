"""No engine or saved pilot data in these tests."""

import json

import numpy as np
import pytest

from brilliantfish.certified import Proposal, order, propose
from brilliantfish.ranking import FEATURES, Ranker, collect, features, fit
from brilliantfish.rules import Position
from brilliantfish.tactics import offers


class Predictor:
    def predict(self, pos):
        return (
            dict.fromkeys(pos.legal, 1 / len(pos.legal)),
            (0.0, 1.0, 0.0),
            dict.fromkeys(pos.legal, 0.5),
        )


def test_monotone_fit_roundtrip(tmp_path):
    data = np.zeros((8, len(FEATURES)))
    data[:, 0] = np.arange(8)
    labels = [0, 0, 0, 0, 1, 1, 1, 1]
    reg = fit(data, labels)
    assert reg.score(data[0]) < 0 < reg.score(data[-1])
    reg.export(tmp_path / "ranker.json", {"size": 8})
    other = Ranker.load(tmp_path / "ranker.json")
    assert [other.score(row) for row in data] == [reg.score(row) for row in data]
    for invalid in ([1] * 8, [0] * 8, labels[:-1]):
        with pytest.raises(ValueError):
            fit(data, invalid)


@pytest.mark.parametrize("key", ["center", "scale", "weights", "intercept", "features"])
def test_reject_bad_ranker(tmp_path, key):
    reg = fit(np.eye(4, len(FEATURES)), [0, 1, 0, 1])
    target = tmp_path / "r.json"
    reg.export(target, {})
    data = json.loads(target.read_text())
    if key == "features":
        data["features"] = data["features"][::-1]
    elif key == "intercept":
        data["ranker"][key] = "bad"
    else:
        data["ranker"][key][0] = 0 if key == "scale" else "bad"
    target.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        Ranker.load(target)


def test_features_reflect_colors():
    a = Position("2r3k1/3p1ppp/4Q3/8/8/8/1q4PP/4R2K w - - 0 34")
    b = Position("4r2k/1Q4pp/8/8/8/4q3/3P1PPP/2R3K1 b - - 0 34")
    x = features(a, "e6e8", 0.1, 0.2, offers(a, "e6e8"))
    y = features(b, "e3e1", 0.1, 0.2, offers(b, "e3e1"))
    assert x == y and len(x) == len(FEATURES)
    assert all(np.isfinite(x))
    assert dict(zip(FEATURES, x))["min_risk"] == 4


def test_training_omits_validation_test_and_unknown(tmp_path):
    fen = "2r3k1/3p1ppp/4Q3/8/8/8/1q4PP/4R2K w - - 0 34"
    pos = Position(fen)
    options = propose(pos, Predictor())
    moves = [o.move for o in options if o.move != "e6e8"]
    assert len(moves) > 1
    path = tmp_path / "data.jsonl"
    row = {
        "split": "train",
        "start_fen": fen,
        "fen": fen,
        "history": [],
        "played": "e6e8",
        "key": pos.key,
        "repetitions": 1,
        "candidates": [{"move": "e6e8", "style": True}, {"move": moves[0], "style": None}],
    }
    path.write_text(
        "\n".join(json.dumps(s) for s in (row, {"split": "valid"}, {"split": "test"}))
    )
    xs, ys, meta = collect(path, Predictor())
    assert len(xs) == len(ys) == len(options) - 1
    assert sum(ys) == meta["positive"] == 1
    assert meta["unknown"] == meta["positions"] == 1


def test_different_orders():
    a = Proposal("e2e3", True, 4, 0.3, 0.02, 1.2)
    b = Proposal("d2d4", False, 7, 0.1, 0.7, 0.9)
    c = Proposal("g1f3", False, 1, 0.6, 0.2, 0.1)
    opts = [b, a, c]
    assert [order(opts, m)[0] for m in ("forcing", "policy", "style", "joint", "learned")] == [
        a,
        c,
        b,
        c,
        a,
    ]
    with pytest.raises(ValueError):
        order(opts, "invalid")
    with pytest.raises(ValueError):
        order([Proposal("e2e4", False, 3, 0.1, 0.2)], "learned")
