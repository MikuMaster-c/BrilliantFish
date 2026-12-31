"""Common-root rescoring must not reward missing proposals or misalign pairs."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from brilliantfish.rules import Position
from brilliantfish.teacher import Line

# Load the source-tree diagnostic without installing experiment scripts as a package.
_spec = importlib.util.spec_from_file_location(
    "coverage_audit", Path(__file__).parents[1] / "experiments" / "coverage_audit.py"
)
audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit)


def prediction(options=(), base="e2e4"):
    orders = {key: {"ranking": list(options), "move": base} for key in audit.ORDERS}
    return {"base": {"move": base}, "options": [{"move": m} for m in options], "orders": orders}


def test_candidates_are_a_union_and_absence_is_not_a_move():
    first, final, moves = audit.choices(prediction())
    assert set(first.values()) == {None}
    assert set(final.values()) == {"e2e4"} and moves == ["e2e4"]
    row = prediction(("g1f3", "b1c3", "d2d4"))
    row["orders"]["learned"] = {"ranking": ["d2d4", "g1f3", "b1c3"], "move": "b1c3"}
    first, final, moves = audit.choices(row)
    assert first["learned"] == "d2d4" and final["learned"] == "b1c3"
    assert moves == ["b1c3", "d2d4", "e2e4", "g1f3"]
    row["orders"]["forcing"]["ranking"].pop()
    with pytest.raises(ValueError, match="support"):
        audit.choices(row)
    del row["orders"]["forcing"]
    with pytest.raises(ValueError, match="method"):
        audit.choices(row)


def fake_line(move, *, mate=None):
    return Line(move, 0 if mate is None else None, mate, (0, 1000, 0), (move,), 16, 111)


@pytest.mark.parametrize("extra", ([], ["g1f3", "d2d4"]))
def test_one_union_search_even_if_all_candidates_were_in_the_top_three(extra):
    opening = Position()
    top = ["e2e4", "e2e3", "c2c3"]
    candidates = ["e2e4", "e2e4", *extra]
    pool = sorted(set(top + extra))
    model = Mock()
    model.analyse.side_effect = [[fake_line(m) for m in top], [fake_line(m) for m in pool]]
    report = audit.assess(model, opening, candidates)
    assert model.analyse.call_count == 2
    assert model.analyse.call_args_list[0].kwargs == {"depth": 16, "multipv": 3}
    assert model.analyse.call_args_list[1].kwargs == {
        "depth": 16,
        "multipv": len(pool),
        "moves": pool,
    }
    assert list(report["audits"]) == sorted(set(candidates))
    assert all(v["strict"] == v["verdict"] == "no_offer" for v in report["audits"].values())


def test_root_and_defence_are_separate():
    queen = Position("2r3k1/3p1ppp/4Q3/8/8/8/1q4PP/4R2K w - - 0 34")
    model = Mock()
    top = [fake_line(m) for m in ["e6d7", "e6e7", "e6f5"]]
    model.analyse.side_effect = [
        top,
        [fake_line("e6e8", mate=2), *top],
        [fake_line("c8e8", mate=-1)],
    ]
    report = audit.assess(model, queen, ["e6e8"])
    assert model.analyse.call_count == 3
    assert model.analyse.call_args_list[-1].kwargs == {
        "moves": ["c8e8"],
        "depth": 16,
        "multipv": 1,
    }
    assert report["audits"]["e6e8"]["strict"] == "sound_offer"


def test_incomplete_or_illegal_selection_is_an_error():
    root = Position()
    engine = Mock()
    engine.analyse.return_value = [fake_line(m) for m in ("e2e3", "d2d3", "b1c3")]
    with pytest.raises(ValueError, match="incomplete"):
        audit.assess(engine, root, ["e2e4"])
    with pytest.raises(ValueError, match="legal"):
        audit.assess(engine, root, ["e2e5"])


def test_matching_inputs_and_corrupt_cached_evidence(tmp_path):
    path = tmp_path / "row.json"
    compute = Mock(return_value={"candidate": "ok"})
    wanted = audit.cached(path, "run-hash", compute)
    assert audit.cached(path, "run-hash", compute) == wanted
    assert compute.call_count == 1
    for content in [b"{", json.dumps({**wanted, "data": {"candidate": "spoiled"}}).encode()]:
        path.write_bytes(content)
        assert audit.cached(path, "run-hash", compute) == wanted
    assert compute.call_count == 3
    assert audit.cached(path, "other-input", compute)["pin"] == "other-input"
    assert compute.call_count == 4


def test_paired_directions_differ_from_unpaired_hit_counts():
    left = [("a", True), ("b", True), ("a", False), ("a", False), (None, False), ("b", True)]
    right = [("b", False), ("b", True), ("b", True), ("a", False), (None, False), ("a", False)]
    assert audit.paired(left, right) == dict(
        left_only=2,
        right_only=1,
        both=1,
        neither=1,
        denominator=5,
        numerator=1,
        skipped=1,
        same_move=2,
    )
    with pytest.raises(ValueError, match="support"):
        audit.paired(left, [("b", False)] * len(left))


def test_summary_does_not_promote_an_unplayed_move_or_count_absence():
    a = {"verdict": audit.HIT, "strict": "mating_exchange"}
    b = {"verdict": "bad_position", "strict": "bad_position"}
    f, s, _ = audit.choices(prediction(("d2d4", "g1f3")))
    t, u, _ = audit.choices(prediction())
    examples = [(f, s, {"d2d4": a, "e2e4": b}), (t, u, {"e2e4": b})]
    old, strict = (audit.summarize(examples, key) for key in ("verdict", "strict"))
    assert old["first"]["learned"] == {"count": 1, "absent": 1, "hits": 1}
    assert strict["first"]["learned"]["hits"] == 0
    assert old["final"]["learned"] == {"count": 2, "absent": 0, "hits": 0}
    assert old["final_vs_base"]["learned"]["same_move"] == 2
    assert strict["first_learned_vs"]["forcing"]["denominator"] == 1


def test_integrity_and_resumption(tmp_path: Path, monkeypatch):
    class Engine:
        name = "Stockfish 19"
        calls = 0

        def __init__(self, *args, **kwargs):
            assert kwargs["hash_mb"] == 16

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def analyse(self, pos, *, depth, multipv, moves=None):
            Engine.calls += 1
            return [fake_line(m) for m in (moves or ("e2e4", "b1c3", "g1f3"))]

    pos = Position()
    item = {
        "stratum": "ordinary",
        "start_fen": pos.start_fen,
        "history": [],
        "fen": pos.fen,
        "repetitions": 1,
        "played": "g1f3",
        "key": pos.key,
    }
    row = json.dumps(item).encode() + b"\n"
    source = tmp_path / "challenge.jsonl"
    source.write_bytes(row * 2)
    data = {
        "params": {"source": audit.fetch.digest(source)},
        "rows": [prediction(), prediction()],
    }
    predictions = tmp_path / "ranked-predictions.json"
    predictions.write_text(json.dumps(data), encoding="utf8")
    fake = tmp_path / "fake"
    fake.write_bytes(b"test engine")
    monkeypatch.setattr(audit.teacher, "Stockfish", Engine)
    monkeypatch.setattr(audit, "STRATA", {"ordinary": 2})
    with pytest.raises(ValueError, match="snapshot"):
        audit.frozen(tmp_path)
    monkeypatch.setattr(audit, "FROZEN", hashlib.sha256(predictions.read_bytes()).hexdigest())
    expected = audit.run(tmp_path, fake, 2)
    assert Engine.calls == 4
    assert audit.run(tmp_path, fake, 1) == expected
    assert Engine.calls == 4
    source.write_bytes(row)
    with pytest.raises(ValueError, match="source"):
        audit.run(tmp_path, fake, 1)
    source.write_bytes(row * 2)
    fake.write_bytes(b"changed engine")
    with pytest.raises(ValueError, match="different coverage"):
        audit.run(tmp_path, fake, 1)
