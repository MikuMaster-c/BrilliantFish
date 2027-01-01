"""Check all deployed win percentages against the archived, out-of-time tests."""

import json
from pathlib import Path

import pytest

from brilliantfish import risk
from experiments import win_calibration as calibration


def test_play_matches_published_calibration():
    folder = Path(__file__).resolve().parents[1] / "docs/results"
    primary = json.loads((folder / "win-calibration.json").read_bytes())
    auxiliary = json.loads((folder / "win-auxiliary.json").read_bytes())
    assert primary["measured_sha256"] == auxiliary["measured_sha256"]
    assert primary["depth"] == 4 and primary["max_nodes_per_move"] == risk.EXTRA_NODES
    assert primary["archives"] == {
        k: v for k, v in calibration.MONTHS.items() if k <= calibration.HOLDOUT
    }
    assert primary["fit"]["n"] == 15676 and primary["test"]["n"] == 5219
    for depth, data in [(4, primary), (2, auxiliary["2"]), (3, auxiliary["3"])]:
        coef, test = data["parameters"], data["test"]
        assert (coef["offset"], coef["slope"]) == risk._CURVES[depth]
        assert coef["transform"] == "asinh(cp/250)"
        assert test["n"] == sum(b["n"] for b in test["bins"])
        assert test["wins"] == sum(b["wins"] for b in test["bins"])
        assert 0 < test["brier"] < test["constant_brier"]
        assert test["draws"] > 0


def test_eligibility():
    headers = dict(WhiteElo="1500", BlackElo="1300", TimeControl="100+2")
    assert calibration.in_scope(headers)
    for change in (
        {"WhiteElo": "1501"},
        {"BlackElo": "1299"},
        {"BlackElo": "?"},
        {"TimeControl": "99+2"},
        {"TimeControl": "-"},
        {"TimeControl": "600+-1"},
    ):
        assert not calibration.in_scope(headers | change)


def test_fit_excludes_holdout_and_does_not_credit_draws():
    rows = [
        dict(score=cp, month="2025-12", win=won, draw=0)
        for cp, results in ((-100, (0, 0, 1)), (100, (0, 1, 1)))
        for won in results
    ]
    held = dict(score=0, month=calibration.HOLDOUT, win=0, draw=1)
    result = calibration.calibrate([*rows, held])
    change = calibration.calibrate([*rows, held | {"win": 1, "draw": 0}])
    assert result["parameters"] == change["parameters"]
    assert result["test"]["draws"] == 1 and result["test"]["wins"] == 0
    assert result["test"]["mean_prediction"] == pytest.approx(0.5)
    assert result["test"]["brier"] == pytest.approx(0.25)
    assert result["fit"]["brier"] == pytest.approx(2 / 9)
    for bad in ([1, 1], [0, 0.5], [1], [0, None]):
        with pytest.raises(ValueError):
            calibration.fit([-100, 100], bad)


def test_archive_drift_is_rejected_locally(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "2026-03.part.zst").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="unexpected input"):
        calibration.source(tmp_path, "2026-03")
