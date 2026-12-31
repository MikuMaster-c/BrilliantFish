"""Statistical units are complete four-game seeds, not individual plies."""

from itertools import product

import pytest

from experiments.report import paired_outcomes, paired_test


@pytest.mark.parametrize(
    ("differences", "expected"),
    [
        ({"0": 96}, 1.0),
        ({"0": 91, "1": 5}, 2 / 32),
        ({"-1": 2, "1": 2}, 1.0),
        ({"-2": 3, "1": 1}, 0.25),
    ],
)
def test_signed_seed_differences(differences, expected):
    assert paired_test(differences) == expected


def schedule():
    return [
        dict(
            seed=seed,
            variant=arm,
            color=side,
            moves=["e2e4"],
            trace=[],
            score=1.0,
        )
        for seed, side, arm in product((10, 11), "wb", ("control", "style"))
    ]


def test_paired_units_and_empirical_percentiles():
    rows = schedule()
    rows[1].update(
        score=None,
        moves=["d2d4"],
        trace=[{"kind": "setup", "status": "changed"}],
    )
    rows[-1].update(
        score=0.5,
        moves=["d2d4"],
        trace=[{"kind": k, "status": "changed"} for k in ("setup", "target", "follow")],
    )
    data = paired_outcomes(rows, [10, 11])
    assert data["observed_outcome_transitions"] == {
        "unchanged": {"win->win": 2},
        "setup_only": {"win->unfinished": 1},
        "target": {"win->draw": 1},
    }
    sensitivity = data["posthoc_win_delta_by_unfinished_score"]
    assert sensitivity["0"]["observed"] == -0.5
    assert sensitivity["0"]["empirical_percentiles_025_975"] == [-0.5, -0.5]
    assert sensitivity["1"]["observed"] == -0.25
    assert sensitivity["1"]["empirical_percentiles_025_975"] == [-0.5, 0]


@pytest.mark.parametrize("problem", ["absent", "duplicate", "departure", "seeds"])
def test_reject_incomplete_or_confounded_pairs(problem):
    rows = schedule()
    if problem == "absent":
        rows.pop()
    elif problem == "duplicate":
        rows.append(rows[0])
    elif problem == "departure":
        rows[1]["moves"] = ["d2d4"]
    else:
        rows[0]["seed"] = 0
    with pytest.raises(ValueError):
        paired_outcomes(rows, [10, 11])
