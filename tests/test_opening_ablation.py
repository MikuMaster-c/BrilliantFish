"""Synthetic checks for the retrospective mechanism comparison."""

import importlib.util
from copy import deepcopy
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest

_spec = importlib.util.spec_from_file_location(
    "ablation", Path(__file__).parents[1] / "experiments" / "opening_ablation.py"
)
a = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(a)


def _pair(score=1):
    moves = ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"]
    trace = [
        dict(
            ply=i,
            kind=k,
            status="changed",
            base=base,
            move=moves[i],
            original={"move": base},
            nodes=10,
            proof_probes=0,
            extra_nodes=0,
            reason="search",
        )
        for i, k, base in [(0, "setup", "d2d4"), (2, "target", "b1c3"), (4, "follow", "f1c4")]
    ]
    game = dict(
        variant="style",
        color="w",
        score=score,
        seed=1,
        opponent="maia3-5m-500",
        opening="start",
        opening_plies=0,
        max_plies=200,
        group="group",
        id="fixture",
        moves=moves,
        trace=trace,
        decisions=3,
    )
    review = dict(
        id="fixture",
        events=[
            dict(
                key="position",
                ply=2,
                ids=["g1"],
                known=True,
                strict="sound_offer",
                mixed_strict="sound_offer",
                d20={},
            )
        ],
    )
    return game, review


def _replacement(original, index):
    game, r = deepcopy(original)
    d = game["trace"][index]
    game["moves"][d["ply"]] = d["base"]
    d.update(status=None, kind=None, move=d["base"])
    r["events"] = []
    return game, r


def test_select_only_first_changed_disabled_choice():
    source = _pair()
    unchanged = deepcopy(source)
    for d in unchanged[0]["trace"]:
        d["status"] = "base_mismatch"
    jobs = a._plan(
        {
            500: {
                ("style", 1, "w"): source,
                ("style", 2, "w"): unchanged,
                ("control", 1, "w"): source,
            }
        }
    )
    assert {k: d["ply"] for k, (_, d) in jobs.items()} == {
        (500, "setup_only", 1, "w"): 2,
        (500, "setup_target", 1, "w"): 4,
    }
    for index in (1, 2):
        a._check_prefix(source[0], _replacement(source, index)[0], source[0]["trace"][index])


@pytest.mark.parametrize(
    "mutation",
    ["opponent", "unchanged", "other", "seed", "base", "trace", "status", "truncated"],
)
def test_prefix_requires_exact_reproduction(mutation):
    source = _pair()
    g, _ = _replacement(source, 1)
    first = source[0]["trace"][1]
    if mutation == "opponent":
        g["moves"][1] = "d7d5"
    if mutation == "unchanged":
        g["moves"][2] = first["move"]
    if mutation == "other":
        g["moves"][2] = "d2d4"
    if mutation == "seed":
        g["seed"] += 1
    if mutation == "base":
        g["trace"][1]["original"]["move"] = "d2d4"
    if mutation == "trace":
        g["trace"] = g["trace"][:1]
    if mutation == "status":
        g["trace"][1]["status"] = "changed"
    if mutation == "truncated":
        g["moves"] = g["moves"][:2]
    with pytest.raises(ValueError):
        a._check_prefix(source[0], g, first)


def test_aggregate_respects_slots_and_separates_levels():
    full = _pair()
    same = _pair(None)
    same[0]["trace"] = []
    sources = {
        500: {("style", 1, "w"): full, ("style", 2, "w"): same},
        1500: {("style", 2, "b"): same},
    }
    lower = _replacement(full, 1)
    lower[0]["score"] = 0.5
    higher = _replacement(full, 2)
    higher[1]["events"] = deepcopy(full[1]["events"])
    higher[1]["events"] *= 2
    revised = {(500, "setup_only", 1, "w"): lower, (500, "setup_target", 1, "w"): higher}
    agg = a._aggregate(sources, revised)
    assert agg["new_games"] == 2
    level = agg["levels"]["500"]
    assert level["full"]["wins"] == 1
    assert level["setup_only"]["reused"] == 1
    assert level["setup_only"]["reconstructed"]["draws"] == 1
    assert level["setup_only"]["reconstructed"]["censored"] == 1
    assert level["setup_only"]["changed_replay"]["winning_games_with_proxy"] == 0
    assert level["setup_target"]["changed_replay"]["offers"] == 1
    assert level["setup_target"]["reconstructed"]["winning_games_with_proxy"] == 1
    assert level["setup_target"]["reconstructed"]["wins_with_proxy_without_known"] == 0
    assert agg["levels"]["1500"]["setup_target"]["replayed"] == 0
    with pytest.raises(ValueError, match="missing or extra"):
        a._aggregate(sources, {})

    def check(data):
        if isinstance(data, dict):
            for item in data.values():
                check(item)
        else:
            assert type(data) is int

    check(agg)


def test_single_replay_resets_opponent_and_starts_at_first_ply(monkeypatch):
    # A short real board sequence, with no starting moves injected.
    class Player:
        log = []

        def reset(self):
            self.calls = []

        def __call__(self, p):
            self.calls.append(p.moves)
            return ("f2f3", "g2g4")[len(p.moves) // 2]

    user = Player()
    rival = MagicMock()
    history = []

    def select(pos):
        history.append(pos.moves)
        return ("e7e5", "d8h4")[len(pos.moves) // 2]

    rival.return_value = select
    factory = MagicMock()
    factory.return_value.__enter__.return_value = rival
    monkeypatch.setattr(a, "ExternalOpponent", factory)
    monkeypatch.setattr(a.runner, "_players", Mock(return_value=(None, None)))
    monkeypatch.setattr(a, "ProofPlayer", Mock())
    monkeypatch.setattr(a.confirm, "ConfirmPlayer", Mock(return_value=user))
    for branch in a.REMOVED:
        g = a._play((1500, branch, 13007, "w"), {}, Path("checkpoint.pt"))
        assert user.calls == [(), ("f2f3", "e7e5")]
        assert g["opening_plies"] == 0 and g["opponent"] == "maia3-5m-1500"
        assert g["score"] == 0 and g["reason"] == "checkmate"
        assert g["branch"] == branch
        rival.assert_called_with(13007)
    assert factory.call_count == rival.call_count == rival.check.call_count == 2
    assert history == [("f2f3",), ("f2f3", "e7e5", "g2g4")] * 2


def test_original_files_never_overwritten():
    for source in a.SOURCES.values():
        with pytest.raises(ValueError, match="source match"):
            a.run("all", None, None, source)


def test_wrong_review_rejected():
    g, r = _pair()
    r["id"] = "another"
    with pytest.raises(ValueError, match="misaligned"):
        a._counts([(g, r)])
