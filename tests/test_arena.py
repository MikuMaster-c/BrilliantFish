import json
from collections import Counter
from itertools import product

import pytest

from brilliantfish import arena
from brilliantfish.rules import Position

MATE = ("f2f3", "e7e5", "g2g4", "d8h4")
REPEAT = ("g1f3", "g8f6", "f3g1", "f6g8") * 2


def _mate(pos: Position) -> str:
    return MATE[len(pos.moves)]


def _games(
    *,
    control=_mate,
    style=_mate,
    opponent=_mate,
    opening=arena.OPENINGS[0],
    max_plies=4,
    seeds=(11,),
):
    return list(
        arena.paired_games(
            {"control": control, "style": style},
            openings=(opening,),
            opponents={"script": lambda seed: opponent},
            seeds=seeds,
            max_plies=max_plies,
        )
    )


def test_schedule_reproducible_fresh_and_censored():
    calls = []

    def factory(seed):
        calls.append(seed)
        return arena.random_opponent(seed)

    players = {v: arena.random_opponent(17) for v in ("control", "style")}

    def run():
        return list(
            arena.paired_games(
                players,
                seeds=(0, 12),
                max_plies=3,
                opponents={"seeded": factory, "capture": arena.capture_opponent},
            )
        )

    rows = run()
    assert Counter(calls) == {0: 4 * len(arena.OPENINGS), 12: 4 * len(arena.OPENINGS)}
    assert len(rows) == 16 * len(arena.OPENINGS)
    assert run() == rows
    for row in rows:
        assert len(row["moves"]) == row["opening_plies"] + 3
        assert row["result"] == "*" and row["score"] is None
        assert row["reason"] == "max_plies"
        assert len(list(arena.decisions(row))) == row["decisions"]
    summary = arena.summarize(rows)
    assert summary["paired"]["changed_pairs"] == 0
    assert summary["paired"]["opponent_changed_first"] == 0
    assert summary["paired"]["score_rate_delta"] is None
    assert summary["paired"]["win_rate_delta_bounds"] == [-1, 1]
    for arm in summary["variants"].values():
        assert arm["scored"] == arm["draws"] == 0
        assert arm["win_rate"] is arm["score_rate"] is arm["style"] is None
        assert arm["by_color"]["w"]["games"] == arm["by_color"]["b"]["games"]
        assert set(arm["by_opponent"]) == {"seeded", "capture"}


def test_capture_preference_includes_en_passant():
    pos = Position("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2")
    for seed in range(10):
        assert arena.capture_opponent(seed)(pos) == "e5d6"


def test_odd_opening_mate_at_cap_and_decisions():
    rows = _games(opening=arena.Opening("f3", "weak", MATE[:1]), max_plies=3)
    for row in rows:
        assert row["moves"] == list(MATE)
        assert row["reason"] == "checkmate"
        assert row["result"] == "0-1"
        assert row["score"] == int(row["color"] == "b")
        assert arena.replay(row).outcome() == row["result"]
        trace = list(arena.decisions(row))
        assert len(trace) == row["decisions"] == (2 if row["color"] == "b" else 1)
        for pos, move in trace:
            assert pos.turn == row["color"] and pos.moves
            assert pos.moves == MATE[: len(pos.moves)]
            assert move == MATE[len(pos.moves)]
    assert arena.summarize(rows)["paired"]["score_rate_delta"] == 0


def test_repetition_history_crosses_opening_boundary():
    def cycle(pos):
        return REPEAT[len(pos.moves)]

    opening = arena.Opening("cycle", "start", REPEAT[:4])
    rows = _games(control=cycle, style=cycle, opponent=cycle, opening=opening)
    for row in rows:
        assert row["reason"] == "threefold_repetition"
        assert row["score"] == 0.5
        assert arena.replay(row).repetitions == 3
        assert row["decisions"] == 2
    stats = arena.summarize(rows)["variants"]["control"]
    assert stats["draws"] == 2 and stats["win_rate"] == 0 and stats["score_rate"] == 0.5


@pytest.mark.parametrize(
    ("fen", "reason"),
    [
        ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", "stalemate"),
        ("7k/8/8/8/8/8/8/K7 w - - 0 1", "insufficient_material"),
        ("7k/8/8/8/8/8/8/KR6 w - - 100 52", "fifty_move_rule"),
    ],
)
def test_draw_reason_priority_over_cap(fen, reason):
    assert arena._ending(Position(fen), 0) == ("1/2-1/2", reason)


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        ("0000", "illegal_move"),
        (None, "illegal_move"),
        (TimeoutError(), "timeout"),
        (RuntimeError(), "selector_error"),
    ],
)
def test_failures_scored_for_responsible_side(failure, reason):
    def broken(pos):
        if isinstance(failure, Exception):
            raise failure
        return failure

    summary = arena.summarize(_games(style=broken))
    assert summary["reasons"][reason] == 2
    assert summary["variants"]["style"]["forfeit_losses"] == 2
    assert summary["paired"]["score_rate_delta"] == -0.5
    assert arena.summarize(_games(opponent=broken))["variants"]["style"]["forfeit_wins"] == 2


def test_single_cap_excludes_quartet_from_paired_point():
    def deviate(pos):
        return "g2g3" if len(pos.moves) == 2 else _mate(pos)

    rows = _games(style=deviate)
    summary = arena.summarize(rows)
    arm = summary["variants"]["style"]
    assert (arm["wins"], arm["draws"], arm["losses"], arm["censored"]) == (1, 0, 0, 1)
    assert arm["win_rate"] == 1 and arm["win_rate_bounds"] == [0.5, 1]
    paired = summary["paired"]
    assert paired["complete_groups"] == 0 and paired["changed_pairs"] == 1
    assert paired["win_rate_delta"] is None and paired["win_rate_delta_bounds"] == [0, 0.5]
    mixed = arena.summarize(rows + _games(seeds=(12,)))["paired"]
    assert mixed["complete_families"] == 0 and mixed["represented_families"] == 1
    assert mixed["win_rate_delta"] == 0 and mixed["win_rate_delta_bounds"] == [0, 0.25]
    # Reusing a schedule does not authorize reusing old transcript labels.
    with pytest.raises(ValueError, match="unknown game"):
        arena.summarize(rows, style_counts={r["id"]: 0 for r in _games()})
    reviews = {r["id"]: 0 for r in rows}
    stats = arena.summarize(rows, style_counts=reviews)["variants"]["style"]["style"]
    assert stats["proxy_per_1000_decisions"] == 0
    assert stats["proxy_game_rate"] is None
    assert stats["proxy_game_rate_bounds"] == [0, 0.5]
    assert stats["win_and_proxy_rate_bounds"] == [0, 0.5]
    reviews[next(r["id"] for r in rows if r["score"] is None)] = 1
    stats = arena.summarize(rows, style_counts=reviews)["variants"]["style"]["style"]
    assert stats["proxy_game_rate"] == 0.5
    assert stats["censored_games_with_proxy"] == 1
    assert stats["win_and_proxy_rate"] is None


def test_family_weights_and_changed_lines():
    # The selector starting after the fixed moves can force the scripted draw.
    def branch(opening, draw, seeds):
        def style(pos):
            n = len(pos.moves)
            return draw[n] if pos.moves == draw[:n] else _mate(pos)

        def opponent(pos):
            return _mate(pos) if pos.moves == opening.moves else style(pos)

        return _games(opening=opening, style=style, opponent=opponent, seeds=seeds, max_plies=8)

    first = branch(arena.OPENINGS[0], REPEAT, (1, 2))
    second = branch(
        arena.Opening("f3", "weak", MATE[:1]),
        MATE[:1] + ("g8f6", "g1h3", "f6g8", "h3g1") * 2,
        (3,),
    )
    paired = arena.summarize(first + second)["paired"]
    assert paired["complete_groups"] == paired["changed_pairs"] == 3
    assert paired["complete_families"] == 2
    assert paired["by_family"]["start"]["score_rate_delta"] == 0.25
    assert paired["by_family"]["weak"]["score_rate_delta"] == -0.25
    assert paired["win_rate_delta"] == -0.25
    assert paired["score_rate_delta"] == 0
    assert paired["score_rate_delta_leave_one_out_range"] == [-0.25, 0.25]


def test_external_proxy_counts_and_unknown_bounds():
    rows = _games()
    counts = {
        r["id"]: int(r["color"] == ("w" if r["variant"] == "control" else "b")) for r in rows
    }
    summary = arena.summarize(rows, style_counts=counts)
    assert summary["paired"]["proxy_game_rate_delta"] == 0
    assert summary["paired"]["win_and_proxy_rate_delta"] == 0.5
    stats = summary["variants"]["style"]["style"]
    assert stats["proxy_per_1000_decisions"] == 250
    assert stats["proxy_rate_in_wins"] == 1
    counts[next(k for k in counts if k.endswith(":control:b"))] = None
    partial = arena.summarize(rows, style_counts=counts)
    assert partial["paired"]["win_and_proxy_rate_delta"] is None
    assert partial["paired"]["win_and_proxy_rate_delta_bounds"] == [0, 0.5]
    assert partial["variants"]["control"]["style"]["proxy_per_1000_decisions"] is None
    assert partial["variants"]["control"]["style"]["proxy_per_1000_decisions_bounds"] == [
        250,
        750,
    ]
    assert arena.summarize(rows, style_counts={})["paired"]["proxy_game_rate_delta_bounds"] == [
        -1,
        1,
    ]
    for invalid in ({rows[0]["id"]: 3}, {rows[0]["id"]: True}, {"missing": 0}):
        with pytest.raises(ValueError):
            arena.summarize(rows, style_counts=invalid)


def test_rate_bounds_match_exhaustive_missing_data_scenarios():
    outcomes = (0.0, 0.5, 1.0)
    states = product((*outcomes, None), (0, 1, None))
    for pair in product(states, repeat=2):
        rows, reviews, options = [], {}, []
        for i, (score, hit) in enumerate(pair):
            rows.append(dict(id=str(i), score=score, decisions=1, reason="fixture"))
            reviews[str(i)] = hit
            scores = outcomes if score is None else (score,)
            # A future move can turn a reviewed zero in a capped game into a hit.
            hits = {0, 1} if hit is None else {hit}
            if score is None:
                hits.add(1)
            options.append(product(scores, hits))
        stats = arena._stats(rows, reviews)
        rates = []
        for (a, x), (b, y) in product(*options):
            rates.append(
                (
                    ((a == 1) + (b == 1)) / 2,
                    (a + b) / 2,
                    (x + y) / 2,
                    ((a == 1) * x + (b == 1) * y) / 2,
                )
            )
        keys = ("win_rate", "score_rate", "proxy_game_rate", "win_and_proxy_rate")
        for key, values in zip(keys, zip(*rates), strict=True):
            report = stats["style"] if "proxy" in key else stats
            assert report[key + "_bounds"] == [min(values), max(values)]


def test_jsonl_roundtrip_and_tamper_rejection(tmp_path):
    rows = _games(max_plies=8)
    path = tmp_path / "runs" / "games.jsonl"
    arena.write_jsonl(path, rows)
    assert list(arena.read_jsonl(path)) == rows
    for changes in (
        {"moves": [*MATE, "e2e4"]},
        {"moves": ["e2e5"]},
        {"group": "other"},
        {"reason": "max_plies"},
        {"result": "*"},
        {"score": None},
        {"decisions": 3},
        {"final_fen": "incorrect"},
    ):
        with pytest.raises(ValueError):
            arena.write_jsonl(path, [rows[0], dict(rows[1], **changes)])
    assert list(arena.read_jsonl(path)) == rows
    path.write_text(json.dumps(rows[0]) + "\n{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=":2:"):
        list(arena.read_jsonl(path))


def test_schedule_validation_and_transpositions():
    players = {"control": _mate, "style": _mate}
    a = arena.Opening("nf3", "a", ("g1f3", "g8f6", "d2d4", "d7d5"))
    b = arena.Opening("d4", "b", ("d2d4", "d7d5", "g1f3", "g8f6"))
    assert a.position().key == b.position().key
    for options in (
        {"seeds": (1, 1)},
        {"openings": ()},
        {"max_plies": 0},
        {"openings": (arena.Opening("mate", "weak", MATE),)},
        {"openings": (a, b)},
    ):
        with pytest.raises(ValueError):
            list(arena.paired_games(players, **options))
    rows = _games()
    for bad in ([], rows[:-1], rows + rows, [*rows[:-1], rows[0]]):
        with pytest.raises(ValueError):
            arena.summarize(bad)


def test_transposition_check_when_merging_separate_runs():
    first = arena.Opening("initial", "start")
    second = arena.Opening("knight-loop", "other", REPEAT[:4])

    def cycle(pos):
        return REPEAT[len(pos.moves)]

    def run(opening):
        return _games(opening=opening, control=cycle, opponent=cycle, style=cycle, max_plies=8)

    with pytest.raises(ValueError, match="transposed"):
        arena.summarize(run(first) + run(second))
    together = arena.summarize(
        run(first) + run(arena.Opening(second.name, "start", second.moves))
    )
    assert together["families"] == 1
    assert together["paired"]["complete_groups"] == 2
