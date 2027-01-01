"""Exercise the arena, move attribution and event audit without any actual engines."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from brilliantfish import arena, external, matches
from brilliantfish.fetch import digest
from brilliantfish.judge import Review
from brilliantfish.player import Decision
from brilliantfish.rules import Position

# A short, legal mating trap. The review verdicts below are synthetic.
_LINE = tuple("e2e4 e7e5 g1f3 d7d6 f1c4 c8g4 b1c3 g7g6 f3e5 g4d1 c4f7 e8e7 c3d5".split())
_ENGINE = SimpleNamespace(name="synthetic", path=Path(__file__))


def _script(pos):
    return _LINE[len(pos.moves)]


def _selector(pos, **kwargs):
    move = _script(pos)
    return Decision(move, 2, 12, 0, (move,), "script")


def _scheduled(openings, opponent=_script):
    return arena.paired_games(
        {"control": _script, "style": _script},
        openings=openings,
        opponents={"fixture": lambda seed: opponent},
        max_plies=len(_LINE),
    )


def test_play_fixed_model_and_budget_without_teacher(tmp_path, monkeypatch):
    output = tmp_path / "match.jsonl"
    weights = Path(__file__)
    calls, progress = [], []
    model = object()

    def select(pos, *, model, style, depth, nodes):
        calls.append((model, style, depth, nodes))
        move = "g1f3" if style and not pos.moves else _script(pos)
        return Decision(move, depth, nodes, 0, (move,), "switch" if style else "base")

    monkeypatch.setattr(matches, "load_player", lambda path: model if path == weights else None)
    monkeypatch.setattr(matches, "choose", select)
    monkeypatch.setattr(matches, "review", lambda *a, **kw: pytest.fail("teacher in play"))
    monkeypatch.setattr(arena, "capture_opponent", lambda seed: _script)
    report = matches.play_match(
        output,
        weights=weights,
        n_openings=1,
        max_plies=2,
        seeds=(1, 5),
        depth=3,
        nodes=125,
        progress=lambda done, total: progress.append((done, total)),
    )
    assert progress == [(i, 8) for i in range(1, 9)]
    assert calls.count((model, True, 3, 125)) == calls.count((model, False, 3, 125)) == 4
    assert report["model_sha256"] == digest(weights)
    assert report["transcript_sha256"] == digest(output)
    assert report["reasons"] == {"control": {"base": 4}, "style": {"switch": 4}}
    assert report["depths"] == {"control": {"3": 4}, "style": {"3": 4}}
    results = report["outcomes"]
    assert results["paired"]["changed_pairs"] == 2
    assert results["paired"]["opponent_changed_first"] == 0
    for variant in results["variants"].values():
        assert variant["censored"] == 4 and variant["style"] is None
    assert json.loads(output.with_suffix(".summary.json").read_bytes())["outcomes"] == results
    with pytest.raises(FileExistsError):
        matches.play_match(output, weights=None)
    assert digest(output) == report["transcript_sha256"]


def test_audit_cache_uses_history_and_attributes_only_after_opening(tmp_path, monkeypatch):
    path = tmp_path / "paired.jsonl"
    # Same diagram and move after transposition. The third opening already
    # contains the offer, so neither player's variant earns anything for it.
    transposed = _LINE[:2] + ("f1c4", "d7d6", "g1f3") + _LINE[5:7]
    openings = (
        arena.Opening("original", "trap", _LINE[:7]),
        arena.Opening("transposed", "trap", transposed),
        arena.Opening("past-offer", "trap", _LINE[:9]),
    )
    arena.write_jsonl(path, _scheduled(openings))
    rows = {row["id"]: row for row in arena.read_jsonl(path)}
    calls, progress = [], []

    def fake_review(engine, pos, move, *, depth, evidence):
        assert engine is _ENGINE and depth == 7
        assert move == "f3e5" and pos.turn == "w"
        assert [o.square for o in evidence if o.credible] == ["d1"]
        calls.append((pos.fen, pos.moves))
        verdict = "sound_offer" if pos.moves == _LINE[:8] else "defence_disagrees"
        return Review(move, verdict, (), evidence)

    monkeypatch.setattr(matches, "review", fake_review)
    monkeypatch.setattr(matches, "choose", lambda *a, **kw: pytest.fail("reselecting moves"))
    report = matches.inspect_match(
        path, _ENGINE, depth=7, progress=lambda done, total: progress.append((done, total))
    )
    assert progress == [(i, 12) for i in range(1, 13)]
    assert report["roots_checked"] == len(calls) == 2
    assert calls[0][0] == calls[1][0] and calls[0][1] != calls[1][1]
    assert report["engine_sha256"] == digest(_ENGINE.path)
    assert report["transcript_sha256"] == digest(path)
    assert report["decisions"] == 32
    assert report["raw"] == {"control": 1, "style": 1}
    assert json.loads(path.with_suffix(".d7.audit.json").read_bytes()) == report
    events = json.loads(path.with_suffix(".d7.events.json").read_bytes())
    assert {item["id"] for item in events} == set(rows)
    for item in events:
        row = rows[item["id"]]
        if row["color"] == "b" or row["opening"] == "past-offer":
            assert item["events"] == [] and item["distinct"] == 0
        else:
            (event,) = item["events"]
            assert event["ids"] == ["d1"] and event["ply"] == 8
            assert event["fen"] == calls[0][0]
            assert event["counted"] == (row["opening"] == "original")
    for stats in report["outcomes"]["variants"].values():
        assert stats["wins"] == stats["losses"] == 3
        assert stats["by_color"]["b"]["style"]["verified_count"] == 0
        assert stats["style"]["win_and_proxy_rate"] == 1 / 6
        assert stats["style"]["proxy_per_1000_decisions"] == 1000 / 16


def _events(monkeypatch, moves, squares, rejected=()):
    """Isolate temporal attribution from the material and soundness screens."""

    def synthetic_offers(pos, move):
        return tuple(
            SimpleNamespace(credible=True, square=sq) for sq in squares.get(len(pos.moves), ())
        )

    def synthetic_review(engine, pos, move, **kwargs):
        verdict = "bad_position" if len(pos.moves) in rejected else "sound_offer"
        return Review(move, verdict, (), ())

    monkeypatch.setattr(matches, "offers", synthetic_offers)
    monkeypatch.setattr(matches, "review", synthetic_review)
    row = dict(id="test", variant="style", color="w", opening_plies=0, moves=moves.split())
    return matches._review_row(_ENGINE, row, 6, {})


def test_deduplicate_piece_across_moves_and_multiple_acceptances(monkeypatch):
    report = _events(
        monkeypatch,
        "g1f3 g8f6 f3g5 f6g8 g5h3 g8f6 h3f4 f6g8 f4d5 g8f6 d5e3 f6g8 e3d5",
        {0: ["f3"], 4: ["h3"], 6: ["f4"], 10: ["e3", "e3"], 12: ["b1", "d1"]},
        rejected=(6,),
    )
    # Four plies is still the same event. Rejections must not reset the window.
    assert report["verified"] == 4 and report["distinct"] == 3
    assert [e["counted"] for e in report["events"]] == [True, False, False, True, True]
    assert [e["ids"] for e in report["events"]] == [["g1"]] * 4 + [["b1", "d1"]]


def test_same_root_is_not_new_after_window_with_a_different_piece(monkeypatch):
    report = _events(
        monkeypatch,
        "g1f3 g8f6 b1c3 b8c6 f3g1 f6g8 c3b1 c6b8 b1c3",
        {0: ["f3"], 8: ["c3"]},
    )
    assert report["verified"] == 2 and report["distinct"] == 1
    assert [e["ids"] for e in report["events"]] == [["g1"], ["b1"]]


def test_summary_counts_distinct_events_without_filtering_losses(tmp_path, monkeypatch):
    def offered(pos, move):
        if len(pos.moves) in (1, 3):
            return (SimpleNamespace(credible=True, square="b8"),)
        return ()

    def accept(engine, pos, move, **kwargs):
        return Review(move, "sound_offer", (), ())

    path = tmp_path / "all.jsonl"
    arena.write_jsonl(path, _scheduled(arena.OPENINGS[:1]))
    monkeypatch.setattr(matches, "offers", offered)
    monkeypatch.setattr(matches, "review", accept)
    report = matches.inspect_match(path, _ENGINE)
    assert report["raw"] == {"control": 2, "style": 2}
    for arm in report["outcomes"]["variants"].values():
        counts = arm["style"]
        assert counts["verified_count"] == counts["lost_games_with_proxy"] == 1
        assert counts["proxy_game_rate"] == 0.5
        assert counts["win_and_proxy_rate"] == 0
        assert counts["proxy_per_1000_decisions"] == 1000 / 13


@pytest.mark.parametrize(
    ("fen", "move", "pieces", "after"),
    [
        (
            "4k3/8/8/8/8/8/8/4K2R w K - 0 1",
            "e1g1",
            {"e1": "e1", "h1": "h1"},
            {"g1": "e1", "f1": "h1"},
        ),
        (
            "r3k3/8/8/8/8/8/8/4K3 b q - 0 1",
            "e8c8",
            {"e8": "e8", "a8": "a8"},
            {"c8": "e8", "d8": "a8"},
        ),
        ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2", "e5d6", {"e5": "e2", "d5": "d7"}, {"d6": "e2"}),
        ("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 2", "a7b8n", {"a7": "a2", "b8": "a8"}, {"b8": "a2n"}),
    ],
)
def test_follow_piece_identity(fen, move, pieces, after):
    matches._advance(pieces, Position(fen), move)
    assert pieces == after


@pytest.mark.parametrize("failure", ["0000", TimeoutError, RuntimeError])
def test_opponent_forfeit_never_credited_in_play_or_audit(tmp_path, monkeypatch, failure):
    def broken(pos):
        if failure == "0000":
            return failure
        raise failure("fixture")

    path = tmp_path / "games.jsonl"
    monkeypatch.setattr(matches, "choose", _selector)
    monkeypatch.setattr(arena, "random_opponent", lambda seed: broken)
    with pytest.raises(RuntimeError):
        matches.play_match(path, weights=None, n_openings=1, opponent="random")
    assert not path.exists() and not path.with_suffix(".summary.json").exists()
    arena.write_jsonl(path, _scheduled(arena.OPENINGS[:1], opponent=broken))
    with pytest.raises(RuntimeError):
        matches.inspect_match(path, _ENGINE)
    assert not path.with_suffix(".d12.audit.json").exists()


def test_player_timeout_is_still_a_loss(tmp_path, monkeypatch):
    def slow_style(pos, **options):
        if options["style"]:
            raise TimeoutError()
        return _selector(pos)

    monkeypatch.setattr(matches, "choose", slow_style)
    monkeypatch.setattr(arena, "random_opponent", lambda seed: _script)
    path = tmp_path / "timeouts.jsonl"
    report = matches.play_match(path, weights=None, n_openings=1, opponent="random")
    stats = report["outcomes"]["variants"]
    assert stats["control"]["wins"] == 1 and stats["control"]["losses"] == 1
    assert stats["style"]["forfeit_losses"] == stats["style"]["losses"] == 2
    assert report["outcomes"]["paired"]["score_rate_delta"] == -0.5


def test_late_external_failure_discards_transcript(tmp_path, monkeypatch):
    class LateFailure:
        def __init__(self, command):
            assert command == ["engine"]

        def __enter__(self):
            return self

        def __call__(self, seed):
            return _script

        def check(self):
            pass

        def __exit__(self, *args):
            raise external.ExternalError("failed cleanup")

    monkeypatch.setattr(external, "ExternalOpponent", LateFailure)
    monkeypatch.setattr(matches, "choose", _selector)
    path = tmp_path / "late.jsonl"
    with pytest.raises(external.ExternalError, match="failed cleanup"):
        matches.play_match(
            path, weights=None, opponent="mock", command=["engine"], n_openings=1
        )
    assert not path.exists() and not path.with_suffix(".summary.json").exists()


def test_bad_audit_or_input_does_not_publish_results(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise TimeoutError("interrupted")

    path = tmp_path / "fixture.jsonl"
    arena.write_jsonl(path, _scheduled(arena.OPENINGS[:1]))
    monkeypatch.setattr(matches, "review", fail)
    with pytest.raises(TimeoutError):
        matches.inspect_match(path, _ENGINE)
    with pytest.raises(ValueError):
        matches.inspect_match(path, _ENGINE, depth=1)
    with path.open("a", encoding="utf-8") as stream:
        stream.write("{}\n")
    # Reject a bad final row before any teacher call on earlier rows.
    with pytest.raises(ValueError):
        matches.inspect_match(path, _ENGINE)
    assert list(tmp_path.iterdir()) == [path]


def test_weight_digest_belongs_to_loaded_snapshot(tmp_path, monkeypatch):
    path = tmp_path / "test.jsonl"
    weights = tmp_path / "fixture.safetensors"
    weights.write_bytes(b"snapshot A")

    def replace(path):
        path.write_bytes(b"snapshot B")

    monkeypatch.setattr(matches, "load_player", replace)
    with pytest.raises(ValueError, match="weights changed"):
        matches.play_match(path, weights=weights, n_openings=1, max_plies=1)
    assert not path.exists()
    monkeypatch.setattr(matches, "load_player", lambda path: None)
    monkeypatch.setattr(matches, "choose", _selector)
    original = digest(weights)
    report = matches.play_match(
        path,
        weights=weights,
        n_openings=1,
        max_plies=1,
        progress=lambda done, total: weights.write_bytes(b"snapshot C"),
    )
    assert report["model_sha256"] == original != digest(weights)


def test_transcript_changed_while_reviewing(tmp_path):
    path = tmp_path / "fixture.jsonl"
    arena.write_jsonl(path, _scheduled([arena.Opening("fixed", "trap", _LINE[:9])]))

    def replace(done, total):
        if done == total:
            path.write_bytes(b"different transcript")

    with pytest.raises(ValueError, match="transcript changed"):
        matches.inspect_match(path, _ENGINE, progress=replace)
    assert list(tmp_path.iterdir()) == [path]


def test_output_guards(tmp_path):
    path = tmp_path / "fixture.txt"
    with pytest.raises(ValueError):
        matches.play_match(path, weights=None, max_plies=1, n_openings=1)
    with pytest.raises(ValueError):
        matches.inspect_match(path, _ENGINE)
    for opts in (
        {"depth": 0},
        {"nodes": 0},
        {"n_openings": 11},
        {"opponent": "missing"},
        {"command": ["engine"]},
    ):
        with pytest.raises(ValueError):
            matches.play_match(tmp_path / "match.jsonl", weights=None, **opts)


def test_risk_match_pairs_identical_base_policies(tmp_path, monkeypatch):
    calls = []

    def select(pos, **kwargs):
        calls.append(kwargs["style"])
        return _selector(pos)

    monkeypatch.setattr(matches, "choose", select)
    monkeypatch.setattr(arena, "capture_opponent", lambda seed: _script)
    report = matches.play_match(
        tmp_path / "match.jsonl", weights=None, n_openings=1, max_plies=2, brilliance_risk=4
    )
    assert calls == [False] * 4
    assert report["reasons"] == {"control": {"script": 2}, "style": {"script": 2}}
    assert report["risk"] == {"budget_pp": 4, "extra_nodes": 0, "status": {"protected": 2}}
    with pytest.raises(ValueError, match="brilliance risk"):
        matches.play_match(tmp_path / "bad.jsonl", weights=None, brilliance_risk=21)
    assert not (tmp_path / "bad.jsonl").exists()
