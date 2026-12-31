"""Stress stays isolated, reusing both frozen selectors and changing only the matchup."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

_spec = importlib.util.spec_from_file_location(
    "stress", Path(__file__).parents[1] / "experiments" / "stress_match.py"
)
stress = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stress)


def command():
    return [
        "python",
        *"-B -s -P -u -m maia3.uci --model maia3-5m --checkpoint-path maia.pt --local-files-only --device cpu --use-uci-history --seed {seed} --elo 1500 --temperature 1.0 --top-p 1.0 --multipv 1".split(),
    ]


def test_frozen_configuration(monkeypatch):
    cmd = command()
    assert stress._opponent(cmd) == Path("maia.pt")
    assert stress.runner.RoutePlayer is stress.confirm.ConfirmPlayer
    assert stress.runner._book is stress.confirm._book
    assert stress.runner.SEEDS == tuple(range(13001, 13033))
    assert {
        "opening_match.py",
        "route_confirm.py",
        "stress_match.py",
        "conversion.py",
    } <= stress._code().keys()
    monkeypatch.setattr(stress.runner, "_inputs", lambda args: {})
    monkeypatch.setattr(stress, "digest", lambda path: "fixture")
    monkeypatch.setattr(stress.importlib.metadata, "version", lambda name: "fixture")
    cfg = stress._configuration(SimpleNamespace(command=cmd))
    assert cfg["opponent"] == "maia3-5m-1500" and cfg["elo"] == 1500
    assert cfg["command_hash"] == stress.runner._hash(cmd)
    assert (
        cfg["shared_nodes"] == 6000
        and cfg["repeat_check_nodes"] == 18000
        and cfg["max_plies"] == 200
    )


@pytest.mark.parametrize(
    "edit",
    [
        lambda cmd: None,
        lambda cmd: cmd[:3],
        lambda cmd: ["500" if v == "1500" else v for v in cmd],
        lambda cmd: cmd + ["--elo", "500"],
        lambda cmd: cmd + ["--elo=500"],
        lambda cmd: cmd + ["--model", "maia3-5m"],
        lambda cmd: cmd + ["--seed=42"],
        lambda cmd: [v for v in cmd if v != "--local-files-only"],
        lambda cmd: ["cuda" if v == "cpu" else v for v in cmd],
        lambda cmd: cmd[:-1],
    ],
)
def test_reject_overrides(edit):
    with pytest.raises(ValueError):
        stress._opponent(edit(command()))


def test_stress_writes_a_different_directory(monkeypatch):
    play, audit = Mock(), Mock()
    monkeypatch.setattr(stress.runner, "play", play)
    monkeypatch.setattr(stress.runner, "audit", audit)
    stress.main(["all", "--stockfish", "teacher", "--command", *command()])
    args = play.call_args.args[0]
    assert args.book == Path("runs/route-confirm/book.json")
    assert args.output == Path("runs/stress/match")
    assert args.workers == 4 and args.command == command()
    audit.assert_called_once_with(args)
