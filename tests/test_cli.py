"""Exercise package entry points without launching online or training jobs."""

import io
import json
import sys
from pathlib import Path

from brilliantfish import cli
from brilliantfish.rules import Position


def test_one_move(capsys):
    assert cli.main(["choose", "--moves", "e2e4", "--nodes", "50"]) == 0
    data = json.loads(capsys.readouterr().out)
    pos = Position().play("e2e4")
    assert data["fen"] == pos.fen and data["move"] in pos.legal
    assert data["san"] == pos.san(data["move"])


def test_missing_teacher(monkeypatch, capsys):
    monkeypatch.delenv("BRILLIANTFISH_STOCKFISH", raising=False)
    assert cli.main(["audit", "--move", "e2e4"]) == 1
    assert "BRILLIANTFISH_STOCKFISH" in capsys.readouterr().err


def test_invalid_position(capsys):
    assert cli.main(["choose", "--moves", "e2e5"]) == 1
    assert not capsys.readouterr().out


def test_engine_cli_does_not_mix_json_into_uci(monkeypatch, capsys):
    monkeypatch.setattr(
        sys, "stdin", io.StringIO("uci\nisready\nposition startpos\ngo nodes 50\n")
    )
    assert cli.main(["uci", "--style"]) == 0
    text = capsys.readouterr().out
    assert "default true" in text
    assert "uciok" in text and "readyok" in text and "{" not in text
    assert text.strip().split()[-1] in Position().legal


def test_gui_model_precedence(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", [str(tmp_path / "brilliantfish-uci.exe")])
    monkeypatch.delenv("BRILLIANTFISH_MODEL", raising=False)
    monkeypatch.setattr(cli, "main", lambda args: args)
    assert cli.gui() == ["uci"]
    path = tmp_path / "brilliantfish.safetensors"
    path.touch()
    assert Path(cli.gui()[2]) == path
    monkeypatch.setenv("BRILLIANTFISH_MODEL", "alternative.safetensors")
    assert cli.gui() == ["uci", "--model", "alternative.safetensors"]


def test_arena_to_pgn(tmp_path, capsys):
    path = tmp_path / "test.jsonl"
    pgn = tmp_path / "replay.pgn"
    assert (
        cli.main(["match", str(path), "--openings", "1", "--max-plies", "2", "--nodes", "20"])
        == 0
    )
    assert json.loads(capsys.readouterr().out)["outcomes"]["games"] == 4
    assert cli.main(["pgn", str(path), str(pgn)]) == 0
    assert pgn.is_file() and json.loads(capsys.readouterr().out)["games"] == 4


def test_play_cli(monkeypatch):
    from brilliantfish import practice

    calls = []
    monkeypatch.setattr(practice, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    assert (
        cli.main(
            ["play", "--model", "net", "--ranker", "rank", "--port", "8542", "--no-browser"]
        )
        == 0
    )
    assert calls == [((Path("net"), Path("rank")), {"port": 8542, "open_browser": False})]


def test_play_launcher_uses_only_matching_local_defaults(monkeypatch, tmp_path):
    argv = [str(tmp_path / "brilliantfish-play.exe")]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.delenv("BRILLIANTFISH_MODEL", raising=False)
    monkeypatch.setattr(cli, "main", lambda args: args)
    net, ranker = (
        tmp_path / "brilliantfish.safetensors",
        tmp_path / "brilliantfish-ranker.json",
    )
    ranker.touch()
    assert cli.play() == ["play"]
    net.touch()
    assert cli.play() == ["play", "--model", str(net), "--ranker", str(ranker)]
    monkeypatch.setenv("BRILLIANTFISH_MODEL", "user-model")
    assert cli.play() == ["play", "--model", "user-model"]
    argv.extend(["--model=another", "--no-browser"])
    assert cli.play() == ["play", "--model=another", "--no-browser"]
