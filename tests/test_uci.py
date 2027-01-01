"""Exercise the adapter with local synthetic positions and real UCI pipes."""

import io
import os
import subprocess
import sys
from pathlib import Path
from queue import Queue
from threading import Thread
from unittest.mock import Mock, call

import pytest

from brilliantfish import uci
from brilliantfish.player import MATE, Decision
from brilliantfish.rules import Position

MATE_IN_ONE = "4r1k1/3Q1ppp/8/8/8/8/5PPP/6K1 b - - 0 42"


def _script(monkeypatch, *commands: str, model_path: str | None = None) -> list[str]:
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdin", io.StringIO("\r\n".join(commands)))
    monkeypatch.setattr(sys, "stdout", out)
    uci.serve(model_path=model_path)
    return out.getvalue().splitlines()


def test_gui_pipe() -> None:
    """Check flushing, stop, idle readiness and normal completion without sleeps."""
    env = dict(os.environ, PYTHONPATH=str(Path(uci.__file__).parents[1]))
    with subprocess.Popen(
        [sys.executable, "-m", "brilliantfish.uci"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        encoding="ascii",
        env=env,
    ) as proc:
        lines: Queue[str] = Queue()

        def read() -> None:
            for line in proc.stdout:
                lines.put(line.rstrip())

        def send(*commands: str) -> None:
            proc.stdin.write("\n".join(commands) + "\n")
            proc.stdin.flush()

        def receive() -> str:
            return lines.get(timeout=10)

        reader = Thread(target=read)
        reader.start()
        try:
            send("uci", "isready")
            assert receive().startswith("id name BrilliantFish")
            assert receive().startswith("id author ")
            assert receive() == "option name Style type check default false"
            assert receive() == "option name BrillianceRisk type spin default 0 min 0 max 20"
            assert receive() == "uciok"
            assert receive() == "readyok"

            send(f"position fen {MATE_IN_ONE}", "go infinite depth 1")
            info = receive()
            assert "depth 1 score mate 1" in info and info.endswith("pv e8e1")
            send("isready")
            assert receive() == "readyok"
            send("stop", "stop", "isready")
            assert receive() == "bestmove e8e1"
            assert receive() == "readyok"

            send(f"position fen {MATE_IN_ONE} moves e8e1", "go depth 1")
            assert receive().startswith("info depth 0 score mate 0 ")
            assert receive() == "bestmove 0000"
            send("ucinewgame", "go movetime 0")
            assert receive().startswith("info depth 0 ")
            assert receive().split()[1] in Position().legal
            send("quit")
            assert proc.wait(timeout=10) == 0
        finally:
            if proc.poll() is None:
                proc.kill()
            reader.join(timeout=10)


def test_cancel_and_style(monkeypatch) -> None:
    calls = []

    def choose(pos, **kwargs):
        calls.append((pos, kwargs))
        kwargs["stop"].wait(timeout=5)
        move = pos.legal[0]
        return Decision(move, 1, 1, 2 - MATE, (move,), "test")

    monkeypatch.setattr(uci, "choose", choose)
    lines = _script(
        monkeypatch,
        "go infinite",
        "position startpos moves e2e4 e7e5 g1f3",
        "setoption name STYLE value TRUE",
        "go depth 5 nodes 321 wtime 0 btime 2000 binc 20 movestogo 10",
        "stop",
        "stop",
        "setoption name Style value false",
        "go infinite",
        "ucinewgame",
        "go infinite",
        "quit",
    )
    assert [args["style"] for _, args in calls] == [False, True, False, False]
    pos, args = calls[1]
    assert pos.moves == ("e2e4", "e7e5", "g1f3")
    assert (args["depth"], args["nodes"], args["movetime_ms"]) == (5, 321, 205)
    assert args["model"] is None
    assert calls[-1][0].moves == ()
    assert len(lines) == 2
    assert "score mate -1" in lines[0]
    assert lines[1] == f"bestmove {pos.legal[0]}"


@pytest.mark.parametrize(
    "invalid",
    [
        "position startpos moves e2e4 e2e3",
        "position fen 8/8/8/8/8/8/8/8 w - - 0 1",
        "position startpos e2e4",
        "position fen 8/8/8/8/8/8/8/K6k w - - 0 1 moves a1b1",
        "position " + " " * uci._MAX_LINE + "go infinite",
    ],
    ids=["illegal", "missing-kings", "syntax", "after-draw", "too-long"],
)
def test_invalid_position_cannot_reuse_previous(monkeypatch, invalid: str) -> None:
    lines = _script(
        monkeypatch,
        f"position fen {MATE_IN_ONE}",
        invalid,
        "go nodes 1",
        "position startpos",
        "go nodes 1",
        "stop",
    )
    moves = [line.split()[1] for line in lines if line.startswith("bestmove ")]
    assert moves[0] == "0000"
    assert len(moves) == 2 and moves[1] in Position().legal


def test_gui_handles_draw_claims(monkeypatch) -> None:
    repeat = " g1f3 g8f6 f3g1 f6g8"
    lines = _script(
        monkeypatch,
        "position startpos moves" + 2 * repeat,
        "go nodes 1",
        "stop",
        "position startpos moves" + 4 * repeat,
        "go nodes 1",
        "stop",
    )
    threefold, fivefold = [line.split()[1] for line in lines if line.startswith("bestmove ")]
    assert threefold in Position().legal
    assert fivefold == "0000"


def test_limits() -> None:
    assert uci._limits([], "b", 3, 20_000) == uci._Limits(3, 20_000, None, False)
    args = "depth 999 nodes 999999999 movetime 999999999".split()
    assert uci._limits(args, "w", 1, 2) == uci._Limits(64, 1_000_000, 120_000, False)
    assert uci._limits("wtime 5 winc 99".split(), "w", 1, 2).movetime_ms == 0
    assert uci._limits("movetime 47".split(), "w", 1, 2).movetime_ms == 47
    sudden_death = "wtime 60000 movestogo 0".split()
    assert uci._limits(sudden_death, "w", 1, 2) == uci._limits(sudden_death[:2], "w", 1, 2)


@pytest.mark.parametrize("ready", [(), ("isready", "isready")])
def test_optional_model_loads_once_after_handshake(monkeypatch, ready) -> None:
    torch, student, model = Mock(), Mock(), Mock()
    torch.get_num_threads.return_value = 4
    model.predict.return_value = ({"a2a3": 1.0}, (0.0, 1.0, 0.0), {})

    def load(path: Path):
        assert sys.stdout.getvalue().endswith("uciok\n")
        return model

    student.Student.load.side_effect = load
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "brilliantfish.student", student)
    lines = _script(monkeypatch, "uci", *ready, "go nodes 1", model_path="input.safetensors")
    student.Student.load.assert_called_once_with(Path("input.safetensors"))
    assert torch.set_num_threads.call_args_list == [call(1), call(4)]
    assert lines[-1] == "bestmove a2a3"


@pytest.mark.parametrize(
    "invalid", ["go depth", "go nodes " + "9" * uci._MAX_LINE], ids=["missing", "too-long"]
)
def test_errors_leave_engine_responsive(monkeypatch, invalid: str) -> None:
    def fail(*args, **kwargs):
        raise RuntimeError("inference unavailable")

    monkeypatch.setattr(uci, "choose", fail)
    lines = _script(monkeypatch, invalid, "go nodes 2", "stop", "isready", "quit")
    assert lines[1] == "bestmove 0000"
    assert "search failed" in lines[2]
    assert lines[3].split()[1] in Position().legal
    assert lines[-1] == "readyok"


def test_gui_disconnect(monkeypatch) -> None:
    class Disconnected(io.StringIO):
        def flush(self) -> None:
            raise BrokenPipeError

    output = Disconnected()
    monkeypatch.setattr(sys, "stdin", io.StringIO("go depth 1\n"))
    monkeypatch.setattr(sys, "stdout", output)
    uci.serve()
    assert output.closed


def test_risk_limits_and_reset(monkeypatch):
    pos = "position fen r1bqk2r/pppp2pp/5n2/2bNppB1/1PB1P3/3P4/P1P3PP/R2Q1K1R b kq b3 0 10"
    go = "go depth 2 nodes 30000"
    low = _script(monkeypatch, pos, "setoption name BrillianceRisk value 2", go)
    assert "2pp over_budget" in low[-2] and "needs 3pp" in low[-2]
    assert low[-1] == "bestmove c5d4"
    high = _script(
        monkeypatch,
        pos,
        "setoption name BRILLIANCERISK value 3",
        "setoption name BrillianceRisk value 3.5",
        "setoption name BrillianceRisk value 21",
        "setoption name BrillianceRisk",
        go,
    )
    assert all("expects an integer" in msg for msg in high[:3])
    assert "3pp selected" in high[-2] and "estimated_loss 2.1778pp" in high[-2]
    assert high[-1] == "bestmove f6d5"
    assert "pv f6d5" in high[-3]
    assert int(high[-3].split(" nodes ")[1].split()[0]) <= 30000
    reset = _script(
        monkeypatch,
        pos,
        "setoption name BrillianceRisk value 3",
        "setoption name BrillianceRisk value 0",
        go,
    )
    assert len(reset) == 2 and reset[-1] == "bestmove c5d4"
    short = _script(
        monkeypatch, pos, "setoption name BrillianceRisk value 20", "go depth 2 nodes 1000"
    )
    assert "incomplete" in short[-2] and short[-1] == "bestmove c5d4"
    assert int(short[0].split(" nodes ")[1].split()[0]) <= 1000
    instant = _script(
        monkeypatch, pos, "setoption name BrillianceRisk value 3", "go movetime 0"
    )
    assert "depth 0" in instant[0] and "protected" in instant[1]
    assert instant[-1].split()[-1] in Position(pos.removeprefix("position fen ")).legal


def test_stop_during_extra_search_retains_the_original_move(monkeypatch):
    def interrupt(pos, move, risk, **kwargs):
        assert kwargs["stop"].wait(timeout=5)
        return move, dict(status="incomplete", budget_pp=risk)

    base = Decision("e2e4", 2, 512, 25, ("e2e4",), "search")
    monkeypatch.setattr(uci, "choose", Mock(return_value=base))
    monkeypatch.setattr(uci, "apply_risk", interrupt)
    commands = ("setoption name BrillianceRisk value 8", "go infinite", "stop", "stop")
    lines = _script(monkeypatch, *commands)
    assert len(lines) == 3 and "8pp incomplete" in lines[-2]
    assert lines[-1] == "bestmove e2e4"
    monkeypatch.setattr(uci, "apply_risk", Mock(side_effect=RuntimeError("private detail")))
    lines = _script(monkeypatch, commands[0], "go depth 2")
    assert lines[-1] == "bestmove e2e4"
    assert "kept original" in lines[-2] and "private" not in lines[-2]
