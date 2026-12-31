"""Exercise the real pipe protocol without requiring a bundled engine."""

import json
import os
import subprocess
import sys
import threading
from dataclasses import FrozenInstanceError

import pytest

from brilliantfish.rules import Position
from brilliantfish.teacher import EngineError, Line, Stockfish

_FIRST = "info depth 4 multipv 1 score cp 47 wdl 412 501 87 nodes 300 pv e2e4 e7e5"
_SECOND = "info depth 4 multipv 2 score cp 10 wdl 45 920 35 nodes 300 pv d2d4 d7d5"
_END = "bestmove e2e4 ponder e7e5"
_BATCH = f"{_FIRST}\n{_SECOND}\n{_END}"

_FAKE = """
import sys, time
log, mode, reply = sys.argv[1:]
with open(log, 'a', encoding='utf-8', buffering=1) as output:
    for line in sys.stdin:
        output.write(line)
        cmd = line.strip()
        if cmd == 'uci':
            if mode == 'no-uciok':
                time.sleep(30)
            print('id name Test Engine')
            print('uciok')
        elif cmd == 'isready':
            print('readyok')
        elif cmd.startswith('go '):
            if mode == 'crash':
                sys.exit(1)
            if mode == 'flood':
                while True:
                    print('info string thinking')
            if mode == 'oversized':
                print('x' * 70000)
            print(reply)
        elif cmd == 'quit':
            if mode == 'ignore-quit':
                time.sleep(30)
            break
"""


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """Use a portable Python subprocess, keeping OS pipes and termination real."""
    launch = subprocess.Popen
    children = []
    log = tmp_path / "uci.log"

    def make(reply=_BATCH, *, mode="normal", **kwargs):
        def spawn(args, **options):
            if os.name == "nt":
                assert options["creationflags"] & subprocess.CREATE_NO_WINDOW
            child = launch(
                [sys.executable, "-I", "-u", "-c", _FAKE, log, mode, reply], **options
            )
            children.append(child)
            return child

        monkeypatch.setattr(subprocess, "Popen", spawn)
        return Stockfish("fake", **kwargs)

    yield make, log
    for child in children:
        assert child.poll() is not None
        assert child.stdin.closed and child.stdout.closed


def test_line_json_and_expected_points():
    line = Line("e2e4", 47, None, (412, 501, 87), ("e2e4", "e7e5"), 4, 300)
    assert line.expected == 0.6625
    data = line.as_dict()
    assert data == json.loads(json.dumps(data))
    assert Line.from_dict({**data, "style": None}) == line
    with pytest.raises(FrozenInstanceError):
        line.nodes = 0
    for bad in ({"mate": 2}, {"wdl": [900, 101, -1]}, {"pv": ["a2a3"]}):
        with pytest.raises(ValueError):
            Line.from_dict({**data, **bad})


def test_cold_search_and_input_checks(fake):
    make, log = fake
    partial = _FIRST.replace("cp 47", "cp 56 lowerbound")
    teacher = make(f"info string score pv\n{partial}\n{_BATCH}", hash_mb=8)
    pos = Position()
    with teacher as engine:
        assert engine.name == "Test Engine"
        for moves in ([], ["e2e4", "e2e5"], ["e2e4\nquit"], ["0000"], "e2e4"):
            with pytest.raises(ValueError):
                engine.analyse(pos, depth=4, moves=moves)
        for options in ({"depth": 0}, {"depth": 246}, {"depth": 4, "multipv": 0}):
            with pytest.raises(ValueError):
                engine.analyse(pos, **options)
        assert engine.analyse(Position("7k/8/8/8/8/8/8/K7 w - - 0 1"), depth=4) == []
        lines = engine.analyse(pos, depth=4, moves=["e2e4", "d2d4", "e2e4"])
        assert [line.cp for line in lines] == [47, 10]
        assert engine.analyse(pos, depth=4, multipv=2) == lines
    teacher.close()
    with pytest.raises(EngineError, match="closed"):
        teacher.analyse(pos, depth=4)
    sent = log.read_text(encoding="utf-8").splitlines()
    assert "setoption name Threads value 1" in sent
    assert "setoption name Hash value 8" in sent
    assert "setoption name UCI_ShowWDL value true" in sent
    reset = ["setoption name MultiPV value 2", "ucinewgame", "isready", "position startpos"]
    assert sent[sent.index(reset[0]) :] == [
        *reset,
        "go depth 4 searchmoves e2e4 d2d4",
        *reset,
        "go depth 4",
        "quit",
    ]


def test_black_root_and_retained_history_without_installed_engine(fake):
    make, log = fake
    reply = "info depth 3 multipv 1 score mate 1 wdl 1000 0 0 nodes 4 pv d8h4\nbestmove d8h4"
    pos = Position().play("f2f3").play("e7e5").play("g2g4")
    with make(reply) as engine:
        (line,) = engine.analyse(pos, depth=3, moves=["d8h4"])
    assert line == Line("d8h4", None, 1, (1000, 0, 0), ("d8h4",), 3, 4)
    assert "position startpos moves f2f3 e7e5 g2g4" in log.read_text(encoding="utf-8")


def test_unexpected_output_from_previous_search(fake):
    make, _ = fake
    with make(f"{_BATCH}\n{_BATCH}") as engine:
        assert len(engine.analyse(Position(), depth=4, multipv=2)) == 2
        with pytest.raises(EngineError, match="before readyok"):
            engine.analyse(Position(), depth=4, multipv=2)


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param(f"{_FIRST}\n{_SECOND}\n{_FIRST}\n{_END}", id="stale-second-rank"),
        pytest.param(_BATCH.replace("depth 4", "depth 3", 1), id="mixed-depth"),
        pytest.param(_BATCH.replace("nodes 300", "nodes 299", 1), id="mixed-nodes"),
        pytest.param(_BATCH.replace("multipv 2", "multipv 3"), id="rank-gap"),
        pytest.param(_BATCH.replace("cp 47", "cp 47 upperbound"), id="bound"),
        pytest.param(_BATCH.replace("cp 10", "cp 10 lowerbound"), id="bound-second"),
        pytest.param(_BATCH.replace("cp 10", "cp 10 score cp 7"), id="ambiguous-score"),
        pytest.param(_BATCH.replace("cp 10", "mate 0"), id="mate-zero-on-live-board"),
        pytest.param(_BATCH.replace("wdl 45 920 35", ""), id="no-wdl"),
        pytest.param(_BATCH.replace("wdl 45", "wdl 44"), id="wrong-sum"),
        pytest.param(_BATCH.replace("d2d4 d7d5", "e2e4 e7e5"), id="duplicate-root"),
        pytest.param(_BATCH.replace("d2d4 d7d5", "a2a3 e7e5"), id="outside-subset"),
        pytest.param(_BATCH.replace("d2d4 d7d5", "d2d4 d7d3"), id="illegal-continuation"),
        pytest.param(_BATCH.replace("bestmove e2e4", "bestmove d2d4"), id="bestmove"),
    ],
)
def test_reject_untrustworthy_result(fake, reply):
    make, _ = fake
    with make(reply) as engine:
        with pytest.raises(EngineError):
            engine.analyse(Position(), depth=4, moves=["e2e4", "d2d4"])
        with pytest.raises(EngineError, match="closed"):
            engine.analyse(Position(), depth=4)


@pytest.mark.parametrize("mode", ["crash", "oversized", "flood"])
def test_search_failure_closes_process(fake, mode):
    make, _ = fake
    with make(mode=mode) as engine:
        engine.timeout = 0.2
        with pytest.raises(EngineError, match="timed out" if mode == "flood" else None):
            engine.analyse(Position(), depth=4, multipv=2)


def test_startup_timeout_and_ignored_quit(fake):
    make, _ = fake
    with pytest.raises(EngineError, match="timed out"), make(mode="no-uciok", timeout=0.2):
        pytest.fail("engine did not handshake")
    with make(mode="ignore-quit") as engine:
        assert engine.name == "Test Engine"


def test_thread_start_failure_also_reaps_engine(fake, monkeypatch):
    make, _ = fake

    def fail_start(self):
        raise RuntimeError("cannot start thread")

    monkeypatch.setattr(threading.Thread, "start", fail_start)
    with pytest.raises(EngineError, match="I/O thread"), make():
        pytest.fail("engine I/O unavailable")


def test_invalid_configuration(tmp_path):
    path = tmp_path / "missing"
    for options in ({"timeout": float("nan")}, {"timeout": 0}, {"hash_mb": True}):
        with pytest.raises(ValueError):
            Stockfish(path, **options)
    with pytest.raises(EngineError), Stockfish(path):
        pytest.fail("engine does not exist")


@pytest.mark.skipif(
    not os.getenv("BRILLIANTFISH_STOCKFISH"),
    reason="set BRILLIANTFISH_STOCKFISH to a local Stockfish 19 binary",
)
def test_stockfish_mover_pov_history_and_reset():
    with Stockfish(os.environ["BRILLIANTFISH_STOCKFISH"]) as engine:
        assert "Stockfish" in engine.name
        first = engine.analyse(Position(), depth=8)
        assert len(first) == 3
        pos = Position().play("f2f3").play("e7e5")
        (loss,) = engine.analyse(pos, depth=6, moves=["g2g4"])
        assert loss.mate == -1 and loss.cp is None and loss.expected == 0
        pos = pos.play("g2g4")
        win = engine.analyse(pos, depth=6)[0]
        assert win.move == "d8h4" and win.mate == 1 and win.expected == 1
        assert engine.analyse(pos.play("d8h4"), depth=6) == []

        # The same board permits a third repetition only with the game's history.
        pos = Position("7k/8/8/8/8/8/8/KQ6 w - - 0 1")
        for move in "a1a2 h8g8 a2a1 g8h8 a1a2 h8g8 a2a1".split():
            pos = pos.play(move)
        (draw,) = engine.analyse(pos, depth=7, moves=["g8h8"])
        (behind,) = engine.analyse(Position(pos.fen), depth=7, moves=["g8h8"])
        assert draw.cp == 0 and behind.cp < 0
        assert engine.analyse(pos.play("g8h8"), depth=7) == []
        assert engine.analyse(Position(), depth=8) == first
