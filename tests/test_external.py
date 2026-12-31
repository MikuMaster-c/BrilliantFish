"""Real UCI pipes with a synthetic opponent, without external engine dependencies."""

import os
import subprocess
import sys
import threading

import pytest

from brilliantfish import arena
from brilliantfish.external import ExternalError, ExternalOpponent
from brilliantfish.rules import Position

_MATE = ("f2f3", "e7e5", "g2g4", "d8h4")
_FAKE = """
import sys, time
log, mode, flag, seed = sys.argv[1:]
assert flag == '--seed=' + seed
ready = 0
with open(log, 'a', encoding='utf-8', buffering=1) as out:
    print('seed', seed, file=out)
    if mode == 'fail-last':
        with open(log, encoding='utf-8') as history:
            mode = 'bestmove 0000' if history.read().count('seed ') == 8 else 'mate'
    for line in sys.stdin:
        out.write(line)
        cmd = line.strip()
        if cmd == 'uci':
            if mode == 'hang':
                time.sleep(30)
            if mode == 'premature':
                print('bestmove e2e4')
            print('id name Test Opponent')
            print('uciok')
        elif cmd == 'isready':
            print('readyok')
            ready += 1
            if mode == 'blocked-write' and ready == 2:
                time.sleep(30)
        elif cmd.startswith('position '):
            ply = len(cmd.partition(' moves ')[2].split())
        elif cmd.startswith('go '):
            print('info depth 1 nodes 1')
            if mode == 'mate':
                print('bestmove', ('f2f3','e7e5','g2g4','d8h4')[ply])
            elif mode == 'crash':
                sys.exit(1)
            elif mode == 'flood':
                while True:
                    print('info string working')
            elif mode == 'oversized':
                print('x' * 70000)
            else:
                print(mode)
        elif cmd == 'quit':
            if mode == 'ignore-quit':
                time.sleep(30)
            break
"""


@pytest.fixture
def fake(tmp_path, monkeypatch):
    log = tmp_path / "game log.txt"
    launch = subprocess.Popen
    children = []

    def spawn(args, **kwargs):
        if args[0] != sys.executable:
            return launch(args, **kwargs)
        assert kwargs["shell"] is False
        if os.name == "nt":
            assert kwargs["creationflags"] & subprocess.CREATE_NO_WINDOW
        assert all(p.poll() is not None for p in children)
        proc = launch(args, **kwargs)
        children.append(proc)
        return proc

    def make(mode="mate", **kwargs):
        command = [sys.executable, "-I", "-u", "-c", _FAKE, str(log), mode]
        return ExternalOpponent([*command, "--seed={seed}", "{seed}"], **kwargs)

    monkeypatch.setattr(subprocess, "Popen", spawn)
    yield make, log
    for proc in children:
        assert proc.poll() is not None
        assert proc.stdin.closed and proc.stdout.closed


def _games(opponent):
    def mate(pos):
        return _MATE[len(pos.moves)]

    return arena.paired_games(
        {"control": mate, "style": mate},
        openings=[arena.OPENINGS[0]],
        opponents={"external": opponent},
        seeds=[7, 11],
        max_plies=4,
    )


def test_paired_games_start_fresh_with_matched_seeds(fake):
    make, log = fake
    with make() as factory:
        rows = list(_games(factory))
        factory.check()
        assert factory.errors == []
    assert len(rows) == 8 and all(arena.replay(row).moves == _MATE for row in rows)
    lines = log.read_text(encoding="utf-8").splitlines()
    assert [s for s in lines if s.startswith("seed ")] == ["seed 7"] * 4 + ["seed 11"] * 4
    assert lines[:5] == ["seed 7", "uci", "isready", "ucinewgame", "isready"]
    assert lines.count("quit") == lines.count("ucinewgame") == 8
    assert lines.count("go nodes 1") == 16
    assert lines.count("position startpos moves f2f3 e7e5 g2g4") == 4


def test_custom_position_budget_and_selector_lifetime(fake):
    make, log = fake
    pos = Position("7k/8/8/8/8/8/8/KQ6 w - - 0 1").play("a1a2")
    with make("bestmove h8g8 ponder a2a1", go="go depth 3") as factory:
        old = factory(0)
        assert old(pos) == "h8g8"
        new = factory(1)
        with pytest.raises(ExternalError, match="expired"):
            old(pos)
        assert new(pos) == "h8g8"
    factory.close()
    with pytest.raises(ExternalError, match="closed"):
        factory(1)
    with pytest.raises(ExternalError, match="expired"):
        new(pos)
    lines = log.read_text(encoding="utf-8").splitlines()
    assert lines.count("position fen 7k/8/8/8/8/8/8/KQ6 w - - 0 1 moves a1a2") == 2
    assert lines.count("go depth 3") == 2


@pytest.mark.parametrize(
    "mode",
    [
        "premature",
        "bestmove",
        "bestmove e2e5",
        "bestmove 0000",
        "bestmove e2e4 garbage",
        "bestmove e2e4 ponder e7e3",
        "bestmove e2e4\nbestmove d2d4",
        "oversized",
        "crash",
    ],
)
def test_bad_reply_invalidates_run(fake, mode):
    make, _ = fake
    with pytest.raises(ExternalError), make(mode) as factory:
        factory(0)(Position())
    assert factory.errors


def test_arena_forfeit_cannot_be_accepted_as_a_win(fake):
    make, _ = fake
    with pytest.raises(ExternalError, match="illegal"), make("bestmove 0000") as factory:
        games = _games(factory)
        assert next(games)["score"] == 1  # Arena itself catches selector errors.
        with pytest.raises(ExternalError):
            factory.check()
        with pytest.raises(ExternalError):
            next(games)


def test_checked_rows_roll_back_on_last_game_failure(fake, tmp_path):
    make, log = fake
    transcript = tmp_path / "games.jsonl"

    def checked(factory):
        for row in _games(factory):
            factory.check()
            yield row

    with pytest.raises(ExternalError, match="seed 11, ply"), make("fail-last") as factory:
        arena.write_jsonl(transcript, checked(factory))
    assert log.read_text(encoding="utf-8").count("seed ") == 8
    assert not transcript.exists()


@pytest.mark.parametrize("mode", ["hang", "flood", "blocked-write"])
def test_timeout_covers_entire_exchange(fake, mode):
    make, _ = fake
    go = "go nodes 1" + (" " * 500_000 if mode == "blocked-write" else "")
    with pytest.raises(TimeoutError, match="timed out"), make(mode, go=go) as factory:
        if mode == "hang":
            factory.timeout = 0.2
        select = factory(1)
        factory.timeout = 0.2
        select(Position())
    assert factory.errors


def test_ignored_quit_and_worker_start_failure(fake, monkeypatch):
    make, _ = fake
    with make("ignore-quit") as factory:
        factory(0)

    def fail_start(self):
        raise RuntimeError("worker unavailable")

    monkeypatch.setattr(threading.Thread, "start", fail_start)
    with pytest.raises(RuntimeError, match="worker unavailable"), make() as factory:
        factory(0)


def test_invalid_configuration(tmp_path):
    for command in ([], "python", ["python"], [str(tmp_path)], [sys.executable, "\0"]):
        with pytest.raises(ValueError):
            ExternalOpponent(command)
    for value in (True, 0, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            ExternalOpponent([sys.executable], timeout=value)
    for go in ("", "go ", "quit", "go nodes 1\nquit", "go depth 2\rstop"):
        with pytest.raises(ValueError):
            ExternalOpponent([sys.executable], go=go)
    with ExternalOpponent([sys.executable]) as factory:
        for seed in (True, -1, 1.5):
            with pytest.raises(ValueError):
                factory(seed)
