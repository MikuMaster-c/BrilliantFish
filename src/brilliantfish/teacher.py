"""Cold, fixed-depth analysis from a separate Stockfish 19 UCI process."""

from __future__ import annotations

import os
import re
import subprocess
import threading
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from queue import SimpleQueue
from typing import Self

from .rules import Position

_MAX_LINE_BYTES = 64 * 1024


class EngineError(RuntimeError):
    """The engine failed to produce a trustworthy result."""


@dataclass(frozen=True, slots=True)
class Line:
    """One principal variation. All scores are for the root side to move."""

    move: str
    cp: int | None
    mate: int | None
    wdl: tuple[int, int, int]
    pv: tuple[str, ...]
    depth: int
    nodes: int

    def __post_init__(self) -> None:
        score = self.cp if self.cp is not None else self.mate
        if type(score) is not int or (self.cp is not None and self.mate is not None):
            raise ValueError("expected exactly one integer cp or mate score")
        if self.mate == 0:
            raise ValueError("mate zero on a nonterminal position")
        if (
            not isinstance(self.wdl, tuple)
            or len(self.wdl) != 3
            or any(type(n) is not int or n < 0 for n in self.wdl)
            or sum(self.wdl) != 1000
        ):
            raise ValueError("expected three nonnegative WDL counts totalling 1000")
        if (
            not isinstance(self.pv, tuple)
            or not self.pv
            or self.pv[0] != self.move
            or any(
                type(m) is not str or not re.fullmatch("[a-h][1-8][a-h][1-8][nbrq]?", m)
                for m in self.pv
            )
        ):
            raise ValueError("invalid principal variation")
        if any(type(n) is not int or n < 1 for n in (self.depth, self.nodes)):
            raise ValueError("expected positive search depth and nodes")

    @property
    def expected(self) -> float:
        """Expected points per game from Stockfish's per-mille WDL."""
        wins, draws, _ = self.wdl
        return (wins + 0.5 * draws) / 1000

    def as_dict(self) -> dict:
        return {
            "move": self.move,
            "cp": self.cp,
            "mate": self.mate,
            "wdl": list(self.wdl),
            "pv": list(self.pv),
            "depth": self.depth,
            "nodes": self.nodes,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Self:
        return cls(
            d["move"],
            d["cp"],
            d["mate"],
            tuple(d["wdl"]),
            tuple(d["pv"]),
            d["depth"],
            d["nodes"],
        )


def _send(proc: subprocess.Popen[bytes], *commands: str) -> None:
    assert proc.stdin is not None
    proc.stdin.write(("\n".join(commands) + "\n").encode("ascii"))
    proc.stdin.flush()


type _Request = tuple[Callable[[subprocess.Popen[bytes]], object], Future]


def _close_pipes(proc: subprocess.Popen[bytes]) -> None:
    for pipe in (proc.stdin, proc.stdout):
        if pipe is not None:
            with suppress(OSError):
                pipe.close()


def _serve(proc: subprocess.Popen[bytes], jobs: SimpleQueue[_Request | None]) -> None:
    """Own both pipes on one thread so even a stalled write can time out."""
    try:
        while (job := jobs.get()) is not None:
            action, result = job
            try:
                result.set_result(action(proc))
            except BaseException as exc:
                result.set_exception(exc)
        if proc.poll() is None:
            with suppress(OSError):
                _send(proc, "quit")
    finally:
        _close_pipes(proc)


def _responses(proc: subprocess.Popen[bytes]) -> Iterator[list[str]]:
    """Read incrementally, including diagnostics on the merged stderr pipe."""
    assert proc.stdout is not None
    while True:
        raw = proc.stdout.readline(_MAX_LINE_BYTES + 1)
        if not raw:
            raise EngineError("engine exited before completing its response")
        if len(raw) > _MAX_LINE_BYTES or not raw.endswith(b"\n"):
            raise EngineError("oversized or truncated UCI response")
        message = raw.decode("utf-8", "replace").strip()
        if message.lower().startswith(
            ("critical error", "unknown command", "no such option", "info string error")
        ):
            raise EngineError(message[:240])
        if message:
            yield message.split()


def _ready(proc: subprocess.Popen[bytes], *commands: str) -> None:
    _send(proc, *commands, "isready")
    for words in _responses(proc):
        if words == ["readyok"]:
            return
        if words[0] == "bestmove" or (words[0] == "info" and words[1:2] != ["string"]):
            raise EngineError("unexpected search output before readyok")


def _start(proc: subprocess.Popen[bytes], hash_mb: int) -> str:
    _send(proc, "uci")
    name = ""
    for words in _responses(proc):
        if words[:2] == ["id", "name"]:
            name = " ".join(words[2:])
        if words == ["uciok"]:
            break
    if not name:
        raise EngineError("missing UCI engine name")
    _ready(
        proc,
        "setoption name Threads value 1",
        f"setoption name Hash value {hash_mb}",
        "setoption name Ponder value false",
        "setoption name Skill Level value 20",
        "setoption name UCI_LimitStrength value false",
        "setoption name UCI_ShowWDL value true",
    )
    return name


def _parse(words: list[str], position: Position) -> Line:
    if "upperbound" in words or "lowerbound" in words:
        raise EngineError("bounded UCI score")
    required = ("depth", "multipv", "score", "wdl", "nodes", "pv")
    if any(words.count(field) != 1 for field in required):
        raise EngineError("missing or duplicate field in UCI variation")
    try:
        i = words.index("score")
        kind, score = words[i + 1], int(words[i + 2])
        j = words.index("wdl") + 1
        pv = tuple(words[words.index("pv") + 1 :])
        line = Line(
            pv[0],
            score if kind == "cp" else None,
            score if kind == "mate" else None,
            (int(words[j]), int(words[j + 1]), int(words[j + 2])),
            pv,
            int(words[words.index("depth") + 1]),
            int(words[words.index("nodes") + 1]),
        )
        for move in line.pv:
            position = position.play(move)
        return line
    except (IndexError, ValueError) as exc:
        raise EngineError("invalid score, WDL or principal variation") from exc


def _search(
    proc: subprocess.Popen[bytes],
    position: Position,
    depth: int,
    multipv: int,
    requested: tuple[str, ...] | None,
) -> list[Line]:
    allowed = position.legal if requested is None else requested
    count = min(multipv, len(allowed))
    _ready(proc, f"setoption name MultiPV value {count}", "ucinewgame")
    go = f"go depth {depth}"
    if requested is not None:
        go += " searchmoves " + " ".join(allowed)
    _send(proc, position.position_command(), go)

    # A new rank 1 replaces the entire batch. Never fill missing ranks from an
    # earlier iteration, even when both reported the requested depth.
    batch: list[list[str]] = []
    for words in _responses(proc):
        if words[0] == "bestmove":
            if len(words) < 2 or len(batch) != count:
                raise EngineError("incomplete final MultiPV batch")
            lines = [_parse(row, position) for row in batch]
            roots = {line.move for line in lines}
            if len(roots) != count or not roots.issubset(allowed):
                raise EngineError("duplicate or unexpected root move")
            if words[1] != lines[0].move:
                raise EngineError("bestmove disagrees with the first variation")
            if any(line.depth != depth or line.nodes != lines[0].nodes for line in lines):
                raise EngineError("inconsistent final depth or node count")
            return lines
        if words[0] != "info" or words[1:2] == ["string"]:
            continue
        if not {"score", "multipv", "pv"}.intersection(words):
            continue
        try:
            rank = int(words[words.index("multipv") + 1])
        except (IndexError, ValueError) as exc:
            raise EngineError("missing or invalid MultiPV rank") from exc
        if rank == 1:
            batch.clear()
        if rank != len(batch) + 1 or rank > count:
            raise EngineError("out-of-order MultiPV rank")
        batch.append(words)
    raise EngineError("missing bestmove")


class Stockfish:
    """Single-process teacher. Enter a fresh context after any engine error."""

    def __init__(self, path: str | Path, *, timeout: float = 30.0, hash_mb: int = 16) -> None:
        if type(timeout) not in (int, float) or not 0 < timeout <= threading.TIMEOUT_MAX:
            raise ValueError("timeout must be a positive finite number of seconds")
        if type(hash_mb) is not int or not 1 <= hash_mb <= 33554432:
            raise ValueError("invalid Stockfish hash size in MiB")
        self.path = Path(path).expanduser()
        self.timeout = float(timeout)
        self.hash_mb = hash_mb
        self.name = ""
        self._lock = threading.RLock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._worker: threading.Thread
        self._jobs: SimpleQueue[_Request | None]

    def __enter__(self) -> Self:
        with self._lock:
            if self._proc is not None:
                raise EngineError("engine already open")
            self.name = ""
            try:
                self._proc = subprocess.Popen(
                    [self.path.absolute() if self.path.is_file() else self.path],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
            except (OSError, ValueError) as exc:
                raise EngineError(f"cannot launch engine: {exc}") from exc
            self._jobs = SimpleQueue()
            self._worker = threading.Thread(
                target=_serve, args=(self._proc, self._jobs), name="uci", daemon=True
            )
            try:
                self._worker.start()
            except RuntimeError as exc:
                proc, self._proc = self._proc, None
                _close_pipes(proc)
                proc.kill()
                proc.wait(timeout=2)
                raise EngineError("could not start engine I/O thread") from exc
            self.name = self._run(lambda proc: _start(proc, self.hash_mb))
            return self

    def _run[T](self, action: Callable[[subprocess.Popen[bytes]], T]) -> T:
        # Time the whole exchange, including writes and engines that keep
        # emitting progress while never delivering a final answer.
        result = Future[T]()
        self._jobs.put((action, result))
        try:
            return result.result(self.timeout)
        except BaseException as exc:
            self._shutdown(graceful=False)
            if isinstance(exc, TimeoutError):
                raise EngineError(f"engine timed out after {self.timeout:g}s") from exc
            if isinstance(exc, OSError):
                raise EngineError(f"engine I/O failed: {exc}") from exc
            raise

    def analyse(
        self,
        position: Position,
        *,
        depth: int,
        multipv: int = 3,
        moves: Sequence[str] | None = None,
    ) -> list[Line]:
        """Reset search state and return an exact batch, or [] for a finished game."""
        with self._lock:
            if self._proc is None:
                raise EngineError("engine is closed")
            if type(depth) is not int or not 1 <= depth <= 245:
                raise ValueError("Stockfish 19 depth must be in 1..245")
            if type(multipv) is not int or multipv < 1:
                raise ValueError("multipv must be a positive integer")
            requested = None
            if moves is not None:
                if not isinstance(moves, Sequence):
                    raise ValueError("expected a nonempty sequence of searchmoves")
                values = tuple(moves)
                if not values or any(
                    type(m) is not str or m not in position.legal for m in values
                ):
                    raise ValueError("illegal searchmove")
                requested = tuple(dict.fromkeys(values))
            if position.outcome() is not None:
                return []
            return self._run(lambda proc: _search(proc, position, depth, multipv, requested))

    def _shutdown(self, *, graceful: bool) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        self._jobs.put(None)
        if graceful:
            with suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=0.5)
        try:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise EngineError("could not terminate engine") from exc
        finally:
            # A launcher may have passed its pipe handles to another process.
            # The caller should never wait indefinitely on such a handle.
            self._worker.join(timeout=0.5)

    def close(self) -> None:
        """Quit the engine, forcibly ending a process that ignores quit."""
        with self._lock:
            self._shutdown(graceful=True)

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
