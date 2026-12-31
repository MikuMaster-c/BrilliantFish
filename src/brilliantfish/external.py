"""Run a trusted local UCI executable as a fresh opponent for each arena game."""

from __future__ import annotations

import os
import signal
import subprocess
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from contextlib import suppress
from pathlib import Path
from queue import SimpleQueue
from typing import Self

from .rules import Position
from .teacher import _close_pipes, _ready, _responses, _send, _serve

_NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


class ExternalError(RuntimeError):
    """Discard this experiment because its opponent failed."""


def _start(proc: subprocess.Popen[bytes]) -> None:
    _send(proc, "uci")
    for words in _responses(proc):
        if words == ["uciok"]:
            break
        if words[0] in ("bestmove", "readyok", "uciok"):
            raise ExternalError("unexpected output before uciok")
    _ready(proc)
    _ready(proc, "ucinewgame")


def _search(proc: subprocess.Popen[bytes], pos: Position, go: str) -> str:
    _send(proc, pos.position_command(), go)
    for words in _responses(proc):
        if words[0] in ("readyok", "uciok"):
            raise ExternalError("unexpected handshake during search")
        if words[0] != "bestmove":
            continue
        if len(words) not in (2, 4) or words[1] not in pos.legal:
            raise ExternalError("missing or illegal UCI bestmove")
        if len(words) == 4 and (
            words[2] != "ponder" or words[3] not in pos.play(words[1]).legal
        ):
            raise ExternalError("invalid bestmove ponder continuation")
        # Reject extra bestmoves even if the next position happens to allow one.
        _ready(proc)
        return words[1]
    raise ExternalError("missing bestmove")


def _reap(proc: subprocess.Popen[bytes], *, force: bool = False) -> None:
    if not force:
        with suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=0.5)
            return
    if proc.poll() is not None:
        return
    # A Windows virtualenv launcher can own the real engine as a child process.
    if os.name == "nt":
        taskkill = Path(os.environ["SystemRoot"]) / "System32" / "taskkill.exe"
        with suppress(OSError, subprocess.TimeoutExpired):
            subprocess.run(
                [str(taskkill), "/PID", str(proc.pid), "/T", "/F"],
                creationflags=_NO_WINDOW,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2,
                shell=False,
            )
    else:
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
    if proc.poll() is None:
        proc.kill()
    proc.wait(timeout=2)


class ExternalOpponent:
    """Sequential arena factory. Use only with trusted executable paths and arguments.

    Each factory call replaces `{seed}` in arguments and retires the prior selector.
    Reproducibility depends on the engine honoring its seed and search budget.
    Call check() before accepting each arena row. The arena catches selector errors
    as forfeits, so any such error also invalidates the entire context on exit.
    """

    def __init__(
        self, command: Sequence[str], *, timeout: float = 30.0, go: str = "go nodes 1"
    ) -> None:
        if (
            not isinstance(command, Sequence)
            or isinstance(command, str)
            or not command
            or any(not isinstance(s, str) or "\0" in s for s in command)
        ):
            raise ValueError("expected an executable and separate string arguments")
        exe = Path(command[0])
        if (
            not exe.is_absolute()
            or "{seed}" in command[0]
            or (os.name == "nt" and not exe.drive.endswith(":"))
            or (os.name == "nt" and exe.suffix.lower() in (".bat", ".cmd"))
            or not exe.is_file()
        ):
            raise ValueError("expected an absolute path to a local executable")
        if type(timeout) not in (int, float) or not 0 < timeout <= threading.TIMEOUT_MAX:
            raise ValueError("expected a positive finite timeout")
        if (
            not isinstance(go, str)
            or not go.isascii()
            or not go.isprintable()
            or not go.startswith("go ")
            or len(go.split()) < 2
        ):
            raise ValueError("expected a single UCI go command")
        self._command = tuple(command)
        self.timeout = float(timeout)
        self._go = go
        self.errors: list[str] = []
        self._active = False
        self._proc: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> Self:
        if self._active:
            raise ExternalError("opponent already open")
        self._active = True
        self.errors.clear()
        return self

    def check(self) -> None:
        """Raise if any game in this context had an opponent failure."""
        if self.errors:
            raise ExternalError(self.errors[0])

    def __call__(self, seed: int) -> Callable[[Position], str]:
        if not self._active:
            raise ExternalError("opponent is closed")
        if type(seed) is not int or seed < 0:
            raise ValueError("expected a nonnegative integer seed")
        self._finish()
        self.check()
        self._jobs = SimpleQueue()
        self._proc = proc = subprocess.Popen(
            [arg.replace("{seed}", str(seed)) for arg in self._command],
            shell=False,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=_NO_WINDOW,
            start_new_session=os.name != "nt",
        )
        try:
            self._worker = threading.Thread(
                target=_serve, args=(proc, self._jobs), name="external-uci", daemon=True
            )
            self._worker.start()
        except BaseException:
            self._proc = None
            _close_pipes(proc)
            _reap(proc)
            raise
        self._exchange(f"seed {seed}, startup", _start)

        def select(pos: Position) -> str:
            if self._proc is not proc:
                raise ExternalError("expired game selector")
            return self._exchange(
                f"seed {seed}, ply {len(pos.moves) + 1}", lambda p: _search(p, pos, self._go)
            )

        return select

    def _exchange[T](self, stage: str, action: Callable[[subprocess.Popen[bytes]], T]) -> T:
        # One deadline covers writes, progress messages and the complete reply.
        result = Future[T]()
        self._jobs.put((action, result))
        try:
            return result.result(self.timeout)
        except BaseException as exc:
            timed_out = isinstance(exc, TimeoutError)
            reason = f"timed out after {self.timeout:g}s" if timed_out else str(exc)
            message = f"external UCI opponent failed ({stage}): {reason}"
            self.errors.append(message)
            self._finish(force=timed_out)
            if timed_out:
                raise TimeoutError(message) from exc
            if isinstance(exc, Exception):
                raise ExternalError(message) from exc
            raise

    def _finish(self, *, force: bool = False) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        self._jobs.put(None)
        try:
            _reap(proc, force=force)
        finally:
            self._worker.join(timeout=0.5)
            if self._worker.is_alive():
                self.errors.append("external UCI engine did not release its pipes")

    def close(self) -> None:
        self._active = False
        self._finish()

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
        if exc_type is None:
            self.check()
