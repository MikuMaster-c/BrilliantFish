"""A bounded, single-search UCI engine for local standard-chess GUIs."""

from __future__ import annotations

import errno
import sys
import threading
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from .certified import ProofPlayer
from .player import MATE, MATE_THRESHOLD, Predictor, choose
from .risk import MAX_RISK, apply_risk, validate_risk
from .rules import Position

_MAX_LINE = 32_768
_MAX_DEPTH = 64
_MAX_NODES = 1_000_000
_MAX_TIME_MS = 120_000
_GO_FIELDS = {"depth", "nodes", "movetime", "movestogo", "wtime", "btime", "winc", "binc"}


def _position(args: list[str]) -> Position:
    if args[:1] == ["startpos"]:
        pos, rest = Position(), args[1:]
    elif args[:1] == ["fen"] and len(args) >= 7:
        pos, rest = Position(" ".join(args[1:7])), args[7:]
    else:
        raise ValueError("expected startpos or fen")
    if rest and rest[0] != "moves":
        raise ValueError("expected moves")
    for move in rest[1:]:
        if pos.outcome(claim=False):
            raise ValueError("move after automatic game end")
        pos = pos.play(move)
    return pos


@dataclass(frozen=True)
class _Limits:
    depth: int
    nodes: int
    movetime_ms: int | None
    infinite: bool


def _limits(args: list[str], turn: str, depth: int, nodes: int) -> _Limits:
    values = {}
    infinite = False
    tokens = iter(args)
    for name in tokens:
        if name == "infinite":
            infinite = True
            continue
        if name not in _GO_FIELDS:
            raise ValueError("unsupported go parameter")
        raw = next(tokens, "")
        if not raw.isascii() or not raw.isdecimal():
            raise ValueError("expected nonnegative integer")
        values[name] = int(raw)

    budget = values.get("movetime")
    remaining = values.get(turn + "time")
    if remaining is not None:
        # Leave time for the GUI and the last non-interruptible node.
        reserve = min(1000, max(10, remaining // 20))
        available = max(0, remaining - reserve)
        if budget is None:
            count = values.get("movestogo") or 30
            budget = available // count + 3 * values.get(turn + "inc", 0) // 4
        budget = min(budget, available)
    return _Limits(
        max(1, min(_MAX_DEPTH, values.get("depth", depth))),
        max(1, min(_MAX_NODES, values.get("nodes", nodes))),
        min(_MAX_TIME_MS, budget) if budget is not None else None,
        infinite,
    )


def _score(cp: int) -> str:
    if abs(cp) < MATE_THRESHOLD:
        return f"cp {cp}"
    moves = (MATE - abs(cp) + 1) // 2
    return f"mate {moves if cp > 0 else -moves}"


def _risk_info(details: dict) -> str:
    text = f"info string BrillianceRisk {details['budget_pp']}pp {details['status']}"
    if "offer_move" in details:
        text += (
            f" base {details['base_move']} {details['base_win_pct']:.2f}%"
            f" offer {details['offer_move']} {details['offer_win_pct']:.2f}%"
            f" estimated_loss {details['loss_pp']:.4f}pp"
            f" needs {details['required_pp']}pp"
        )
    return text


class _Engine:
    def __init__(self, style: bool, depth: int, nodes: int, brilliance_risk: int = 0):
        self.brilliance_risk = validate_risk(brilliance_risk)
        self.model: Predictor | None = None
        self.proof: ProofPlayer | None = None
        self.style = style
        self.depth, self.nodes = depth, nodes
        self.position: Position | None = Position()
        self._output = threading.Lock()
        self._stop = threading.Event()
        self._worker: threading.Thread | None = None
        self._discard = False
        self._infinite = False

    def _send(self, *lines: str, search: bool = False) -> None:
        with self._output:
            if sys.stdout.closed or (search and self._discard):
                return
            try:
                print("\n".join(lines), flush=True)
            except OSError as exc:
                # Windows can return EINVAL when the GUI closes its pipe.
                if not isinstance(exc, BrokenPipeError) and not (
                    sys.platform == "win32" and exc.errno == errno.EINVAL
                ):
                    raise
                self._stop.set()
                with suppress(OSError):
                    sys.stdout.close()  # Avoid repeating the failed flush on exit.

    def finish(self, *, discard: bool) -> None:
        if self._worker is None:
            return
        with self._output:
            self._discard = discard
        self._stop.set()
        self._worker.join()
        self._worker = None

    def drain(self) -> None:
        """Let a final finite search finish when reading commands from a pipe."""
        if self._worker is not None and not self._infinite:
            self._worker.join()
            self._worker = None

    def _search(self, pos: Position, style: bool, limits: _Limits, risk: int) -> None:
        start = perf_counter()
        extra_info = ()
        try:
            budget = dict(
                model=self.model,
                depth=limits.depth,
                nodes=limits.nodes,
                movetime_ms=limits.movetime_ms,
                stop=self._stop,
            )
            probes = 0
            if style and self.proof:
                trial = self.proof.decide(pos, **budget, shared_limit=True)
                result, probes = trial.selected, trial.spent
            else:
                result = choose(pos, **budget, style=style)
            if risk:
                deadline = (
                    None if limits.movetime_ms is None else start + limits.movetime_ms / 1000
                )
                try:
                    result, details = apply_risk(
                        pos,
                        result,
                        risk,
                        model=self.model,
                        ranker=self.proof.ranker if self.proof else None,
                        nodes=max(0, limits.nodes - probes - result.nodes),
                        deadline=deadline,
                        stop=self._stop,
                    )
                    extra_info = (_risk_info(details),)
                except Exception:
                    # An optional probe may never replace a completed search by a random move.
                    extra_info = ("info string BrillianceRisk unavailable, kept original",)
            move = result.move
            elapsed = int(1000 * (perf_counter() - start))
            info = (
                f"info depth {result.depth} score {_score(result.cp)} "
                f"nodes {result.nodes + probes} time {elapsed}"
            )
            if result.pv:
                info += " pv " + " ".join(result.pv)
        except Exception as exc:
            # A failed inference must still release the GUI with a legal reply.
            move = "0000" if pos.outcome(claim=False) else pos.legal[0]
            info = f"info string search failed ({type(exc).__name__}), using fallback"
        if limits.infinite:
            # Report the bounded analysis now, but only release the move on stop.
            self._send(info, *extra_info, search=True)
            self._stop.wait()
            self._send(f"bestmove {move}", search=True)
        else:
            self._send(info, *extra_info, f"bestmove {move}", search=True)

    def reject(self, name: str, message: str) -> None:
        if name in ("position", "go"):
            self.finish(discard=True)
        if name == "position":
            self.position = None
        if name == "go":
            self._send(f"info string {message}", "bestmove 0000")
        else:
            self._send(f"info string {message}")

    def command(self, name: str, args: list[str]) -> None:
        if name == "uci":
            self._send(
                "id name BrilliantFish",
                "id author BrilliantFish contributors",
                f"option name Style type check default {str(self.style).lower()}",
                f"option name BrillianceRisk type spin default {self.brilliance_risk} min 0 max {MAX_RISK}",
                "uciok",
            )
        elif name == "isready":
            self._send("readyok")
        elif name == "setoption":
            option = [word.lower() for word in args]
            if option[:3] == ["name", "style", "value"]:
                if option[3:] in (["true"], ["false"]):
                    self.style = option[3] == "true"
                else:
                    self._send("info string Style expects true or false")
            elif option[:2] == ["name", "brilliancerisk"]:
                try:
                    if (
                        len(option) != 4
                        or option[2] != "value"
                        or not (option[3].isascii() and option[3].isdecimal())
                    ):
                        raise ValueError
                    self.brilliance_risk = validate_risk(int(option[3]))
                except ValueError:
                    self._send(
                        f"info string BrillianceRisk expects an integer from 0 to {MAX_RISK}"
                    )
        elif name in ("ucinewgame", "position"):
            self.finish(discard=True)
            try:
                if name == "ucinewgame" and self.proof:
                    self.proof.reset()
                self.position = Position() if name == "ucinewgame" else _position(args)
            except ValueError as exc:
                self.reject(name, f"invalid position ({exc})")
        elif name == "go":
            self.finish(discard=True)
            if self.position is None:
                self.reject(name, "valid position required")
                return
            try:
                limits = _limits(args, self.position.turn, self.depth, self.nodes)
            except ValueError:
                self.reject(name, "invalid or unsupported go")
                return
            self._discard = False
            self._infinite = limits.infinite
            self._stop.clear()
            self._worker = threading.Thread(
                target=self._search,
                args=(self.position, self.style, limits, self.brilliance_risk),
            )
            self._worker.start()
        elif name == "stop":
            self.finish(discard=False)


def serve(
    *,
    model_path: str | Path | None = None,
    style: bool = False,
    depth: int = 3,
    nodes: int = 20_000,
    proof: ProofPlayer | None = None,
    brilliance_risk: int = 0,
) -> None:
    """Serve UCI commands on stdin/stdout. Only an explicit model needs PyTorch."""
    engine = _Engine(style, depth, nodes, brilliance_risk)
    engine.proof = proof
    previous_threads = None
    try:
        # Keep console reads on the main thread, including on Windows.
        while not sys.stdout.closed and (line := sys.stdin.readline(_MAX_LINE + 1)):
            if len(line) > _MAX_LINE:
                prefix = line.split(maxsplit=1)
                while line and not line.endswith("\n"):
                    line = sys.stdin.readline(_MAX_LINE + 1)
                engine.reject(prefix[0] if prefix else "", "command too long")
                continue
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "quit":
                break
            # An optional CPU model may take seconds to import. Complete the
            # handshake first, then initialize once before readyok or search.
            if (
                model_path is not None
                and engine.model is None
                and fields[0] in ("isready", "go")
            ):
                import torch

                from .student import Student

                previous_threads = torch.get_num_threads()
                torch.set_num_threads(1)
                engine.model = Student.load(Path(model_path))
            engine.command(fields[0], fields[1:])
        else:
            engine.drain()
    finally:
        engine.finish(discard=True)
        if previous_threads is not None:
            torch.set_num_threads(previous_threads)


if __name__ == "__main__":
    serve()
