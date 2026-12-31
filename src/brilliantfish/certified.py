"""Optional tactical extension. No teacher calls or engine labels enter the search."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event
from time import perf_counter
from typing import Literal

from .player import MATE, MATE_THRESHOLD, Decision, Predictor, choose
from .proof import prove, verify
from .ranking import Ranker, features
from .rules import Position
from .tactics import offers

Order = Literal["forcing", "policy", "style", "joint", "learned"]
ORDERS = ("forcing", "policy", "style", "joint", "learned")


@dataclass(frozen=True)
class Proposal:
    move: str
    checks: bool
    replies: int
    policy: float
    style: float
    learned: float | None = None


def propose(
    pos: Position,
    model: Predictor | None,
    *,
    ranker: Ranker | None = None,
    stop: Callable[[], bool] | None = None,
) -> list[Proposal]:
    """All immediate new non-pawn offers with a net local risk of at least two."""
    if pos.outcome() or len(pos.legal) < 2:
        return []
    legal = []
    for move in pos.legal:
        if stop and stop():
            return []
        evidence = offers(pos, move)
        if any(o.credible and o.local_loss >= 2 for o in evidence):
            after = pos.play(move)
            legal.append((move, after.in_check, len(after.legal), evidence))
    if not legal:
        return []
    if model is None:
        policy, style = {}, {}
    else:
        policy, _, style = model.predict(pos)
    result = []
    for m, c, n, ev in legal:
        p, s = policy.get(m, 0), style.get(m, 0)
        if ranker and model is None:
            raise ValueError("learned order requires the student")
        rank = ranker.score(features(pos, m, p, s, ev)) if ranker else None
        result.append(Proposal(m, c, n, p, s, rank))
    return result


def order(options: list[Proposal], method: Order) -> list[Proposal]:
    """Actual and equal-budget control orders. No teacher evaluation is consulted."""
    if method not in ORDERS:
        raise ValueError("unknown proposal order")

    def key(o: Proposal):
        score = {
            "forcing": 0.0,
            "policy": o.policy,
            "style": o.style,
            "joint": o.policy * o.style,
            "learned": o.learned,
        }[method]
        if score is None:
            raise ValueError("supply a trained ranking model")
        return (-score, not o.checks, o.replies, o.move)

    return sorted(options, key=key)


@dataclass(frozen=True)
class Extension:
    selected: Decision
    spent: int
    attempts: tuple[str, ...] = ()
    certificate: dict | None = None


def improve(
    pos: Position,
    base: Decision,
    options: list[Proposal],
    *,
    method: Order = "joint",
    nodes: int = 3000,
    limit: int = 2,
    max_moves: int = 4,
    stop: Callable[[], bool] | None = None,
) -> Extension:
    """Override only with a verified strategy. The caller must retain its replies.

    nodes is a separate move-probe budget. Proposal enumeration and independent
    certificate replay are not counted as alpha-beta nodes.
    """
    if type(nodes) is not int or nodes < 0 or type(limit) is not int or limit < 1:
        raise ValueError("invalid proof budget")
    if not 1 <= max_moves <= 5:
        raise ValueError("max_moves must be 1..5")
    if base.cp >= MATE_THRESHOLD or base.depth < 2 or pos.outcome() or not nodes:
        return Extension(base, 0)
    attempted = []
    spent = 0
    for proposal in order(options, method)[:limit]:
        if spent >= nodes or (stop and stop()):
            break
        move = proposal.move
        attempted.append(move)
        result = prove(pos, move, max_moves=max_moves, nodes=nodes - spent, stop=stop)
        spent += result.nodes
        if not result.certificate:
            continue
        if result.certificate["move"] != move or not verify(pos, result.certificate):
            raise RuntimeError("invalid mate certificate")
        if stop and stop():
            break
        return Extension(
            replace(
                base, move=move, pv=result.pv, cp=MATE - result.distance, reason="proved_offer"
            ),
            spent,
            tuple(attempted),
            result.certificate,
        )
    return Extension(base, spent, tuple(attempted))


def _longest(node: dict) -> tuple[str, ...]:
    branches = ((reply, *_longest(child)) for reply, child in node["replies"].items())
    return (node["move"], *max(branches, key=len, default=()))


class Continuation:
    """Bind an already verified proof to a game, including the full known prefix."""

    def __init__(self):
        self.clear()

    def clear(self):
        self._start = None
        self._moves = ()
        self._proof = None

    def remember(self, pos: Position, certificate: dict):
        if not verify(pos, certificate):
            raise ValueError("cannot follow an invalid certificate")
        self._start = pos.start_fen
        self._moves = pos.moves
        self._proof = certificate

    def follow(self, pos: Position) -> Decision | None:
        n = len(self._moves)
        if (
            self._proof is None
            or pos.start_fen != self._start
            or pos.moves[:n] != self._moves
            or (len(pos.moves) - n) % 2
            or len(pos.moves) < n
            or pos.outcome()
        ):
            return None
        node = self._proof
        for i in range(n, len(pos.moves), 2):
            if pos.moves[i] != node["move"] or pos.moves[i + 1] not in node["replies"]:
                return None
            node = node["replies"][pos.moves[i + 1]]
        if not verify(pos, node):
            return None
        pv = _longest(node)
        return Decision(pv[0], len(pv), 0, MATE - len(pv), pv, "proof_continuation")


class ProofPlayer:
    """State for a single player. Reuse only when the complete UCI history matches."""

    def __init__(self, method: Order, ranker: Ranker | None = None):
        if method not in ORDERS:
            raise ValueError("unknown proposal order")
        if (method == "learned") != (ranker is not None):
            raise ValueError("only the learned order takes a ranker file")
        self.method = method
        self.ranker = ranker
        self.plan = Continuation()

    def reset(self):
        self.plan.clear()

    def decide(
        self,
        pos: Position,
        *,
        model: Predictor | None,
        depth: int,
        nodes: int,
        movetime_ms: int | None = None,
        stop: Event | None = None,
        shared_limit: bool = False,
    ) -> Extension:
        if model is None and self.method != "forcing":
            raise ValueError("selected proposal order requires a student")
        deadline = None if movetime_ms is None else perf_counter() + movetime_ms / 1000

        def expired():
            return (stop is not None and stop.is_set()) or (
                deadline is not None and perf_counter() >= deadline
            )

        # Stopping new search must not discard an already verified mating line.
        # The continuation rechecks the history and has zero search nodes.
        if stored := self.plan.follow(pos):
            return Extension(stored, 0)
        base = choose(
            pos,
            model=model,
            style=False,
            depth=depth,
            nodes=nodes,
            movetime_ms=movetime_ms,
            stop=stop,
        )
        extra = min(3000, nodes - base.nodes) if shared_limit else 3000
        if expired() or base.depth < 2 or base.cp >= MATE_THRESHOLD or not extra:
            return Extension(base, 0)
        items = propose(pos, model, ranker=self.ranker, stop=expired)
        trial = improve(pos, base, items, method=self.method, nodes=extra, stop=expired)
        if trial.certificate:
            self.plan.remember(pos, trial.certificate)
        return trial


def make_player(
    method: str | None, ranker_path: Path | None, model_path: Path | None
) -> ProofPlayer | None:
    if not method:
        if ranker_path:
            raise ValueError("a ranker requires --proof-order learned")
        return None
    if method != "forcing" and model_path is None:
        raise ValueError("a learned order requires --model")
    return ProofPlayer(method, Ranker.load(ranker_path) if ranker_path else None)
