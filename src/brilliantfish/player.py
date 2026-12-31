"""CPU player with a root policy and an optional, search-constrained style tie-break."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Event
from time import perf_counter
from typing import Protocol

import fastchess as chess

from .rules import Position, index
from .tactics import offers

MATE = 30_000
MATE_THRESHOLD = 29_000
_INF = MATE + 1
_Q_PLIES = 4
_VALUE = (0, 100, 320, 335, 500, 900, 0)
_PROMOTION = dict(n=320, b=335, r=500, q=900)


class Predictor(Protocol):
    """One prediction at the root. The WDL estimate does not score the search."""

    def predict(
        self, pos: Position
    ) -> tuple[dict[str, float], tuple[float, float, float], dict[str, float]]: ...


@dataclass(frozen=True, slots=True)
class Decision:
    """Scores are mover-relative. Mate scores encode distance in plies."""

    move: str
    depth: int
    nodes: int
    cp: int
    pv: tuple[str, ...]
    reason: str

    def as_dict(self) -> dict:
        return {
            "move": self.move,
            "depth": self.depth,
            "nodes": self.nodes,
            "cp": self.cp,
            "pv": list(self.pv),
            "reason": self.reason,
        }


def _bonus(kind: int, sq: int) -> int:
    """Small positional terms in centipawns, from White's perspective."""
    rank, file = divmod(sq, 8)
    center = 14 - abs(2 * file - 7) - abs(2 * rank - 7)
    if kind == chess.PAWN:
        return (0, 0, 2, 8, 15, 35, 75, 0)[rank] + (2 * center if rank >= 2 else 0)
    if kind == chess.KING:
        return 25 if not rank and file in (1, 2, 6) else -3 * center
    if kind == chess.ROOK:
        return 20 if rank == 6 else rank
    return center * {chess.KNIGHT: 5, chess.BISHOP: 3, chess.QUEEN: 1}[kind]


_BONUS = {kind: tuple(_bonus(kind, sq) for sq in range(64)) for kind in range(1, 7)}


def _evaluate(pos: Position) -> int:
    board = pos.board
    material = score = 0
    kings = [0, 0]
    for sq in range(64):
        piece = board.piece_at(sq)
        if piece is None:
            continue
        kind, color = piece
        if kind == chess.KING:
            kings[color] = sq
            continue
        material += _VALUE[kind]
        value = _VALUE[kind] + _BONUS[kind][sq ^ (56 * color)]
        score += -value if color else value
    # In sparse endings centralize the king. With a large advantage bring it
    # close enough to help deliver mate instead of shuffling a major piece.
    ending = material <= 1800
    table = _BONUS[chess.KNIGHT if ending else chess.KING]
    score += table[kings[0]] - table[kings[1] ^ 56]
    if ending and abs(score) >= 400:
        a, b = kings
        distance = max(abs(a % 8 - b % 8), abs(a // 8 - b // 8))
        score += (14 if score > 0 else -14) * (7 - distance)
    return score if pos.turn == "w" else -score


def _moves(pos: Position, *, tactical: bool = False, checks: bool = False) -> list[str]:
    """Order captures, promotions and developing moves. Never filter evasions."""
    board = pos.board
    flip = 56 * board.turn
    ranked = []
    for move in pos.legal:
        dst = index(move[2:4])
        target = board.piece_at(dst)
        victim = target[0] if target else 0
        if dst == board.ep_square and board.piece_at(index(move[:2]))[0] == chess.PAWN:
            victim = chess.PAWN
        if tactical and not victim and len(move) == 4:
            # A recapture may vacate the only defense against a quiet mate.
            # Try all checks at the horizon and only mating checks beyond it.
            probe = board.copy()
            probe.push_uci(move)
            if not probe.is_check() or (not checks and probe.legal_moves_uci()):
                continue
            ranked.append((0, move))
            continue
        src = index(move[:2])
        kind = board.piece_at(src)[0]
        if victim or len(move) == 5:
            priority = 16 * (_VALUE[victim] + _PROMOTION.get(move[4:], 0)) - _VALUE[kind]
        else:
            priority = _BONUS[kind][dst ^ flip] - _BONUS[kind][src ^ flip]
        ranked.append((-priority, move))
    return [move for _, move in sorted(ranked)]


class _Interrupted(Exception):
    pass


@dataclass
class _Search:
    limit: int
    deadline: float | None
    stop: Event | None
    nodes: int = 0

    def poll(self) -> None:
        if (self.stop is not None and self.stop.is_set()) or (
            self.deadline is not None and perf_counter() >= self.deadline
        ):
            raise _Interrupted

    def visit(
        self, pos: Position, depth: int, ply: int, alpha: int, beta: int
    ) -> tuple[int, tuple[str, ...]]:
        self.poll()
        if self.nodes >= self.limit:
            raise _Interrupted
        self.nodes += 1
        outcome = pos.outcome()
        if outcome:
            return (0 if outcome == "1/2-1/2" else ply - MATE), ()

        best, pv = -_INF, ()
        tactical = depth <= 0 and not pos.in_check
        if tactical:
            best = _evaluate(pos)
            if best >= beta or depth <= -_Q_PLIES:
                return best, ()
            alpha = max(alpha, best)
        elif depth < -_Q_PLIES:
            # Hard stop for chains of counterchecks after the last evasion.
            return _evaluate(pos), ()
        for move in _moves(pos, tactical=tactical, checks=depth == 0):
            child, line = self.visit(pos.play(move), depth - 1, ply + 1, -beta, -alpha)
            if -child > best:
                best, pv = -child, (move, *line)
            if best >= beta:
                break
            alpha = max(alpha, best)
        return best, pv

    def iteration(
        self, pos: Position, moves: list[str], depth: int
    ) -> tuple[int, dict[str, tuple[str, ...]]]:
        best, tied = -_INF, {}
        for move in moves:
            # Keep equality inside the window. A cutoff then proves this move
            # strictly worse, so a defensive bound can never masquerade as a tie.
            beta = min(_INF, 1 - best)
            child, line = self.visit(pos.play(move), depth - 1, 1, -_INF, beta)
            if -child > best:
                best, tied = -child, {}
            if -child == best:
                tied[move] = (move, *line)
        return best, tied


def choose(
    pos: Position,
    *,
    model: Predictor | None = None,
    style: bool = False,
    depth: int = 2,
    nodes: int = 20_000,
    movetime_ms: int | None = None,
    stop: Event | None = None,
) -> Decision:
    """Return the last complete iteration, or a legal depth-zero fallback.

    The root plays on until an automatic result. Descendants assume draws
    are claimed. The node budget counts searched positions across iterations.
    Time and stop signals are cooperative, including around one policy call.

    Policy orders every legal root move and breaks exact ties. Once all first
    replies have been considered at depth two or more, style can prefer a
    credible offer tied for a nonnegative best score. This is a guarantee
    about this finite search only. The same horizon may miss a deeper defense.
    """
    if type(depth) is not int or not 1 <= depth <= 128:
        raise ValueError("depth must be an integer from 1 to 128")
    if type(nodes) is not int or nodes <= 0:
        raise ValueError("nodes must be a positive integer")
    if movetime_ms is not None and (type(movetime_ms) is not int or movetime_ms < 0):
        raise ValueError("movetime_ms must be a nonnegative integer")
    deadline = None if movetime_ms is None else perf_counter() + movetime_ms / 1000
    search = _Search(nodes, deadline, stop)
    outcome = pos.outcome(claim=False)
    if outcome:
        cp = 0 if outcome == "1/2-1/2" else -MATE
        return Decision("0000", 0, 0, cp, (), "terminal")

    natural = _moves(pos)
    ordered = natural
    completed, cp, tied = 0, 0, {}
    style_scores = {}
    try:
        search.poll()
        if model is not None:
            policy, _, style_scores = model.predict(pos)
            search.poll()
            ordered = sorted(natural, key=lambda m: policy.get(m, 0), reverse=True)
        for horizon in range(1, depth + 1):
            moves = sorted(ordered, key=lambda m: m not in tied)
            cp, tied = search.iteration(pos, moves, horizon)
            completed = horizon
    except _Interrupted:
        pass

    if not completed:
        return Decision(ordered[0], 0, search.nodes, 0, (ordered[0],), "fallback")
    move = next(m for m in ordered if m in tied)
    reason = "search" if move == next(m for m in natural if m in tied) else "policy"
    if style and completed >= 2 and cp >= 0 and len(tied) > 1:
        candidates = (m for m in ordered if m in tied)
        try:
            for candidate in sorted(
                candidates, key=lambda m: style_scores.get(m, 0), reverse=True
            ):
                search.poll()
                if pos.play(candidate).outcome() is None and any(
                    offer.credible for offer in offers(pos, candidate)
                ):
                    search.poll()
                    if candidate != move:
                        move, reason = candidate, "style"
                    break
        except _Interrupted:
            pass
    return Decision(move, completed, search.nodes, cp, tied[move], reason)
