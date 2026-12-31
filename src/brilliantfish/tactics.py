"""Find immediate material offers. Soundness needs a separate full-board search.

All losses are in pawn units, relative to the mover before playing the move.
An offer describes a single legal acceptance, whether or not it is ever played.
"""

from collections.abc import Iterator
from dataclasses import asdict, dataclass
from typing import Literal

from .rules import Position

_VALUE = {"P": 1, "N": 3, "B": 3, "R": 5, "Q": 9}
_MIN_LOSS = 2
_EXCHANGE_NODES = 512
_Kind = Literal["direct", "exposed", "existing", "uncertain"]
_Line = tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Offer:
    """One acceptance and its local evidence, with all moves in UCI.

    Recaptures start after the reply. A separate recovery line starts with an
    off-square capture or promotion that may erase the loss. Its presence calls
    for a full-board review unless a mate in one already proves compensation.
    A missing local loss means the exchange could not be resolved.
    """

    reply: str
    square: str
    victim: str
    initial_loss: int
    local_loss: int | None
    kind: _Kind
    recaptures: _Line
    immediate_mate: bool
    mate_move: str | None = None
    prior_risk: int | None = None
    recovery: _Line = ()
    recovery_loss: int | None = None

    @property
    def uncertain(self) -> bool:
        """Whether this evidence is inconclusive for automatic classification."""
        return (
            self.kind == "uncertain"
            or self.local_loss is None
            or (bool(self.recovery) and not self.immediate_mate)
        )

    @property
    def credible(self) -> bool:
        """A new material offer or mate trap, subject to best-defense analysis."""
        return (
            self.kind in ("direct", "exposed")
            and not self.uncertain
            and self.local_loss is not None
            and (self.immediate_mate or self.local_loss >= _MIN_LOSS)
        )

    def as_dict(self) -> dict[str, object]:
        return {
            **asdict(self),
            "recaptures": list(self.recaptures),
            "recovery": list(self.recovery),
            "uncertain": self.uncertain,
            "credible": self.credible,
        }


def _promotion(move: str) -> int:
    return _VALUE[move[4].upper()] - _VALUE["P"] if len(move) == 5 else 0


def _gain(position: Position, move: str) -> int:
    square = position.capture_square(move)
    if not square:
        return _promotion(move)
    victim = position.piece(square)
    assert victim is not None
    return _VALUE[victim.upper()] + _promotion(move)


def _acceptances(after: Position, earned: int) -> Iterator[tuple[str, str, int]]:
    # En passant on the reply can only remove a pawn. Every eligible victim
    # therefore occupies the destination, even on a promotion capture.
    for reply in after.legal:
        victim = after.piece(reply[2:4])
        if victim is None or victim in "Pp":
            continue
        loss = _VALUE[victim.upper()] + _promotion(reply) - earned
        if loss >= _MIN_LOSS:
            yield reply, victim, loss


def may_offer(position: Position, move: str) -> bool:
    """Cheap initial-loss screen. Use offers directly when evidence is needed."""
    return next(_acceptances(position.play(move), _gain(position, move)), None) is not None


def _exchange(position: Position, square: str) -> tuple[int, _Line] | None:
    """Maximize the side to move's gain from legal captures on an occupied square.

    Each recursion removes one piece and updates pins, checks and slider rays.
    An exit scores zero only if there is a legal way to leave material unchanged.
    When every alternative changes material elsewhere, defer to full search.
    """
    remaining = _EXCHANGE_NODES

    def visit(pos: Position) -> tuple[int, _Line] | None:
        nonlocal remaining
        remaining -= 1
        if remaining < 0:
            return None
        if not pos.legal:
            return 0, ()
        recaps = [m for m in pos.legal if m[2:4] == square]
        best: tuple[int, _Line] | None = None
        if len(recaps) < len(pos.legal):
            if not any(m[2:4] != square and _gain(pos, m) == 0 for m in pos.legal):
                return None
            best = (0, ())
        for move in sorted(recaps):
            child = visit(pos.play(move))
            if child is None:
                return None
            gain = _gain(pos, move) - child[0]
            if best is None or gain > best[0]:
                best = gain, (move, *child[1])
        return best

    return visit(position)


def _before(position: Position) -> Position | None:
    """Hypothetically pass for threat comparison only, clearing en passant."""
    if position.in_check:
        return None
    placement, _, rights, *_ = position.fen.split()
    other = "b" if position.turn == "w" else "w"
    return Position(f"{placement} {other} {rights} - 0 1")


def _prior_risk(before: Position | None, square: str) -> tuple[int, bool] | None:
    """Best earlier material gain on an unmoved target, plus whether attacked."""
    if before is None:
        return None
    losses = []
    for move in before.legal:
        if move[2:4] != square:
            continue
        line = _exchange(before.play(move), square)
        if line is None:
            return None
        losses.append(_gain(before, move) - line[0])
    return max([0, *losses]), bool(losses)


def _mate_in_one(position: Position) -> str | None:
    # Probe on independent snapshots to avoid allocating a history for each
    # quiet move. Only checking moves need a second legal-move generation.
    snapshot = position.board
    for move in sorted(position.legal):
        board = snapshot.copy()
        board.push_uci(move)
        if board.is_check() and not board.legal_moves_uci():
            return move
    return None


def _recovery(position: Position, square: str, loss: int) -> tuple[_Line, int | None]:
    """Look for an immediate alternative that reduces the loss below threshold."""
    best: _Line = ()
    best_loss = None
    for move in sorted(position.legal):
        if move[2:4] == square:
            continue
        net = loss - _gain(position, move)
        if net >= _MIN_LOSS:
            continue
        counter = _exchange(position.play(move), move[2:4])
        if counter is None:
            if not best:
                best = (move,)
            continue
        net += counter[0]
        if net < _MIN_LOSS and (best_loss is None or net < best_loss):
            best, best_loss = (move, *counter[1]), net
    return best, best_loss


def offers(position: Position, move: str) -> tuple[Offer, ...]:
    """Enumerate all legal acceptances of a net two-pawn or larger piece offer.

    Direct offers move the victim, even if its old square was also threatened.
    Exposed offers create or worsen a threat against an unmoved victim. Compare
    its risk before crediting material earned by this move, so the two threat
    estimates have the same baseline.
    """
    after = position.play(move)
    earned = _gain(position, move)
    candidates = sorted(_acceptances(after, earned))
    if not candidates:
        return ()

    unmoved = {r[2:4] for r, v, _ in candidates if position.piece(r[2:4]) == v}
    before = _before(position) if unmoved else None
    prior = {sq: _prior_risk(before, sq) for sq in unmoved}
    results = []
    for reply, victim, loss in candidates:
        square = reply[2:4]
        accepted = after.play(reply)
        line = _exchange(accepted, square)
        local_loss = loss - line[0] if line is not None else None
        kind: _Kind = "direct"
        prior_risk = None
        if square in unmoved:
            previous = prior[square]
            if previous is None or local_loss is None:
                kind = "uncertain"
            else:
                prior_risk, attacked = previous
                kind = (
                    "existing" if attacked and local_loss + earned <= prior_risk else "exposed"
                )

        mate = _mate_in_one(accepted)
        recovery, recovery_loss = (), None
        if kind in ("direct", "exposed") and local_loss is not None and local_loss >= _MIN_LOSS:
            recovery, recovery_loss = _recovery(accepted, square, loss)
        results.append(
            Offer(
                reply=reply,
                square=square,
                victim=victim,
                initial_loss=loss,
                local_loss=local_loss,
                kind=kind,
                recaptures=line[1] if line is not None else (),
                immediate_mate=mate is not None,
                mate_move=mate,
                prior_risk=prior_risk,
                recovery=recovery,
                recovery_loss=recovery_loss,
            )
        )
    return tuple(results)
