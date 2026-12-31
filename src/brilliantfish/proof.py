"""Bounded forced-mate strategies and a separate verifier for decoded JSON.

Each node records one attacking move and a map from *every* legal defense to
another node. An empty map is valid only at checkmate. Replay starts from the
supplied Position, including all its known repetition history.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .rules import Position

_MAX_MOVES = 5
_Strategy = tuple[dict, tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class ProofResult:
    """Distance is the longest line in this strategy, measured in plies."""

    nodes: int
    certificate: dict | None = None
    pv: tuple[str, ...] = ()

    @property
    def distance(self) -> int | None:
        return len(self.pv) if self.certificate is not None else None

    def as_dict(self) -> dict:
        return {
            "nodes": self.nodes,
            "certificate": self.certificate,
            "pv": list(self.pv),
            "distance": self.distance,
        }


class _Interrupted(Exception):
    pass


def prove(
    pos: Position,
    move: str,
    *,
    max_moves: int = 3,
    nodes: int = 2500,
    stop: Callable[[], bool] | None = None,
) -> ProofResult:
    """Attempt a mate starting with a specified legal move, possibly quiet.

    The limit counts attacking moves including the first. Further attacks
    must check. Each move tried costs one node, including nonchecking probes.
    A failed or interrupted search makes no assertion about the position.
    """
    if type(max_moves) is not int or not 1 <= max_moves <= _MAX_MOVES:
        raise ValueError("max_moves must be an integer from 1 to 5")
    if type(nodes) is not int or nodes < 0:
        raise ValueError("nodes must be a nonnegative integer")
    if type(move) is not str or move not in pos.legal:
        raise ValueError("expected a legal UCI move")
    if pos.outcome() is not None:
        return ProofResult(0)

    used = 0

    def charge() -> None:
        nonlocal used
        if used >= nodes or (stop is not None and stop()):
            raise _Interrupted
        used += 1

    def attack(before: Position, left: int) -> _Strategy | None:
        # The defender could have claimed a draw by announcing the reply
        # that reached this position. Do not allow play past such a claim.
        if before.outcome() is not None:
            return None
        candidates = []
        for choice in sorted(before.legal):
            charge()
            probe = before.board
            probe.push_uci(choice)
            if not probe.is_check():
                continue
            count = len(probe.legal_moves_uci())
            if not count:
                return {"move": choice, "replies": {}}, (choice,)
            if left > 1:
                candidates.append((count, choice))
        # Try the most forcing checks first. Replay with full history.
        for _, choice in sorted(candidates):
            proof = defend(before.play(choice), choice, left - 1)
            if proof is not None:
                return proof
        return None

    def defend(after: Position, choice: str, left: int) -> _Strategy | None:
        if not after.legal and after.in_check:
            return {"move": choice, "replies": {}}, (choice,)
        if not left or after.outcome() is not None:
            return None
        replies = {}
        longest = ()
        for reply in sorted(after.legal):
            charge()
            branch = attack(after.play(reply), left)
            if branch is None:
                return None
            replies[reply], line = branch
            if len(line) + 1 > len(longest):
                longest = (reply, *line)
        return {"move": choice, "replies": replies}, (choice, *longest)

    try:
        charge()
        result = defend(pos.play(move), move, max_moves - 1)
        if result is not None and (stop is None or not stop()):
            return ProofResult(used, *result)
    except _Interrupted:
        pass
    return ProofResult(used)


def verify(pos: Position, certificate: object) -> bool:
    """Exhaustively replay a decoded certificate without invoking the prover.

    The root's move is part of the certificate. To verify a particular
    proposal, additionally compare that move with the requested one.
    """
    seen: set[int] = set()

    def replay(before: Position, node: object, depth: int) -> bool:
        # Reject aliases and cycles, which cannot occur in decoded JSON.
        if type(node) is not dict or id(node) in seen or len(node) != 2:
            return False
        seen.add(id(node))
        if any(type(k) is not str for k in node) or node.keys() != {"move", "replies"}:
            return False
        choice, replies = node["move"], node["replies"]
        if type(choice) is not str or type(replies) is not dict:
            return False
        # At depth > 1 this also excludes a draw by intended defensive move.
        if before.outcome() is not None or choice not in before.legal:
            return False
        after = before.play(choice)
        if depth > 1 and not after.in_check:
            return False
        if not after.legal:
            return after.in_check and not replies
        if after.outcome() is not None or depth == _MAX_MOVES:
            return False
        if len(replies) != len(after.legal) or any(type(k) is not str for k in replies):
            return False
        for reply in after.legal:
            if reply not in replies or not replay(after.play(reply), replies[reply], depth + 1):
                return False
        return True

    return replay(pos, certificate, 1)
