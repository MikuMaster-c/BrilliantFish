"""Optional extra CPU search when a positive line is entering a repetition."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .player import MATE_THRESHOLD, Decision, Predictor, choose
from .rules import Position


@dataclass(frozen=True)
class Rescue:
    choice: Decision
    tried: bool = False
    extra_nodes: int = 0


def protect(pos: Position, base: Decision, *, model: Predictor | None = None) -> Rescue:
    """Only take a fully searched, favorable alternative to repeating.

    The original decision retains its node count. The cost of any attempted
    deeper iteration is returned separately, even when rejected. This screen
    cannot guarantee a win, and is outside the standard player's node cap.
    """
    if (
        base.depth < 2
        or not 0 <= base.cp < MATE_THRESHOLD
        or base.reason in {"proved_offer", "proof_continuation"}
        or pos.repetitions < 2
        or pos.outcome()
        or pos.play(base.move).repetitions < 2
    ):
        return Rescue(base)
    extra = choose(pos, model=model, style=False, depth=3, nodes=18_000)
    fallback = Rescue(base, True, extra.nodes)
    if extra.depth < 3 or extra.cp < 100 or extra.move == base.move:
        return fallback
    after = pos.play(extra.move)
    loss = "0-1" if pos.turn == "w" else "1-0"
    if after.repetitions != 1 or after.outcome() in (loss, "1/2-1/2"):
        return fallback
    if any(after.play(reply).outcome() in (loss, "1/2-1/2") for reply in after.legal):
        return fallback
    return Rescue(
        replace(extra, reason="conversion", nodes=base.nodes),
        True,
        extra.nodes,
    )
