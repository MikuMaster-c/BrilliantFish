"""Local, falsifiable sacrifice criteria, separate from the player's search.

The examiner compares lines from the mover's perspective. It explicitly tests
the strongest acceptance and the strongest alternative defence. This module
does not import training code or the player that it evaluates.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from .rules import Position
from .tactics import Offer, offers
from .teacher import Line

if TYPE_CHECKING:
    from .teacher import Stockfish

VERSION = "offer-v1"


@dataclass(frozen=True)
class Thresholds:
    """Pilot screens in SF19 units. These are not odds against a human."""

    loss_cp: int = 35
    loss_score: float = 0.04
    floor_cp: int = -70
    floor_score: float = 0.35
    easy_alternative_cp: int = 180
    easy_alternative_score: float = 0.90


DEFAULT = Thresholds()


def is_winning(line: Line, limits: Thresholds = DEFAULT) -> bool:
    if line.mate is not None:
        return line.mate > 0
    return (
        line.cp >= limits.easy_alternative_cp and line.expected >= limits.easy_alternative_score
    )


def guard(best: Line, candidate: Line, limits: Thresholds = DEFAULT) -> str | None:
    """Reject unsafe lines before considering any style signal."""
    if candidate.mate is not None:
        if candidate.mate <= 0:
            return "gets_mated"
        if best.mate is not None and 0 < best.mate < candidate.mate:
            return "slower_mate"
        return None
    if best.mate is not None and best.mate > 0:
        return "misses_mate"
    if candidate.cp < limits.floor_cp or candidate.expected < limits.floor_score:
        return "bad_position"
    if best.cp is not None and best.cp - candidate.cp > limits.loss_cp:
        return "cp_loss"
    if best.expected - candidate.expected > limits.loss_score + 1e-9:
        return "score_loss"
    return None


def _priority(line: Line) -> tuple[int, int]:
    if line.mate is None:
        return 0, line.cp
    return (1 if line.mate > 0 else -1), -line.mate


def compare(
    engine: Stockfish, pos: Position, move: str, depth: int, *, k: int = 3
) -> list[Line]:
    """First search all moves. If absent, re-rank the union at a common root."""
    if move not in pos.legal or pos.outcome():
        raise ValueError("analysis requires a live position and a legal move")
    lines = engine.analyse(pos, depth=depth, multipv=max(k, 2))
    if not any(line.move == move for line in lines):
        subset = [line.move for line in lines] + [move]
        lines = engine.analyse(pos, depth=depth, multipv=len(subset), moves=subset)
    return sorted(lines, key=_priority, reverse=True)


@dataclass(frozen=True)
class Screen:
    reason: str
    offers: tuple[Offer, ...]

    @property
    def eligible(self) -> bool:
        return self.reason == "candidate"


def screen(
    pos: Position,
    move: str,
    lines: list[Line],
    *,
    evidence: tuple[Offer, ...] | None = None,
    limits: Thresholds = DEFAULT,
) -> Screen:
    """Separate legal material evidence from engine price and necessity."""
    if move not in pos.legal or pos.outcome():
        raise ValueError("move must be legal in a live position")
    if evidence is None:
        evidence = offers(pos, move)
    if len(pos.legal) == 1:
        return Screen("forced", evidence)
    if not evidence:
        return Screen("no_offer", evidence)
    if not any(o.credible for o in evidence):
        if any(o.uncertain for o in evidence):
            return Screen("uncertain_exchange", evidence)
        if all(o.kind == "existing" for o in evidence):
            return Screen("already_hanging", evidence)
        return Screen("recovers_material", evidence)
    selected = next((line for line in lines if line.move == move), None)
    others = [line for line in lines if line.move != move]
    if selected is None or not others:
        return Screen("incomplete", evidence)
    best = max(lines, key=_priority)
    rejection = guard(best, selected, limits)
    if rejection:
        return Screen(rejection, evidence)
    if any(is_winning(line, limits) for line in others):
        return Screen("winning_alternative", evidence)
    return Screen("candidate", evidence)


@dataclass(frozen=True)
class Review:
    move: str
    verdict: str
    lines: tuple[Line, ...]
    evidence: tuple[Offer, ...]
    accepted: Line | None = None
    declined: Line | None = None

    @property
    def passed(self) -> bool:
        return self.verdict == "sound_offer"

    def as_dict(self) -> dict:
        return {
            "protocol": VERSION,
            "move": self.move,
            "verdict": self.verdict,
            "passed": self.passed,
            "root": [line.as_dict() for line in self.lines],
            "offers": [o.as_dict() for o in self.evidence],
            "reply_pov": "opponent",
            "accepted": self.accepted.as_dict() if self.accepted else None,
            "declined": self.declined.as_dict() if self.declined else None,
        }


def _contradiction(reply: Line, best: Line, selected: Line, limits: Thresholds) -> bool:
    """A separate child search can find a defence the root did not see."""
    if reply.mate is not None:
        return reply.mate >= 0
    if selected.mate is not None:
        return True
    mover_expected = 1 - reply.expected
    return (
        -reply.cp < limits.floor_cp
        or mover_expected < limits.floor_score
        or best.expected - mover_expected > limits.loss_score + 1e-9
        or (best.cp is not None and best.cp + reply.cp > limits.loss_cp)
    )


def review(
    engine: Stockfish,
    pos: Position,
    move: str,
    *,
    depth: int = 12,
    lines: list[Line] | None = None,
    evidence: tuple[Offer, ...] | None = None,
    limits: Thresholds = DEFAULT,
    explain: bool = False,
) -> Review:
    """Audit one move. A child report always uses the defender's point of view.

    When supplied, lines must be complete, unfiltered teacher candidates
    from this position. With explain=True also show defences on rejected offers.
    """
    if depth < 2:
        raise ValueError("review depth must be at least 2")
    if lines is None or not any(line.move == move for line in lines):
        lines = compare(engine, pos, move, depth)
    result = screen(pos, move, lines, evidence=evidence, limits=limits)
    decisions = (move, result.reason, tuple(lines), result.offers)
    if not result.eligible and not (explain and result.offers):
        return Review(*decisions)
    after = pos.play(move)
    if after.outcome():
        return Review(move, "terminal", tuple(lines), result.offers)
    take = {o.reply for o in result.offers if o.credible}
    if not take:
        take = {o.reply for o in result.offers}
    other = set(after.legal) - take

    def defence(moves: set[str]) -> Line | None:
        if not moves:
            return None
        return engine.analyse(after, depth=depth, multipv=1, moves=sorted(moves))[0]

    accepted, declined = defence(take), defence(other)
    verdict = result.reason
    if result.eligible:
        selected = next(line for line in lines if line.move == move)
        best = max(lines, key=_priority)
        verdict = "sound_offer"
        for reply in (accepted, declined):
            if reply and _contradiction(reply, best, selected, limits):
                verdict = "defence_disagrees"
                break
    return Review(move, verdict, tuple(lines), result.offers, accepted, declined)


def explain_move(engine: Stockfish, pos: Position, move: str, depth: int = 12) -> dict:
    result = review(engine, pos, move, depth=depth, explain=True)
    data = result.as_dict()
    return {
        "fen": pos.fen,
        "known_plies": len(pos.moves),
        "san": pos.san(move),
        "teacher": engine.name,
        "depth": depth,
        "thresholds": asdict(DEFAULT),
        "other_defence": "declined may include an alternative capture",
        "strict_screen": strict_screen(pos, result),
        **data,
    }


def strict_screen(pos: Position, result: Review) -> str:
    """Conservative additional diagnostic, never overwrites the v1 verdict.

    The original local metric allows some immediate mates via a profitable
    recapture and accepts certain drawing combinations. Separate these cases
    from a sustained material risk with no immediate draw available.
    """
    if not result.passed:
        return result.verdict
    after = pos.play(result.move)
    if any(after.play(m).outcome() == "1/2-1/2" for m in after.legal):
        return "immediate_draw"
    if not any(o.credible and o.local_loss >= 2 for o in result.evidence):
        return "mating_exchange"
    selected = next(line for line in result.lines if line.move == result.move)
    if selected.mate is not None:
        for answer in (result.accepted, result.declined):
            if answer and (answer.mate is None or 1 - answer.mate > selected.mate):
                return "mate_distance_unstable"
    return "sound_offer"
