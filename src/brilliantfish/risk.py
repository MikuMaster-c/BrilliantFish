"""Optional local sacrifices priced in estimated win percentage points.

Compare complete two-, three- and four-ply searches on their own win scales.
A teacher, recorded game result or randomly sampled action never enters play.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from threading import Event

from .certified import order, propose
from .player import _INF, MATE_THRESHOLD, Decision, Predictor, _Interrupted, _moves, _Search
from .ranking import Ranker
from .rules import Position
from .tactics import _gain, offers

MAX_RISK = 20
EXTRA_NODES = 24_000
_DEPTH = 4
# Fitted from wins, without treating a draw as half a win. See experiments/win_calibration.py.
_CURVES = {
    2: (0.0215732244, 0.876029161),
    3: (-0.0560834498, 0.8898941673),
    4: (0.018853323, 0.8892596523),
}


def validate_risk(value: int) -> int:
    if type(value) is not int or not 0 <= value <= MAX_RISK:
        raise ValueError(f"brilliance risk must be an integer from 0 to {MAX_RISK}")
    return value


def win_percent(cp: int, depth: int) -> float:
    """Estimated wins per 100 games, with draws counting zero. Never price a mate."""
    if (
        type(cp) is not int
        or abs(cp) >= MATE_THRESHOLD
        or type(depth) is not int
        or depth not in _CURVES
    ):
        raise ValueError("expected a non-mating score at a calibrated depth")
    offset, slope = _CURVES[depth]
    return 100 / (1 + math.exp(-offset - slope * math.asinh(cp / 250)))


@dataclass(frozen=True, slots=True)
class Price:
    depth: int
    base: int
    offer: int

    @property
    def difference(self) -> float:
        return win_percent(self.base, self.depth) - win_percent(self.offer, self.depth)

    def as_dict(self) -> dict:
        return dict(
            depth=self.depth,
            base_cp=self.base,
            offer_cp=self.offer,
            base_win_pct=round(win_percent(self.base, self.depth), 4),
            offer_win_pct=round(win_percent(self.offer, self.depth), 4),
            loss_pp=round(max(0.0, self.difference), 4),
        )


@dataclass(frozen=True, slots=True)
class Candidate:
    move: str
    pv: tuple[str, ...]
    prices: tuple[Price, Price, Price]
    acceptance: str
    follow: str
    victim: str

    def __post_init__(self):
        if (
            tuple(p.depth for p in self.prices) != (2, 3, 4)
            or not self.pv
            or self.pv[0] != self.move
        ):
            raise ValueError("incomplete sacrifice comparison")

    @property
    def critical(self) -> Price:
        return max(self.prices, key=lambda p: (p.difference, p.depth))

    @property
    def cost(self) -> float:
        return max(0.0, self.critical.difference)


@dataclass(frozen=True, slots=True)
class Comparison:
    """Completed candidates are in fixed style order, independent of the slider."""

    original: Decision
    probes: int
    status: str
    candidates: tuple[Candidate, ...] = ()

    def pick(self, pos: Position, limit: int) -> tuple[Decision, dict | None]:
        if not validate_risk(limit):
            return self.original, None
        old = self.original
        report = {"budget_pp": limit, "status": self.status, "nodes": self.probes}
        kept = replace(old, nodes=old.nodes + self.probes)
        if not self.candidates:
            return kept, report
        # Apply the unrounded cap, never a rounded value shown by a GUI.
        allowed = next((o for o in self.candidates if o.cost <= limit), None)
        candidate = allowed or min(self.candidates, key=lambda o: o.cost)
        cost = candidate.cost
        after = pos.play(candidate.move)
        accepted = after.play(candidate.acceptance)
        report.update(
            status="selected" if allowed else "over_budget",
            **candidate.critical.as_dict(),
            comparisons=[p.as_dict() for p in candidate.prices],
            base_move=old.move,
            base_san=pos.san(old.move),
            offer_move=candidate.move,
            offer_san=pos.san(candidate.move),
            required_pp=max(1, math.ceil(cost)),
            victim=candidate.victim,
            acceptance=after.san(candidate.acceptance),
            follow=accepted.san(candidate.follow),
        )
        if allowed:
            return Decision(
                candidate.move,
                _DEPTH,
                kept.nodes,
                candidate.prices[-1].offer,
                candidate.pv,
                "risk_offer",
            ), report
        return kept, report


def _line(search: _Search, pos: Position, move: str, depth: int):
    value, tail = search.visit(pos.play(move), depth - 1, 1, -_INF, _INF)
    return -value, (move, *tail)


def _counterplay(pos: Position, pv: tuple[str, ...]) -> bool:
    """After acceptance, require recovery at the end of the line, or an actual mate."""
    if len(pv) < 3:
        return False
    balance = 0
    for i, move in enumerate(pv):
        balance += _gain(pos, move) * (-1 if i % 2 else 1)
        pos = pos.play(move)
        if pos.repetitions > 1 or pos.outcome() == "1/2-1/2":
            return False
    if pos.outcome():
        return len(pv) % 2 == 1  # The last move was ours.
    return balance >= -1


def _plan(search: _Search, pos: Position, move: str):
    """Check all credible acceptances and show the most challenging one."""
    after = pos.play(move)
    replies = []
    for o in offers(pos, move):
        if not o.credible or o.local_loss < 2:
            continue
        score, tail = search.visit(after.play(o.reply), _DEPTH - 2, 2, -_INF, _INF)
        if not tail or not _counterplay(pos, (move, o.reply, *tail)):
            return None
        replies.append((score, o.reply, tail, o.victim))
    if not replies:
        return None
    _, reply, line, victim = min(replies)
    return reply, line[0], victim


def _repeat_or_draw(pos: Position, pv: tuple[str, ...]) -> bool:
    for move in pv:
        pos = pos.play(move)
        if pos.repetitions > 1 or pos.outcome() == "1/2-1/2":
            return True
    return False


def _viable(search: _Search, pos: Position, move: str, shallow: int) -> int | None:
    # Checkmate, stalemate, repetition and draw claims are handled before scoring.
    after = pos.play(move)
    if after.outcome() or after.repetitions > 1:
        return None
    for reply in after.legal:
        search.poll()
        if after.play(reply).outcome():
            return None
    # Fail-high scores reject the offer. Only a score strictly inside the
    # window reaches pricing, so a bound never becomes a win probability.
    floor = max(-300, shallow - 300)
    child, reply = search.visit(after, 1, 1, -_INF, 1 - floor)
    if not floor <= -child < MATE_THRESHOLD or _repeat_or_draw(after, reply):
        return None
    return -child


def _survives_forcing_replies(search: _Search, pos: Position, move: str) -> bool:
    """Check every capture, promotion and check one ply beyond the three prices.

    A sacrifice can work if taken yet allow a much stronger capture elsewhere.
    This is a veto only. A narrow search window yields bounds, not probabilities.
    """
    after = pos.play(move)
    for reply in _moves(after, tactical=True, checks=True):
        # Back to the original mover. Search to ply five, including quiet moves.
        value, _ = search.visit(after.play(reply), 3, 2, -121, -120)
        if value < -120:
            return False
    return True


def compare_offers(
    pos: Position,
    base: Decision,
    *,
    model: Predictor | None = None,
    ranker: Ranker | None = None,
    nodes: int = EXTRA_NODES,
    deadline: float | None = None,
    stop: Event | None = None,
) -> Comparison:
    """Only run after choosing the unmodified move. Do not weaken the base search."""
    if type(nodes) is not int or nodes < 0:
        raise ValueError("expected a nonnegative extra node allowance")
    if (
        pos.outcome()
        or len(pos.legal) < 2
        or pos.repetitions > 1
        or not 2 <= base.depth <= _DEPTH
        or abs(base.cp) >= MATE_THRESHOLD
        or base.reason not in {"search", "policy", "style"}
        or pos.play(base.move).outcome()
    ):
        return Comparison(base, 0, "protected")
    if not nodes:
        return Comparison(base, 0, "incomplete")
    search = _Search(min(EXTRA_NODES, nodes), deadline, stop)

    def expired():
        search.poll()
        return False

    try:
        search.poll()
        options = propose(pos, model, ranker=ranker, stop=expired)
        search.poll()
        if not options:
            return Comparison(base, 0, "no_offer")
        if any(o.move == base.move for o in options):
            return Comparison(base, 0, "already_offer")
        method = "learned" if ranker else "joint" if model else "forcing"
        shallow = base.cp if base.depth == 2 else _line(search, pos, base.move, 2)[0]
        if abs(shallow) >= MATE_THRESHOLD:
            return Comparison(base, search.nodes, "protected")
        accepted = []
        original_cp = middle = None
        for option in order(options, method)[:3]:
            move = option.move
            fast = _viable(search, pos, move, shallow)
            if fast is None:
                continue
            # A central pawn fork can look down a piece until the fourth ply.
            # Only admit these outlying shallow lines if the deeper comparison
            # recovers almost the full value. The win cap still uses all plies.
            extended = fast < max(-150, shallow - 225)
            if extended and Price(2, shallow, fast).difference > MAX_RISK:
                continue
            plan = _plan(search, pos, move)
            if not plan:
                continue
            if original_cp is None:
                original_cp, original_pv = _line(search, pos, base.move, _DEPTH)
                if (
                    abs(original_cp) >= MATE_THRESHOLD
                    or original_cp > 320
                    or _repeat_or_draw(pos, original_pv)
                ):
                    return Comparison(base, search.nodes, "protected")
            cp, line = _line(search, pos, move, _DEPTH)
            if (
                abs(cp) >= MATE_THRESHOLD
                or cp < max(-120, original_cp - 225)
                or (extended and cp < max(-70, original_cp - 35))
                or _repeat_or_draw(pos, line)
            ):
                continue
            if middle is None:
                middle = base.cp if base.depth == 3 else _line(search, pos, base.move, 3)[0]
                if abs(middle) >= MATE_THRESHOLD:
                    return Comparison(base, search.nodes, "protected")
            mid_cp, mid_line = _line(search, pos, move, 3)
            if abs(mid_cp) >= MATE_THRESHOLD or _repeat_or_draw(pos, mid_line):
                continue
            prices = (
                Price(2, shallow, fast),
                Price(3, middle, mid_cp),
                Price(4, original_cp, cp),
            )
            candidate = Candidate(move, line, prices, *plan)
            accepted.append(candidate)
            if candidate.cost == 0:
                break
        search.poll()
        if not accepted:
            return Comparison(base, search.nodes, "screened")
        # Only remove options. Do not use extra time to generate different offers
        # or spend nodes on a move which is beyond even the largest allowance.
        checked = tuple(
            c
            for c in accepted
            if c.cost > MAX_RISK or _survives_forcing_replies(search, pos, c.move)
        )
        search.poll()
        return Comparison(base, search.nodes, "compared" if checked else "refuted", checked)
    except _Interrupted:
        return Comparison(base, search.nodes, "incomplete")


def apply_risk(
    pos: Position, base: Decision, limit: int, **options
) -> tuple[Decision, dict | None]:
    """A zero allowance bypasses even candidate generation, preserving old behavior."""
    if not validate_risk(limit):
        return base, None
    return compare_offers(pos, base, **options).pick(pos, limit)
