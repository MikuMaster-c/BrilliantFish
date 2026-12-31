"""Offline experiment: look for reviewed offers on the mover's next turn.

The baseline and each best defence come from independent unrestricted single-PV
searches. MultiPV supplies alternatives. A different reply may be just as good,
and a fixed-depth best reply is not a proof of optimal play. Counts describe
only the variations inspected. There is no opponent model or move selector.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from typing import TYPE_CHECKING

from . import judge
from .rules import Position
from .teacher import Line

if TYPE_CHECKING:
    from .teacher import Stockfish


def _from_defence(reply: Line) -> Line:
    """Convert a defender score for guard comparisons only, never for display."""
    wins, draws, losses = reply.wdl
    # After our move, mate -N for the defender means we needed N+1 moves.
    mate = reply.mate
    if mate is not None:
        mate = 1 - mate if mate < 0 else -mate
    return replace(
        reply,
        cp=-reply.cp if reply.cp is not None else None,
        mate=mate,
        wdl=(losses, draws, wins),
    )


def _veto(references: tuple[Line, ...], score: Line) -> str | None:
    for ref in references:
        if reason := judge.guard(ref, score):
            return reason
    return None


def _offer_veto(
    references: tuple[Line, ...], reply: Line, line: Line, review: judge.Review
) -> str | None:
    """Guard the actual continuation and its defences against earlier searches."""
    answers = [r for r in (review.accepted, review.declined) if r]
    if reply.mate is not None:
        references = (*references, _from_defence(reply))
    for score in [line, *(_from_defence(answer) for answer in answers)]:
        if line.mate and (reason := judge.guard(line, score)):
            return reason
        # Account for the setup move when comparing a winning mate from
        # our next turn with a mate from the original root.
        if score.mate is not None and score.mate > 0:
            score = replace(score, mate=score.mate + 1)
        if reason := _veto(references, score):
            return reason
    return None


def _branch(
    engine: Stockfish,
    after: Position,
    move: str,
    reply: Line,
    *,
    best: bool,
    depth: int,
    continuations: int,
    references: tuple[Line, ...],
) -> dict:
    pos = after.play(reply.move)
    outcome = pos.outcome()
    lines = [] if outcome else engine.analyse(pos, depth=depth, multipv=continuations)
    verdicts = {}
    hits = []
    for line in lines:
        result = judge.review(engine, pos, line.move, depth=depth, lines=lines)
        verdicts[line.move] = result.verdict
        if not result.passed:
            continue

        if veto := _offer_veto(references, reply, line, result):
            verdicts[line.move] = veto
        else:
            hits.append({"uci": [move, reply.move, line.move], "review": result.as_dict()})

    return {
        "reply": reply.move,
        "best": best,
        "line": reply.as_dict(),
        "outcome": outcome,
        "legal_continuations": len(pos.legal),
        "inspected_continuations": len(lines),
        "verdicts": verdicts,
        "offers": hits,
    }


def _candidate(
    engine: Stockfish,
    pos: Position,
    line: Line,
    baseline: Line,
    top: Line,
    *,
    baseline_defence: Line | None,
    depth: int,
    replies: int,
    continuations: int,
) -> tuple[dict, Line | None]:
    after = pos.play(line.move)
    outcome = after.outcome()
    # Compare like-for-like scores in the nomination search. The same move's
    # two scores may differ without representing a loss from changing moves.
    veto = judge.guard(top, line) or judge.guard(
        baseline, baseline if line.move == baseline.move else line
    )
    references = (baseline, top, line)
    if baseline_defence:
        # Compare the alternative and the baseline at the same child budget.
        # The latter may have revealed a forced win missed at the original root.
        references += (_from_defence(baseline_defence),)
    strongest = None
    refutation = None
    ranked = []
    branches = []
    if not veto and not outcome:
        (strongest,) = engine.analyse(after, depth=depth, multipv=1)
        if replies > 1 and len(after.legal) > 1:
            ranked = engine.analyse(after, depth=depth, multipv=replies)
        for best in [strongest, *ranked[:1]]:
            if best.mate is not None and best.mate < 0:
                references += (_from_defence(best),)
        # A refutation in either unrestricted search vetoes the root, even
        # if a more cooperative reply leads to a beautiful combination.
        for reply in [strongest, *ranked]:
            veto = _veto(references, _from_defence(reply))
            if veto:
                refutation = reply.as_dict()
                break
        if not veto:
            others = [r for r in ranked if r.move != strongest.move]
            for reply in [strongest, *others[: replies - 1]]:
                branches.append(
                    _branch(
                        engine,
                        after,
                        line.move,
                        reply,
                        best=reply is strongest,
                        depth=depth,
                        continuations=continuations,
                        references=references,
                    )
                )
    report = {
        "move": line.move,
        "line": line.as_dict(),
        "rejection": veto,
        "outcome": outcome,
        "best_reply": strongest.move if strongest else None,
        "multipv_best_reply": ranked[0].move if ranked else None,
        "refutation": refutation,
        "legal_replies": len(after.legal),
        "inspected_replies": len(branches),
        "found_after_best": bool(branches[0]["offers"]) if branches else None,
        "alternative_hits": [b["reply"] for b in branches[1:] if b["offers"]],
        "branches": branches,
    }
    return report, strongest if veto is None else None


def analyse_opportunities(
    engine: Stockfish,
    pos: Position,
    *,
    depth: int = 10,
    roots: int = 3,
    replies: int = 3,
    continuations: int = 3,
) -> dict:
    """Return JSON evidence for (root move, opposing reply, reviewed next move).

    Roots include the baseline and replies include the independent best defence.
    A false hit flag means no offer was verified among the inspected moves.
    A null flag means the root was skipped. Engine errors propagate, so unfinished
    searches cannot become negative labels.
    """
    for name, value, low, high in (
        ("depth", depth, 2, 245),
        ("roots", roots, 2, 3),
        ("replies", replies, 1, 5),
        ("continuations", continuations, 2, 5),
    ):
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"{name} must be an integer in {low}..{high}")

    result = {
        "protocol": "opportunity-v1",
        "judge": judge.VERSION,
        "thresholds": asdict(judge.DEFAULT),
        "teacher": engine.name,
        "depth": depth,
        "budget": {"roots": roots, "replies": replies, "continuations": continuations},
        "fen": pos.fen,
        "start_fen": pos.start_fen,
        "moves": list(pos.moves),
        "outcome": pos.outcome(),
        "legal_roots": len(pos.legal),
        "baseline": None,
        "baseline_line": None,
        "candidates": [],
        "reply_pov": "opponent",
        "best_reply_method": "Independent unrestricted single-PV. Alternatives may be equally strong.",
        "coverage": "Searched branches only. Uninspected moves are unknown. No human probabilities.",
    }
    if result["outcome"]:
        return result

    (baseline,) = engine.analyse(pos, depth=depth, multipv=1)
    ranked = engine.analyse(pos, depth=depth, multipv=roots)
    # Preserve the baseline even when MultiPV changes its shortlist.
    shortlist = {baseline.move: baseline}
    shortlist.update((line.move, line) for line in ranked)
    result["baseline"] = baseline.move
    result["baseline_line"] = baseline.as_dict()
    baseline_defence = None
    for line in list(shortlist.values())[:roots]:
        report, defence = _candidate(
            engine,
            pos,
            line,
            baseline,
            ranked[0],
            baseline_defence=baseline_defence,
            depth=depth,
            replies=replies,
            continuations=continuations,
        )
        if line.move == baseline.move:
            baseline_defence = defence
        result["candidates"].append(report)
    return result
