"""Run paired CPU games and audit the player's offers with a different engine."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from pathlib import Path

from . import arena
from .certified import make_player
from .fetch import digest, write_json
from .judge import VERSION, review
from .player import choose
from .risk import apply_risk, validate_risk
from .rules import Position
from .tactics import offers
from .teacher import Stockfish


def load_player(path: Path | None):
    if path is not None:
        import torch

        from .student import Student

        torch.set_num_threads(1)
        return Student.load(path)
    return None


def _check_path(path: Path) -> None:
    if path.suffix.lower() != ".jsonl":
        raise ValueError("expected a .jsonl transcript path")


def _check_result(row: dict) -> None:
    if row["score"] == 1 and row["reason"] in ("illegal_move", "selector_error", "timeout"):
        raise RuntimeError("cannot credit an opponent forfeit as a win")


def play_match(
    output: Path,
    *,
    weights: Path | None,
    depth: int = 2,
    nodes: int = 6000,
    n_openings: int = 10,
    seeds: tuple[int, ...] = (42,),
    opponent: str = "capture",
    command: Sequence[str] | None = None,
    max_plies: int = 200,
    proof_order: str | None = None,
    ranker: Path | None = None,
    brilliance_risk: int = 0,
    progress: Callable[[int, int], None] | None = None,
) -> dict:
    """Keep the schedule fixed. Never credit opponent setup failures as wins."""
    _check_path(output)
    validate_risk(brilliance_risk)
    if not 1 <= n_openings <= len(arena.OPENINGS):
        raise ValueError("invalid opening count")
    if not (1 <= depth <= 128 and nodes >= 1):
        raise ValueError("invalid search budget")
    if output.exists():
        raise FileExistsError(f"match file already exists: {output}")
    weights_digest = digest(weights) if weights else None
    net = load_player(weights)
    if weights and digest(weights) != weights_digest:
        raise ValueError("weights changed while loading")
    reasons, selected_depths = Counter(), Counter()
    rank_digest = digest(ranker) if ranker else None
    # A positive cap compares risk-off and risk-on under the same underlying
    # policy. Keep each player's continuation state isolated across games.
    extension = make_player(proof_order, ranker, weights)
    baseline = make_player(proof_order, ranker, weights) if brilliance_risk else None
    risk_status = Counter()
    risk_nodes = 0
    if ranker and rank_digest != digest(ranker):
        raise ValueError("ranker changed while loading")
    proof_spent = 0

    def selector(variant: str):
        player = extension if variant == "style" else baseline

        def evaluate(pos: Position) -> str:
            nonlocal proof_spent, risk_nodes
            if player:
                trial = player.decide(pos, model=net, depth=depth, nodes=nodes)
                proof_spent += trial.spent
                choice = trial.selected
            else:
                choice = choose(
                    pos,
                    model=net,
                    depth=depth,
                    nodes=nodes,
                    style=variant == "style" and not brilliance_risk,
                )
            if brilliance_risk and variant == "style":
                choice, report = apply_risk(
                    pos,
                    choice,
                    brilliance_risk,
                    model=net,
                    ranker=player.ranker if player else None,
                )
                risk_status[report["status"]] += 1
                risk_nodes += report["nodes"]
            reasons[variant, choice.reason] += 1
            selected_depths[variant, choice.depth] += 1
            return choice.move

        if player:
            evaluate.reset = player.reset
        return evaluate

    variants = {v: selector(v) for v in ("control", "style")}
    suite = arena.OPENINGS[:n_openings]

    def games():
        with ExitStack() as stack:
            external = None
            if command:
                from .external import ExternalOpponent

                if opponent in ("capture", "random"):
                    raise ValueError("give the external opponent a distinct label")
                external = stack.enter_context(ExternalOpponent(command))
                factory = external
            elif opponent in ("capture", "random"):
                factory = {"capture": arena.capture_opponent, "random": arena.random_opponent}[
                    opponent
                ]
            else:
                raise ValueError("provide a command for the selected external opponent")
            for i, row in enumerate(
                arena.paired_games(
                    variants,
                    openings=suite,
                    opponents={opponent: factory},
                    seeds=seeds,
                    max_plies=max_plies,
                ),
                start=1,
            ):
                if external:
                    external.check()
                _check_result(row)
                if progress:
                    progress(i, n_openings * len(seeds) * 4)
                yield row

    arena.write_jsonl(output, games())
    rows = list(arena.read_jsonl(output))
    report = {
        "model_sha256": weights_digest,
        "proof_order": proof_order,
        "ranker_sha256": rank_digest,
        "proof_probes": proof_spent,
        "transcript_sha256": digest(output),
        "depth": depth,
        "nodes": nodes,
        "max_plies": max_plies,
        "opponent": opponent,
        "seeds": seeds,
        "reasons": {v: {k: n for (z, k), n in reasons.items() if z == v} for v in variants},
        "depths": {
            v: {str(k): n for (z, k), n in selected_depths.items() if z == v} for v in variants
        },
        "outcomes": arena.summarize(rows),
    }
    if brilliance_risk:
        report["risk"] = {
            "budget_pp": brilliance_risk,
            "extra_nodes": risk_nodes,
            "status": dict(risk_status),
        }
    write_json(output.with_suffix(".summary.json"), report)
    return report


def _advance(pieces: dict[str, str], pos: Position, move: str) -> None:
    """Follow the identity of an offered piece even through castling."""
    src, dst = move[:2], move[2:4]
    if taken := pos.capture_square(move):
        pieces.pop(taken)
    if pos.piece(src).upper() == "K" and abs(ord(src[0]) - ord(dst[0])) == 2:
        h, t = ("h", "f") if dst[0] == "g" else ("a", "d")
        pieces[t + src[1]] = pieces.pop(h + src[1])
    pieces[dst] = pieces.pop(src) + move[4:]


def _review_row(engine: Stockfish, row: dict, depth: int, cache: dict) -> dict:
    pos = Position()
    pieces = {f + i: f + i for i in "1278" for f in "abcdefgh"}
    events = []
    seen_keys: set[str] = set()
    latest: dict[str, int] = {}
    for ply, move in enumerate(row["moves"]):
        _advance(pieces, pos, move)
        if ply >= row["opening_plies"] and pos.turn == row["color"]:
            material = offers(pos, move)
            if any(o.credible for o in material):
                # Never reuse a diagram across different histories.
                key = pos.moves + (move,)
                if key not in cache:
                    cache[key] = review(engine, pos, move, depth=depth, evidence=material)
                audit = cache[key]
                ids = sorted({pieces[o.square] for o in material if o.credible})
                # One event per decision. A re-offer of a piece on either of
                # the next two own turns, or the same root, earns no new credit.
                repeated = pos.key in seen_keys or any(
                    ply - latest.get(i, -10) <= 4 for i in ids
                )
                if audit.passed:
                    seen_keys.add(pos.key)
                    latest.update({i: ply for i in ids})
                events.append(
                    {
                        "ply": ply,
                        "ids": ids,
                        "counted": audit.passed and not repeated,
                        "fen": pos.fen,
                        **audit.as_dict(),
                    }
                )
        pos = pos.play(move)
    return {
        "id": row["id"],
        "variant": row["variant"],
        "verified": sum(e["passed"] for e in events),
        "distinct": sum(e["counted"] for e in events),
        "events": events,
    }


def inspect_match(
    path: Path,
    engine: Stockfish,
    *,
    depth: int = 12,
    progress: Callable[[int, int], None] | None = None,
) -> dict:
    """Independently review all played decisions. Count local proxy events only."""
    _check_path(path)
    if depth < 2:
        raise ValueError("audit depth must be at least two")
    original = digest(path)
    rows = list(arena.read_jsonl(path))
    cache, summaries = {}, []
    for i, row in enumerate(rows, start=1):
        _check_result(row)
        summaries.append(_review_row(engine, row, depth, cache))
        if progress:
            progress(i, len(rows))
    if digest(path) != original:
        raise ValueError("transcript changed during review")
    counts = {row["id"]: row["distinct"] for row in summaries}
    report = {
        "transcript_sha256": original,
        "teacher": engine.name,
        "engine_sha256": digest(engine.path),
        "depth": depth,
        "protocol": VERSION,
        "roots_checked": len(cache),
        "decisions": sum(r["decisions"] for r in rows),
        "raw": {
            v: sum(s["verified"] for s in summaries if s["variant"] == v)
            for v in ("control", "style")
        },
        "outcomes": arena.summarize(rows, style_counts=counts),
    }
    write_json(path.with_suffix(f".d{depth}.events.json"), summaries)
    write_json(path.with_suffix(f".d{depth}.audit.json"), report)
    return report
