"""Recompute every decision after adding the veto. Rematch only on actual changes."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from brilliantfish import arena, practice
from brilliantfish.external import ExternalOpponent
from brilliantfish.fetch import write_json
from brilliantfish.teacher import Stockfish

from . import risk_games as match
from . import risk_studies as studies
from .coverage_audit import fingerprint
from .risk_audit import RECOVERY_SELECTOR


def recompute(game, opening, rating, restart):
    match.validate(game)
    level, color, seed = game["level"], game["color"], game["seed"]
    group = arena._group(opening, f"maia3-5m-{rating}", seed, 200)
    if any(game[k] != v for k, v in group.items()):
        raise ValueError("different match parameters")
    trace = []
    server = match.server
    for pos, move in arena.decisions(game):
        result = practice._turn(
            dict(
                human="b" if color == "w" else "w",
                play=True,
                mode="control",
                moves=list(pos.moves),
                brilliance_risk=level,
            ),
            server.model,
            server.proof,
        )
        decision = result["decision"]
        trace.append(decision)
        if decision["move"] == move:
            continue
        if level == 0 or game["trace"][len(trace) - 1]["reason"] != "risk_offer":
            raise ValueError("a veto cannot add a new offer on a previously ordinary turn")
        replayed = match.play_game(level, rating, seed, color, restart(seed), opening)
        if (
            replayed["moves"][: len(pos.moves)] != list(pos.moves)
            or replayed["trace"][: len(trace)] != trace
        ):
            raise ValueError("different prefix in paired replay")
        return replayed, len(trace)
    kept = game | {"trace": trace}
    match.validate(kept)
    return kept, 0


def replay(task):
    source, dest, checkpoint, initial, revised, key, example, rating, seed = task
    name = (f"{key}-" if key else "") + f"{rating}-{seed}.json"
    path = dest / name
    old = json.loads((source / name).read_bytes())
    if old["stamp"] != initial or fingerprint(old["games"]) != old["sha256"]:
        raise ValueError("inconsistent source pair")
    if path.exists():
        saved = json.loads(path.read_bytes())
        if (
            saved["stamp"] != revised
            or saved["source"] != old["sha256"]
            or fingerprint(saved["games"]) != saved["sha256"]
        ):
            raise ValueError("stale replay")
        return saved["counts"]
    opening = studies.opening(key, example) if key else arena.OPENINGS[0]
    original = old["games"]
    entries = original.items() if key else enumerate(original)
    games = {}
    counts = dict(games=0, rematches=0, decisions=0, checked_prefix=0)
    with ExternalOpponent(match.command(checkpoint, rating), timeout=90) as factory:
        for label, game in entries:
            if seed != game["seed"]:
                raise ValueError("inconsistent seed")
            result, n = recompute(game, opening, rating, factory)
            games[label] = result
            counts["games"] += 1
            counts["decisions"] += result["decisions"]
            counts["checked_prefix"] += n or result["decisions"]
            counts["rematches"] += bool(n)
        factory.check()
    rows = games if key else list(games.values())
    write_json(
        path,
        dict(
            stamp=revised,
            source=old["sha256"],
            games=rows,
            sha256=fingerprint(rows),
            counts=counts,
        ),
    )
    return counts


def run(args):
    is_study = args.suite == "studies"
    module = studies if is_study else match
    config = module.inputs(args.runs, args.checkpoint)
    expected = config | {
        "programs": config["programs"] | {"brilliantfish.risk": RECOVERY_SELECTOR}
    }
    source = args.runs / "win-risk" / args.suite
    summary = json.loads((source / "summary.json").read_bytes())
    if summary["config"] != expected or config == expected:
        raise ValueError("replay only the frozen recovery variant with a new selector")
    dest = source / config["programs"]["brilliantfish.risk"]
    samples = studies.cases() if is_study else {"": None}
    jobs = [
        (
            source,
            dest,
            args.checkpoint,
            fingerprint(expected),
            fingerprint(config),
            key,
            example,
            rating,
            seed,
        )
        for seed in module.SEEDS
        for key, example in samples.items()
        for rating in match.RATINGS
    ]
    counts = {}
    with ProcessPoolExecutor(
        args.workers, initializer=match.init, initargs=(args.runs,)
    ) as pool:
        results = [pool.submit(replay, job) for job in jobs]
        for i, future in enumerate(as_completed(results), 1):
            for metric, n in future.result().items():
                counts[metric] = counts.get(metric, 0) + n
            if i % 8 == 0:
                print(f"{i}/{len(jobs)}", counts, flush=True)
    if module.inputs(args.runs, args.checkpoint) != config:
        raise ValueError("replay inputs changed")
    with Stockfish(args.stockfish, timeout=180) as teacher:
        if teacher.name != "Stockfish 19":
            raise ValueError("expected Stockfish 19")
        module.review(dest, config, teacher)
    final = json.loads((dest / "summary.json").read_bytes())
    write_json(
        dest / "verified.json",
        dict(
            suite=args.suite,
            source=summary["rows"],
            rows=final["rows"],
            **counts,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["confirmation", "studies"])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--stockfish", type=Path, default=os.getenv("BRILLIANTFISH_STOCKFISH"))
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    if not args.stockfish:
        parser.error("supply the offline Stockfish reviewer")
    run(args)
