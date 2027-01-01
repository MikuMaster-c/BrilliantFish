"""Test the five practice positions on both sides of each live decision boundary."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.resources import files
from pathlib import Path

from brilliantfish import arena
from brilliantfish.external import ExternalOpponent
from brilliantfish.fetch import digest, write_json
from brilliantfish.teacher import Stockfish

from . import risk_games as match
from .coverage_audit import fingerprint
from .temporary import assess

SEEDS = range(17101, 17117)
LIMITS = {"queen": 2, "knight": 3, "bishop": 8, "forkBlack": 16, "forkWhite": 20}
OUTCOME = {1: "win", 0.5: "draw", 0: "loss", None: "unresolved"}


def cases():
    page = files("brilliantfish").joinpath("studio.html").read_text("utf-8")
    data, _ = json.JSONDecoder().raw_decode(page.partition("const practiceLines = ")[2])
    if data.keys() != LIMITS.keys():
        raise ValueError("unknown teaching sample")
    return data


def opening(name, example):
    return arena.Opening(name, "practice", tuple(example["moves"].split()))


def inputs(runs, checkpoint):
    return match.inputs(runs, checkpoint) | dict(
        start="practice",
        seed_range=[min(SEEDS), max(SEEDS)],
        levels={name: [limit - 1, limit] for name, limit in LIMITS.items()},
        cases=fingerprint(cases()),
    )


def play(task):
    folder, checkpoint, stamp, name, sample, rating, seed = task
    path = folder / f"{name}-{rating}-{seed}.json"
    if path.exists():
        return
    book = opening(name, sample)
    color = book.position().turn
    levels = [LIMITS[name] - 1, LIMITS[name]]
    if seed % 2:
        levels.reverse()
    with ExternalOpponent(match.command(checkpoint, rating), timeout=90) as factory:
        pair = {
            str(limit): match.play_game(limit, rating, seed, color, factory(seed), book)
            for limit in levels
        }
        factory.check()
    write_json(path, dict(stamp=stamp, sha256=fingerprint(pair), games=pair))


def check(row, book, limit, rating, seed):
    match.validate(row)
    pos = book.position()
    group = arena._group(book, f"maia3-5m-{rating}", seed, 200)
    if (
        any(row[k] != v for k, v in group.items())
        or tuple(row["moves"][: len(pos.moves)]) != pos.moves
        or row["color"] != pos.turn
        or row["level"] != limit
    ):
        raise ValueError("incorrect teaching position or pairing")
    return row["trace"][0]["risk"]


def compare(before, after, sample):
    if (
        before["status"] != "over_budget"
        or after["status"] != "selected"
        or before["budget_pp"] + 1 != after["budget_pp"]
        or after["required_pp"] != after["budget_pp"]
        or any(before[k] != v for k, v in after.items() if k not in {"budget_pp", "status"})
        or sample.san(after["offer_move"]) != after["offer_san"]
    ):
        raise ValueError("expected a live price boundary with identical alternatives")


def review(folder, cfg, teacher):
    stamp = fingerprint(cfg)
    reports = {}
    row_hashes = []
    for name, item in cases().items():
        book = opening(name, item)
        pos = book.position()
        size = len(book.moves)
        limit = LIMITS[name]
        rows = {}
        example = None
        for rating in match.RATINGS:
            below, above, transitions, reactions = Counter(), Counter(), Counter(), Counter()
            for seed in SEEDS:
                path = folder / f"{name}-{rating}-{seed}.json"
                data = json.loads(path.read_bytes())
                pair = data["games"]
                if (
                    data["stamp"] != stamp
                    or fingerprint(pair) != data["sha256"]
                    or len(pair) != 2
                ):
                    raise ValueError("changed practice pair")
                row_hashes.append(data["sha256"])
                a, b = pair[str(limit - 1)], pair[str(limit)]
                before = check(a, book, limit - 1, rating, seed)
                after = check(b, book, limit, rating, seed)
                compare(before, after, pos)
                if example and example != after:
                    raise ValueError("different first decision at fixed settings")
                example = after
                taken = pos.play(after["offer_move"])
                if taken.san(item["reply"]) != after["acceptance"]:
                    raise ValueError("displayed reply does not match the actual acceptance")
                if b["moves"][size + 1] == item["reply"]:
                    reactions["took"] += 1
                    actual = taken.play(item["reply"]).san(b["moves"][size + 2])
                    reactions["played_follow"] += int(actual == after["follow"])
                lo, hi = OUTCOME[a["score"]], OUTCOME[b["score"]]
                below[lo] += 1
                above[hi] += 1
                transitions[f"{lo}_to_{hi}"] += 1
            rows[str(rating)] = dict(
                pairs=len(SEEDS),
                below=dict(below),
                above=dict(above),
                outcomes=dict(transitions),
                reactions=dict(reactions),
            )
        audits = {}
        for depth in (16, 20):
            evidence = assess(teacher, pos, example["base_move"], example["offer_move"], depth)
            audits[str(depth)] = {
                k: evidence[k] for k in ("strict", "relative_veto", "difference")
            } | {k: evidence[k]["cp"] for k in ("old_line", "new_line")}
        reports[name] = dict(
            examples=rows,
            first_move={
                k: example[k]
                for k in (
                    "base_san",
                    "offer_san",
                    "required_pp",
                    "loss_pp",
                    "acceptance",
                    "follow",
                    "comparisons",
                )
            },
            audits=audits,
        )
        print(name, example["offer_san"], rows, flush=True)
    write_json(
        folder / "summary.json",
        dict(
            config=cfg,
            rows=fingerprint(row_hashes),
            judge=teacher.name,
            engine_sha256=digest(teacher.path),
            results=reports,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--stockfish", type=Path, default=os.getenv("BRILLIANTFISH_STOCKFISH"))
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    if not args.stockfish:
        parser.error("supply the offline Stockfish reviewer")
    cfg = inputs(args.runs, args.checkpoint)
    folder = args.runs / "win-risk/studies"
    tasks = [
        (folder, args.checkpoint, fingerprint(cfg), name, item, rating, seed)
        for seed in SEEDS
        for name, item in cases().items()
        for rating in match.RATINGS
    ]
    with ProcessPoolExecutor(
        args.workers, initializer=match.init, initargs=(args.runs,)
    ) as pool:
        jobs = [pool.submit(play, task) for task in tasks]
        for i, job in enumerate(as_completed(jobs), 1):
            job.result()
            print(f"{i}/{len(tasks)} pairs", flush=True)
    if cfg != inputs(args.runs, args.checkpoint):
        raise ValueError("changed study settings")
    with Stockfish(args.stockfish, timeout=180) as teacher:
        if teacher.name != "Stockfish 19":
            raise ValueError("expected Stockfish 19")
        review(folder, cfg, teacher)


if __name__ == "__main__":
    main()
