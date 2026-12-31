"""Look one own turn ahead on the reserved puzzle prefix and a fixed match replay."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from brilliantfish.arena import read_jsonl
from brilliantfish.fetch import SOURCES, digest, write_json
from brilliantfish.judge import review
from brilliantfish.opportunity import analyse_opportunities
from brilliantfish.rules import Position
from brilliantfish.sources import iter_puzzles
from brilliantfish.teacher import Stockfish


def puzzles(path):
    if digest(path) != SOURCES["puzzles"][1]:
        raise ValueError("unexpected puzzle snapshot")
    counts = Counter()
    for sample in iter_puzzles(path, limit=1000):
        if len(sample.position.moves) != 1:
            continue
        group = "sacrifice" if "sacrifice" in sample.tags else "other"
        if counts[group] < 48:
            counts[group] += 1
            yield group, sample.position, sample.move


def games(path):
    for game in read_jsonl(path):
        if game["variant"] != "control":
            continue
        pos = Position()
        for i, move in enumerate(game["moves"]):
            if i >= game["opening_plies"] and game["color"] == pos.turn:
                yield game["opponent"], pos, move
            pos = pos.play(move)


def run(path, output, engine, depth, matches):
    tally = defaultdict(Counter)
    source = games if matches else puzzles
    hits = []
    for i, (group, pos, played) in enumerate(source(path), 1):
        if i % 25 == 0:
            print(group, i, flush=True)
        counts = tally[group]
        lines = engine.analyse(pos, depth=depth)
        choices = [
            c.move
            for c in lines
            if review(engine, pos, c.move, depth=depth, lines=lines).passed
        ]
        counts.update(
            n=1,
            direct=int(bool(choices)),
            direct_played=int(played in choices),
            played_first=int(lines[0].move == played),
        )
        if matches:
            if choices:
                hits.append(
                    {"fen": pos.fen, "played": played, "group": group, "choices": choices}
                )
            continue
        evidence = analyse_opportunities(engine, pos, depth=depth)
        options = evidence["candidates"]
        best = [c for c in options if c["found_after_best"]]
        other = [c for c in options if c["alternative_hits"]]
        baseline = evidence["baseline"]
        counts.update(
            roots=len(options),
            roots_searched=sum(bool(c["branches"]) for c in options),
            reply_branches=sum(c["inspected_replies"] for c in options),
            found_after_best=int(bool(best)),
            only_after_alternative=int(bool(other and not best)),
            baseline_after_best=int(any(c["move"] == baseline for c in best)),
            added_by_alternative=int(bool(best) and all(c["move"] != baseline for c in best)),
            direct_or_after_best=int(bool(choices or best)),
            best_setup_is_solution=int(any(c["move"] == played for c in best)),
        )
        if choices or best or other:
            hits.append(
                {"group": group, "played": played, "choices": choices, "evidence": evidence}
            )
    report = {
        "sha256": digest(path),
        "engine": engine.name,
        "depth": depth,
        "mode": "match_shortlist" if matches else "puzzle_continuations",
        "counts": {k: dict(v) for k, v in tally.items()},
    }
    write_json(output.with_suffix(".hits.json"), hits)
    write_json(output, report)
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stockfish", type=Path, default=os.getenv("BRILLIANTFISH_STOCKFISH"))
    parser.add_argument("--pilot", type=Path, default=Path("runs/pilot"))
    parser.add_argument("--puzzles", type=Path, default=Path("runs/raw/puzzles.part.zst"))
    parser.add_argument("--match", type=Path)
    parser.add_argument("--depth", type=int)
    args = parser.parse_args()
    if not args.stockfish:
        parser.error("supply --stockfish or BRILLIANTFISH_STOCKFISH")
    with Stockfish(args.stockfish) as sf:
        if args.match:
            depth = args.depth or 12
            run(
                args.match,
                args.pilot / f"{args.match.stem}.shortlist-d{depth}.json",
                sf,
                depth,
                True,
            )
        else:
            depth = args.depth or 10
            run(args.puzzles, args.pilot / f"opportunities-d{depth}.json", sf, depth, False)
