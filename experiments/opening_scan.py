"""Find proposed openings independently, then review the top three legal moves."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from brilliantfish.certified import order, propose
from brilliantfish.fetch import digest, write_json
from brilliantfish.judge import review, strict_screen
from brilliantfish.matches import load_player
from brilliantfish.ranking import Ranker
from brilliantfish.rules import Position
from brilliantfish.teacher import Stockfish

from .opening_data import build_counts


def position(history):
    pos = Position()
    for move in history:
        pos = pos.play(move)
    return pos


def prepare(runs):
    rows = build_counts(runs)
    student = runs / "pilot/student/best.safetensors"
    ranker = runs / "pilot/student/ranker.json"
    net = load_player(student)
    model = Ranker.load(ranker)
    overlap = seen = 0
    for r in rows:
        pos = position(r["history"])
        if not set(r["replies"]).issubset(pos.legal):
            raise ValueError("illegal reply in opening tree")
        options = order(propose(pos, net, ranker=model), "learned")
        r["first"] = options[0].move if options else None
        r["seen"] = sorted(o.move for o in options if o.move in r["replies"])
        overlap += r["first"] in r["seen"]
        seen += len(r["seen"])
    identity = {
        "model": digest(student),
        "ranker": digest(ranker),
        "frequencies": digest(runs / "route/build.json"),
    }
    counts = {
        "positions": len(rows),
        "proposed": sum(bool(r["first"]) for r in rows),
        "seen": seen,
        "overlap": overlap,
    }
    write_json(runs / "route/proposals.json", dict(identity=identity, rows=rows, counts=counts))
    print(counts, flush=True)


def assess(sf, row):
    pos = position(row["history"])
    lines = sf.analyse(pos, depth=12, multipv=3)
    reviews = {}
    for line in lines:
        move = line.move
        if move == row["first"] or move in row["seen"]:
            result = review(sf, pos, move, lines=lines, depth=12)
            reviews[move] = {"v1": result.verdict, "strict": strict_screen(pos, result)}
    return {"history": row["history"], "top": [item.move for item in lines], "judged": reviews}


def scan(runs, engine, workers):
    route = runs / "route"
    proposals = route / "proposals.json"
    rows = json.loads(proposals.read_bytes())["rows"]
    trace = {
        "input": digest(proposals),
        "teacher": digest(engine),
        "schema": 1,
        "depth": 12,
        "multipv": 3,
    }

    def shard(slots):
        scored = []
        with Stockfish(engine, timeout=120) as sf:
            for i in slots:
                row = rows[i]
                path = route / "scan" / f"{i:05d}.json"
                if path.exists():
                    data = json.loads(path.read_bytes())
                    if data["trace"] != trace or data["case"]["history"] != row["history"]:
                        raise ValueError(f"stale record {i}")
                    case = data["case"]
                else:
                    case = assess(sf, row)
                    write_json(path, {"trace": trace, "case": case})
                scored.append((i, case))
        return scored

    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(shard, [range(j, len(rows), workers) for j in range(workers)]))
    cases = [v for i, v in sorted(item for part in parts for item in part)]
    counts = Counter()
    for case, row in zip(cases, rows, strict=True):
        for move, judged in case["judged"].items():
            counts["judged"] += 1
            counts["v1"] += judged["v1"] == "sound_offer"
            if judged["strict"] == "sound_offer":
                counts["strict"] += 1
                counts["from_ranker"] += move == row["first"]
                counts["from_games"] += move in row["seen"]
    write_json(route / "screen.json", dict(trace=trace, counts=dict(counts), cases=cases))
    print(counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stockfish", type=Path, default=os.getenv("BRILLIANTFISH_STOCKFISH"))
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--only", choices=("prepare", "scan"))
    a = parser.parse_args()
    if a.only != "scan":
        prepare(a.runs)
    if a.only != "prepare":
        if not a.stockfish:
            parser.error("supply --stockfish or BRILLIANTFISH_STOCKFISH")
        scan(a.runs, a.stockfish, a.workers)
