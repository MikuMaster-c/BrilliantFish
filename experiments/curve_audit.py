"""Independently review all April roots at which any deployed decision differed."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from queue import SimpleQueue

from brilliantfish.fetch import digest
from brilliantfish.prepare import restore
from brilliantfish.teacher import Stockfish

from .coverage_audit import DEPTH, assess, cached, code_pins, fingerprint
from .curve_predict import METHODS, origin
from .curve_train import freeze, read


def inputs(runs):
    root = runs / "curve"
    output = root / "predictions.jsonl"
    meta = read(output.with_suffix(".manifest.json"))
    if meta["sha256"] != digest(output) or meta["inputs"] != origin(runs):
        raise ValueError("prediction provenance")
    with (root / "panel.jsonl").open("rb") as fd, output.open("rb") as pp:
        pairs = [(json.loads(a), json.loads(b)) for a, b in zip(fd, pp, strict=True)]
    if Counter(r["stratum"] for r, _ in pairs) != meta["counts"]:
        raise ValueError("prediction stratum counts")
    return meta["sha256"], pairs


def moves_for(pred):
    if set(pred["trials"]) != set(METHODS):
        raise ValueError("unexpected methods")
    moves = sorted({d["move"] for d in pred["trials"].values()})
    if not set(moves).issubset(pred["legal"]):
        raise ValueError("bad selection")
    return moves


def run(runs, engine, workers):
    sha, pairs = inputs(runs)
    todo = {i: moves for i, (_, pred) in enumerate(pairs) if len(moves := moves_for(pred)) > 1}
    folder = runs / "curve/d16"
    protocol = dict(
        predictions=sha, teacher=digest(engine), depth=DEPTH, coverage_code=code_pins()
    )
    freeze(folder / "origin.json", protocol)
    queue = SimpleQueue()
    print("changed roots", len(todo), flush=True)

    def check(job):
        i, moves = job
        sample = pairs[i][0]

        def examine():
            sf = queue.get()
            try:
                return assess(sf, restore(sample), moves)
            finally:
                queue.put(sf)

        stamp = fingerprint([protocol, i, moves])
        row = cached(folder / f"{i:04d}.json", stamp, examine)
        if set(row["data"]["audits"]) != set(moves):
            raise ValueError("unreviewed move")
        return row["sha256"]

    results = {}
    with ExitStack() as stack:
        for _ in range(workers):
            sf = stack.enter_context(Stockfish(engine, timeout=180))
            if sf.name != "Stockfish 19":
                raise ValueError("expected Stockfish 19")
            queue.put(sf)
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=workers))
        for k, (i, code) in enumerate(zip(todo, pool.map(check, todo.items()), strict=True), 1):
            results[str(i)] = code
            if k % 25 == 0 or k == len(todo):
                print(k, flush=True)
    if (
        digest(engine) != protocol["teacher"]
        or inputs(runs)[0] != sha
        or code_pins() != protocol["coverage_code"]
    ):
        raise ValueError("sources changed during audit")
    freeze(folder / "manifest.json", {"origin": protocol, "rows": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--stockfish", type=Path, default=os.getenv("BRILLIANTFISH_STOCKFISH"))
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=3)
    args = parser.parse_args()
    if not args.stockfish:
        parser.error("supply --stockfish or BRILLIANTFISH_STOCKFISH")
    run(args.runs, args.stockfish, args.workers)
