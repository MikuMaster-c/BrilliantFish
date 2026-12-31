"""Blind, stratified CPU follow-up on independent mother games, see extension-plan.md."""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from itertools import groupby
from pathlib import Path

from brilliantfish.fetch import SOURCES, digest, fetch_samples, write_bytes, write_json
from brilliantfish.judge import VERSION, review
from brilliantfish.prepare import canonical, restore, to_record
from brilliantfish.rules import Position
from brilliantfish.sources import SourceStats, iter_game_decisions, iter_puzzles
from brilliantfish.tactics import offers
from brilliantfish.teacher import Stockfish

SEED = 4137
MONTHS = {"dev": "2026-10", "confirm": "2026-09"}
CAP = {"offer": 512, "ordinary": 512, "themed": 512, "other": 128}


def read(path):
    with path.open(encoding="utf8") as stream:
        for row in stream:
            yield json.loads(row)


def write_rows(path, rows):
    data = (json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in rows)
    write_bytes(path, "".join(data).encode())


def draw(path, groups, keys, stage, *, puzzles):
    """A single observation per game. Keep the two strata mutually exclusive."""
    stats = SourceStats()
    stream = (
        iter_puzzles(path, stats=stats) if puzzles else iter_game_decisions(path, stats=stats)
    )
    counts = Counter()
    available = Counter()
    buckets = {s: [] for s in CAP}
    rng = {s: random.Random(f"{SEED}:{stage}:{s}") for s in CAP}
    seen = set()
    for game, seq in groupby(stream, key=lambda s: s.group):
        options = list(seq)
        if game in seen or game in groups:
            continue
        seen.add(game)
        choices = [
            s
            for s in options
            if len(s.position.legal) > 1
            and not s.position.outcome()
            and canonical(s.position) not in keys
        ]
        if not choices:
            continue
        counts.update(games=1, decisions=len(choices))
        if puzzles:
            stratum = "themed" if "sacrifice" in choices[0].tags else "other"
        else:
            credible = [
                s for s in choices if any(o.credible for o in offers(s.position, s.move))
            ]
            counts.update(credible_decisions=len(credible))
            stratum = "offer" if credible else "ordinary"
            choices = credible or choices
        selected = random.Random(f"{SEED}:{game}").choice(choices)
        bucket = buckets[stratum]
        available[stratum] += 1
        # Go a little past each quota to replace transpositions deterministically.
        if len(bucket) < CAP[stratum] + 64:
            bucket.append(selected)
        else:
            i = rng[stratum].randrange(available[stratum])
            if i < len(bucket):
                bucket[i] = selected
    rows = []
    for stratum, bucket in buckets.items():
        rng[stratum].shuffle(bucket)
        n = 0
        for s in bucket:
            key = canonical(s.position)
            if key in keys or s.group in groups:
                continue
            keys.add(key)
            groups.add(s.group)
            rows.append({**to_record(s, SEED), "stratum": stratum, "split": stage})
            n += 1
            if n >= CAP[stratum]:
                break
    print(stage, path.name, counts, available, flush=True)
    return rows, {
        "sha256": digest(path),
        "records": stats.as_dict(),
        "eligible": dict(counts),
        "strata": dict(available),
    }


def prepare(base):
    raw = base / "raw"
    fetch_samples(raw, extension=True)
    puzzles = raw / "puzzles.part.zst"
    if digest(puzzles) != SOURCES["puzzles"][1]:
        raise ValueError("unexpected puzzle snapshot")
    groups, keys = set(), set()
    for record in read(base / "pilot" / "positions.jsonl"):
        groups.add(record["group"])
        keys.add(canonical(Position(record["fen"])))
    for sample in iter_puzzles(puzzles, limit=1000):
        groups.add(sample.group)
        keys.add(canonical(sample.position))
    for stage, month in MONTHS.items():
        path = base / stage / "challenge.jsonl"
        records, report = draw(
            raw / f"standard-{month}.part.zst", groups, keys, stage, puzzles=False
        )
        extra, pr = draw(puzzles, groups, keys, stage, puzzles=True)
        records.extend(extra)
        random.Random(f"{SEED}:{stage}").shuffle(records)
        write_rows(path, records)
        write_json(
            path.with_suffix(".manifest.json"),
            {
                "month": month,
                "seed": SEED,
                "sha256": digest(path),
                "games": report,
                "puzzles": pr,
                "selected": dict(Counter(r["stratum"] for r in records)),
            },
        )
        print(stage, path, len(records), flush=True)


def annotate(base, engine, depth):
    path = base / "challenge.jsonl"
    origin = {
        "engine": engine.name,
        "executable_sha256": digest(engine.path),
        "depth": depth,
        "protocol": VERSION,
        "input": digest(path),
    }
    folder = base / f"assessment-d{depth}"
    meta = folder / "origin.json"
    if meta.exists() and json.loads(meta.read_bytes()) != origin:
        raise ValueError("new samples or engine, use a separate run")
    write_json(meta, origin)
    output = base / f"reviewed-d{depth}.jsonl"
    result = []
    counts = Counter()
    for i, r in enumerate(read(path)):
        if i % 100 == 0:
            print(base.name, i, flush=True)
        dest = folder / f"{i:05d}.json"
        if not dest.exists():
            pos = restore(r)
            lines = engine.analyse(pos, depth=depth)
            reviews = {
                c.move: review(engine, pos, c.move, depth=depth, lines=lines) for c in lines
            }
            if r["stratum"] == "offer" and r["played"] not in reviews:
                reviews[r["played"]] = review(engine, pos, r["played"], depth=depth)
            notes = {
                "ranked": [c.as_dict() for c in lines],
                "audits": {m: a.as_dict() for m, a in reviews.items()},
            }
            write_json(dest, notes)
        else:
            notes = json.loads(dest.read_bytes())
        hits = [m for m, a in notes["audits"].items() if a["passed"]]
        counts[r["stratum"], "positions"] += 1
        counts[r["stratum"], "with_hit"] += bool(hits)
        counts[r["stratum"], "played_hit"] += r["played"] in hits
        counts[r["stratum"], "only_extra"] += bool(hits) and not any(
            c["move"] in hits for c in notes["ranked"]
        )
        result.append({**r, **notes})
    write_rows(output, result)
    report = {
        **origin,
        "sha256": digest(output),
        "counts": {".".join(k): v for k, v in counts.items()},
    }
    write_json(output.with_suffix(".manifest.json"), report)
    print(report)


def middle(base):
    raw = base / "raw"
    fetch_samples(raw, extension=True)
    groups, keys = set(), set()
    for origin in [
        base / "pilot/positions.jsonl",
        base / "dev/challenge.jsonl",
        base / "confirm/challenge.jsonl",
    ]:
        for r in read(origin):
            groups.add(r["group"])
            keys.add(canonical(Position(r["fen"])))
    for sample in iter_puzzles(raw / "puzzles.part.zst", limit=1000):
        groups.add(sample.group)
        keys.add(canonical(sample.position))
    for stage, month in [("aug", "2026-08"), ("jul", "2026-07")]:
        path = base / stage / "challenge.jsonl"
        records, report = draw(
            raw / f"standard-{month}.part.zst", groups, keys, stage, puzzles=False
        )
        random.Random(f"{SEED}:{stage}").shuffle(records)
        write_rows(path, records)
        write_json(
            path.with_suffix(".manifest.json"),
            {
                "month": month,
                "seed": SEED,
                "sha256": digest(path),
                "games": report,
                "selected": dict(Counter(r["stratum"] for r in records)),
            },
        )
        print(stage, len(records), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "dev", "confirm", "middle", "aug", "jul"])
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--depth", type=int, default=12)
    parser.add_argument("--stockfish", type=Path, default=os.getenv("BRILLIANTFISH_STOCKFISH"))
    args = parser.parse_args()
    if args.stage == "middle":
        middle(args.runs)
    elif args.stage == "prepare":
        prepare(args.runs)
    else:
        if not args.stockfish:
            parser.error("supply --stockfish or BRILLIANTFISH_STOCKFISH")
        with Stockfish(args.stockfish, timeout=120) as sf:
            annotate(args.runs / args.stage, sf, args.depth)
