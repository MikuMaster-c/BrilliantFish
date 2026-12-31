"""Deeper, still fallible review. Keep per-move records local and separate from training."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from brilliantfish.fetch import digest, write_json
from brilliantfish.judge import VERSION, review
from brilliantfish.prepare import restore
from brilliantfish.teacher import EngineError, Stockfish


def select_rows(path):
    count = Counter()
    with path.open(encoding="utf-8") as file:
        for index, text in enumerate(file):
            row = json.loads(text)
            source = row["source"]
            if row["candidates"][0]["depth"] == 9:
                # Exploratory check for missed candidates outside the shallow shortlist.
                count[source, "omitted"] += 1
                if count[source, "omitted"] <= 128:
                    yield index, row, None
                continue
            for candidate in row["candidates"]:
                reason = candidate["reason"]
                if reason in (
                    "no_offer",
                    "uncertain_exchange",
                    "recovers_material",
                    "already_hanging",
                ):
                    continue
                count[source, reason] += 1
                if (
                    reason in ("sound_offer", "defence_disagrees")
                    or count[source, reason] <= 32
                ):
                    yield index, row, candidate


def flags(pos, result):
    taken = [o for o in result.evidence if o.credible]
    after = pos.play(result.move)
    return {
        "has_net_risk": any(o.local_loss >= 2 for o in taken),
        "mating_recapture_only": bool(taken)
        and all(
            o.mate_move and o.mate_move[2:4] == o.square and o.local_loss < 2 for o in taken
        ),
        "allows_immediate_draw": any(after.play(o.reply).outcome() == "1/2-1/2" for o in taken),
        "root_mate": any(
            line.move == result.move and line.mate and line.mate > 0 for line in result.lines
        ),
    }


def run(path, folder, engine, depth):
    fingerprint = {
        "teacher": engine.name,
        "engine_sha256": digest(engine.path),
        "depth": depth,
        "input": digest(path),
        "protocol": VERSION,
        "schema": 1,
    }
    target = folder / f"d{depth}-records"
    manifest = target / "origin.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf8")) != fingerprint:
        raise ValueError("use a fresh output directory for the new audit")
    write_json(manifest, fingerprint)
    results = defaultdict(Counter)
    markers = defaultdict(Counter)
    omitted = defaultdict(Counter)
    skipped = []
    n = 0
    for n, (index, row, candidate) in enumerate(select_rows(path), start=1):
        if n == 1 or n % 100 == 0:
            print(n, flush=True)
        source = row["source"]
        move = candidate["move"] if candidate else "screen"
        dest = target / f"{index:06d}-{move}.json"
        if not dest.exists():
            pos = restore(row)
            if candidate is None:
                lines = engine.analyse(pos, depth=depth)
                reviews = [
                    review(engine, pos, line.move, lines=lines, depth=depth) for line in lines
                ]
                data = {
                    "changed_first": lines[0].move != row["candidates"][0]["move"],
                    "reviews": [r.as_dict() for r in reviews],
                }
            else:
                try:
                    result = review(engine, pos, move, depth=depth)
                except EngineError as exc:
                    if "timed out" not in str(exc):
                        raise
                    skipped.append([index, move])
                    print("timeout", index, move, flush=True)
                    engine.close()
                    engine.__enter__()
                    continue
                data = {"review": result.as_dict(), "flags": flags(pos, result)}
            write_json(dest, data)
        else:
            data = json.loads(dest.read_text(encoding="utf8"))
        if candidate is None:
            omitted[source].update(
                n=1,
                changed_first=int(data["changed_first"]),
                new_hits=sum(r["passed"] for r in data["reviews"]),
            )
            continue
        reason = candidate["reason"]
        verdict = data["review"]["verdict"]
        for name in (source, "total"):
            results[name, reason][verdict] += 1
            if reason == "sound_offer":
                markers[name, "initial"].update({k: int(v) for k, v in data["flags"].items()})
                if verdict == "sound_offer":
                    markers[name, "retained"].update(
                        {k: int(v) for k, v in data["flags"].items()}
                    )
    report = {
        **fingerprint,
        "scheduled": n,
        "cases": n - len(skipped),
        "timeouts": skipped,
        "d9_rescan": dict(omitted),
        "counts": {f"{s}.{r}": dict(c) for (s, r), c in sorted(results.items())},
        "positive_flags": {f"{s}.{r}": dict(c) for (s, r), c in sorted(markers.items())},
    }
    write_json(folder / f"recheck-d{depth}.json", report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stockfish", type=Path, default=os.getenv("BRILLIANTFISH_STOCKFISH"))
    parser.add_argument("--pilot", type=Path, default=Path("runs/pilot"))
    parser.add_argument("--depth", type=int, default=16)
    args = parser.parse_args()
    if args.stockfish is None:
        parser.error("supply --stockfish or BRILLIANTFISH_STOCKFISH")
    with Stockfish(args.stockfish, timeout=120) as engine:
        run(args.pilot / "labels.jsonl", args.pilot, engine, args.depth)
