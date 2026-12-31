"""Reassess frozen first proposals and final moves on a common depth-16 panel.

See docs/research/coverage-plan.md. This is a post-hoc diagnostic. It never
refits a model, runs a player, changes the d12 audit, or assigns a benefit to
an unplayed move. Each independent UCI worker is single-threaded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from queue import SimpleQueue
from time import monotonic

from brilliantfish import fetch, judge, prepare, rules, tactics, teacher
from brilliantfish.certified import ORDERS

FROZEN = "cf177eca834f0eb724266081ac84151074200053fdce0242289eda270269f418"
STRATA = {"themed": 512, "offer": 512, "ordinary": 512, "other": 128}
DEPTH = 16
HASH_MB = 16
HIT = "sound_offer"


def fingerprint(data) -> str:
    payload = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def code_pins():
    files = [
        Path(__file__),
        *(Path(m.__file__) for m in (fetch, judge, prepare, rules, tactics, teacher)),
    ]
    # Checkouts may differ only in LF/CRLF. No absolute paths in the report.
    return {
        p.name: hashlib.sha256(p.read_text(encoding="utf8").encode()).hexdigest() for p in files
    }


def frozen(base: Path):
    predictions = base / "ranked-predictions.json"
    source = base / "challenge.jsonl"
    data = predictions.read_bytes()
    if hashlib.sha256(data).hexdigest() != FROZEN:
        raise ValueError("prediction file does not match the predeclared snapshot")
    p = json.loads(data)
    rows = source.read_bytes()
    if hashlib.sha256(rows).hexdigest() != p["params"]["source"]:
        raise ValueError("prediction/source mismatch")
    jobs = list(zip(map(json.loads, rows.splitlines()), p["rows"], strict=True))
    if Counter(r["stratum"] for r, _ in jobs) != STRATA:
        raise ValueError("unexpected stratum counts")
    return p["params"], jobs


def choices(prediction):
    """Only this function and aggregation know which method proposed a move."""
    orders = prediction["orders"]
    if set(orders) != set(ORDERS):
        raise ValueError("missing or unknown method")
    options = {item["move"] for item in prediction["options"]}
    first, final = {}, {"base": prediction["base"]["move"]}
    for key in ORDERS:
        rank = orders[key]["ranking"]
        if set(rank) != options or len(rank) != len(options):
            raise ValueError("different proposal support")
        first[key] = rank[0] if rank else None
        final[key] = orders[key]["move"]
    moves = sorted((set(first.values()) | set(final.values())) - {None})
    return first, final, moves


def assess(engine, pos, moves):
    """The examiner sees only a position and de-duplicated UCI moves."""
    if not moves or not set(moves).issubset(pos.legal) or pos.outcome():
        raise ValueError("expected live position and legal proposals")
    initial = engine.analyse(pos, depth=DEPTH, multipv=3)
    pool = sorted(set(moves) | {line.move for line in initial})
    lines = engine.analyse(pos, depth=DEPTH, multipv=len(pool), moves=pool)
    if sorted(line.move for line in lines) != pool:
        raise ValueError("incomplete common-root assessment")
    verdicts = {}
    for move in sorted(set(moves)):
        result = judge.review(engine, pos, move, depth=DEPTH, lines=lines, explain=True)
        data = result.as_dict()
        del data["root"]  # shared by all verdicts below
        data["strict"] = judge.strict_screen(pos, result)
        verdicts[move] = data
    return {
        "initial": [line.as_dict() for line in initial],
        "root": [line.as_dict() for line in lines],
        "audits": verdicts,
    }


def cached(path: Path, pin: str, compute):
    """Cache only complete rows with matching inputs and intact content."""
    if path.exists():
        try:
            row = json.loads(path.read_bytes())
            if row["pin"] == pin and row["sha256"] == fingerprint(row["data"]):
                return row
        except (ValueError, TypeError, KeyError):
            pass
    data = compute()
    row = {"pin": pin, "sha256": fingerprint(data), "data": data}
    fetch.write_json(path, row)
    return row


def paired(left, right):
    """Pairs follow the same position order. Null means no proposal on either side."""
    out = Counter(both=0, left_only=0, right_only=0, neither=0, skipped=0, same_move=0)
    for (a, x), (b, y) in zip(left, right, strict=True):
        if a is None or b is None:
            if a != b:
                raise ValueError("mismatched proposal support")
            out["skipped"] += 1
            continue
        out["same_move"] += int(a == b)
        if x and y:
            out["both"] += 1
        elif x:
            out["left_only"] += 1
        elif y:
            out["right_only"] += 1
        else:
            out["neither"] += 1
    out["numerator"] = out["left_only"] - out["right_only"]
    out["denominator"] = len(left) - out["skipped"]
    return dict(out)


def summarize(samples, field):
    """Tabulate all first/final selections and paired differences within a stratum."""
    first = {k: [] for k in ORDERS}
    final = {k: [] for k in ("base", *ORDERS)}
    counts = Counter()
    for f, s, audits in samples:
        counts.update(positions=1, unique_moves=len(audits))
        for group, picks in ((first, f), (final, s)):
            for method, move in picks.items():
                group[method].append((move, move is not None and audits[move][field] == HIT))
    out = dict(counts)
    for name, group in (("first", first), ("final", final)):
        out[name] = {
            key: {
                "count": sum(m is not None for m, _ in entries),
                "absent": sum(m is None for m, _ in entries),
                "hits": sum(hit for _, hit in entries),
            }
            for key, entries in group.items()
        }
        out[name + "_learned_vs"] = {
            k: paired(group["learned"], v) for k, v in group.items() if k != "learned"
        }
    out["final_vs_base"] = {k: paired(final[k], final["base"]) for k in ORDERS}
    return out


def run(base: Path, executable: Path, workers: int):
    if not 1 <= workers <= 16:
        raise ValueError("use 1..16 workers")
    params, jobs = frozen(base)
    folder = base / "coverage-d16"
    meta = folder / "origin.json"
    protocol = {
        "source": params["source"],
        "predictions_sha256": FROZEN,
        "params": params,
        "engine": "Stockfish 19",
        "executable_sha256": fetch.digest(executable),
        "depth": DEPTH,
        "threads_per_engine": 1,
        "hash_mb": HASH_MB,
        "protocol": judge.VERSION,
        "fastchess": version("fastchess"),
        "code_sha256": code_pins(),
    }
    if meta.exists():
        if json.loads(meta.read_bytes()) != protocol:
            raise ValueError("different coverage inputs or code, use a separate run")
    else:
        fetch.write_json(meta, protocol)
    stamp = fingerprint(protocol)
    engines = SimpleQueue()
    groups = {key: [] for key in STRATA}
    results = {}
    start = monotonic()

    def evaluate(index):
        row, pred = jobs[index]
        first, final, moves = choices(pred)
        pin = fingerprint([stamp, index, row, moves])
        path = folder / f"{index:05d}.json"

        def compute():
            pos = prepare.restore(row)
            engine = engines.get()
            try:
                return assess(engine, pos, moves)
            finally:
                engines.put(engine)

        block = cached(path, pin, compute)
        audits = block["data"]["audits"]
        if set(audits) != set(moves):
            raise ValueError("incomplete cached audit")
        return index, block["sha256"], (first, final, audits)

    with ExitStack() as stack:
        for _ in range(workers):
            engine = stack.enter_context(
                teacher.Stockfish(executable, timeout=180, hash_mb=HASH_MB)
            )
            if engine.name != protocol["engine"]:
                raise ValueError("expected Stockfish 19")
            engines.put(engine)
        executor = stack.enter_context(ThreadPoolExecutor(max_workers=workers))
        pending = [executor.submit(evaluate, i) for i in range(len(jobs))]
        try:
            for n, future in enumerate(as_completed(pending), 1):
                idx, sha, samples = future.result()
                results[idx] = sha
                groups[jobs[idx][0]["stratum"]].append(samples)
                if n in (1, 12, 30, len(jobs)) or n % 100 == 0:
                    print(f"{n}/{len(jobs)} in {monotonic() - start:.1f}s", flush=True)
        except BaseException:
            for task in pending:
                task.cancel()
            raise

    if len(results) != len(jobs) or any(len(groups[k]) != n for k, n in STRATA.items()):
        raise ValueError("incomplete audit")
    if (
        protocol["code_sha256"] != code_pins()
        or fetch.digest(executable) != protocol["executable_sha256"]
    ):
        raise ValueError("engine or scorer changed during review")
    if frozen(base) != (params, jobs):
        raise ValueError("input changed during review")
    summary = {
        "origin": protocol,
        "rows_sha256": fingerprint([results[i] for i in range(len(jobs))]),
        "counts": {
            key: {
                label: summarize(samples, field)
                for label, field in (("v1", "verdict"), ("strict", "strict"))
            }
            for key, samples in groups.items()
        },
    }
    fetch.write_json(folder.with_suffix(".json"), summary)
    print("ordered row digest", summary["rows_sha256"])
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("runs/confirm"))
    parser.add_argument("--stockfish", type=Path, default=os.getenv("BRILLIANTFISH_STOCKFISH"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if not args.stockfish:
        parser.error("supply --stockfish or BRILLIANTFISH_STOCKFISH")
    run(args.base, args.stockfish, args.workers)
