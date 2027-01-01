"""Fit the optional four-ply win scale on CC0 human games. No teacher or model calls."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

from brilliantfish import sources
from brilliantfish.fetch import digest, write_bytes, write_json
from brilliantfish.player import _INF, MATE_THRESHOLD, _Interrupted, _Search
from brilliantfish.prepare import canonical

MONTHS = {
    "2025-10": "f7236c318c93508ce2093a2e3cd4714a4e6237150947b97bc0f3d28406ac8a81",
    "2025-11": "34547b36f0874bf8953945344289b02552080dfc3f69e41a57e70cc43d816c91",
    "2025-12": "7675f1fe42db83466e5ddf095c0de4d1e0351ef6c7d3e4202def5c65109abb7a",
    "2026-01": "a233aea9e46afad2fd41089782ac2e805810fb1a5219dd318074efdb75b92ba8",
    "2026-02": "98440846269bec1ee9ed9380f688c83c7a12394c80cf34a5546d6455d6a63f53",
    "2026-03": "c95e00cff232812e8ffb8def8142c839757635bce533d57344667e6e2451cc61",
    "2026-08": "c7eec4bdb3690ce617b0e39d086cdd9ffdb7ec0e630f94cf3ec08c590cb8eda0",
    "2026-09": "1ab89365391bdad0d71cc9f85ba5193470de61f956f7141962ac9d441a975098",
    "2026-10": "d58c5b686f7cf0a495ffd9398bbaffd44ead8e9a39c6bafa93401d0ba20cdee6",
    "2026-11": "297ec59d57abc9ada7b3e3244ad484f3e48e0c6c691b9d1c2c0f42c8144c029e",
}
SEED = 7719
HOLDOUT = "2026-01"
LIMIT = 24_000
ROOT = Path("runs/win-risk")


def source(root: Path, month: str) -> Path:
    pin = MONTHS[month]
    mib = 8 if month <= HOLDOUT else 4 if month == "2026-11" else 2
    size = mib * 1024**2
    suffix = ".4m" if mib == 4 else ""
    path = root / "raw" / f"{month}{suffix}.part.zst"
    if not path.exists():
        req = Request(
            f"https://database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst",
            headers={
                "Range": f"bytes=0-{size - 1}",
                "Accept-Encoding": "identity",
                "User-Agent": "BrilliantFish/0.2 (+https://github.com/MikuMaster-c/BrilliantFish)",
            },
        )
        with urlopen(req, timeout=60) as res:
            if res.status != 206 or not res.headers.get("Content-Range", "").startswith(
                f"bytes 0-{size - 1}/"
            ):
                raise ValueError("expected the exact partial game archive")
            data = res.read(size + 1)
        if len(data) != size or hashlib.sha256(data).hexdigest() != pin:
            raise ValueError("different archive prefix")
        write_bytes(path, data)
    if path.stat().st_size != size or digest(path) != pin:
        raise ValueError(f"unexpected input for {month}")
    return path


def in_scope(headers: dict) -> bool:
    try:
        a, b = int(headers["WhiteElo"]), int(headers["BlackElo"])
        seconds, inc = map(int, headers["TimeControl"].split("+"))
    except (ValueError, KeyError, AttributeError, TypeError):
        return False
    return (
        0 < min(a, b) <= max(a, b) <= 1500
        and abs(a - b) <= 200
        and min(seconds, inc) >= 0
        and seconds + 40 * inc >= 180
    )


def games(path: Path, counts: Counter):
    for record in sources._games(path):
        counts["records"] += 1
        try:
            headers, _ = sources._headers(record)
        except sources._Skip:
            counts["unsupported"] += 1
            continue
        if not in_scope(headers):
            counts["outside"] += 1
            continue
        yield record


def measure(record: list[str]):
    try:
        (sample,) = sources._game(record, SEED)
        result = sources._headers(record)[0]["Result"]
    except (sources._Skip, ValueError):
        return "invalid_or_short"
    pos = sample.position
    after = pos.play(sample.move)
    if after.outcome():
        return "terminal"
    trial = _Search(LIMIT, None, None)
    try:
        score, _ = trial.visit(after, 3, 1, -_INF, _INF)
    except _Interrupted:
        return "unfinished"
    if abs(score) >= MATE_THRESHOLD:
        return "mate"
    won = result == ("1-0" if pos.turn == "w" else "0-1")
    return {
        "group": sample.group,
        "before": canonical(pos),
        "after": canonical(after),
        "score": -score,
        "win": int(won),
        "draw": int(result == "1/2-1/2"),
    }


def collect(root: Path, workers: int):
    groups, keys = set(), set()
    report = {}
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for month in MONTHS:
            if month > HOLDOUT:
                break
            counts = Counter()
            path = source(root, month)
            print(month, "reading", flush=True)
            for row in pool.map(measure, games(path, counts), chunksize=8):
                if isinstance(row, str):
                    counts[row] += 1
                    continue
                if row["group"] in groups or keys.intersection((row["before"], row["after"])):
                    counts["duplicate"] += 1
                    continue
                groups.add(row["group"])
                keys.update((row["before"], row["after"]))
                rows.append({"month": month, **row})
                counts["used"] += 1
                if counts["used"] % 1000 == 0:
                    print(month, counts["used"], flush=True)
            if sum(counts.values()) != 2 * counts["records"] or not counts["used"]:
                raise ValueError("unexpected extraction counts")
            report[month] = dict(counts)
            print(month, report[month], flush=True)
    data = "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in rows)
    write_bytes(root / "measured.jsonl", data.encode("ascii"))
    return report, rows


def fit(scores, wins) -> tuple[float, float]:
    """Fit win vs draw-or-loss by Newton's method, with no holdout optimization."""
    x = np.asarray(scores, dtype=np.float64)
    y = np.asarray(wins, dtype=np.float64)
    if (
        x.ndim != 1
        or x.shape != y.shape
        or not np.isfinite(x).all()
        or set(y) != {0.0, 1.0}
        or x.std() == 0
    ):
        raise ValueError("expected varied scores and binary wins")
    design = np.column_stack((np.ones(len(x)), np.arcsinh(x / 250)))
    coef = np.zeros(2)
    for _ in range(50):
        p = np.exp(-np.logaddexp(0, -(design @ coef)))
        hessian = (design.T * (p * (1 - p))) @ design
        delta = np.linalg.solve(hessian, design.T @ (p - y))
        coef -= delta
        if abs(delta).max() < 1e-10:
            if coef[1] <= 0 or not np.isfinite(coef).all():
                raise ValueError("invalid win curve")
            return round(float(coef[0]), 10), round(float(coef[1]), 10)
    raise ValueError("win curve did not converge")


def describe(rows, offset, slope, constant):
    actual = np.asarray([r["win"] for r in rows])
    pred = np.asarray(
        [1 / (1 + math.exp(-offset - slope * math.asinh(r["score"] / 250))) for r in rows]
    )
    buckets = (pred * 10).astype(int)
    bins = []
    for b in range(10):
        mask = buckets == b
        if mask.any():
            bins.append(
                dict(
                    start=b / 10,
                    n=int(mask.sum()),
                    wins=int(actual[mask].sum()),
                    average=float(pred[mask].mean()),
                )
            )
    return {
        "n": len(rows),
        "wins": int(actual.sum()),
        "draws": sum(r["draw"] for r in rows),
        "mean_prediction": float(pred.mean()),
        "brier": float(np.mean((actual - pred) ** 2)),
        "constant_brier": float(np.mean((actual - constant) ** 2)),
        "bins": bins,
        "ece_10": sum(abs(b["wins"] - b["average"] * b["n"]) for b in bins) / len(rows),
    }


def calibrate(rows):
    train = [r for r in rows if r["month"] < HOLDOUT]
    test = [r for r in rows if r["month"] == HOLDOUT]
    offset, slope = fit([r["score"] for r in train], [r["win"] for r in train])
    constant = sum(r["win"] for r in train) / len(train)
    return {
        "parameters": {"offset": offset, "slope": slope, "transform": "asinh(cp/250)"},
        "fit": describe(train, offset, slope, constant),
        "test": describe(test, offset, slope, constant),
    }


def run(root, workers):
    report, rows = collect(root, workers)
    result = dict(
        protocol="win-risk-1",
        depth=4,
        max_nodes_per_move=LIMIT,
        seed=SEED,
        archives={k: MONTHS[k] for k in report},
        counts=report,
        measured_sha256=digest(root / "measured.jsonl"),
        **calibrate(rows),
    )
    write_json(root / "calibration.json", result)
    print(json.dumps(result, indent=2))


def auxiliary_scores(record: list[str]):
    try:
        (sample,) = sources._game(record, SEED)
    except (sources._Skip, ValueError):
        return None
    pos = sample.position
    after = pos.play(sample.move)
    if after.outcome():
        return None
    scores = {}
    for depth in (2, 3):
        try:
            value, _ = _Search(LIMIT, None, None).visit(after, depth - 1, 1, -_INF, _INF)
        except _Interrupted:
            continue
        if abs(value) < MATE_THRESHOLD:
            scores[depth] = -value
    return sample.group, canonical(pos), canonical(after), scores


def auxiliary(root, workers):
    """Measure the same played moves at two shorter horizons, without new labels."""
    snapshot = root / "measured.jsonl"
    calibration = json.loads((root / "calibration.json").read_bytes())
    if digest(snapshot) != calibration["measured_sha256"]:
        raise ValueError("unexpected primary sample")
    expected = {}
    with snapshot.open(encoding="ascii") as fh:
        for line in fh:
            row = json.loads(line)
            expected[row["group"]] = row
    if len(expected) != sum(calibration[k]["n"] for k in ("fit", "test")):
        raise ValueError("duplicate or missing primary records")
    rows = {2: [], 3: []}
    with ProcessPoolExecutor(workers) as pool:
        for month in calibration["archives"]:
            print(month, "checking both horizons", flush=True)
            records = games(source(root, month), Counter())
            for result in pool.map(auxiliary_scores, records, chunksize=8):
                if not result:
                    continue
                group, before, after, scores = result
                if group not in expected:
                    continue
                original = expected.pop(group)
                if (month, before, after) != (
                    original["month"],
                    original["before"],
                    original["after"],
                ):
                    raise ValueError("position does not match the primary sample")
                for depth, score in scores.items():
                    rows[depth].append({**original, "score": score})
    if expected:
        raise ValueError("missing primary groups")
    data = {"measured_sha256": calibration["measured_sha256"]}
    for depth, items in rows.items():
        report = calibrate(items)
        data[str(depth)] = report
        print(
            depth,
            report["parameters"],
            report["test"]["n"],
            report["test"]["brier"],
            report["test"]["constant_brier"],
            flush=True,
        )
    write_json(root / "auxiliary.json", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT)
    parser.add_argument(
        "--auxiliary", action="store_true", help="check depths two and three after fitting"
    )
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    args = parser.parse_args()
    if args.auxiliary:
        auxiliary(args.directory, args.workers)
    else:
        run(args.directory, args.workers)
