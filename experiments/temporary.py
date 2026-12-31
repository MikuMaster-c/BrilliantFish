"""Offline only. Compare a local 4-ply check of a proposed sacrifice with uniform deepening.

All selectors see the same pre-move position, fixed student and no teacher labels.
The total alpha-beta node ceilings are 6000 + 12000 and 18000, respectively.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from brilliantfish.arena import read_jsonl
from brilliantfish.certified import order, propose
from brilliantfish.fetch import digest, write_json
from brilliantfish.judge import guard, review, strict_screen
from brilliantfish.matches import load_player
from brilliantfish.player import _INF, _Interrupted, _Search, choose
from brilliantfish.prepare import restore
from brilliantfish.ranking import Ranker
from brilliantfish.rules import Position
from brilliantfish.teacher import Stockfish

LIMIT = 18000
BUDGET = 6000
FLOOR = -40
VERSION = "short-compensation-v1"


def read(path):
    with path.open(encoding="utf8") as stream:
        for raw in stream:
            yield json.loads(raw)


def cases(path):
    if path.name == "challenge.jsonl":
        for row in read(path):
            yield row["stratum"], restore(row)
    else:
        for row in read_jsonl(path):
            if row["variant"] != "control":
                continue
            pos = Position()
            for i, move in enumerate(row["moves"]):
                if i >= row["opening_plies"] and pos.turn == row["color"]:
                    yield "replay", pos
                pos = pos.play(move)


def branch(pos, move, base):
    """Cut off a clear refutation early. Only compare totals at a shared horizon."""
    trial = _Search(LIMIT - BUDGET, None, None)
    data = {"proposal": move, "move": base, "nodes": 0}
    try:
        after = pos.play(move)
        if after.outcome():
            return {**data, "reason": "terminal"}
        value, pv = trial.visit(after, 3, 1, -_INF, 1 - FLOOR)
        if -value < FLOOR:
            return {**data, "reason": "below_floor", "nodes": trial.nodes}
        old, _ = trial.visit(pos.play(base), 3, 1, -_INF, _INF)
        data.update(nodes=trial.nodes, proposal_cp=-value, base_cp=-old, pv=[move, *pv])
        if -old >= 150 or -value < -old + 15:
            return {**data, "reason": "no_gain"}
        if not pv or pos.play(move).play(pv[0]).outcome():
            return {**data, "reason": "reply_draw"}
        return {**data, "move": move, "reason": "proposed"}
    except _Interrupted:
        return {**data, "reason": "budget", "nodes": trial.nodes}


def decide(pos, net, ranker, *, full=True):
    base = choose(pos, model=net, depth=2, nodes=BUDGET)
    data = {"base": base.as_dict()}
    cache = {}
    why = None
    if base.depth < 2 or not -180 <= base.cp < 150:
        why = "outside_window"
    else:
        opts = propose(pos, net, ranker=ranker)
        if not opts:
            why = "no_candidate"
        elif any(o.move == base.move for o in opts):
            why = "already_offers"
    for method in ("forcing", "learned"):
        if why:
            data[method] = {"move": base.move, "reason": why, "nodes": 0}
        else:
            move = order(opts, method)[0].move
            if move not in cache:
                cache[move] = branch(pos, move, base.move)
            data[method] = cache[move]
    if full:
        control = choose(pos, model=net, depth=4, nodes=LIMIT)
        data["uniform"] = control.as_dict()
    return data


def run(source, folder, student, full=True, shard=0, parts=1):
    weights = student / "best.safetensors"
    ranker = student / "ranker.json"
    config = {
        "protocol": VERSION,
        "input": digest(source),
        "weights": digest(weights),
        "ranker": digest(ranker),
        "full": full,
    }
    cache = folder / "temporary-choices"
    manifest = cache / "meta.json"
    if manifest.exists() and json.loads(manifest.read_bytes()) != config:
        raise ValueError("mismatched run cache")
    write_json(manifest, config)
    net = load_player(weights)
    learned = Ranker.load(ranker)
    for i, (group, pos) in enumerate(cases(source)):
        if i % parts != shard:
            continue
        path = cache / f"{i:06d}.json"
        if path.exists():
            continue
        if i // parts % 50 == 0:
            print(folder.name, shard, i, flush=True)
        data = decide(pos, net, learned, full=full)
        write_json(path, {"index": i, "group": group, "fen": pos.fen, **data})


def assess(engine, pos, base, method, depth):
    """Use the same search for the two switches and a fresh screen for each move."""
    first = engine.analyse(pos, depth=depth)
    moves = list(dict.fromkeys([*(line.move for line in first), base, method]))
    lines = first
    if len(moves) != len(first):
        lines = engine.analyse(pos, depth=depth, multipv=len(moves), moves=moves)
    a = next(c for c in lines if c.move == base)
    b = next(c for c in lines if c.move == method)
    original = review(engine, pos, base, depth=depth, lines=lines)
    alt = review(engine, pos, method, depth=depth, lines=lines, explain=True)
    return {
        "old": original.verdict,
        "new": alt.verdict,
        "strict": strict_screen(pos, alt),
        "relative_veto": guard(a, b),
        "best_veto": guard(lines[0], b),
        "difference": b.expected - a.expected,
        "cp": b.cp - a.cp if b.cp is not None and a.cp is not None else None,
        "old_line": a.as_dict(),
        "new_line": b.as_dict(),
        "review": alt.as_dict(),
    }


def score(source, folder, engine):
    cache = folder / "temporary-choices"
    meta = json.loads((cache / "meta.json").read_bytes())
    if meta["input"] != digest(source) or meta["protocol"] != VERSION:
        raise ValueError("choices do not belong to this snapshot")
    labels = None
    if source.name == "challenge.jsonl":
        label_path = folder / "reviewed-d12.jsonl"
        label_meta = json.loads(label_path.with_suffix(".manifest.json").read_bytes())
        if label_meta["input"] != meta["input"] or digest(label_path) != label_meta["sha256"]:
            raise ValueError("unexpected teacher input")
        labels = list(read(label_path))
    totals = defaultdict(Counter)
    events = []
    for i, (stratum, pos) in enumerate(cases(source)):
        r = json.loads((cache / f"{i:06d}.json").read_bytes())
        if (r["index"], r["fen"], r["group"]) != (i, pos.fen, stratum):
            raise ValueError("cached moves from the wrong board")
        if labels:
            record = labels[i]
            if record["fen"] != pos.fen:
                raise ValueError("teacher label mismatch")
            hits = {m for m, a in record["audits"].items() if a["passed"]}
            best = record["ranked"][0]["move"]
        base = r["base"]["move"]
        deep = {}
        for method in ("base", "uniform", "forcing", "learned"):
            if method not in r:
                continue
            move = r[method]["move"]
            stats = totals[stratum, method]
            nodes = r[method]["nodes"] + (
                r["base"]["nodes"] if method in ("forcing", "learned") else 0
            )
            stats.update(n=1, changed=int(move != base), nodes=nodes)
            if labels:
                stats.update(picked=int(move in hits), first=int(move == best))
            if method in ("base", "uniform"):
                stats["depth_" + str(r[method]["depth"])] += 1
                continue
            stats[r[method]["reason"]] += 1
            if move == base:
                continue
            dest = folder / "temporary-reviews" / f"{i:06d}-{move}.json"
            if not dest.exists():
                write_json(dest, assess(engine, pos, base, move, 16))
            audit = json.loads(dest.read_bytes())
            stats.update(
                verified=int(audit["new"] == "sound_offer"),
                previous_verified=int(audit["old"] == "sound_offer"),
                strict=int(audit["strict"] == "sound_offer"),
                unsafe=int(bool(audit["relative_veto"])),
                outside_best=int(bool(audit["best_veto"])),
            )
            deep[method] = {
                k: audit[k] for k in ("new", "strict", "relative_veto", "cp", "difference")
            }
        if deep:
            events.append({"index": i, "group": stratum, "result": deep})
    report = {
        "config": meta,
        "outcomes": {".".join(k): dict(v) for k, v in totals.items()},
        "interventions": events,
    }
    write_json(folder / "temporary.json", report)
    print(folder, report["outcomes"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["aug", "jul", "replay"])
    parser.add_argument("--stockfish", type=Path, default=os.getenv("BRILLIANTFISH_STOCKFISH"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--only", choices=["choose", "score"])
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    a = parser.parse_args()
    if not 0 <= a.shard < a.parts or (a.parts != 1 and a.only != "choose"):
        parser.error("invalid shard settings")
    root = a.runs / a.stage
    source = (
        (a.runs / "pilot" / "maia3-5m-500.jsonl")
        if a.stage == "replay"
        else root / "challenge.jsonl"
    )
    if a.only != "score":
        run(source, root, a.runs / "pilot/student", True, a.shard, a.parts)
    if a.only != "choose":
        if not a.stockfish:
            parser.error("supply --stockfish or BRILLIANTFISH_STOCKFISH")
        with Stockfish(a.stockfish, timeout=120) as sf:
            score(source, root, sf)
