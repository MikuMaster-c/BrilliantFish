"""Student proposals, bounded checkmate proofs and equal-budget order ablations."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from brilliantfish.certified import ORDERS, improve, order, propose
from brilliantfish.fetch import digest, write_json
from brilliantfish.judge import review, strict_screen
from brilliantfish.matches import load_player
from brilliantfish.player import MATE_THRESHOLD, choose
from brilliantfish.prepare import restore
from brilliantfish.proof import verify
from brilliantfish.ranking import Ranker
from brilliantfish.teacher import Stockfish


def read(path):
    with path.open(encoding="utf8") as stream:
        for row in stream:
            yield json.loads(row)


def predict(path, weights, config):
    """One blind pass. The only chess input to the selectors is the reconstructed board."""
    source = path / "challenge.jsonl"
    output = path / "ranked-predictions.json"
    ranker = weights.with_name("ranker.json")
    rank = Ranker.load(ranker)
    params = {
        "source": digest(source),
        "weights": digest(weights),
        "ranker": digest(ranker),
        **config,
    }
    if output.exists():
        old = json.loads(output.read_bytes())
        if old["params"] != params:
            raise ValueError("different predictions are present")
        return
    net = load_player(weights)
    rows = []
    for i, row in enumerate(read(source)):
        if i % 200 == 0:
            print(i, flush=True)
        pos = restore(row)
        base = choose(pos, model=net, depth=2, nodes=6000, style=False)
        options = propose(pos, net, ranker=rank)
        full = {"base": base.as_dict(), "options": [asdict(o) for o in options], "orders": {}}
        for method in ORDERS:
            result = improve(pos, base, options, method=method, **config)
            if result.certificate and (
                not verify(pos, result.certificate)
                or result.selected.move != result.certificate["move"]
            ):
                raise ValueError("invalid proof")
            full["orders"][method] = {
                "move": result.selected.move,
                "spent": result.spent,
                "proof": result.certificate,
                "pv": result.selected.pv if result.certificate else [],
                "ranking": [o.move for o in order(options, method)],
            }
        rows.append(full)
    write_json(output, {"params": params, "rows": rows})


def score(path, engine):
    predictions = path / "ranked-predictions.json"
    p = json.loads(predictions.read_bytes())
    labels = path / "reviewed-d12.jsonl"
    meta = json.loads(labels.with_suffix(".manifest.json").read_bytes())
    if meta["input"] != p["params"]["source"] or meta["sha256"] != digest(labels):
        raise ValueError("inconsistent labels")
    totals = defaultdict(Counter)
    interventions = []
    for i, (r, d) in enumerate(zip(read(labels), p["rows"], strict=True)):
        group = r["stratum"]
        known = {m for m, item in r["audits"].items() if item["passed"]}
        base = d["base"]["move"]
        options = {o["move"] for o in d["options"]}
        totals[group, "base"].update(
            n=1,
            any_offer=int(bool(options)),
            teacher_hit=int(bool(known)),
            hit_available=int(bool(known & options)),
            chose_hit=int(base in known),
            any_mate=int(d["base"]["cp"] >= MATE_THRESHOLD),
            policy1=int(base == r["ranked"][0]["move"]),
        )
        changed = set()
        for method, result in d["orders"].items():
            selected = result["move"]
            rank = result["ranking"]
            totals[group, method].update(
                n=1,
                spent=result["spent"],
                top_proposal=int(bool(known & set(rank[:1]))),
                top_two=int(bool(known & set(rank[:2]))),
                proven=int(result["proof"] is not None),
                picked=int(selected in known),
                changed=int(selected != base),
                gained=int(selected in known and base not in known),
                lost=int(base in known and selected not in known),
            )
            if selected != base:
                changed.add(selected)
        if not changed:
            continue
        pos = restore(r)
        extra = {}
        for move in sorted(changed | {base}):
            case = review(engine, pos, move, depth=16)
            extra[move] = {
                "d16": case.verdict,
                "strict": strict_screen(pos, case),
                "root": [[line.move, line.cp, line.mate] for line in case.lines],
            }
        for method, result in d["orders"].items():
            move = result["move"]
            if move == base:
                continue
            for key in ("d16", "strict"):
                old = extra[base][key] == "sound_offer"
                new = extra[move][key] == "sound_offer"
                totals[group, method][key + "_gained"] += int(new and not old)
                totals[group, method][key + "_lost"] += int(old and not new)
        interventions.append(
            {
                "index": i,
                "group": group,
                "base": base,
                "details": extra,
                "picks": {k: o["move"] for k, o in d["orders"].items()},
            }
        )
    report = {
        "params": p["params"],
        "labels": digest(labels),
        "predictions": digest(predictions),
        "counts": {".".join(k): dict(v) for k, v in sorted(totals.items())},
        "changed_roots": len(interventions),
    }
    write_json(path / "interventions.json", interventions)
    write_json(path / "tactical.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dev", "confirm"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--stockfish", type=Path, default=os.getenv("BRILLIANTFISH_STOCKFISH"))
    parser.add_argument("--only", choices=("predict", "score"))
    args = parser.parse_args()
    path = args.runs / args.stage
    if args.only != "score":
        predict(
            path,
            args.runs / "pilot" / "student" / "best.safetensors",
            {"nodes": 3000, "limit": 2, "max_moves": 4},
        )
    if args.only != "predict":
        if not args.stockfish:
            parser.error("supply --stockfish or BRILLIANTFISH_STOCKFISH")
        with Stockfish(args.stockfish, timeout=120) as sf:
            score(path, sf)
