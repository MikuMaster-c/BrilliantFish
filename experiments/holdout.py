"""Score fixed CPU models and compare their decisions on exactly the same roots."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import torch
from safetensors.torch import save

from brilliantfish.fetch import digest, write_json
from brilliantfish.judge import review
from brilliantfish.learn import evaluate
from brilliantfish.player import choose
from brilliantfish.prepare import restore
from brilliantfish.student import Student
from brilliantfish.teacher import Stockfish


def fingerprint(model):
    """Ignore noncanonical ordering of safetensors metadata."""
    return hashlib.sha256(save(dict(model.state_dict()))).hexdigest()


def networks(pilot):
    labels = pilot / "labels.jsonl"
    scores = {}
    for tag in ("student", "no_style_loss", "initial"):
        report = json.loads(
            (pilot / ("student" if tag == "initial" else tag) / "metrics.json").read_bytes()
        )
        if digest(labels) != report["sha256"]:
            raise ValueError("labels differ from training input")
        config = report["config"]
        if tag == "initial":
            torch.manual_seed(config["seed"])
            model = Student(config["width"], config["blocks"]).eval()
            filename = None
        else:
            filename = pilot / tag / "best.safetensors"
            model = Student.load(filename)
        scores[tag] = {
            "file_sha256": digest(filename) if filename else None,
            "tensor_sha256": fingerprint(model),
            "epoch": report["best_epoch"] if filename else 0,
            "test": evaluate(labels, model, split="test"),
        }
        print(tag, scores[tag]["test"]["overall"], flush=True)
    write_json(pilot / "held-out.json", scores)


class PolicyOnly:
    def __init__(self, net):
        self.net = net

    def predict(self, pos):
        policy, wdl, _ = self.net.predict(pos)
        return policy, wdl, {}


def decisions(pilot, engine):
    path = pilot / "labels.jsonl"
    model = Student.load(pilot / "student" / "best.safetensors")
    variants = {
        "search": (None, False),
        "policy": (model, False),
        "rules": (PolicyOnly(model), True),
        "full": (model, True),
    }
    pairs = [("search", "policy"), ("policy", "rules"), ("rules", "full"), ("policy", "full")]
    counts = defaultdict(Counter)
    changes = defaultdict(Counter)
    reviews = []
    n = 0
    with path.open(encoding="utf8") as stream:
        for number, text in enumerate(stream, 1):
            row = json.loads(text)
            if row["split"] != "test":
                continue
            pos, source = restore(row), row["source"]
            n += 1
            if n % 50 == 0:
                print(n, flush=True)
            choices = {
                tag: choose(pos, model=net, style=style, depth=2, nodes=6000)
                for tag, (net, style) in variants.items()
            }
            lines = {c["move"]: c for c in row["candidates"]}
            for tag, d in choices.items():
                c = lines.get(d.move, {})
                counts[source, tag].update(
                    n=1,
                    teacher_top1=int(d.move == next(iter(lines))),
                    in_shortlist=int(bool(c)),
                    known_positive=int(c.get("style") is True),
                    completed_two=int(d.depth == 2),
                    fallback=int(d.depth == 0),
                    nodes=d.nodes,
                )
            for a, b in pairs:
                one, two = choices[a], choices[b]
                changes[source, a, b].update(
                    n=1,
                    different_move=int(one.move != two.move),
                    different_depth=int(one.depth != two.depth),
                )
            moves = {choices[key].move for key in ("policy", "rules", "full")}
            if len(moves) > 1:
                reviews.append(
                    {
                        "row": number,
                        "source": source,
                        "choices": {k: v.as_dict() for k, v in choices.items()},
                        "d16": {
                            m: review(engine, pos, m, depth=16).as_dict() for m in sorted(moves)
                        },
                    }
                )
    report = {
        "labels_sha256": digest(path),
        "tensors": fingerprint(model),
        "split": "test",
        "teacher": engine.name,
        "depth": 2,
        "nodes": 6000,
        "counts": {".".join(k): dict(v) for k, v in counts.items()},
        "changes": {".".join(k): dict(v) for k, v in changes.items()},
        "d16_interventions": [
            {
                "source": r["source"],
                "verdicts": {
                    k: r["d16"][d["move"]]["verdict"]
                    for k, d in r["choices"].items()
                    if k != "search"
                },
            }
            for r in reviews
        ],
    }
    write_json(pilot / "decisions.json", report)
    write_json(pilot / "decision-changes.json", reviews)
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stockfish", type=Path, default=os.getenv("BRILLIANTFISH_STOCKFISH"))
    parser.add_argument("--pilot", type=Path, default=Path("runs/pilot"))
    parser.add_argument("--only", choices=["networks", "decisions"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.only != "decisions":
        networks(args.pilot)
    if args.only != "networks":
        if not args.stockfish:
            parser.error("supply --stockfish or BRILLIANTFISH_STOCKFISH")
        with Stockfish(args.stockfish) as examiner:
            decisions(args.pilot, examiner)
