"""Replay the frozen opening policy from move one, allowing any legal opposing replies.

A registered history can be supplied manually even if the same player would have
chosen a different move earlier. Count these separately. No opponent, teacher,
game transcript or estimate of reply probability is needed.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from copy import deepcopy
from functools import cache
from pathlib import Path

from brilliantfish.certified import ProofPlayer
from brilliantfish.fetch import digest, write_json
from brilliantfish.matches import load_player
from brilliantfish.practice import _turn
from brilliantfish.ranking import Ranker
from brilliantfish.repertoire import Repertoire
from brilliantfish.rules import Position


def analyze(table, model, ranker, responses):
    expected = {}
    for response in responses:
        row = response["row"]
        key = (row["target"], row["offer"], row["reply"])
        if key in expected:
            raise ValueError("duplicate reference reply")
        expected[key] = response

    @cache
    def visit(history):
        # One fixed engine color. The intervening opponent move is free. Copy
        # verified continuations so exploring a sibling cannot reset our plan.
        reachable = True
        proof = ProofPlayer("learned", ranker)
        if len(history) >= 2:
            prior, action, previous = visit(history[:-2])
            reachable = prior and action["move"] == history[-2]
            if reachable:
                proof = deepcopy(previous)
        request = dict(
            moves=list(history), human="bw"[len(history) % 2], mode="opening", play=True
        )
        decision = _turn(request, model, proof, table)["decision"]
        if not decision:
            raise ValueError("unexpected terminal prefix")
        return reachable, decision, proof

    entries = Counter()
    positions = set()
    replies = Counter()
    unique = {}
    for history, entry in table.entries.items():
        reachable, action, _ = visit(history)
        if action["move"] != entry.move or action["reason"] != "book_" + entry.kind:
            raise ValueError("registered action did not trigger on its exact prefix")
        side = "wb"[len(history) % 2]
        entries[entry.kind, side, "registered"] += 1
        entries[entry.kind, side, "reachable"] += int(reachable)
        if not reachable or entry.kind != "target":
            continue
        pos = Position()
        for move in history:
            pos = pos.play(move)
        positions.add(pos.key)
        after = pos.play(entry.move)
        for reply in after.legal:
            branch = after.play(reply)
            key = (pos.key, entry.move, reply)
            ref = expected.get(key)
            if not ref or ref["row"]["fen"] != branch.fen or branch.repetitions != 1:
                raise ValueError("missing or inconsistent reference for a legal reply")
            active, result, _ = visit(branch.moves)
            status = ref["status"]
            changed = result["reason"] == "book_follow"
            if (
                not active
                or status not in ("unchanged", "follow", "uncovered")
                or changed != (status == "follow")
                or result["move"] != ref["move"]
                or changed != (result["move"] != ref["row"]["student"])
            ):
                raise ValueError("played continuation does not match the frozen decision")
            replies[status] += 1
            unique[key] = status

    def summary(kind):
        fields = ("registered", "reachable")
        colors = {s: {k: entries[kind, s, k] for k in fields} for s in "wb"}
        return {
            **{k: sum(c[k] for c in colors.values()) for k in fields},
            "by_color": colors,
        }

    follow = summary("follow")
    if replies["follow"] != follow["reachable"]:
        raise ValueError("reachable follow-up without a triggered target")
    return {
        "setup": summary("setup"),
        "target": summary("target"),
        "follow": follow,
        "reachable_target_positions": len(positions),
        "reachable_replies": {
            "histories": replies.total(),
            "by_status": dict(replies),
            "distinct": len(unique),
            "distinct_by_status": dict(Counter(unique.values())),
        },
    }


def audit(runs):
    folder = runs / "route-confirm"
    student = runs / "pilot" / "student"
    files = {
        "book": folder / "book.json",
        "responses": folder / "responses.json",
        "weights": student / "best.safetensors",
        "ranker": student / "ranker.json",
    }
    inputs = {k: digest(p) for k, p in files.items()}
    config = json.loads((folder / "match/config.json").read_bytes())
    book = json.loads(files["book"].read_bytes())
    if (
        any(inputs[k] != config[k] for k in ("book", "weights", "ranker"))
        or inputs["responses"] != book["responses"]
    ):
        raise ValueError("inputs differ from the frozen confirmation run")
    table = Repertoire.load(files["book"], files["weights"], files["ranker"])
    result = analyze(
        table,
        load_player(files["weights"]),
        Ranker.load(files["ranker"]),
        json.loads(files["responses"].read_bytes()),
    )
    if any(digest(p) != inputs[k] for k, p in files.items()):
        raise ValueError("inputs changed during replay")
    return {"protocol": "opening-reachability-v1", "inputs": inputs, **result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    output = args.runs / "reachability.json"
    report = audit(args.runs)
    if output.exists():
        if json.loads(output.read_bytes()) != report:
            parser.error("refusing to replace a different audit")
    else:
        write_json(output, report)
    print(json.dumps(report, indent=2))
