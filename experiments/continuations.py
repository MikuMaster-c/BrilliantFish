"""Check real student follow-through after all legal answers to a frozen opening offer."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from brilliantfish.certified import ProofPlayer, order, propose
from brilliantfish.fetch import digest, write_json
from brilliantfish.judge import DEFAULT, guard, is_winning
from brilliantfish.matches import load_player
from brilliantfish.ranking import Ranker
from brilliantfish.tactics import offers
from brilliantfish.teacher import Stockfish

from .opening_scan import position


def enumerate_replies(book, net, ranker):
    """The player has no access to the offline scores."""
    decisions = []
    for item in book["entries"]:
        if item["kind"] != "target":
            continue
        root = position(item["history"])
        move = item["move"]
        accepted = {e.reply for e in offers(root, move) if e.credible}
        pos = root.play(move)
        options = propose(root, net, ranker=ranker)
        nominations = {
            k: order(options, k)[0].move
            for k in ("forcing", "policy", "style", "joint", "learned")
        }
        if pos.outcome():
            raise ValueError("terminal opening target")
        for reply in sorted(pos.legal):
            child = pos.play(reply)
            if child.outcome() or child.halfmove > 20 or child.repetitions > 1:
                raise ValueError("cannot combine a draw-sensitive opening reply")
            choice = (
                ProofPlayer("learned", ranker)
                .decide(child, model=net, depth=2, nodes=6000, shared_limit=True)
                .selected
            )
            decisions.append(
                {
                    "history": list(root.moves),
                    "target": root.key,
                    "color": root.turn,
                    "offer": move,
                    "ranking": nominations,
                    "reply": reply,
                    "accepted": reply in accepted,
                    "fen": child.fen,
                    "student": choice.move,
                    "reason": choice.reason,
                }
            )
    return decisions


def summarize_line(original, joint, selected):
    chosen = next(li for li in joint if li.move == selected)
    winner = any(is_winning(best) for best in (original[0], joint[0]))
    price = guard(original[0], chosen) or guard(joint[0], chosen)
    below = (chosen.mate is not None and chosen.mate <= 0) or (
        chosen.cp is not None
        and (chosen.cp < DEFAULT.floor_cp or chosen.expected < DEFAULT.floor_score)
    )
    return {
        "veto": price,
        "below_floor": below,
        "lost_winning_score": winner and not is_winning(chosen),
        "mate": chosen.mate,
        "cp": chosen.cp,
        "first": chosen.move == original[0].move,
        "selected": chosen.as_dict(),
        "best": joint[0].as_dict(),
        "global": original[0].as_dict(),
    }


def assess_reply(sf, case, depth):
    pos = position([*case["history"], case["offer"], case["reply"]])
    if pos.fen != case["fen"]:
        raise ValueError("history changed")
    move = case["student"]
    original = sf.analyse(pos, depth=depth, multipv=3)
    joint = original
    if move not in {v.move for v in original}:
        moves = [v.move for v in original] + [move]
        joint = sf.analyse(pos, depth=depth, multipv=len(moves), moves=moves)
    return summarize_line(original, joint, move)


def combine(rows):
    reps = {}
    variants = defaultdict(set)
    for row in rows:
        key = (row["target"], row["offer"], row["reply"])
        if key in reps and reps[key]["fen"] != row["fen"]:
            raise ValueError("transposition differs in rule state")
        variants[key].add(row["student"])
        reps.setdefault(key, row)
    unique = {}
    for row in rows:
        key = (row["target"], row["offer"], row["reply"], row["student"])
        unique.setdefault(key, row)
    return list(unique.values()), sum(len(s) > 1 for s in variants.values())


def run(runs, engine, workers):
    route = runs / "route"
    book = json.loads((route / "book.json").read_bytes())
    source = runs / "pilot/student"
    student = source / "best.safetensors"
    ranker = source / "ranker.json"
    audits = json.loads((route / "audits.json").read_bytes())
    origin = audits["origin"]
    if (
        digest(student) != origin["model"]
        or digest(ranker) != origin["ranker"]
        or digest(engine) != origin["engine"]
        or digest(route / "audits.json") != book["audit_sha256"]
    ):
        raise ValueError("wrong frozen book, model or examiner")
    all_rows = enumerate_replies(book, load_player(student), Ranker.load(ranker))
    decisions = route / "follow" / "decisions.json"
    write_json(decisions, dict(book=digest(route / "book.json"), rows=all_rows))
    fingerprint = digest(decisions)
    cases, changed = combine(all_rows)
    print(len(all_rows), len(cases), "changed", changed, flush=True)

    def work(slots):
        reviewed = []
        with Stockfish(engine, timeout=120) as sf:
            for i in slots:
                case = cases[i]
                target = route / "follow" / f"{i:03d}.json"
                if not target.exists():
                    checks = {str(d): assess_reply(sf, case, d) for d in (16, 20)}
                    write_json(target, dict(fingerprint=fingerprint, case=case, checks=checks))
                data = json.loads(target.read_bytes())
                if data["fingerprint"] != fingerprint or data["case"] != case:
                    raise ValueError("stale continuation result")
                reviewed.append((i, data))
        return reviewed

    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = pool.map(work, [range(j, len(cases), workers) for j in range(workers)])
        results = [v for i, v in sorted(entry for part in parts for entry in part)]
    counts = defaultdict(Counter)
    for item in results:
        row = item["case"]
        key = row["color"] + (".accept" if row["accepted"] else ".other")
        pair = item["checks"]
        stats = counts[key]
        stats.update(
            inspected=1,
            pass_both=int(not any(v["veto"] for v in pair.values())),
            **{
                f"{d}_{field}": int(value)
                for d, v in pair.items()
                for field, value in {
                    "below_floor": v["below_floor"],
                    "lost_winning_score": v["lost_winning_score"],
                    "first": v["first"],
                    "passes": not v["veto"],
                    "winning_mate": (v["mate"] or 0) > 0,
                    "losing_mate": (v["mate"] or 0) < 0,
                }.items()
            },
        )
    report = {
        "book": digest(route / "book.json"),
        "decisions": fingerprint,
        "paths": len(all_rows),
        "distinct": len(cases),
        "changed_across_histories": changed,
        "counts": {k: dict(v) for k, v in counts.items()},
    }
    write_json(route / "continuations.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--stockfish", type=Path, default=os.getenv("BRILLIANTFISH_STOCKFISH"))
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    a = parser.parse_args()
    if not a.stockfish:
        parser.error("supply --stockfish or BRILLIANTFISH_STOCKFISH")
    run(a.runs, a.stockfish, a.workers)
