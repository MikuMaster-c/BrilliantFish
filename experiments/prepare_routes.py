"""Expand two reviewed positions to matching legal histories and one follow-up only."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations, product
from pathlib import Path

from brilliantfish.certified import ProofPlayer, order, propose
from brilliantfish.fetch import digest, write_json
from brilliantfish.judge import guard, is_winning
from brilliantfish.matches import load_player
from brilliantfish.player import MATE_THRESHOLD
from brilliantfish.ranking import Ranker
from brilliantfish.rules import Position
from brilliantfish.teacher import Line, Stockfish

from .opening_scan import position


def alternatives(history):
    """Only permutations of each side's own moves recreating all six FEN fields."""
    if len(history) > 7:
        raise ValueError("this enumeration is limited to four opening moves per side")
    original = position(history)
    candidates = set()
    for whites, blacks in product(permutations(history[::2]), permutations(history[1::2])):
        pos = Position()
        for i in range(len(history)):
            move = (whites, blacks)[i % 2][i // 2]
            if move not in pos.legal or pos.outcome():
                break
            pos = pos.play(move)
            if pos.repetitions > 1:
                break
        else:
            if pos.fen == original.fen:
                candidates.add(pos.moves)
    return sorted(candidates)


def screen(reference, current_best, chosen):
    for other in (reference["global"], reference["best"], current_best):
        best = Line.from_dict(other)
        if veto := guard(best, chosen):
            return veto
        if is_winning(best) and not is_winning(chosen):
            return "preserve_win"
    return None


def replacement(record, sf):
    """Require cross-depth support; prefer the unrestricted depth-20 choice."""
    report = record["checks"]
    r = record["case"]
    if not any(a["veto"] or a["lost_winning_score"] for a in report.values()):
        return dict(status="unchanged", move=r["student"])
    pool = list(
        dict.fromkeys(
            report[d][kind]["move"] for d in ["20", "16"] for kind in ["global", "best"]
        )
    )
    checks = {}
    pos = position([*r["history"], r["offer"], r["reply"]])
    if pos.fen != r["fen"]:
        raise ValueError("inconsistent follow-up history")
    tried = {}
    for d, ref in report.items():
        if len(pool) == 1:
            # The same move was independently first in all four original searches.
            joint = [Line.from_dict(ref["best"])]
        else:
            moves = list(dict.fromkeys([*pool, r["student"]]))
            joint = sf.analyse(pos, depth=int(d), multipv=len(moves), moves=moves)
        by_move = {li.move: li for li in joint}
        tried[d] = [li.as_dict() for li in joint]
        checks[d] = {m: screen(ref, joint[0].as_dict(), by_move[m]) for m in pool}
    for move in pool:
        if all(not checks[d][move] for d in checks) and move != r["student"]:
            return dict(status="follow", move=move, checks=checks, lines=tried)
    blocked = any(a["below_floor"] for a in report.values())
    return dict(
        status="blocked" if blocked else "uncovered",
        move=r["student"],
        checks=checks,
        lines=tried,
    )


def verify(runs, stockfish, workers):
    initial = runs / "route"
    output = runs / "route-confirm"
    summary = json.loads((initial / "continuations.json").read_bytes())
    official = json.loads((initial / "audits.json").read_bytes())["origin"]
    if (
        summary["changed_across_histories"]
        or digest(initial / "book.json") != summary["book"]
        or digest(initial / "follow/decisions.json") != summary["decisions"]
        or digest(stockfish) != official["engine"]
    ):
        raise ValueError("inconsistent inputs to confirmation study")

    def batch(slots):
        decisions = []
        with Stockfish(stockfish, timeout=180) as sf:
            for n in slots:
                src = initial / "follow" / f"{n:03}.json"
                record = json.loads(src.read_bytes())
                if record["fingerprint"] != summary["decisions"]:
                    raise ValueError("inconsistent follow-up record")
                result = replacement(record, sf)
                decisions.append((n, dict(row=record["case"], source=digest(src), **result)))
        return decisions

    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = pool.map(
            batch, [range(j, summary["distinct"], workers) for j in range(workers)]
        )
        results = [v for n, v in sorted(entry for part in parts for entry in part)]
    write_json(output / "responses.json", results)
    print(dict(Counter(r["status"] for r in results)), flush=True)
    return results


def make_entries(book, results, net, ranker):
    unchanged = []
    target = {}
    original = {}
    disabled = {v["row"]["target"] for v in results if v["status"] == "blocked"}
    for entry in book["entries"]:
        h = tuple(entry["history"])
        pos = position(h)
        if entry["kind"] == "setup":
            unchanged.append(entry)
        elif entry["kind"] == "target":
            if pos.key in disabled:
                continue
            signature = entry["move"], entry["base"]
            if original.setdefault(pos.fen, signature) != signature:
                raise ValueError("conflicting moves at same target")
            for prefix in alternatives(h):
                target[prefix] = signature
        else:
            raise ValueError("unexpected route type")
    choices = {}
    for v in results:
        row = v["row"]
        key = row["target"], row["offer"], row["reply"]
        if key in choices:
            raise ValueError("duplicate follow-up")
        choices[key] = v
    entries = []
    for history, (move, base) in sorted(target.items()):
        pos = position(history)
        planned = ProofPlayer("learned", ranker).decide(
            pos, model=net, depth=2, nodes=6000, shared_limit=True
        )
        nominated = order(propose(pos, net, ranker=ranker), "learned")
        if (
            not nominated
            or nominated[0].move != move
            or planned.selected.move != base
            or planned.selected.cp >= MATE_THRESHOLD
        ):
            continue
        entries.append(dict(history=list(history), move=move, base=base, kind="target"))
        after = pos.play(move)
        for reply in sorted(after.legal):
            case = choices[pos.key, move, reply]
            branch = after.play(reply)
            if branch.fen != case["row"]["fen"] or branch.repetitions != 1:
                raise ValueError("not the approved branch")
            if case["status"] == "follow":
                entries.append(
                    dict(
                        history=list(branch.moves),
                        move=case["move"],
                        base=case["row"]["student"],
                        kind="follow",
                    )
                )
    targets = [row["history"] for row in entries if row["kind"] == "target"]
    for setup in unchanged:
        prefix = [*setup["history"], setup["move"]]
        if any(h[: len(prefix)] == prefix for h in targets):
            entries.append(
                dict(
                    history=setup["history"],
                    move=setup["move"],
                    base=setup["base"],
                    kind="setup",
                )
            )
    if len({tuple(e["history"]) for e in entries}) != len(entries):
        raise ValueError("conflicting route roles")
    if not targets:
        raise ValueError("all opening targets vetoed")
    return sorted(entries, key=lambda e: e["history"])


def build(runs, stockfish, workers):
    initial = runs / "route"
    output = runs / "route-confirm"
    official = json.loads((initial / "audits.json").read_bytes())["origin"]
    student = runs / "pilot/student/best.safetensors"
    ranker = student.with_name("ranker.json")
    if digest(student) != official["model"] or digest(ranker) != official["ranker"]:
        raise ValueError("wrong frozen weights")
    results = verify(runs, stockfish, workers)
    book = json.loads((initial / "book.json").read_bytes())
    entries = make_entries(book, results, load_player(student), Ranker.load(ranker))
    counts = dict(Counter(e["kind"] for e in entries))
    payload = {
        "protocol": "opening-confirmation-1",
        "book": digest(initial / "book.json"),
        "responses": digest(output / "responses.json"),
        "counts": counts,
        "entries": entries,
    }
    dest = output / "book.json"
    if dest.exists() and json.loads(dest.read_bytes()) != payload:
        raise ValueError("refusing to change a frozen repertoire")
    if not dest.exists():
        write_json(dest, payload)
    print(counts, digest(dest), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--stockfish", type=Path, default=os.getenv("BRILLIANTFISH_STOCKFISH"))
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    args = parser.parse_args()
    if not args.stockfish:
        parser.error("supply --stockfish or BRILLIANTFISH_STOCKFISH")
    build(args.runs, args.stockfish, args.workers)
