"""Build an offline, finite repertoire. No engine is queried by the resulting table."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

from brilliantfish.certified import ProofPlayer
from brilliantfish.fetch import digest, write_json
from brilliantfish.judge import guard, is_winning, review, strict_screen
from brilliantfish.matches import load_player
from brilliantfish.player import MATE_THRESHOLD
from brilliantfish.ranking import Ranker
from brilliantfish.tactics import offers
from brilliantfish.teacher import Stockfish

from .opening_data import Counts, Hist, blocked, frequencies
from .opening_scan import position

KNOWN = position("e2e4 e7e5 g1f3 b8c6 b1c3 g8f6 f1c4".split()).key


def routes(cases):
    """Keep target moves and only their same-side ancestors."""
    possibilities = defaultdict(dict)
    for item in cases:
        h = tuple(item["history"])
        for move, result in item["judged"].items():
            if result["strict"] != "sound_offer":
                continue
            possibilities[h][move] = "target"
            for i in range(len(h) - 2, -1, -2):
                possibilities[h[:i]].setdefault(h[i], "setup")
    return dict(possibilities)


def evaluate_root(sf, pos, base, candidates, depth):
    original = sf.analyse(pos, depth=depth, multipv=3)
    missing = ({base} | set(candidates)) - {line.move for line in original}
    if missing:
        subset = [line.move for line in original] + sorted(missing)
        joint = sf.analyse(pos, depth=depth, multipv=len(subset), moves=subset)
    else:
        joint = original
    by_move = {line.move: line for line in joint}
    if set(candidates) - by_move.keys() or base not in by_move:
        raise ValueError("missing move from a verified comparison")
    checks = {}
    for move, kind in sorted(candidates.items()):
        line = by_move[move]
        veto = guard(joint[0], line) or guard(original[0], line) or guard(by_move[base], line)
        if (
            not veto
            and any(is_winning(item) for item in [joint[0], original[0], by_move[base]])
            and not is_winning(line)
        ):
            veto = "preserve_win"
        details = None
        if kind == "setup":
            if any(o.credible or o.uncertain for o in offers(pos, move)):
                veto = veto or "new_risk"
        elif kind == "target":
            result = review(sf, pos, move, lines=joint, depth=depth)
            strict = strict_screen(pos, result)
            details = {
                "v1": result.verdict,
                "strict": strict,
                "accepted": result.accepted.as_dict() if result.accepted else None,
                "declined": result.declined.as_dict() if result.declined else None,
            }
            if strict != "sound_offer":
                veto = veto or strict
        else:
            raise ValueError("unknown opening action")
        checks[move] = {"kind": kind, "veto": veto, "review": details}
    return {
        "global": [item.as_dict() for item in original],
        "joint": [item.as_dict() for item in joint],
        "checks": checks,
    }


def verify_routes(runs, stockfish, workers):
    route = runs / "route"
    screen = json.loads((route / "screen.json").read_bytes())
    proposals = json.loads((route / "proposals.json").read_bytes())
    student = runs / "pilot/student/best.safetensors"
    ranker = student.with_name("ranker.json")
    identity = {
        "model": digest(student),
        "ranker": digest(ranker),
        "frequencies": digest(route / "build.json"),
    }
    if (
        identity != proposals["identity"]
        or screen["trace"]["input"] != digest(route / "proposals.json")
        or screen["trace"]["teacher"] != digest(stockfish)
    ):
        raise ValueError("mismatched inputs")
    origin = {
        **identity,
        "screen": digest(route / "screen.json"),
        "engine": digest(stockfish),
        "version": "opening-1",
    }
    candidates = routes(screen["cases"])
    net = load_player(student)
    rank = Ranker.load(ranker)
    requests = []
    for h, actions in sorted(candidates.items()):
        pos = position(h)
        baseline = ProofPlayer("learned", rank).decide(
            pos, model=net, depth=2, nodes=6000, shared_limit=True
        )
        requests.append(
            {"history": list(h), "actions": actions, "base": baseline.selected.as_dict()}
        )
    print(
        "prefixes",
        len(requests),
        "targets",
        sum(k == "target" for c in candidates.values() for k in c.values()),
        flush=True,
    )

    def shard(slots):
        results = []
        with Stockfish(stockfish, timeout=180) as sf:
            for i in slots:
                request = requests[i]
                path = route / "deep" / f"{i:04d}.json"
                pos = position(request["history"])
                if path.exists():
                    row = json.loads(path.read_bytes())
                    if row["origin"] != origin or row["request"] != request:
                        raise ValueError(f"outdated opening record {i}")
                else:
                    root = request["base"]
                    checks = {}
                    for d in (16, 20):
                        checks[str(d)] = evaluate_root(
                            sf, pos, root["move"], request["actions"], d
                        )
                    row = {"request": request, "origin": origin, "audits": checks}
                    write_json(path, row)
                results.append((i, row))
        return results

    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = list(
            pool.map(shard, [range(j, len(requests), workers) for j in range(workers)])
        )
    rows = [v for i, v in sorted(item for part in parts for item in part)]
    write_json(route / "audits.json", dict(origin=origin, rows=rows))
    return rows


def eligible(rows):
    base = {}
    options = defaultdict(dict)
    reasons = Counter()
    for row in rows:
        req = row["request"]
        history = tuple(req["history"])
        current = req["base"]
        base[history] = current["move"]
        for move, kind in req["actions"].items():
            veto = next(
                (v for audit in row["audits"].values() if (v := audit["checks"][move]["veto"])),
                None,
            )
            if current["cp"] >= MATE_THRESHOLD or current["reason"] == "proved_offer":
                veto = "base_mates"
            if not veto:
                options[history][move] = kind
            reasons[kind + "." + (veto or "passed")] += 1
    return base, dict(options), dict(reasons)


def solve(counts: Counts, base: dict[Hist, str], allowed: dict):
    """Maximize smoothed response coverage bottom-up, stopping at the first target."""
    entries = {}
    values = {}
    for h in sorted(base, key=lambda t: (-len(t), t)):
        actions = allowed.get(h, {})
        candidates = []
        for move in sorted(set(actions) | {base[h]}):
            kind = actions.get(move, "default")
            if kind == "target":
                gain = 1.0
            else:
                replies = counts.get(h + (move,), Counter())
                gain = sum(
                    n * values.get(h + (move, reply), 0.0)
                    for reply, n in sorted(replies.items())
                ) / (replies.total() + 4)
            candidates.append((gain, move == base[h], move, kind))
        mass, _, move, kind = max(candidates)
        values[h] = mass
        if mass and (kind == "target" or move != base[h]):
            entries[h] = {
                "history": list(h),
                "move": move,
                "base": base[h],
                "kind": kind,
                "planning_mass": mass,
            }
    return [entries[k] for k in sorted(entries)]


def assemble(runs, rows):
    directory = runs / "route"
    build = json.loads((directory / "build.json").read_bytes())
    counts = {tuple(r["history"]): Counter(r["replies"]) for r in build["prefixes"]}
    base, allowed, reasons = eligible(rows)
    entries = solve(counts, base, allowed)
    report = {
        "protocol": "opening-1",
        "audit_sha256": digest(directory / "audits.json"),
        "data_sha256": digest(directory / "build.json"),
        "checks": reasons,
        "counts": dict(Counter(e["kind"] for e in entries)),
        "entries": entries,
    }
    file = directory / "book.json"
    if file.exists() and json.loads(file.read_bytes()) != report:
        raise ValueError("will not replace a different frozen opening table")
    if not file.exists():
        write_json(file, report)
    print(report["counts"], reasons, digest(file), flush=True)


def coverage(counts, base, entries, color, policy):
    """Attribute all covered mass to terminal exact histories, not visits."""
    if policy not in {"base", "target", "route"} or color not in {"w", "b"}:
        raise ValueError("unknown policy or color")
    table = {tuple(row["history"]): row for row in entries}

    @cache
    def visit(h):
        if len(h) >= 12:
            return Counter()
        if ("wb"[len(h) % 2]) == color:
            if h not in base:
                return Counter()
            entry = table.get(h)
            if entry and entry["base"] != base[h]:
                raise ValueError("opening table and control do not match")
            use = entry and (
                policy == "route" or (policy == "target" and entry["kind"] == "target")
            )
            move = entry["move"] if use else base[h]
            if entry and entry["kind"] == "target" and move == entry["move"]:
                return Counter({h: 1.0})
            return visit(h + (move,))
        branches = counts.get(h, Counter())
        total = Counter()
        for reply, n in sorted(branches.items()):
            for target, p in visit(h + (reply,)).items():
                total[target] += p * n / branches.total()
        return total

    result = visit(())
    return {
        "mass": result.total(),
        "excluding_known_mass": sum(p for h, p in result.items() if position(h).key != KNOWN),
        "targets": len(result),
    }


def evaluate(runs):
    directory = runs / "route"
    book = json.loads((directory / "book.json").read_bytes())
    if book["data_sha256"] != digest(directory / "build.json") or book[
        "audit_sha256"
    ] != digest(directory / "audits.json"):
        raise ValueError("inconsistent frozen opening table")
    build = json.loads((directory / "build.json").read_bytes())
    rows = json.loads((directory / "audits.json").read_bytes())["rows"]
    base, allowed, _ = eligible(rows)
    original = {tuple(r["history"]): Counter(r["replies"]) for r in build["prefixes"]}
    if solve(original, base, allowed) != book["entries"]:
        raise ValueError("frozen opening rules no longer match")
    counts, _, report = frequencies(runs, "2026-05", blocked(runs) | set(build["groups"]))
    result = {
        "book": digest(directory / "book.json"),
        "build": build["report"],
        "evaluation": report,
        "opportunity": {
            color: {
                policy: coverage(counts, base, book["entries"], color, policy)
                for policy in ("base", "target", "route")
            }
            for color in "wb"
        },
    }
    write_json(directory / "exposure.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("build", "evaluate"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--stockfish", type=Path, default=os.getenv("BRILLIANTFISH_STOCKFISH"))
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    args = parser.parse_args()
    if args.stage == "evaluate":
        evaluate(args.runs)
    else:
        if not args.stockfish:
            parser.error("set BRILLIANTFISH_STOCKFISH")
        assemble(args.runs, verify_routes(args.runs, args.stockfish, args.workers))
