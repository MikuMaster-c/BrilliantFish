"""A three-arm paired practice test. Each response is produced by the actual board."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from brilliantfish import arena, certified, conversion, player, practice, repertoire, risk
from brilliantfish.external import ExternalOpponent
from brilliantfish.fetch import digest, write_json
from brilliantfish.prepare import canonical
from brilliantfish.teacher import Stockfish

from .coverage_audit import fingerprint
from .temporary import assess

LEVELS = (0, 3, 20)
RATINGS = (500, 1500)
SEEDS = range(16101, 16165)
PREP_SEEDS = range(18101, 18197)
BOOK = "082804427e49a9a1835ba5be3568db100581d98d94057529f91459cfe473b002"
CHECKPOINT = "ba14208b2992d85502f5fb501934abf6aaaeb355e9f3fdf90e326911f562524f"


def setup_book(runs):
    book = runs / "route-confirm/book.json"
    if digest(book) != BOOK:
        raise ValueError("unexpected opening table")
    return book


def inputs(runs, checkpoint, *, prepare=False):
    if digest(checkpoint) != CHECKPOINT:
        raise ValueError("unexpected Maia-3 5M weights")
    folder = runs / "pilot/student"
    seeds = PREP_SEEDS if prepare else SEEDS
    modules = (practice, risk, certified, player, arena)
    if prepare:
        modules += (conversion, repertoire)
    return dict(
        programs={m.__name__: fingerprint(Path(m.__file__).read_text("utf8")) for m in modules},
        weights=digest(folder / "best.safetensors"),
        ranker=digest(folder / "ranker.json"),
        opponent=CHECKPOINT,
        seed_range=[min(seeds), max(seeds)],
        levels=list(LEVELS),
        ratings=list(RATINGS),
        base="prepare" if prepare else "control",
        **({"opening_sha256": digest(setup_book(runs))} if prepare else {}),
        max_plies=200,
        start="standard",
        depth=2,
        base_nodes=6000,
        extra_nodes=risk.EXTRA_NODES,
    )


def init(runs, prepare=False):
    global server
    model = runs / "pilot/student"
    server = practice.make_server(
        model / "best.safetensors",
        model / "ranker.json",
        book_path=setup_book(runs) if prepare else None,
    )
    server.server_close()


def command(checkpoint, rating):
    return [
        sys.executable,
        "-B",
        "-s",
        "-P",
        "-u",
        "-m",
        "maia3.uci",
        "--model",
        "maia3-5m",
        "--checkpoint-path",
        str(checkpoint.resolve()),
        "--local-files-only",
        "--device",
        "cpu",
        "--use-uci-history",
        "--seed",
        "{seed}",
        "--elo",
        str(rating),
        "--temperature",
        "1.0",
        "--top-p",
        "1.0",
        "--multipv",
        "1",
    ]


def play_game(
    level, rating, seed, color, opponent, opening=arena.OPENINGS[0], *, prepare=False
):
    group = arena._group(opening, f"maia3-5m-{rating}", seed, 200)
    trace = []
    if prepare:
        server.proof.reset()

    def select(pos):
        request = dict(
            human="b" if color == "w" else "w",
            mode="prepare" if prepare else "control",
            moves=list(pos.moves),
            play=True,
            brilliance_risk=level,
        )
        decision = practice._turn(
            request, server.model, server.proof, server.book if prepare else None
        )["decision"]
        trace.append(decision)
        return decision["move"]

    row = arena._play(
        group, "style" if level else "control", color, opening.position(), select, opponent
    )
    row.update(level=level, trace=trace)
    validate(row, prepare=prepare)
    return row


def validate(row, *, prepare=False):
    risk.validate_risk(row["level"])
    if row["variant"] != ("style" if row["level"] else "control"):
        raise ValueError("risk level does not match variant")
    if row["reason"] in {"timeout", "illegal_move", "selector_error"}:
        raise ValueError(f"invalid game: {row['reason']} {row['detail']}")
    for (pos, move), note in zip(arena.decisions(row), row["trace"], strict=True):
        detail = note.get("risk")
        setup = note["reason"] == "book_setup"
        if note["reason"].startswith("book_"):
            if not prepare or not setup or detail is not None or note["depth"] != 0:
                raise ValueError("unexpected opening override")
            prefix = ("e2e4", "e7e5", "g1f3", "b8c6")
            if pos.moves + (move,) != prefix[: len(pos.moves) + 1]:
                raise ValueError("different opening preparation")
        if note["move"] != move or bool(detail) != bool(row["level"] and not setup):
            raise ValueError("missing decision trace")
        extra = detail["nodes"] if detail else 0
        base_nodes = note["nodes"] - extra
        if (
            not 0 <= extra <= risk.EXTRA_NODES
            or not 0 <= base_nodes <= (24000 if prepare and pos.repetitions > 1 else 6000)
            or (base_nodes == 0 and not (prepare and note["reason"] == "proof_continuation"))
        ):
            raise ValueError("unexpected search size")
        if not detail:
            if note["reason"] == "risk_offer":
                raise ValueError("zero cap must preserve the base move")
            continue
        if detail["budget_pp"] != row["level"]:
            raise ValueError("unexpected risk cap")
        if detail["status"] in ("selected", "over_budget"):
            series = detail["comparisons"]
            if [p["depth"] for p in series] != [2, 3, 4]:
                raise ValueError("incomplete comparison")
            prices = [risk.Price(p["depth"], p["base_cp"], p["offer_cp"]) for p in series]
            worst = max(prices, key=lambda p: (p.difference, p.depth))
            cost = max(0.0, worst.difference)
            if (
                [p.as_dict() for p in prices] != series
                or any(detail.get(k) != v for k, v in worst.as_dict().items())
                or detail["required_pp"] != max(1, math.ceil(cost))
                or (detail["status"] == "selected") != (cost <= row["level"])
                or detail["offer_move"] == detail["base_move"]
                or detail["offer_move"] not in pos.legal
                or (detail["status"] == "over_budget" and detail["base_move"] != move)
            ):
                raise ValueError("inconsistent risk comparison")
        if detail["status"] == "selected":
            if (
                detail["offer_move"] != move
                or detail["required_pp"] > row["level"]
                or detail["loss_pp"] > row["level"]
                or note["reason"] != "risk_offer"
                or detail["base_move"] not in pos.legal
            ):
                raise ValueError("invalid risk decision")
        elif note["reason"] == "risk_offer":
            raise ValueError("unpriced change")


def play_group(task):
    folder, checkpoint, stamp, rating, seed, prepare = task
    path = folder / f"{rating}-{seed}.json"
    if path.exists():
        return
    slots = [(level, color) for color in "wb" for level in LEVELS]
    random.Random(f"risk:{rating}:{seed}").shuffle(slots)
    with ExternalOpponent(command(checkpoint, rating), timeout=90) as factory:
        games = [
            play_game(level, rating, seed, color, factory(seed), prepare=prepare)
            for level, color in slots
        ]
        factory.check()
    write_json(path, dict(stamp=stamp, sha256=fingerprint(games), games=games))


def groups(folder, stamp, *, prepare=False):
    for rating in RATINGS:
        for seed in PREP_SEEDS if prepare else SEEDS:
            record = json.loads((folder / f"{rating}-{seed}.json").read_bytes())
            games = record["games"]
            if record["stamp"] != stamp or fingerprint(games) != record["sha256"]:
                raise ValueError("stale game data")
            paired = {}
            for row in games:
                validate(row, prepare=prepare)
                if (row["seed"], row["opponent"], row["opening_plies"], row["max_plies"]) != (
                    seed,
                    f"maia3-5m-{rating}",
                    0,
                    200,
                ):
                    raise ValueError("wrong game settings")
                paired[row["color"], row["level"]] = row
            if len(games) != len(paired) or set(paired) != {
                (c, limit) for c in "wb" for limit in LEVELS
            }:
                raise ValueError("missing game")
            yield rating, paired


def first_change(baseline, experiment):
    if baseline["moves"] == experiment["moves"]:
        return False
    first = next(
        (i for i, (a, b) in enumerate(zip(baseline["moves"], experiment["moves"])) if a != b),
        None,
    )
    if first is None:
        raise ValueError("one game stopped earlier on the same line")
    if (
        "wb"[first % 2] != experiment["color"]
        or experiment["trace"][first // 2].get("risk", {}).get("base_move")
        != baseline["moves"][first]
        or experiment["trace"][first // 2]["reason"] != "risk_offer"
    ):
        raise ValueError("first difference was not authorized by the slider")
    return True


def review(folder, cfg, sf, *, depth=16):
    prepare = cfg["base"] == "prepare"
    positions = {(r, n): set() for r in RATINGS for n in LEVELS}
    metrics = {(r, limit): Counter() for r in RATINGS for limit in LEVELS}
    audits = {}
    transitions = {(r, limit): Counter() for r in RATINGS for limit in LEVELS}
    outcome = {1: "win", 0.5: "draw", 0: "loss", None: "unresolved"}
    hashes = []
    for rating, table in groups(folder, fingerprint(cfg), prepare=prepare):
        for c in "wb":
            base = table[c, 0]
            for level in LEVELS:
                row = table[c, level]
                hashes.append(fingerprint(row))
                m = metrics[rating, level]
                m.update(
                    games=1, decisions=row["decisions"], changed=int(first_change(base, row))
                )
                m[outcome[row["score"]]] += 1
                if row["moves"] != base["moves"]:
                    pair = outcome[base["score"]] + "_to_" + outcome[row["score"]]
                    transitions[rating, level][pair] += 1
                count = strict = 0
                for (pos, mv), note in zip(arena.decisions(row), row["trace"], strict=True):
                    if note["reason"] != "risk_offer":
                        continue
                    count += 1
                    original = note["risk"]["base_move"]
                    key = fingerprint([pos.moves, original, mv])
                    if key not in audits:
                        audits[key] = assess(sf, pos, original, mv, depth)
                    event = audits[key]
                    strict += int(event["strict"] == "sound_offer")
                    if prepare and event["strict"] == "sound_offer":
                        positions[rating, level].add(canonical(pos))
                    m["outside_guard"] += int(bool(event["relative_veto"]))
                m.update(
                    switches=count,
                    strict=strict,
                    won_with_strict=int(strict > 0 and row["score"] == 1),
                )
    if prepare:
        for k, counts in metrics.items():
            counts["distinct_strict_positions"] = len(positions[k])
    suffix = "" if depth == 16 else f"-d{depth}"
    write_json(folder / f"review{suffix}.json", audits)
    out = dict(
        config=cfg,
        rows=fingerprint(hashes),
        distinct_switches=len(audits),
        judge=sf.name,
        engine_sha256=digest(sf.path),
        depth=depth,
        results={
            str(r): {str(limit): dict(metrics[r, limit]) for limit in LEVELS} for r in RATINGS
        },
        changed_game_outcomes={
            str(r): {str(limit): dict(transitions[r, limit]) for limit in LEVELS}
            for r in RATINGS
        },
    )
    write_json(folder / f"summary{suffix}.json", out)
    print(json.dumps(out["results"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--stockfish", type=Path, default=os.getenv("BRILLIANTFISH_STOCKFISH"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    parser.add_argument("--prepare", action="store_true", help="test setup moves only")
    args = parser.parse_args()
    if not args.stockfish:
        parser.error("supply the offline Stockfish reviewer")
    cfg = inputs(args.runs, args.checkpoint, prepare=args.prepare)
    folder = args.runs / "win-risk" / ("preparation" if args.prepare else "confirmation")
    jobs = [
        (folder, args.checkpoint, fingerprint(cfg), rating, seed, args.prepare)
        for seed in (PREP_SEEDS if args.prepare else SEEDS)
        for rating in RATINGS
    ]
    with ProcessPoolExecutor(
        args.workers, initializer=init, initargs=(args.runs, args.prepare)
    ) as pool:
        done = [pool.submit(play_group, job) for job in jobs]
        for i, future in enumerate(as_completed(done), 1):
            future.result()
            print(f"{i}/{len(jobs)} groups", flush=True)
    if inputs(args.runs, args.checkpoint, prepare=args.prepare) != cfg:
        raise ValueError("changed simulation inputs")
    with Stockfish(args.stockfish, timeout=180) as sf:
        if sf.name != "Stockfish 19":
            raise ValueError("expected Stockfish 19")
        review(folder, cfg, sf)
        if args.prepare:
            review(folder, cfg, sf, depth=20)


if __name__ == "__main__":
    main()
