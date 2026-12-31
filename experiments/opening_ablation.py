"""Nine retrospective, from-start branch replays. See docs/research/opening-ablation.md.

Run in the same offline environment as the two source matches. The setup_only
branch removes target and follow rules. The setup_target branch drops only
follow rules. Never pool these selected continuations with the original games.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from brilliantfish import arena, pgn
from brilliantfish.certified import ProofPlayer
from brilliantfish.external import ExternalOpponent
from brilliantfish.fetch import digest, write_json
from brilliantfish.judge import VERSION
from brilliantfish.teacher import Stockfish

_spec = importlib.util.spec_from_file_location(
    "_ablation_confirmation", Path(__file__).with_name("route_confirm.py")
)
confirm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(confirm)
runner = confirm.runner
OUTPUT = Path("runs/ablation")
BOOK = Path("runs/route-confirm/book.json")
SOURCES = {500: Path("runs/route-confirm/match"), 1500: Path("runs/stress/match")}
REMOVED = {"setup_only": {"target", "follow"}, "setup_target": {"follow"}}
# Lock the exact two source populations and their adjudications before selecting slots.
PINNED = {
    500: (
        "f1e03e41c161e006a7390aad7e9bc3d0d4c4b83d63501ac61f7a13b2b1e9671d",
        "da26b4b2baa248c333f124b39d476136fe3469e87fc9ab5fbefa0d34bc703964",
    ),
    1500: (
        "7dc90fe3b270725ccfaca143a8f67eabfdaee1784ceaa202becd390569bdf891",
        "c117f1134367bad81f8b34b8c7db95c644ab0aabdcc654511af8f706eb5d1246",
    ),
}


def _read(path):
    return json.loads(path.read_bytes())


def _command(checkpoint, elo):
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
        str(checkpoint),
        "--local-files-only",
        "--device",
        "cpu",
        "--use-uci-history",
        "--seed",
        "{seed}",
        "--elo",
        str(elo),
        "--temperature",
        "1.0",
        "--top-p",
        "1.0",
        "--multipv",
        "1",
    ]


def _config(checkpoint, elo):
    args = SimpleNamespace(
        command=_command(checkpoint, 500),
        book=BOOK,
        model=runner.STUDENT / "best.safetensors",
        ranker=runner.STUDENT / "ranker.json",
    )
    config = runner._configuration(args)
    if elo == 1500:
        config.update(
            seeds=list(range(13001, 13033)),
            opponent="maia3-5m-1500",
            elo=1500,
            command_hash=runner._hash(_command(checkpoint, 1500)),
        )
        config["code"]["stress_match.py"] = digest(Path(__file__).with_name("stress_match.py"))
    return config


def _source(checkpoint, engine, elo):
    folder = SOURCES[elo]
    config = _config(checkpoint, elo)
    transcript, events = folder / "games.jsonl", folder / "games.d16.events.json"
    games_hash, events_hash = digest(transcript), digest(events)
    results = _read(folder / "results.json")
    inputs = dict(
        config=config,
        engine=digest(engine),
        protocol=VERSION,
        transcript=games_hash,
        depth=16,
        recheck=20,
    )
    if (
        (games_hash, events_hash) != PINNED[elo]
        or config != _read(folder / "config.json")
        or inputs != results["inputs"]
        or events_hash != results["events"]
    ):
        raise ValueError(f"source or frozen configuration changed at {elo}")
    slots = {}
    for g, r in zip(arena.read_jsonl(transcript), _read(events), strict=True):
        key = g["variant"], g["seed"], g["color"]
        if (
            key in slots
            or g["opponent"] != config["opponent"]
            or g["id"] != r["id"]
            or g["opening"] != "start"
            or g["opening_plies"]
            or g["max_plies"] != runner.LIMIT
        ):
            raise ValueError("duplicate or misaligned source")
        slots[key] = g, r
    if set(slots) != {
        (v, s, c) for v in ("control", "style") for s in config["seeds"] for c in "wb"
    }:
        raise ValueError("incomplete source population")
    return slots, dict(**inputs, events=events_hash)


def _plan(sources):
    jobs = {}
    for elo, slots in sources.items():
        for (variant, seed, color), (g, _) in sorted(slots.items()):
            if variant != "style":
                continue
            for branch, disabled in REMOVED.items():
                first = next(
                    (
                        d
                        for d in g["trace"]
                        if d["kind"] in disabled and d["status"] == "changed"
                    ),
                    None,
                )
                if first is None:
                    continue
                kind = "target" if branch == "setup_only" else "follow"
                if (
                    first["kind"] != kind
                    or first["base"] == first["move"]
                    or first["move"] != g["moves"][first["ply"]]
                ):
                    raise ValueError("inconsistent first book change")
                jobs[elo, branch, seed, color] = (g, first)
    return jobs


def _inputs(checkpoint, engine):
    sources = {}
    snapshot = {"program": digest(Path(__file__)), "sources": {}}
    for elo in SOURCES:
        sources[elo], snapshot["sources"][str(elo)] = _source(checkpoint, engine, elo)
    jobs = _plan(sources)
    sizes = {
        (rating, arm): sum((e, b) == (rating, arm) for e, b, _, _ in jobs)
        for rating in SOURCES
        for arm in REMOVED
    }
    if sizes != {
        (500, "setup_only"): 5,
        (500, "setup_target"): 2,
        (1500, "setup_only"): 2,
        (1500, "setup_target"): 0,
    }:
        raise ValueError("wrong replay population")
    snapshot["plan"] = [
        dict(
            elo=e,
            branch=b,
            seed=s,
            color=c,
            source=g["id"],
            ply=d["ply"],
            old=d["move"],
            new=d["base"],
        )
        for (e, b, s, c), (g, d) in jobs.items()
    ]
    return sources, jobs, snapshot


def _check_prefix(old, game, first):
    i = first["ply"]
    if (
        len(game["moves"]) <= i
        or game["moves"][:i] != old["moves"][:i]
        or game["moves"][i] != first["base"]
        or game["moves"][i] == old["moves"][i]
    ):
        raise ValueError("unexpected trajectory before or at divergence")
    for key in (
        "group",
        "variant",
        "seed",
        "color",
        "opponent",
        "max_plies",
        "opening",
        "opening_plies",
    ):
        if game[key] != old[key]:
            raise ValueError("wrong replay slot")
    for a, b in zip(old["trace"], game["trace"]):
        if a["ply"] > i:
            break
        if any(
            a[k] != b[k]
            for k in (
                "original",
                "ply",
                "base",
                "nodes",
                "proof_probes",
                "extra_nodes",
                "reason",
            )
        ):
            raise ValueError("different search on the shared prefix")
        if a["ply"] == i:
            if b["kind"] is not None or b["status"] is not None or b["move"] != a["base"]:
                raise ValueError("disabled entry in use")
            return
    raise ValueError("missing divergence trace")


def _validate(game, source, book, branch):
    _check_prefix(source[0], game, source[1])
    if game["branch"] != branch or game["reason"] in (
        "illegal_move",
        "timeout",
        "selector_error",
    ):
        raise ValueError("invalid replay or forfeit")
    target = None
    for (p, played), d in zip(arena.decisions(game), game["trace"], strict=True):
        confirm._check_conversion(p, d)
        entry = confirm._entry(book, p.moves, target)
        move, status = runner._decision(
            entry, d["base"], confirm._protected(d["cp"], d["reason"]), True
        )
        kind = entry["kind"] if entry else None
        if (d["ply"], d["kind"], d["status"], d["move"], played) != (
            len(p.moves),
            kind,
            status,
            move,
            move,
        ):
            raise ValueError("replay trace mismatch")
        if kind == "target" and move == entry["move"]:
            target = (*p.moves, move)


def _play(key, book, checkpoint):
    elo, branch, seed, color = key
    model, ranker = runner._players(
        runner.STUDENT / "best.safetensors", runner.STUDENT / "ranker.json"
    )
    player = confirm.ConfirmPlayer(model, ProofPlayer("learned", ranker), book, True)
    opening = arena.OPENINGS[0]
    group = arena._group(opening, f"maia3-5m-{elo}", seed, runner.LIMIT)
    with ExternalOpponent(_command(checkpoint, elo), timeout=120) as opponent:
        row = arena._play(group, "style", color, opening.position(), player, opponent(seed))
        opponent.check()
    return dict(**row, branch=branch, trace=player.log)


def _counts(pairs):
    games = list(pairs)

    def hits(g, r, field="strict", exclude=False):
        if g["id"] != r["id"]:
            raise ValueError("misaligned review")
        return len(runner._score_events(r["events"], field, exclude))

    return dict(
        games=len(games),
        wins=sum(g["score"] == 1 for g, _ in games),
        draws=sum(g["score"] == 0.5 for g, _ in games),
        losses=sum(g["score"] == 0 for g, _ in games),
        censored=sum(g["score"] is None for g, _ in games),
        decisions=sum(g["decisions"] for g, _ in games),
        candidates=sum(len(r["events"]) for _, r in games),
        rechecked_d20=sum(e["d20"] is not None for _, r in games for e in r["events"]),
        offers=sum(hits(g, r) for g, r in games),
        games_with_offer=sum(bool(hits(g, r)) for g, r in games),
        winning_games_with_proxy=sum(g["score"] == 1 and hits(g, r) > 0 for g, r in games),
        wins_with_proxy_without_known=sum(
            g["score"] == 1 and hits(g, r, exclude=True) > 0 for g, r in games
        ),
        wins_with_proxy_partial_d20=sum(
            g["score"] == 1 and hits(g, r, "mixed_strict") > 0 for g, r in games
        ),
    )


def _aggregate(sources, replays):
    if set(replays) != set(_plan(sources)):
        raise ValueError("missing or extra replay")
    levels = {}
    for elo, slots in sources.items():
        full = {(s, c): pair for (v, s, c), pair in slots.items() if v == "style"}
        level = dict(
            control=_counts(pair for (v, _, _), pair in slots.items() if v == "control"),
            full=_counts(full.values()),
        )
        for name in REMOVED:
            changed = {
                (s, c): pair for (e, b, s, c), pair in replays.items() if (e, b) == (elo, name)
            }
            level[name] = dict(
                replayed=len(changed),
                reused=len(full) - len(changed),
                changed_original=_counts(full[k] for k in changed),
                changed_replay=_counts(changed.values()),
                reconstructed=_counts((full | changed).values()),
            )
        levels[str(elo)] = level
    return {"new_games": len(replays), "levels": levels}


def run(stage, checkpoint, engine, output):
    if any(output.resolve().is_relative_to(p.resolve()) for p in SOURCES.values()):
        raise ValueError("replays cannot overwrite a source match")
    sources, jobs, snapshot = _inputs(checkpoint, engine)
    full = confirm._book(_read(BOOK))
    books = {
        name: {h: e for h, e in full.items() if e["kind"] not in disabled}
        for name, disabled in REMOVED.items()
    }
    plan = output / "plan.json"
    if plan.exists() and _read(plan) != snapshot:
        raise ValueError("incompatible prior replay plan")
    if not plan.exists():
        if (output / "games.jsonl").exists():
            raise ValueError("unrelated transcript in the output directory")
        write_json(plan, snapshot)
    if stage == "plan":
        print(json.dumps(snapshot["plan"]))
        return
    rows = {}
    for key, source in jobs.items():
        e, b, s, c = key
        path = output / "games" / f"{e}-{b}-{s}-{c}.json"
        signature = runner._hash([snapshot, key])
        if path.exists():
            row = runner._load(path, signature)
        elif stage == "audit":
            raise ValueError("cannot audit a missing game")
        else:
            row = _play(key, books[b], checkpoint)
        _validate(row, source, books[b], b)
        if not path.exists():
            runner._save(path, signature, row)
        rows[key] = row
        print("verified", *key, "ply", source[1]["ply"], flush=True)
    if _inputs(checkpoint, engine)[2] != snapshot:
        raise ValueError("inputs changed during replays")
    transcript = output / "games.jsonl"
    arena.write_jsonl(transcript, rows.values())
    if stage == "play":
        return
    reviewed = {}
    with Stockfish(engine, timeout=180) as sf:
        if sf.name != "Stockfish 19":
            raise ValueError("Stockfish 19 required")
        caches = ({}, {})
        for key, g in rows.items():
            reviewed[key] = (g, runner._inspect(g, sf, caches))
    if _inputs(checkpoint, engine)[2] != snapshot:
        raise ValueError("inputs changed during audit")
    events = output / "games.d16.events.json"
    write_json(events, [r for _, r in reviewed.values()])
    pgn_path = output / "games.d16.pgn"
    pgn.export(transcript, pgn_path, events=events)
    aggregate = _aggregate(sources, reviewed)
    write_json(
        output / "summary.json",
        dict(
            scope="Retrospective selected branches. Do not pool with either original match.",
            files={path.name: digest(path) for path in (plan, transcript, events, pgn_path)},
            unique_d16=len(caches[0]),
            unique_d20=len(caches[1]),
            aggregate=aggregate,
        ),
    )
    print(json.dumps(aggregate))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "play", "audit", "all"))
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--stockfish", type=Path, default=os.getenv("BRILLIANTFISH_STOCKFISH"))
    p.add_argument("--output", type=Path, default=OUTPUT)
    args = p.parse_args(argv)
    if not args.stockfish:
        p.error("supply --stockfish or BRILLIANTFISH_STOCKFISH")
    run(args.stage, args.checkpoint, args.stockfish, args.output)


if __name__ == "__main__":
    main()
