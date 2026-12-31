"""Pinned April holdout and blind teacher labels for the CPU learning curve.

Run as python -m experiments.curve_data prepare, then ... label. Neither command
reads model outputs. The labeling command never prints teacher results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import Counter
from itertools import groupby
from pathlib import Path
from urllib.request import Request, urlopen

from brilliantfish.fetch import SIZE, SOURCES, digest, write_bytes, write_json
from brilliantfish.label import annotate
from brilliantfish.prepare import canonical, restore, to_record
from brilliantfish.rules import Position
from brilliantfish.sources import Sample, SourceStats, iter_game_decisions, iter_puzzles
from brilliantfish.tactics import offers
from brilliantfish.teacher import Stockfish

MONTH = "2026-04"
URL = f"https://database.lichess.org/standard/lichess_db_standard_rated_{MONTH}.pgn.zst"
PIN = "93fc8b53bc1ff466d7cbb50cc59888877312f0fc928681affa66c159f8fa7bb7"
SEED = 6173
PRIOR = {
    "pilot/positions.jsonl": "52499ddf363b004aa55c9ff365c2aec7b12f03e16ddf7d86bb1f9b51ca323013",
    "dev/challenge.jsonl": "04db8c7c632ac4f54974dded152578bfd2a0239ef944b557ef463bc0ab8142c4",
    "confirm/challenge.jsonl": "27c7f544a7f519a77c565e53cccc4f9a64509a977eedc541ed8400a664370141",
    "aug/challenge.jsonl": "6f4630ea92f3f4e82e3e318735e6f8502c315ce617d76f65c66bc52cc81e1bc6",
    "jul/challenge.jsonl": "17249d07019efb7b8599cacffebd9adede99380d9c24526f8735b9397ac2b23f",
}
BUILD = "85c5bad5f590769c65ad02e725bdbc0aafbdf6d992333c7edf51f642dabb6732"
MAY = "fc95565721a066a174cf13244f63f79de21a39021bfaa0dab9223932355763a3"


def checked(path: Path, pin: str) -> Path:
    if digest(path) != pin:
        raise ValueError(f"changed input: {path.name}")
    return path


def source(raw: Path) -> Path:
    path = raw / f"standard-{MONTH}.part.zst"
    if not path.exists():
        req = Request(
            URL,
            headers={
                "Range": f"bytes=0-{SIZE - 1}",
                "Accept-Encoding": "identity",
                "User-Agent": "BrilliantFish/0.1 (+https://github.com/MikuMaster-c/BrilliantFish)",
            },
        )
        with urlopen(req, timeout=45) as res:
            if res.status != 206 or not res.headers.get("Content-Range", "").startswith(
                f"bytes 0-{SIZE - 1}/"
            ):
                raise ValueError("expected a partial April response")
            data = res.read(SIZE + 1)
        if len(data) != SIZE or hashlib.sha256(data).hexdigest() != PIN:
            raise ValueError("different April archive")
        write_bytes(path, data)
    return checked(path, PIN)


def exclusions(runs: Path):
    """Block previous boards as well as the IDs used for the two opening months."""
    groups, keys = set(), set()
    for name, pin in PRIOR.items():
        with checked(runs / name, pin).open(encoding="utf8") as records:
            for line in records:
                row = json.loads(line)
                keys.add(canonical(Position(row["fen"])))
                groups.add(row["group"])
    if (len(keys), len(groups)) != (13567, 12974):
        raise ValueError("unexpected earlier panel")
    info = {"prior_positions": len(keys), "prior_groups": len(groups)}
    puzzles = checked(runs / "raw/puzzles.part.zst", SOURCES["puzzles"][1])
    for item in iter_puzzles(puzzles, limit=1000):
        groups.add(item.group)
        keys.add(canonical(item.position))
    info.update(with_reserved_groups=len(groups), with_reserved_positions=len(keys))
    build = json.loads(checked(runs / "route/build.json", BUILD).read_bytes())
    groups.update(build["groups"])
    # The May coverage report contains counts but does not retain group IDs.
    # Reconstruct its exact legal-game membership from the pinned local input.
    may = checked(runs / "raw/standard-2026-05.part.zst", MAY)
    more = {g for g, _ in groupby(iter_game_decisions(may), key=lambda s: s.group)} - groups
    if (len(build["groups"]), len(more)) != (6077, 6154):
        raise ValueError("unexpected opening sample")
    groups.update(more)
    info.update(
        build_groups=len(build["groups"]), coverage_groups=len(more), total_groups=len(groups)
    )
    return groups, keys, info


def eligible(stream, groups, keys):
    """Keep small replay indices. All records have already passed full PGN validation."""
    games = {}
    for group, game in groupby(stream, key=lambda s: s.group):
        if group in groups or group in games:
            continue
        windows = []
        for sample in game:
            pos = sample.position
            ply = len(pos.moves)
            if not 12 <= ply < 120 or len(pos.legal) < 2 or pos.outcome():
                continue
            key = canonical(pos)
            if key not in keys:
                windows.append((ply, key))
                history = pos.moves + (sample.move,)
        if windows:
            games[group] = (history, windows)
    return games


def extract(group, history, selected):
    """Rebuild all plies, including mandatory replies omitted by the decision iterator."""
    pos = Position()
    for ply, move in enumerate(history):
        if ply in selected:
            if canonical(pos) != selected[ply]:
                raise ValueError("inconsistent history or replay index")
            yield Sample(group, "game", pos, move)
        pos = pos.play(move)


def draw(games, *, natural=1024, offer=512):
    # A permutation of mother games makes sampling independent of game length.
    # Per-game RNG streams leave that permutation unchanged by decisions within a game.
    order = sorted(games)
    random.Random(SEED).shuffle(order)
    used = set()
    rows = []
    counts = Counter()
    for group in order:
        if counts["natural"] >= natural and counts["offer"] >= offer:
            break
        history, windows = games[group]
        selected = {ply: key for ply, key in windows if key not in used}
        if not selected:
            counts["duplicates_only"] += 1
            continue
        rng = random.Random(f"{SEED}:{group}")
        if counts["natural"] < natural:
            # No consultation of the recorded move or sacrifice filter before this draw.
            stratum = "natural"
            ply = rng.choice(list(selected))
            chosen = next(extract(group, history, {ply: selected[ply]}))
        else:
            stratum = "offer"
            counts["offer_games_screened"] += 1
            choices = [
                s
                for s in extract(group, history, selected)
                if any(o.credible for o in offers(s.position, s.move))
            ]
            if not choices:
                continue
            chosen = rng.choice(choices)
        counts[stratum] += 1
        used.add(canonical(chosen.position))
        rows.append({**to_record(chosen, SEED), "split": "test", "stratum": stratum})
    random.Random(f"{SEED}:panel").shuffle(rows)
    return rows, dict(counts)


def validate(rows, groups, keys):
    groups, keys = groups.copy(), keys.copy()
    if not rows:
        raise ValueError("empty panel")
    for row in rows:
        pos = restore(row)
        key = canonical(pos)
        if (
            row["source"] != "game"
            or row["split"] != "test"
            or row["stratum"] not in ("natural", "offer")
            or not 12 <= len(pos.moves) < 120
            or len(pos.legal) < 2
            or row["group"] in groups
            or key in keys
        ):
            raise ValueError("unexpected or duplicate held-out sample")
        groups.add(row["group"])
        keys.add(key)


def prepare(runs: Path):
    raw = source(runs / "raw")
    print("Checking exclusions", flush=True)
    groups, keys, info = exclusions(runs)
    print("Loading April decisions", flush=True)
    stats = SourceStats()
    games = eligible(iter_game_decisions(raw, stats=stats), groups, keys)
    print("Sampling from", len(games), "games", flush=True)
    rows, counts = draw(games)
    validate(rows, groups, keys)
    data = "".join(
        json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in rows
    ).encode()
    path = runs / "curve/panel.jsonl"
    if path.exists() and path.read_bytes() != data:
        raise ValueError("different panel exists")
    write_bytes(path, data)
    meta = {
        "schema": 1,
        "month": MONTH,
        "url": URL,
        "license": "CC0-1.0",
        "seed": SEED,
        "input_sha256": PIN,
        "bytes": SIZE,
        "excluded_inputs": {
            **PRIOR,
            "route/build.json": BUILD,
            "raw/puzzles.part.zst": SOURCES["puzzles"][1],
            "raw/standard-2026-05.part.zst": MAY,
        },
        "excluded": info,
        "records": stats.as_dict(),
        "eligible_games": len(games),
        "eligible_decisions": sum(len(w) for _, w in games.values()),
        "sampling": counts,
        "rows": len(rows),
        "by_source": {"game": len(rows)},
        "selected": dict(Counter(row["stratum"] for row in rows)),
        "sha256": digest(path),
    }
    write_json(path.with_suffix(".manifest.json"), meta)
    return meta


def label(runs: Path, executable: Path):
    source = runs / "curve/panel.jsonl"
    meta = json.loads(source.with_suffix(".manifest.json").read_bytes())
    if meta["input_sha256"] != PIN or meta["seed"] != SEED:
        raise ValueError("changed sampling conditions")
    checked(source, meta["sha256"])
    output = source.with_name("labels.jsonl")
    with Stockfish(executable, timeout=120, hash_mb=16) as sf:
        if sf.name != "Stockfish 19":
            raise ValueError("expected Stockfish 19")
        summary = annotate(
            source,
            output,
            sf,
            depth=12,
            verify=12,
            progress=lambda n, total: print(f"{n}/{total}", flush=True),
        )
    if summary["source_sha256"] != meta["sha256"] or summary["by_source"] != meta["by_source"]:
        raise ValueError("unexpected label provenance")
    checked(output, summary["sha256"])
    return {
        k: summary[k]
        for k in ("source_sha256", "sha256", "rows", "by_source", "executable_sha256")
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "label"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--stockfish", type=Path, default=os.getenv("BRILLIANTFISH_STOCKFISH"))
    args = parser.parse_args()
    if args.stage == "prepare":
        print(json.dumps(prepare(args.runs), indent=2))
    else:
        if not args.stockfish:
            parser.error("supply --stockfish or BRILLIANTFISH_STOCKFISH")
        print(json.dumps(label(args.runs, args.stockfish), indent=2))
