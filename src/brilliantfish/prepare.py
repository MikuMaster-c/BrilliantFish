"""Build a reproducible, de-identified CPU pilot from two pinned CC0 exports."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .fetch import SIZE, SOURCES, digest, protect_outputs, write_bytes, write_json
from .rules import Position
from .sources import Sample, SourceStats, iter_games, iter_puzzles


@dataclass(frozen=True)
class Budget:
    games: int = 4608
    sacrifices: int = 2304
    other_puzzles: int = 1280
    seed: int = 3701

    def __post_init__(self) -> None:
        if min(self.games, self.sacrifices, self.other_puzzles) < 0 or not (
            self.games + self.sacrifices + self.other_puzzles
        ):
            raise ValueError("choose nonnegative sampling counts and a nonempty pilot")


def canonical(pos: Position) -> str:
    """Same position under color exchange + rank reflection belongs to one group."""
    placement, turn, castles, ep = pos.key.split()
    if turn == "b":
        placement = "/".join(placement.swapcase().split("/")[::-1])
        castles = "".join(flag for flag in "KQkq" if flag.swapcase() in castles) or "-"
        if ep != "-":
            ep = ep[0] + str(9 - int(ep[1]))
    return f"{placement} w {castles} {ep}"


def partition(group: str, seed: int) -> str:
    bucket = int(hashlib.sha256(f"{seed}:{group}".encode()).hexdigest(), 16) % 100
    return "train" if bucket < 80 else "valid" if bucket < 90 else "test"


def to_record(sample: Sample, seed: int) -> dict:
    pos = sample.position
    return {
        "group": sample.group,
        "split": partition(sample.group, seed),
        "source": sample.source,
        "key": pos.key,
        "fen": pos.fen,
        "start_fen": pos.start_fen,
        "history": list(pos.moves),
        "repetitions": pos.repetitions,
        "played": sample.move,
        "sacrifice_theme": "sacrifice" in sample.tags,
    }


def restore(row: dict) -> Position:
    """Never trim a known move history to just the final board diagram."""
    pos = Position(row["start_fen"])
    for move in row["history"]:
        pos = pos.play(move)
    if (pos.fen, pos.key, pos.repetitions) != (row["fen"], row["key"], row["repetitions"]):
        raise ValueError("saved position differs from replay")
    if row["played"] not in pos.legal or pos.outcome():
        raise ValueError("invalid or terminal training position")
    return pos


def _pick(
    count: int, sample: Sample, reservoir: list[Sample], n_seen: int, rng: random.Random
) -> None:
    if n_seen <= count:
        reservoir.append(sample)
    elif count and (idx := rng.randrange(n_seen)) < count:
        reservoir[idx] = sample


def select(directory: Path, budget: Budget) -> tuple[list[dict], dict]:
    """Sample by decisions within each stratum. Reserve the research prefix.

    Quotas are upper bounds. A single game can contribute several solver plies.
    Hashing game IDs keeps those plies together, then global deduplication removes
    transpositions (including color-reflected ones) before labels are computed.
    """
    inputs = {}
    for name, (_, sha) in SOURCES.items():
        path = directory / f"{name}.part.zst"
        if path.stat().st_size != SIZE or digest(path) != sha:
            raise ValueError(f"pilot requires the pinned CC0 prefix for {name}")
        inputs[name] = path
    gs, ps = SourceStats(), SourceStats()
    stream_seed = budget.seed
    limits = {"game": budget.games, "theme": budget.sacrifices, "other": budget.other_puzzles}
    pools = {k: [] for k in limits}
    rng = {k: random.Random(f"{stream_seed}:{k}") for k in pools}
    available = Counter()

    def consider(sample: Sample, category: str) -> None:
        if len(sample.position.legal) < 2 or sample.position.outcome():
            return
        available[category] += 1
        _pick(limits[category], sample, pools[category], available[category], rng[category])

    if budget.games:
        for sample in iter_games(inputs["standard"], seed=stream_seed, stats=gs):
            consider(sample, "game")
    if budget.sacrifices or budget.other_puzzles:
        for sample in iter_puzzles(inputs["puzzles"], stats=ps):
            if ps.records > 1000:
                consider(sample, "theme" if "sacrifice" in sample.tags else "other")
    records = []
    keys = set()
    for pool in pools.values():
        for sample in pool:
            key = canonical(sample.position)
            if key in keys:
                continue
            keys.add(key)
            records.append(to_record(sample, stream_seed))
    if not records:
        raise ValueError("no usable samples")
    random.Random(stream_seed).shuffle(records)
    return records, {
        "seed": stream_seed,
        "cap": limits,
        "eligible": dict(available),
        "excluded_puzzle_prefix": 1000,
        "inputs": {k: v[1] for k, v in SOURCES.items()},
        "games": gs.as_dict(),
        "puzzles": ps.as_dict(),
        "duplicates_removed": sum(map(len, pools.values())) - len(records),
        "records": len(records),
        "groups": len({r["group"] for r in records}),
        "split": dict(Counter(r["split"] for r in records)),
        "by_source": {
            s: dict(Counter(r["split"] for r in records if r["source"] == s))
            for s in ("game", "puzzle")
        },
    }


def prepare(directory: Path, output: Path, budget: Budget = Budget()) -> dict:
    protect_outputs(
        output,
        directory / "manifest.json",
        *(directory / f"{name}.part.zst" for name in SOURCES),
    )
    rows, report = select(directory, budget)
    data = "".join(json.dumps(r, separators=(",", ":"), sort_keys=True) + "\n" for r in rows)
    write_bytes(output, data.encode("ascii"))
    report["sha256"] = digest(output)
    write_json(output.with_suffix(".manifest.json"), report)
    return report
