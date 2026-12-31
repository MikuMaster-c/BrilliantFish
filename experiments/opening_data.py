"""Build complete-prefix reply counts from two pinned CC0 standard exports."""

from __future__ import annotations

import collections
import json
from itertools import groupby
from pathlib import Path
from urllib.request import Request, urlopen

from brilliantfish.fetch import SIZE, digest, write_bytes, write_json
from brilliantfish.sources import SourceStats, iter_game_decisions, iter_puzzles

MONTHS = {
    "2026-06": "f8c8ebbce4730ecb7afbfb1449cf110ccad128e1139627f65e0b83d756170c4e",
    "2026-05": "fc95565721a066a174cf13244f63f79de21a39021bfaa0dab9223932355763a3",
}
Hist = tuple[str, ...]
Counts = dict[Hist, collections.Counter[str]]


def source(raw: Path, month: str) -> Path:
    sha = MONTHS[month]
    target = raw / f"standard-{month}.part.zst"
    if not target.exists():
        from hashlib import sha256

        url = f"https://database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst"
        request = Request(
            url,
            headers={
                "Range": f"bytes=0-{SIZE - 1}",
                "Accept-Encoding": "identity",
                "User-Agent": "BrilliantFish/0.1 (+https://github.com/MikuMaster-c/BrilliantFish)",
            },
        )
        with urlopen(request, timeout=40) as r:
            if r.status != 206 or not r.headers.get("Content-Range", "").startswith(
                f"bytes 0-{SIZE - 1}/"
            ):
                raise ValueError("expected only a pinned archive prefix")
            blob = r.read(SIZE + 1)
        if len(blob) != SIZE or sha256(blob).hexdigest() != sha:
            raise ValueError("another archive version")
        write_bytes(target, blob)
    if target.stat().st_size != SIZE or digest(target) != sha:
        raise ValueError(f"unexpected local input {target}")
    return target


def blocked(runs: Path) -> set[str]:
    ids = {s.group for s in iter_puzzles(runs / "raw/puzzles.part.zst", limit=1000)}
    for filename in [
        "pilot/positions",
        "dev/challenge",
        "confirm/challenge",
        "aug/challenge",
        "jul/challenge",
    ]:
        path = runs / (filename + ".jsonl")
        with path.open(encoding="utf-8") as lines:
            ids.update(json.loads(line)["group"] for line in lines)
    return ids


def count_replies(stream, exclude: set[str]) -> tuple[Counts, set[str]]:
    counts = collections.defaultdict(collections.Counter)
    added = set()
    for group, series in groupby(stream, key=lambda s: s.group):
        if group in exclude or group in added:
            continue
        # The iterator omits forced positions. Reconstruct from a complete
        # prefix, never concatenate decision moves across an omitted ply.
        last = collections.deque(series, maxlen=1)[0]
        moves = last.position.moves + (last.move,)
        added.add(group)
        for i, move in enumerate(moves[:12]):
            counts[moves[:i]][move] += 1
    return dict(counts), added


def frequencies(runs: Path, month: str, exclude: set[str]) -> tuple[Counts, set[str], dict]:
    stats = SourceStats()
    path = source(runs / "raw", month)
    counts, added = count_replies(iter_game_decisions(path, stats=stats), exclude)
    report = {
        "month": month,
        "sha256": MONTHS[month],
        "records": stats.as_dict(),
        "groups": len(added),
        "excluded_or_duplicate": stats.accepted - len(added),
        "prefixes": len(counts),
        "at_least_three": sum(c.total() >= 3 for c in counts.values()),
    }
    return counts, added, report


def build_counts(runs: Path):
    counts, added, report = frequencies(runs, "2026-06", blocked(runs))
    rows = [
        {"history": list(k), "replies": dict(sorted(v.items()))}
        for k, v in sorted(counts.items())
        if v.total() >= 3
    ]
    write_json(
        runs / "route/build.json", {"report": report, "groups": sorted(added), "prefixes": rows}
    )
    print(report, flush=True)
    return rows
