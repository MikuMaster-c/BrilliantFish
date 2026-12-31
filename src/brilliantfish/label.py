"""Resumable Stockfish distillation and high-confidence, local style targets."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from .fetch import digest, protect_outputs, write_bytes, write_json
from .judge import DEFAULT, VERSION, review, screen
from .prepare import restore
from .teacher import Stockfish

# An ambiguous or incomplete exchange is NOT evidence for a negative label.
_UNKNOWN = frozenset({"uncertain_exchange", "defence_disagrees", "incomplete", "terminal"})


def _dumps(data) -> bytes:
    return (
        json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def label_one(engine: Stockfish, row: dict, *, depth: int, verify: int) -> dict:
    pos = restore(row)
    lines = engine.analyse(pos, depth=depth)
    first = [line.move for line in lines]
    screening = [screen(pos, line.move, lines) for line in lines]
    # Do not restrict the deeper search to the old shortlist. The best reply
    # and even the three most promising moves can change with search depth.
    if any(any(o.credible for o in r.offers) for r in screening) and verify > depth:
        lines = engine.analyse(pos, depth=verify)
        screening = [screen(pos, line.move, lines) for line in lines]
    items = []
    for line, check in zip(lines, screening, strict=True):
        item = line.as_dict()
        verdict = check.reason
        if check.eligible:
            result = review(
                engine, pos, line.move, depth=verify, lines=lines, evidence=check.offers
            )
            verdict = result.verdict
            item["evidence"] = [o.as_dict() for o in check.offers if o.credible]
            for name in ("accepted", "declined"):
                reply = getattr(result, name)
                item[name] = reply.as_dict() if reply else None
        item.update(
            reason=verdict, style=None if verdict in _UNKNOWN else verdict == "sound_offer"
        )
        items.append(item)
    if not items:
        raise ValueError("no teacher candidates")
    return {**row, "initial": first, "candidates": items}


def _shard(
    folder: Path, offset: int, rows: list[dict], engine: Stockfish, depth: int, verify: int
) -> bytes:
    dest = folder / f"{offset:09d}.jsonl"
    stamp = dest.with_suffix(".sha256")
    if dest.is_file() and stamp.is_file():
        cached = dest.read_bytes()
        if stamp.read_bytes().strip() == hashlib.sha256(cached).hexdigest().encode("ascii"):
            return cached
    data = b"".join(_dumps(label_one(engine, r, depth=depth, verify=verify)) for r in rows)
    write_bytes(dest, data)
    write_bytes(stamp, hashlib.sha256(data).hexdigest().encode("ascii"))
    return data


def annotate(
    source: Path,
    output: Path,
    engine: Stockfish,
    *,
    depth: int = 9,
    verify: int = 12,
    chunk: int = 64,
    progress: Callable[[int, int], None] | None = None,
) -> dict:
    """A failed batch is never published as training data. Re-run to resume."""
    if not (2 <= depth <= verify <= 245) or chunk <= 0:
        raise ValueError("require 2 <= depth <= verify <= 245 and a positive chunk size")
    protect_outputs(output, source, source.with_suffix(".manifest.json"), engine.path)
    provenance = {
        "schema": 1,
        "protocol": VERSION,
        "criteria": asdict(DEFAULT),
        "source_sha256": digest(source),
        "teacher": engine.name,
        "executable_sha256": digest(engine.path),
        "hash_mb": engine.hash_mb,
        "threads": 1,
        "depth": depth,
        "verify": verify,
        "multipv": 3,
        "chunk": chunk,
    }
    nonce = hashlib.sha256(_dumps(provenance)).hexdigest()
    folder = output.parent / ".shards" / nonce
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "run.json", provenance)
    with source.open("rb") as raw:
        total = sum(1 for _ in raw)
    if not total:
        raise ValueError("empty input")
    counts, depths, winners, sources = Counter(), Counter(), Counter(), Counter()
    top_changes = 0
    with NamedTemporaryFile(dir=output.parent, suffix=".tmp", delete=False) as handle:
        stage = Path(handle.name)
    try:
        with source.open("rb") as raw, stage.open("wb") as file:
            for offset in range(0, total, chunk):
                rows = [json.loads(next(raw)) for _ in range(min(chunk, total - offset))]
                data = _shard(folder, offset, rows, engine, depth, verify)
                for sample, line in zip(rows, data.splitlines(), strict=True):
                    labeled = json.loads(line)
                    if not all(labeled.get(k) == v for k, v in sample.items()):
                        raise ValueError("cached teacher row belongs to a different sample")
                    ranked = labeled["candidates"]
                    depths[ranked[0]["depth"]] += 1
                    top_changes += int(labeled["initial"][0] != ranked[0]["move"])
                    sources[labeled["source"]] += 1
                    for candidate in ranked:
                        counts[candidate["reason"]] += 1
                        if candidate["style"] is True:
                            winners[labeled["source"]] += 1
                file.write(data)
                if progress:
                    progress(offset + len(rows), total)
        if digest(source) != provenance["source_sha256"]:
            raise ValueError("input changed while labeling")
        report = {
            **provenance,
            "rows": total,
            "by_source": dict(sources),
            "reasons": dict(counts),
            "positive_moves": dict(winners),
            "depths": {str(k): v for k, v in depths.items()},
            "changed_first": top_changes,
            "sha256": digest(stage),
        }
        stage.replace(output)
        write_json(output.with_suffix(".manifest.json"), report)
        return report
    finally:
        stage.unlink(missing_ok=True)
