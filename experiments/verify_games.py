"""Replay every arena decision and check sensitivity to the examiner's depth."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from brilliantfish.arena import read_jsonl
from brilliantfish.fetch import digest, write_json
from brilliantfish.judge import review, strict_screen
from brilliantfish.matches import inspect_match
from brilliantfish.pgn import export
from brilliantfish.rules import Position
from brilliantfish.teacher import Stockfish


def verify_games(base: Path, engine: Stockfish):
    result = []
    for name in ("capture", "maia3-5m-500", "proof-500", "proof-1500"):
        path = base / (name + ".jsonl")
        meta = json.loads(path.with_suffix(".summary.json").read_bytes())
        if digest(path) != meta["transcript_sha256"]:
            raise ValueError("unexpected transcript")
        games = {g["id"]: g for g in read_jsonl(path)}
        reports = {}
        targets = {}
        for d in (12, 16):
            audits = path.with_suffix(f".d{d}.audit.json")
            events = path.with_suffix(f".d{d}.events.json")
            if not audits.exists() or not events.exists():
                inspect_match(path, engine, depth=d)
            report = json.loads(audits.read_bytes())
            if report["transcript_sha256"] != digest(path) or report["engine_sha256"] != digest(
                engine.path
            ):
                raise ValueError("audit does not match input")
            export(path, path.with_suffix(f".d{d}.pgn"), events=events)
            scores = report["outcomes"]
            reports[str(d)] = {
                "unique_roots": report["roots_checked"],
                "changed_pairs": scores["paired"]["changed_pairs"],
                "opponent_changed_first": scores["paired"]["opponent_changed_first"],
                "groups": scores["groups"],
                "families": scores["families"],
                "termination": scores["reasons"],
                "variants": {
                    k: {x: y for x, y in r.items() if x not in ("by_color", "by_opponent")}
                    for k, r in scores["variants"].items()
                },
            }
            for row in json.loads(events.read_bytes()):
                for item in row["events"]:
                    if item["passed"] or item["verdict"] == "winning_alternative":
                        game = games[row["id"]]
                        key = tuple(game["moves"][: item["ply"] + 1])
                        targets.setdefault(key, set()).add(row["id"])
        extra = []
        for key, ids in targets.items():
            pos = Position()
            for move in key[:-1]:
                pos = pos.play(move)
            data = {
                "game_ids": sorted(ids),
                "ply": len(key) - 1,
                "fen": pos.fen,
                "san": pos.san(key[-1]),
                "reviews": {},
            }
            for d in (12, 16, 20):
                res = review(engine, pos, key[-1], depth=d, explain=True)
                data["reviews"][str(d)] = {**res.as_dict(), "strict": strict_screen(pos, res)}
                print(
                    name,
                    data["san"],
                    d,
                    res.verdict,
                    data["reviews"][str(d)]["strict"],
                    flush=True,
                )
            extra.append(data)
        write_json(path.with_suffix(".sensitivity.json"), extra)
        result.append(
            {
                "match": name,
                **{k: v for k, v in meta.items() if k != "outcomes"},
                "audits": reports,
                "selected_rechecks": [
                    {
                        "san": e["san"],
                        "games": len(e["game_ids"]),
                        "verdicts": {d: r["verdict"] for d, r in e["reviews"].items()},
                        "strict": {d: r["strict"] for d, r in e["reviews"].items()},
                    }
                    for e in extra
                ],
            }
        )
    write_json(
        base / "matches.json",
        {"engine": engine.name, "engine_sha256": digest(engine.path), "results": result},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path("runs/pilot"))
    parser.add_argument("--stockfish", type=Path, default=os.getenv("BRILLIANTFISH_STOCKFISH"))
    args = parser.parse_args()
    if not args.stockfish:
        parser.error("supply --stockfish or BRILLIANTFISH_STOCKFISH")
    with Stockfish(args.stockfish, timeout=180) as engine:
        verify_games(args.pilot, engine)
