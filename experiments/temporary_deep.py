"""Recheck every distinct switch from the temporary material experiment at depth 20."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from brilliantfish.fetch import digest, write_json
from brilliantfish.teacher import Stockfish

from .temporary import assess, cases


def run(runs, sf):
    results = {}
    for name in ("aug", "jul", "replay"):
        folder = runs / name
        source = (
            folder / "challenge.jsonl"
            if name != "replay"
            else runs / "pilot/maia3-5m-500.jsonl"
        )
        report = json.loads((folder / "temporary.json").read_bytes())
        if report["config"]["input"] != digest(source):
            raise ValueError("unexpected source")
        rows = list(cases(source))
        for r in report["interventions"]:
            index = r["index"]
            pos = rows[index][1]
            choice = json.loads(
                (folder / "temporary-choices" / f"{index:06d}.json").read_bytes()
            )
            old = choice["base"]["move"]
            for new in sorted({choice[k]["move"] for k in r["result"]}):
                file = f"{index:06d}-{new}.json"
                original = json.loads((folder / "temporary-reviews" / file).read_bytes())
                if (
                    pos.fen != choice["fen"]
                    or original["old_line"]["move"] != old
                    or original["new_line"]["move"] != new
                ):
                    raise ValueError("decision and reference differ")
                deep = assess(sf, pos, old, new, 20)
                results[f"{name}-{file[:-5]}"] = {
                    "fen": pos.fen,
                    "old": pos.san(old),
                    "new": pos.san(new),
                    "d16": original["new"],
                    "d20": deep["new"],
                    "strict": deep["strict"],
                    "veto": deep["relative_veto"],
                    "delta": deep["difference"],
                    "scores": [
                        [deep[k]["cp"], deep[k]["mate"]] for k in ("old_line", "new_line")
                    ],
                }
                write_json(folder / "temporary-d20" / file, deep)
    write_json(runs / "pilot/temporary-deeper.json", results)
    print("Rechecked", len(results), "distinct switches")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--stockfish", type=Path, default=os.getenv("BRILLIANTFISH_STOCKFISH"))
    args = parser.parse_args()
    if not args.stockfish:
        parser.error("set BRILLIANTFISH_STOCKFISH")
    with Stockfish(args.stockfish, timeout=180) as sf:
        run(args.runs, sf)
