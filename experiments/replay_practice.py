"""Match every deployed practice move and node count against both paired schedules."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from brilliantfish import arena, practice
from brilliantfish.fetch import digest, write_json
from brilliantfish.rules import Position


def init(runs):
    global server
    student = runs / "pilot/student"
    server = practice.make_server(
        student / "best.safetensors",
        student / "ranker.json",
        book_path=runs / "route-confirm/book.json",
    )
    server.server_close()  # The test calls the turn handler without serving HTTP.


def replay(game):
    moves = game["moves"]
    mode = {"control": "proof", "style": "opening"}[game["variant"]]
    human = "b" if game["color"] == "w" else "w"
    server.proof.reset()
    actions = Counter(games=1)
    steps = range(int(human == "w"), len(moves), 2)
    last = None
    for i, trace in zip(steps, game["trace"], strict=True):
        req = dict(human=human, mode=mode, moves=moves[:i], play=True)
        turn = practice._turn(req, server.model, server.proof, server.book)
        d = turn["decision"]
        expected = "book_" + trace["kind"] if trace["status"] == "changed" else trace["reason"]
        if (
            i != trace["ply"]
            or not d
            or d["move"] != moves[i]
            or d["nodes"] != trace["nodes"] + trace["extra_nodes"]
            or d["reason"] != expected
            or turn["moves"] != moves[: i + 1]
        ):
            raise ValueError(f"practice mismatch in {game['id']} at ply {i}")
        last = turn
        actions.update(decisions=1)
        actions[expected] += 1
    end = practice._turn(
        dict(human=human, mode=mode, moves=moves, play=False),
        server.model,
        server.proof,
        server.book,
    )
    if (
        not last
        or end["fen"] != game["final_fen"]
        or (end["outcome"] or "*") != game["result"]
        or Position(end["fen"]).turn != end["turn"]
    ):
        raise ValueError(f"final position mismatch in {game['id']}")
    return mode, actions


def run(runs, workers):
    summary = {}
    with ProcessPoolExecutor(workers, initializer=init, initargs=(runs,)) as pool:
        for folder in ("route-confirm", "stress"):
            path = runs / folder / "match"
            source = path / "games.jsonl"
            results = json.loads((path / "results.json").read_bytes())
            cfg = results["inputs"]["config"]
            if (
                digest(source) != results["inputs"]["transcript"]
                or digest(runs / "route-confirm/book.json") != cfg["book"]
                or digest(runs / "pilot/student/best.safetensors") != cfg["weights"]
                or digest(runs / "pilot/student/ranker.json") != cfg["ranker"]
            ):
                raise ValueError("inconsistent practice inputs")
            counts = {"proof": Counter(), "opening": Counter()}
            for i, (mode, data) in enumerate(pool.map(replay, arena.read_jsonl(source)), 1):
                counts[mode].update(data)
                if i % 32 == 0:
                    print(folder, i, flush=True)
            for key in ("games", "decisions"):
                if sum(r[key] for r in counts.values()) != results[key]:
                    raise ValueError(f"inconsistent total {key}")
            summary[folder] = {"transcript": digest(source), "verified": counts}
    write_json(runs / "practice-replay.json", summary)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    run(args.runs, args.workers)
