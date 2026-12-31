"""Independent cold MultiPV ranks only. Never convert another engine's cp to our WDL."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Timer

from brilliantfish import arena
from brilliantfish.fetch import digest, write_json
from brilliantfish.prepare import restore
from brilliantfish.rules import Position

DEPTHS = (16, 20)


def roots(runs):
    match = runs / "route-confirm/match"
    transcript = match / "games.jsonl"
    manifest = json.loads((match / "results.json").read_bytes())
    if digest(transcript) != manifest["inputs"]["transcript"]:
        raise ValueError("mismatched transcript")
    for row in arena.read_jsonl(transcript):
        for (p, m), trace in zip(arena.decisions(row), row["trace"], strict=True):
            if trace["move"] != m:
                raise ValueError("mismatched trace")
            if trace["status"] == "changed" and trace["kind"] in {"target", "follow"}:
                yield trace["kind"], p, m
            elif trace["reason"] == "conversion" and trace["original"]["move"] != m:
                yield "conversion", p, m
    challenge = runs / "confirm/challenge.jsonl"
    predictions = json.loads((runs / "confirm/ranked-predictions.json").read_bytes())
    if digest(challenge) != predictions["params"]["source"]:
        raise ValueError("mismatched challenge")
    with challenge.open(encoding="utf8") as fp:
        for data, row in zip(fp, predictions["rows"], strict=True):
            move = row["orders"]["learned"]["move"]
            if move != row["base"]["move"]:
                yield "mate", restore(json.loads(data)), move


def parse_info(pos, words, depth):
    if "upperbound" in words or "lowerbound" in words or "multipv" not in words:
        return None
    if words[0] != "info" or int(words[words.index("depth") + 1]) != depth:
        return None
    rank = int(words[words.index("multipv") + 1])
    pv = words[words.index("pv") + 1 :]
    if rank not in (1, 2, 3) or not pv:
        raise ValueError("bad MultiPV")
    score = words.index("score") + 1
    if words[score] not in ("cp", "mate"):
        raise ValueError("bad score")
    for m in pv:
        pos = pos.play(m)
    return {"rank": rank, "move": pv[0], "pv": pv, words[score]: int(words[score + 1])}


def analyse(engine: Path, pos: Position, depth: int, timeout: int = 240):
    """One clean process per search. Patricia can print intermediate aspiration bounds."""
    with subprocess.Popen(
        [str(engine.resolve())],
        cwd=engine.resolve().parent,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    ) as proc:
        assert proc.stdin and proc.stdout
        limit = Timer(timeout, proc.kill)

        def send(*lines):
            proc.stdin.write(("\n".join(lines) + "\n").encode("ascii"))
            proc.stdin.flush()

        def receive():
            data = proc.stdout.readline(65536)
            if not data or not data.endswith(b"\n"):
                raise ValueError("incomplete Patricia response or timeout")
            return data.decode("ascii", "replace").strip().split()

        limit.start()
        try:
            send("uci")
            named = False
            while (words := receive()) != ["uciok"]:
                if words == ["id", "name", "Patricia", "4.0"]:
                    named = True
            if not named:
                raise ValueError("this diagnostic requires Patricia 4.0")
            send(
                "setoption name Threads value 1",
                "setoption name Hash value 32",
                "setoption name MultiPV value 3",
                "setoption name UCI_LimitStrength value false",
                "ucinewgame",
                "isready",
            )
            while (words := receive()) != ["readyok"]:
                if "unknown" in " ".join(words).lower():
                    raise ValueError("unsupported options")
            send(pos.position_command(), f"go depth {depth}")
            result = {}
            while True:
                words = receive()
                if words[:1] == ["bestmove"]:
                    count = min(3, len(pos.legal))
                    if (
                        set(result) != set(range(1, count + 1))
                        or len({v["move"] for v in result.values()}) != count
                        or words[1] != result[1]["move"]
                    ):
                        raise ValueError("incomplete or inconsistent principal variations")
                    send("quit")
                    return [result[i] for i in sorted(result)]
                if words and (entry := parse_info(pos, words, depth)):
                    if entry["rank"] == 1:
                        result.clear()
                    result[entry["rank"]] = entry
        finally:
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3)
            finally:
                limit.cancel()


def run(runs, engine, workers):
    cases = list(roots(runs))
    output = runs / "cross-engine"
    stamp = dict(
        engine="Patricia 4.0",
        executable_sha256=digest(engine),
        threads=1,
        hash_mb=32,
        multipv=3,
    )

    def work(pair):
        n, depth = pair
        group, pos, move = cases[n]
        path = output / f"{n:03d}-d{depth}.json"
        request = dict(
            **stamp,
            group=group,
            start=pos.start_fen,
            history=list(pos.moves),
            move=move,
            depth=depth,
        )
        if not path.exists():
            lines = analyse(engine, pos, depth)
            write_json(path, dict(request=request, lines=lines))
        row = json.loads(path.read_bytes())
        if row["request"] != request:
            raise ValueError("inconsistent independent analysis")
        rank = next((v["rank"] for v in row["lines"] if v["move"] == move), None)
        print(n, depth, group, rank, flush=True)
        return group, depth, rank, digest(path)

    counts = defaultdict(Counter)
    fingerprints = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for group, depth, rank, sha in pool.map(
            work, [(n, d) for d in DEPTHS for n in range(len(cases))]
        ):
            counts[f"{group}.d{depth}"].update(
                n=1, top1=int(rank == 1), top3=int(rank is not None)
            )
            fingerprints.append(sha)
    report = dict(
        **stamp, records=fingerprints, counts={k: dict(v) for k, v in sorted(counts.items())}
    )
    write_json(output / "summary.json", report)
    print(report["counts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=3)
    a = parser.parse_args()
    run(a.runs, a.engine, a.workers)
