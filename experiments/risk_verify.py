"""Replay the published risk experiments through the installed practice engine."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from brilliantfish import arena, practice, risk
from brilliantfish.fetch import digest, write_json

from . import risk_games as match
from . import risk_studies as studies
from .coverage_audit import fingerprint
from .risk_report import DEFENCE, read

SUITES = ("confirmation", "studies", "preparation")


def records(folder, suite, cfg, hashes):
    stamp = fingerprint(cfg)
    if suite != "studies":
        for _, table in match.groups(folder, stamp, prepare=suite == "preparation"):
            for color in "wb":
                for level in match.LEVELS:
                    game = table[color, level]
                    hashes.append(fingerprint(game))
                    yield game
        return
    for name, case in studies.cases().items():
        for rating in match.RATINGS:
            for seed in studies.SEEDS:
                row = read(folder / f"{name}-{rating}-{seed}.json")
                pair = row["games"]
                limit = studies.LIMITS[name]
                if (
                    row["stamp"] != stamp
                    or set(pair) != {str(limit - 1), str(limit)}
                    or fingerprint(pair) != row["sha256"]
                ):
                    raise ValueError("inconsistent teaching pair")
                hashes.append(row["sha256"])
                for level in (limit - 1, limit):
                    game = pair[str(level)]
                    studies.check(game, studies.opening(name, case), level, rating, seed)
                    yield game


def check_game(row, mode):
    server = match.server
    server.proof.reset()
    human = "b" if row["color"] == "w" else "w"
    stats = Counter(games=1, decisions=0, switches=0, setup=0)
    for (pos, move), saved in zip(arena.decisions(row), row["trace"], strict=True):
        request = dict(
            moves=list(pos.moves),
            human=human,
            mode=mode,
            play=True,
            brilliance_risk=row["level"],
        )
        turn = practice._turn(request, server.model, server.proof, server.book)
        if turn["decision"] != saved or turn["moves"] != [*pos.moves, move]:
            raise ValueError(f"changed decision at ply {len(pos.moves)} of {row['id']}")
        stats.update(
            decisions=1,
            switches=int(saved["reason"] == "risk_offer"),
            setup=int(saved["reason"] == "book_setup"),
        )
    if stats["decisions"] != row["decisions"]:
        raise ValueError("missing decisions")
    return stats


def pins():
    return {
        m.__name__: fingerprint(Path(m.__file__).read_text("utf8")) for m in (practice, risk)
    }


def run(runs, suite, workers):
    root = runs / "win-risk" / suite
    folder = root if suite == "preparation" else root / DEFENCE
    report = read(folder / "summary.json")
    cfg = report["config"]
    code = pins()
    mode = "prepare" if suite == "preparation" else "control"
    student = runs / "pilot/student"
    if (
        code["brilliantfish.risk"] != cfg["programs"]["brilliantfish.risk"]
        or cfg["base"] != mode
        or cfg["weights"] != digest(student / "best.safetensors")
        or cfg["ranker"] != digest(student / "ranker.json")
    ):
        raise ValueError("expected release selector, weights and mode")
    hashes, counts = [], Counter()
    with ProcessPoolExecutor(workers, initializer=match.init, initargs=(runs, True)) as pool:
        tasks = [
            pool.submit(check_game, row, mode) for row in records(folder, suite, cfg, hashes)
        ]
        if fingerprint(hashes) != report["rows"]:
            raise ValueError("different transcripts")
        for i, job in enumerate(tasks, 1):
            counts.update(job.result())
            if i % 64 == 0:
                print(suite, i, len(tasks), flush=True)
    if (
        pins() != code
        or counts["games"] != {"confirmation": 768, "studies": 320, "preparation": 1152}[suite]
    ):
        raise ValueError("changed code or incomplete schedule")
    result = dict(rows=report["rows"], programs=code, **counts)
    write_json(folder / "live.json", result)
    print(suite, result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=SUITES)
    p.add_argument("--workers", type=int, choices=range(1, 7), default=3)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    args = p.parse_args()
    run(args.runs, args.suite, args.workers)
