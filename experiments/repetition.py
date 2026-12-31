"""Replay repeated positions only. Do not treat the counterfactual lines as matches."""

from __future__ import annotations

import argparse
import os
from collections import Counter
from pathlib import Path

from brilliantfish import arena
from brilliantfish.certified import ProofPlayer
from brilliantfish.conversion import protect
from brilliantfish.fetch import digest, write_json
from brilliantfish.matches import load_player
from brilliantfish.ranking import Ranker
from brilliantfish.teacher import Stockfish


def run(runs, sf):
    pilot = runs / "pilot"
    student = pilot / "student/best.safetensors"
    ranking = student.with_name("ranker.json")
    model = load_player(student)
    rank = Ranker.load(ranking)
    paths = [
        pilot / (stem + ".jsonl")
        for stem in ("capture", "maia3-5m-500", "proof-500", "proof-1500")
    ] + [runs / "route/match/games.jsonl"]
    history = {}
    counts = Counter()
    for path in paths:
        for game in arena.read_jsonl(path):
            counts["games"] += 1
            for p, m in arena.decisions(game):
                counts["moves"] += 1
                if p.repetitions < 2:
                    continue
                counts["repeated"] += 1
                if p.play(m).repetitions < 2:
                    continue
                counts["enters_another_repeat"] += 1
                history[p.moves] = p
    diagnostics = []
    for pos in history.values():
        base = (
            ProofPlayer("learned", rank)
            .decide(pos, model=model, depth=2, nodes=6000, shared_limit=True)
            .selected
        )
        rescue = protect(pos, base, model=model)
        counts["distinct"] += 1
        counts["tried"] += rescue.tried
        if base.move == rescue.choice.move:
            continue
        counts["changed"] += 1
        changes = {}
        for depth in [16, 20]:
            best = sf.analyse(pos, depth=depth, multipv=3)
            subset = list(
                dict.fromkeys([li.move for li in best] + [base.move, rescue.choice.move])
            )
            audit = sf.analyse(pos, depth=depth, multipv=len(subset), moves=subset)
            changes[str(depth)] = {li.move: li.as_dict() for li in audit}
        diagnostics.append(
            {
                "history": list(pos.moves),
                "fen": pos.fen,
                "original": base.as_dict(),
                "proposed": rescue.choice.as_dict(),
                "extra": rescue.extra_nodes,
                "checks": changes,
            }
        )
    out = runs / "route-confirm/repetition.json"
    write_json(
        out,
        dict(
            teacher=digest(sf.path),
            inputs={p.name: digest(p) for p in paths},
            counts=counts,
            diagnostics=diagnostics,
        ),
    )
    print(counts, flush=True)
    for record in diagnostics:
        a, b = (record[k]["move"] for k in ("original", "proposed"))
        print(a, b, [[g[m]["cp"] for m in [a, b]] for g in record["checks"].values()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--stockfish", type=Path, default=os.getenv("BRILLIANTFISH_STOCKFISH"))
    args = parser.parse_args()
    if not args.stockfish:
        parser.error("set BRILLIANTFISH_STOCKFISH")
    with Stockfish(args.stockfish, timeout=180) as engine:
        run(args.runs, engine)
