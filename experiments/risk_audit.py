"""Hold out full months for risk selection, then review every change at depth 16."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from brilliantfish import risk
from brilliantfish.fetch import digest, write_json
from brilliantfish.matches import load_player
from brilliantfish.player import choose
from brilliantfish.prepare import canonical, restore
from brilliantfish.ranking import Ranker
from brilliantfish.rules import Position
from brilliantfish.sources import iter_game_decisions, iter_games
from brilliantfish.teacher import Stockfish

from . import curve_data, win_calibration
from .challenge import read, write_rows
from .coverage_audit import fingerprint
from .temporary import assess

LEVELS = (0, 1, 3, 5, 10, 20)
PANELS = {
    "development": "2026-02",
    "check": "2026-03",
    "august": "2026-08",
    "september": "2026-09",
    "october": "2026-10",
    "november": "2026-11",
}
FIRST_SELECTOR = "740cacb4bd86802055892dc026fb255a4a81a8d76b99d0755550c4750acc71e6"
RECOVERY_SELECTOR = "172820fd2d79877e9beeb6461c6ec0a9bcbe0c2009fc0937cf32fca0bffccaab"
COUNTS = {"natural": 2048, "offer": 1024}
APRIL = "75346a3bedd5434d4d5b56a1d2a906e0ce8bcb46c092a7dc39e7755cc1a7eccd"


def prepare(runs, name):
    folder = runs / "win-risk"
    groups, keys, _ = curve_data.exclusions(runs)
    extra = [curve_data.checked(runs / "curve/panel.jsonl", APRIL)]
    for earlier in PANELS:
        if earlier == name:
            break
        prior = folder / earlier / "panel.jsonl"
        extra.append(
            curve_data.checked(
                prior, json.loads(prior.with_suffix(".json").read_bytes())["sha256"]
            )
        )
    for path in extra:
        for row in read(path):
            groups.add(row["group"])
            keys.add(canonical(Position(row["fen"])))
    config = json.loads((folder / "calibration.json").read_bytes())
    for row in read(curve_data.checked(folder / "measured.jsonl", config["measured_sha256"])):
        groups.add(row["group"])
        keys.update((row["before"], row["after"]))
    month = PANELS[name]
    path = win_calibration.source(folder, month)
    if month == "2026-11":
        # The first two MiB overlap the original pilot. Drop even unused games
        # from the pilot's complete prefix before considering the later records.
        from brilliantfish.fetch import SOURCES

        pilot = curve_data.checked(runs / "raw/standard.part.zst", SOURCES["standard"][1])
        if not path.read_bytes().startswith(pilot.read_bytes()):
            raise ValueError("unexpected November prefix")
        groups.update(sample.group for sample in iter_games(pilot))
    games = curve_data.eligible(iter_game_decisions(path), groups, keys)
    rows, counts = curve_data.draw(games, **COUNTS)
    curve_data.validate(rows, groups, keys)
    if Counter(row["stratum"] for row in rows) != COUNTS:
        raise ValueError("incomplete risk panel")
    out = folder / name / "panel.jsonl"
    write_rows(out, rows)
    info = {
        "month": month,
        "raw_sha256": digest(path),
        "seed": curve_data.SEED,
        "sample": counts,
        "sha256": digest(out),
    }
    write_json(out.with_suffix(".json"), info)
    print(info, flush=True)


def initialize(student):
    global model, ranker
    model = load_player(student / "best.safetensors")
    ranker = Ranker.load(student / "ranker.json")


def predict_one(row):
    pos = restore(row)
    base = choose(pos, model=model, depth=2, nodes=6000)
    panel = risk.compare_offers(pos, base, model=model, ranker=ranker)
    choices = {}
    previous = -1.0
    for budget in range(risk.MAX_RISK + 1):
        action, report = panel.pick(pos, budget)
        loss = 0.0
        changed = action.move != base.move
        if changed:
            if (
                not report
                or report["status"] != "selected"
                or report["offer_move"] != action.move
            ):
                raise ValueError("change without evidence")
            if [p["depth"] for p in report["comparisons"]] != [2, 3, 4]:
                raise ValueError("missing price")
            loss = max(
                0.0,
                *(
                    risk.win_percent(p["base_cp"], p["depth"])
                    - risk.win_percent(p["offer_cp"], p["depth"])
                    for p in report["comparisons"]
                ),
            )
            if loss > budget or report["loss_pp"] != round(loss, 4):
                raise ValueError("win budget exceeded")
        if (
            (budget == 0 and (action != base or report is not None))
            or (budget > 0 and action.nodes != base.nodes + panel.probes)
            or loss < previous
            or action.move not in pos.legal
        ):
            raise ValueError("inconsistent pricing")
        previous = loss
        choices[str(budget)] = action.move
    return {
        "base": base.as_dict(),
        "choices": choices,
        "status": panel.status,
        "candidates": [
            {"move": c.move, "loss_pp": c.cost, "depth": c.critical.depth}
            for c in panel.candidates
        ],
        "nodes": panel.probes,
    }


def inputs(runs, name):
    directory = runs / "win-risk" / name
    file = directory / "panel.jsonl"
    info = json.loads(file.with_suffix(".json").read_bytes())
    student = runs / "pilot/student"
    selector = fingerprint(Path(risk.__file__).read_text("utf-8"))
    # Keep decisions on identical positions separate by the complete selector source.
    tag = {FIRST_SELECTOR: "", RECOVERY_SELECTOR: "recovery"}.get(selector, selector)
    destination = directory / tag
    return (
        destination,
        list(read(curve_data.checked(file, info["sha256"]))),
        student,
        dict(
            panel=info,
            model_sha256=digest(student / "best.safetensors"),
            ranker_sha256=digest(student / "ranker.json"),
            calibration_sha256=digest(runs / "win-risk/calibration.json"),
            auxiliary_sha256=digest(runs / "win-risk/auxiliary.json"),
            selector_sha256=selector,
            nodes=6000,
            depth=2,
            extra=risk.EXTRA_NODES,
        ),
    )


def predict(runs, name, workers):
    directory, rows, student, config = inputs(runs, name)
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(student,)) as pool:
        predictions = []
        for i, p in enumerate(pool.map(predict_one, rows, chunksize=4), 1):
            predictions.append(p)
            if i % 256 == 0:
                print(name, i, flush=True)
    if inputs(runs, name)[3] != config:
        raise ValueError("changed prediction inputs")
    out = directory / "choices.json"
    write_json(out, dict(config=config, predictions=predictions))
    print(name, digest(out), Counter(r["status"] for r in predictions), flush=True)


def score(runs, name, engine, *, depth=16):
    # A deeper post-hoc sensitivity check must never overwrite the primary review.
    suffix = "" if depth == 16 else f"-d{depth}"
    directory, rows, _, config = inputs(runs, name)
    file = directory / "choices.json"
    pin = digest(file)
    frozen = json.loads(file.read_bytes())
    if frozen["config"] != config:
        raise ValueError("stale decisions")
    decisions = frozen["predictions"]
    audits = {}
    events = []
    for index, (row, decision) in enumerate(zip(rows, decisions, strict=True)):
        base = decision["base"]["move"]
        alternatives = set(decision["choices"].values()) - {base}
        if not alternatives:
            continue
        pos = restore(row)
        for move in sorted(alternatives):
            key = (index, move)
            evidence = assess(engine, pos, base, move, depth)
            audits[key] = evidence
            events.append({"index": index, "move": move, "details": evidence})
    if digest(file) != pin or inputs(runs, name)[3] != config:
        raise ValueError("changed evaluation inputs")
    write_json(directory / f"reviews{suffix}.json", events)
    print("Reviewed", len(audits), "distinct changes", flush=True)
    groups = {}
    for stratum in COUNTS:
        data = [
            (i, d)
            for i, (r, d) in enumerate(zip(rows, decisions, strict=True))
            if r["stratum"] == stratum
        ]
        levels = {}
        for level in LEVELS:
            changed = []
            costs = []
            for i, d in data:
                move = d["choices"][str(level)]
                if move != d["base"]["move"]:
                    changed.append(audits[i, move])
                    costs.append(
                        next(c["loss_pp"] for c in d["candidates"] if c["move"] == move)
                    )
            levels[str(level)] = dict(
                changed=len(changed),
                paid=sum(c > 0 for c in costs),
                max_pp=max(costs, default=0),
                total_pp=sum(costs),
                passed_strict=sum(c["strict"] == "sound_offer" for c in changed),
                previous_v1=sum(c["old"] == "sound_offer" for c in changed),
                outside_guard=sum(bool(c["relative_veto"]) for c in changed),
                gets_mated=sum((c["new_line"]["mate"] or 0) < 0 for c in changed),
                misses_mate=sum(
                    (c["old_line"]["mate"] or 0) > 0 and (c["new_line"]["mate"] or 0) <= 0
                    for c in changed
                ),
                verdicts=dict(Counter(c["strict"] for c in changed)),
                worst_teacher_expected_delta=min(
                    (c["difference"] for c in changed), default=None
                ),
            )
        groups[stratum] = dict(
            n=len(data),
            mean_extra_nodes=mean(d["nodes"] for i, d in data),
            statuses=dict(Counter(d["status"] for i, d in data)),
            levels=levels,
        )
    result = dict(
        config=config,
        choices_sha256=pin,
        teacher=engine.name,
        teacher_sha256=digest(engine.path),
        teacher_depth=depth,
        distinct_changes=len(audits),
        groups=groups,
    )
    write_json(directory / f"results{suffix}.json", result)
    for s, g in groups.items():
        print(
            s,
            {
                k: (c["changed"], c["passed_strict"], c["outside_guard"])
                for k, c in g["levels"].items()
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "predict", "score"])
    p.add_argument("name", choices=PANELS)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--stockfish", type=Path, default=os.getenv("BRILLIANTFISH_STOCKFISH"))
    p.add_argument("--review-depth", type=int, choices=(16, 20), default=16)
    a = p.parse_args()
    if a.stage != "score" and a.review_depth != 16:
        p.error("--review-depth can only be used with score")
    if a.stage == "prepare":
        prepare(a.runs, a.name)
    elif a.stage == "predict":
        predict(a.runs, a.name, a.workers)
    else:
        if not a.stockfish:
            p.error("supply --stockfish or BRILLIANTFISH_STOCKFISH")
        with Stockfish(a.stockfish, timeout=120) as teacher:
            if teacher.name != "Stockfish 19":
                raise ValueError("expected Stockfish 19")
            score(a.runs, a.name, teacher, depth=a.review_depth)
