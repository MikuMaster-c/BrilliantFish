"""Verify cached pricing, paired experiments and reviews. Export aggregates only."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from brilliantfish import arena, practice, risk
from brilliantfish.fetch import digest, write_json
from brilliantfish.prepare import canonical

from . import risk_audit as audit
from . import risk_games as games
from .coverage_audit import fingerprint
from .risk_studies import LIMITS, cases

DEFENCE = "78431f13b6110c970cc2bd42b1a897e02ba6d607dca59c5b8cf57154e98bde14"
SOURCES = {
    "initial": (audit.FIRST_SELECTOR, ""),
    "recovery": (audit.RECOVERY_SELECTOR, "recovery"),
    "defence": (DEFENCE, DEFENCE),
}
SCHEDULE = {
    "development": ("initial",),
    "check": ("initial",),
    "august": tuple(SOURCES),
    "september": tuple(SOURCES),
    "october": ("recovery", "defence"),
    "november": ("recovery", "defence"),
}


def read(file):
    return json.loads(file.read_bytes())


def evaluate(folder, original, name, stage, data, teacher):
    selector, tag = SOURCES[stage]
    place = folder / tag
    source = place / "choices.json"
    snapshot = read(source)
    config = snapshot["config"]
    predictions = snapshot["predictions"]
    if (
        config["selector_sha256"] != selector
        or config["panel"] != read(folder / "panel.json")
        or digest(folder / "panel.jsonl") != config["panel"]["sha256"]
        or config["panel"]["month"] != audit.PANELS[name]
        or {k: v for k, v in config.items() if k not in {"selector_sha256", "panel"}} != data
        or len(predictions) != sum(audit.COUNTS.values())
    ):
        raise ValueError("different decisions or unpaired inputs")
    bases = fingerprint([r["base"] for r in predictions])
    if original is not None and original != bases:
        raise ValueError("base moves changed between versions")
    changed = set()
    for i, r in enumerate(predictions):
        if not 0 <= r["nodes"] <= risk.EXTRA_NODES:
            raise ValueError("different node cap")
        old = r["base"]["move"]
        last = 0.0
        for limit in range(21):
            move = old
            cost = 0.0
            for c in r["candidates"]:
                if limit and c["loss_pp"] <= limit:
                    move, cost = c["move"], c["loss_pp"]
                    break
            if move != r["choices"][str(limit)] or not last <= cost <= limit:
                raise ValueError("unpriced choice or inconsistent tier")
            last = cost
            if move != old:
                changed.add((i, move))
    result = dict(
        choices=digest(source),
        decisions=len(predictions),
        price_checks=21 * len(predictions),
        distinct_switches=len(changed),
        statuses=dict(Counter(r["status"] for r in predictions)),
        reviews={},
    )
    for suffix, depth in [("", 16)] if name == "development" else [("", 16), ("-d20", 20)]:
        report = read(place / f"results{suffix}.json")
        reviews = read(place / f"reviews{suffix}.json")
        if (
            report["config"] != config
            or report["choices_sha256"] != result["choices"]
            or (report["teacher"], report["teacher_sha256"], report["teacher_depth"])
            != ("Stockfish 19", teacher, depth)
            or report["distinct_changes"] != len(reviews)
            or len(changed) != len(reviews)
            or changed != {(r["index"], r["move"]) for r in reviews}
        ):
            raise ValueError("incomplete or changed teacher review")
        records = {(r["index"], r["move"]): r["details"] for r in reviews}
        panel = [
            json.loads(line)["stratum"]
            for line in (folder / "panel.jsonl").read_bytes().splitlines()
        ]
        fields = (
            "changed",
            "passed_strict",
            "outside_guard",
            "gets_mated",
            "misses_mate",
            "max_pp",
            "worst_teacher_expected_delta",
        )
        groups = {}
        for key, count in audit.COUNTS.items():
            g = report["groups"][key]
            if (
                g["n"] != count
                or panel.count(key) != count
                or sum(g["statuses"].values()) != count
            ):
                raise ValueError("wrong stratum")
            tiers = {}
            for cap in map(str, audit.LEVELS):
                notes = [
                    records[i, m]
                    for i, m in sorted(changed)
                    if panel[i] == key and predictions[i]["choices"][cap] == m
                ]
                charges = [
                    next(c["loss_pp"] for c in predictions[i]["candidates"] if c["move"] == m)
                    for i, m in sorted(changed)
                    if panel[i] == key and predictions[i]["choices"][cap] == m
                ]
                v = g["levels"][cap]
                if (
                    v["changed"] != len(notes)
                    or v["passed_strict"] != sum(x["strict"] == "sound_offer" for x in notes)
                    or v["outside_guard"] != sum(bool(x["relative_veto"]) for x in notes)
                    or v["gets_mated"] != sum((x["new_line"]["mate"] or 0) < 0 for x in notes)
                    or v["misses_mate"]
                    != sum(
                        (x["old_line"]["mate"] or 0) > 0 and (x["new_line"]["mate"] or 0) <= 0
                        for x in notes
                    )
                    or v["worst_teacher_expected_delta"]
                    != min((x["difference"] for x in notes), default=None)
                    or v["max_pp"] != max(charges, default=0)
                    or v["max_pp"] > int(cap)
                ):
                    raise ValueError("aggregate does not agree with the individual reviews")
                tiers[cap] = {k: v[k] for k in fields}
            groups[key] = tiers
        result["reviews"][str(depth)] = groups
    return result, bases


def check_games(folder, stage, common, teacher, *, prepare=False, depth=16):
    suffix = "" if depth == 16 else f"-d{depth}"
    r = read(folder / f"summary{suffix}.json")
    cfg = r["config"]
    if (
        cfg["programs"]["brilliantfish.risk"] != SOURCES[stage][0]
        or cfg["opponent"] != games.CHECKPOINT
        or cfg["base"] != ("prepare" if prepare else "control")
        or (prepare and cfg["opening_sha256"] != games.BOOK)
        or cfg["base_nodes"] != common["nodes"]
        or cfg["extra_nodes"] != common["extra"]
        or cfg["depth"] != common["depth"]
        or cfg["ratings"] != list(games.RATINGS)
        or cfg["weights"] != common["model_sha256"]
        or cfg["ranker"] != common["ranker_sha256"]
        or r["judge"] != "Stockfish 19"
        or r["engine_sha256"] != teacher
    ):
        raise ValueError("different match configuration")
    if cfg["start"] == "standard":
        n = (cfg["seed_range"][1] - cfg["seed_range"][0] + 1) * 2
        expected = (
            games.PREP_SEEDS
            if prepare
            else (range(14101, 14133) if stage == "initial" else games.SEEDS)
        )
        if (
            cfg["seed_range"] != [min(expected), max(expected)]
            or cfg["levels"] != list(games.LEVELS)
            or r["depth"] != depth
        ):
            raise ValueError("different schedule")
        for rating in map(str, games.RATINGS):
            for cap in map(str, games.LEVELS):
                v = r["results"][rating][cap]
                if (
                    v["games"] != n
                    or n != sum(v.get(k, 0) for k in ("win", "draw", "loss", "unresolved"))
                    or not 0 <= v["strict"] <= v["switches"]
                    or not 0 <= v["changed"] <= v["switches"]
                    or not 0 <= v["won_with_strict"] <= min(v["strict"], v.get("win", 0))
                    or (prepare and not 0 <= v["distinct_strict_positions"] <= v["strict"])
                    or (cap == "0" and v["switches"])
                ):
                    raise ValueError("unexpected number of results or changes")
                if "changed_game_outcomes" in r:
                    transitions = r["changed_game_outcomes"][rating][cap]
                    if sum(transitions.values()) != v["changed"]:
                        raise ValueError("missing paired outcome")
    elif cfg["cases"] == fingerprint(cases()):
        for key, limit in LIMITS.items():
            entry = r["results"][key]
            if (
                entry["first_move"]["required_pp"] != limit
                or set(entry["examples"]) != {"500", "1500"}
                or set(entry["audits"]) != {"16", "20"}
            ):
                raise ValueError("unexpected threshold")
            for d in entry["examples"].values():
                if (
                    not 16
                    == sum(d["below"].values())
                    == sum(d["above"].values())
                    == sum(d["outcomes"].values())
                ):
                    raise ValueError("missing study cases")
    else:
        raise ValueError("unexpected teaching schedule")
    if stage == "defence" and not prepare:
        extra = read(folder / "verified.json")
        if (
            extra["rows"] != r["rows"]
            or extra["source"] != read(folder.parent / "summary.json")["rows"]
            or extra["games"] != (768 if cfg["start"] == "standard" else 320)
        ):
            raise ValueError("replay is not tied to the right pair")
        r["replay"] = extra
    return r


def verify_live(folder, stats, games_expected):
    live = read(folder / "live.json")
    if (
        live["programs"]["brilliantfish.risk"] != DEFENCE
        or live["programs"]["brilliantfish.practice"]
        != fingerprint(Path(practice.__file__).read_text("utf8"))
        or live["rows"] != stats["rows"]
        or live["games"] != games_expected
    ):
        raise ValueError("missing or outdated verification of the practice engine")
    if stats["config"]["start"] == "standard":
        totals = Counter()
        for group in stats["results"].values():
            for metrics in group.values():
                totals.update(metrics)
        if any(live[k] != totals[k] for k in ("games", "decisions", "switches")):
            raise ValueError("different number of verified decisions")
    elif live["decisions"] != stats["replay"]["decisions"]:
        raise ValueError("different number of verified teaching decisions")
    if bool(live["setup"]) != (stats["config"]["base"] == "prepare"):
        raise ValueError("unexpected opening assistance")
    return live


def paired_reviews(folder, prepared):
    """Count games winning with the same sacrifice approved at both depths."""
    reviews = [read(folder / name) for name in ("review.json", "review-d20.json")]
    if reviews[0].keys() != reviews[1].keys():
        raise ValueError("unpaired opening reviews")
    cfg = prepared["16"]["config"]
    reached, positions = set(), set()
    counts = {str(r): {str(n): 0 for n in games.LEVELS} for r in games.RATINGS}
    for rating, table in games.groups(folder, fingerprint(cfg), prepare=True):
        for row in table.values():
            hit = False
            for (pos, move), note in zip(arena.decisions(row), row["trace"], strict=True):
                if note["reason"] != "risk_offer":
                    continue
                key = fingerprint([pos.moves, note["risk"]["base_move"], move])
                reached.add(key)
                if all(r[key]["strict"] == "sound_offer" for r in reviews):
                    hit = True
                    positions.add(canonical(pos))
            if hit and row["score"] == 1:
                counts[str(rating)][str(row["level"])] += 1
    if reached != set(reviews[0]) or len(reached) != prepared["16"]["distinct_switches"]:
        raise ValueError("missing depth review")
    for rating, levels in counts.items():
        for cap, count in levels.items():
            if any(
                count > v["results"][rating][cap]["won_with_strict"] for v in prepared.values()
            ):
                raise ValueError("unexpected cross-depth total")
    return dict(won_with_both=counts, distinct_strict_positions=len(positions))


def report(runs):
    if fingerprint(Path(risk.__file__).read_text("utf8")) != DEFENCE:
        raise ValueError("use the frozen release selector")
    folder = runs / "win-risk"
    student = runs / "pilot/student"
    common = dict(
        model_sha256=digest(student / "best.safetensors"),
        ranker_sha256=digest(student / "ranker.json"),
        calibration_sha256=digest(folder / "calibration.json"),
        auxiliary_sha256=digest(folder / "auxiliary.json"),
        depth=2,
        nodes=6000,
        extra=risk.EXTRA_NODES,
    )
    teacher = read(folder / "games/summary.json")["engine_sha256"]
    studies = {}
    for name, stages in SCHEDULE.items():
        base = None
        row = dict(panel=read(folder / name / "panel.json"), versions={})
        for stage in stages:
            row["versions"][stage], base = evaluate(
                folder / name, base, name, stage, common, teacher
            )
        studies[name] = row | {"base_fingerprint": base}
    standard = {
        stage: check_games(location, stage, common, teacher)
        for stage, location in [
            ("initial", folder / "games"),
            ("recovery", folder / "confirmation"),
            ("defence", folder / "confirmation" / DEFENCE),
        ]
    }
    teaching = check_games(folder / "studies" / DEFENCE, "defence", common, teacher)
    prepared = {
        str(depth): check_games(
            folder / "preparation", "defence", common, teacher, prepare=True, depth=depth
        )
        for depth in (16, 20)
    }
    for key in ("config", "rows", "distinct_switches", "changed_game_outcomes"):
        if prepared["16"][key] != prepared["20"][key]:
            raise ValueError("different games between two reviews")
    live = {
        "confirmation": verify_live(
            folder / "confirmation" / DEFENCE, standard["defence"], 768
        ),
        "studies": verify_live(folder / "studies" / DEFENCE, teaching, 320),
        "preparation": verify_live(folder / "preparation", prepared["16"], 1152),
    }
    return dict(
        protocol="brilliance-risk-0.2",
        teacher=dict(name="Stockfish 19", sha256=teacher),
        common=common,
        selectors={k: v[0] for k, v in SOURCES.items()},
        panels=studies,
        standard=standard,
        practice=teaching,
        prepared=prepared,
        prepared_overlap=paired_reviews(folder / "preparation", prepared),
        live_verification=live,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("docs/results/brilliance-risk.json"))
    args = parser.parse_args()
    result = report(args.runs)
    write_json(args.out, result)
    print(args.out, digest(args.out))
