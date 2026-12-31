"""Reconcile published counts against frozen local records without publishing games."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from brilliantfish import arena
from brilliantfish.fetch import digest, write_json
from brilliantfish.judge import Review, strict_screen
from brilliantfish.prepare import canonical, restore
from brilliantfish.rules import Position
from brilliantfish.tactics import offers
from brilliantfish.teacher import Line


def read(path):
    return json.loads(path.read_bytes())


def check(expected, observed, label):
    if expected != observed:
        raise ValueError(f"mismatched {label}: {expected!r} != {observed!r}")


def select(data, *keys):
    return {k: data[k] for k in keys}


def paired_test(hist):
    """Two-sided sign randomization of the summed paired difference by seed."""
    dist = Counter({0: 1})
    observed = 0
    for difference, n in hist.items():
        v = int(difference)
        if v == 0:
            continue
        observed += v * n
        for _ in range(n):
            step = Counter()
            for k, freq in dist.items():
                step[k + v] += freq
                step[k - v] += freq
            dist = step
    return sum(n for x, n in dist.items() if abs(x) >= abs(observed)) / dist.total()


def datasets(runs):
    groups = {}
    unique = {}
    stats = defaultdict(Counter)
    for folder in ("pilot", "dev", "confirm", "aug", "jul", "curve"):
        prefix, annotated = (
            ("positions", "labels") if folder == "pilot" else ("challenge", "reviewed-d12")
        )
        if folder == "curve":
            prefix, annotated = "panel", "labels"
        parent = runs / folder
        source = parent / f"{prefix}.jsonl"
        labels = parent / f"{annotated}.jsonl"
        m = read(source.with_suffix(".manifest.json"))
        a = read(labels.with_suffix(".manifest.json"))
        check(digest(source), m["sha256"], "source")
        check(m["sha256"], a.get("source_sha256", a.get("input")), "label source")
        check(digest(labels), a["sha256"], "labels")
        with source.open(encoding="utf-8") as fh, labels.open(encoding="utf-8") as responses:
            for first, second in zip(fh, responses, strict=True):
                r, label = json.loads(first), json.loads(second)
                for key in ("group", "split", "fen"):
                    check(r[key], label[key], key)
                split = "april_" + r["stratum"] if folder == "curve" else r["split"]
                key = canonical(Position(r["fen"]))
                if key in unique:
                    raise ValueError("cross-color position overlap")
                unique[key] = split
                check(split, groups.setdefault(r["group"], split), "split leakage")
                stats[split]["positions"] += 1
                stats[split][r["source"]] += 1
    for value in groups.values():
        stats[value]["mother_games"] += 1
    return {
        "positions": len(unique),
        "mother_games": len(groups),
        "splits": dict(stats),
    }, unique


def deep(pilot):
    counts = defaultdict(Counter)
    report = read(pilot / "recheck-d16.json")
    check(digest(pilot / "labels.jsonl"), report["input"], "deep source")
    with (pilot / "labels.jsonl").open(encoding="utf-8") as fp:
        for n, line in enumerate(fp):
            row = json.loads(line)
            for m in row["candidates"]:
                if m["reason"] != "sound_offer":
                    continue
                pos = restore(row)
                move = m["move"]
                raw = read(pilot / "d16-records" / f"{n:06d}-{move}.json")["review"]
                check(move, raw["move"], "candidate")

                def child(k):
                    return Line.from_dict(raw[k]) if raw[k] else None

                review = Review(
                    move,
                    raw["verdict"],
                    tuple(Line.from_dict(v) for v in raw["root"]),
                    offers(pos, move),
                    child("accepted"),
                    child("declined"),
                )
                verdict = strict_screen(pos, review)
                counts[row["source"]].update(
                    original=1,
                    retained=int(review.passed),
                    strict=int(verdict == "sound_offer"),
                )
    return {
        "cases": report["cases"],
        "timeouts": len(report["timeouts"]),
        "initial_positives": dict(counts),
        "original_counts": report["counts"]["total.sound_offer"],
        "defence_disagreements": report["counts"]["total.defence_disagrees"],
        "shallow_rescan": report["d9_rescan"],
    }


def models(p):
    results = read(p / "held-out.json")
    metrics = read(p / "student/metrics.json")
    files = p / "student"
    ranker = read(files / "ranker.json")["training"]
    net = results["student"]
    check(digest(files / "best.safetensors"), net["file_sha256"], "model")
    check(ranker["model_sha256"], net["file_sha256"], "ranker student")
    labels = digest(p / "labels.jsonl")
    for data in results.values():
        check(labels, data["test"]["sha256"], "test labels")
    check(labels, ranker["source_sha256"], "ranker labels")
    repeated = read(p / "replicated-cache.json")
    check(net["tensor_sha256"], repeated["tensors"], "repeated tensors")
    check(labels, repeated["cache"]["sha256"], "repeated input")
    for k in ("best", "latest", "resume"):
        check(True, repeated[k + "_identical"], k)
    check(ranker["positions"], repeated["cache"]["counts"]["train"], "training split")
    return {
        "network": select(metrics, "parameters", "selected_by", "config", "best_epoch"),
        "ranker": {**ranker, "sha256": digest(files / "ranker.json")},
        "student": select(net, "file_sha256", "tensor_sha256"),
        "test": net["test"],
        "ablations": {
            key: select(
                results[key]["test"]["overall"], "top1", "top3", "expected_mae", "policy_loss"
            )
            for key in ("initial", "no_style_loss")
        },
        "decisions": select(
            read(p / "decisions.json"), "counts", "changes", "d16_interventions"
        ),
        "packed": {
            **select(repeated, "best_identical", "latest_identical", "resume_identical"),
            "bytes": repeated["cache"]["bytes"],
            "legal_moves": sum(repeated["cache"]["moves"].values()),
            "median_seconds_per_epoch": round(median(repeated["seconds_per_epoch"]), 3),
        },
    }


def stats(v):
    out = select(
        v,
        "games",
        "scored",
        "wins",
        "draws",
        "losses",
        "censored",
        "decisions",
        "win_rate_bounds",
        "score_rate_bounds",
    )
    out.update(
        select(
            v["style"],
            "winning_games_with_proxy",
            "drawn_games_with_proxy",
            "lost_games_with_proxy",
            "censored_games_with_proxy",
            "verified_count",
            "proxy_per_1000_decisions",
            "win_and_proxy_rate_bounds",
        )
    )
    for key in (
        "unique_position_moves",
        "known_events",
        "changed_target_events",
        "winning_events",
    ):
        if key in v:
            out[key] = v[key]
    return out


def phase1(p, keys):
    result = {}
    distinct = set()
    for name in ("capture", "maia3-5m-500", "proof-500", "proof-1500"):
        path = p / (name + ".jsonl")
        s = read(p / (name + ".summary.json"))
        check(digest(path), s["transcript_sha256"], name)
        rows = list(arena.read_jsonl(path))
        lines = {tuple(row["moves"]) for row in rows}
        distinct.update(lines)
        overlap = set()
        positions = set()
        for row in rows:
            for pos, _ in arena.decisions(row):
                key = canonical(pos)
                if key in keys:
                    positions.add(key)
                    overlap.add(row["group"])
        summary = select(s, "transcript_sha256", "opponent", "seeds", "max_plies")
        summary["proof_order"] = s.get("proof_order")
        summary["unique_games"] = len(lines)
        summary["positions_seen_in_datasets"] = len(positions)
        summary["overlapping_groups"] = len(overlap)
        for d in (12, 16):
            record = read(p / f"{name}.d{d}.audit.json")
            check(record["transcript_sha256"], s["transcript_sha256"], "reviewed transcript")
            report = record["outcomes"]
            check(report["games"], len(rows), "number of games")
            summary[f"d{d}"] = {k: stats(v) for k, v in report["variants"].items()}
            summary["changed_pairs"] = report["paired"]["changed_pairs"]
        result[name] = summary
    return {"unique_games": len(distinct), "schedules": result}


def resampled_win_difference(pairs, unresolved):
    """Exact empirical bootstrap percentiles for a pair of games in each arm per seed."""
    by_seed = Counter()
    for (seed, _), pair in pairs.items():
        for label, sign in (("control", -1), ("style", 1)):
            value = pair[label]["score"]
            by_seed[seed] += sign * int((unresolved if value is None else value) == 1)
    freq = Counter(by_seed.values())
    n = len(by_seed)
    distribution = Counter({0: 1})
    for _ in range(n):
        step = Counter()
        for total, weight in distribution.items():
            for amount, times in freq.items():
                step[total + amount] += weight * times
        distribution = step

    def quantile(fortieths):
        cumulative = 0
        for amount in sorted(distribution):
            cumulative += distribution[amount]
            if 40 * cumulative >= fortieths * distribution.total():
                return amount / (2 * n)
        raise ValueError("empty distribution")

    return {
        "seed_effect_counts": {str(k): v for k, v in sorted(freq.items())},
        "observed": sum(by_seed.values()) / (2 * n),
        "empirical_percentiles_025_975": [quantile(1), quantile(39)],
    }


def paired_outcomes(rows, seeds):
    """Group a matched colour pair by the deepest actual intervention."""
    pairs = defaultdict(dict)
    for row in rows:
        key = (row["seed"], row["color"])
        arms = pairs[key]
        if row["variant"] in arms:
            raise ValueError("duplicate arm")
        arms[row["variant"]] = row
    check(set(pairs), {(s, c) for s in seeds for c in "wb"}, "scheduled pairs")
    outcomes = {None: "unfinished", 0: "loss", 0.5: "draw", 1: "win"}
    transitions = defaultdict(Counter)
    for pair in pairs.values():
        check(set(pair), {"control", "style"}, "arms")
        first, second = pair["control"], pair["style"]
        edits = {t["kind"] for t in second["trace"] if t["status"] == "changed"}
        changed = first["moves"] != second["moves"]
        check(bool(edits), changed, "first departure")
        group = "unchanged"
        if edits:
            group = "target" if "target" in edits else "setup_only"
        transitions[group][outcomes[first["score"]] + "->" + outcomes[second["score"]]] += 1
    result = {"observed_outcome_transitions": dict(transitions)}
    if any(row["score"] is None for row in rows):
        result["posthoc_win_delta_by_unfinished_score"] = {
            str(v): resampled_win_difference(pairs, v) for v in (0, 1)
        }
    return result


def check_second_engine(runs):
    from experiments.patricia import DEPTHS, roots

    folder = runs / "cross-engine"
    s = read(folder / "summary.json")
    params = select(s, "engine", "executable_sha256", "threads", "multipv", "hash_mb")
    cases = list(roots(runs))
    check(
        Counter(kind for kind, _, _ in cases),
        Counter(target=5, follow=2, conversion=3, mate=2),
        "engine scope",
    )
    records, counts = [], defaultdict(Counter)
    for depth in DEPTHS:
        for n, (kind, pos, move) in enumerate(cases):
            path = folder / f"{n:03d}-d{depth}.json"
            data = read(path)
            records.append(digest(path))
            check(
                data["request"],
                dict(
                    **params,
                    group=kind,
                    start=pos.start_fen,
                    history=list(pos.moves),
                    move=move,
                    depth=depth,
                ),
                "independent request",
            )
            lines = data["lines"]
            check(
                [line["rank"] for line in lines],
                list(range(1, min(3, len(pos.legal)) + 1)),
                "ranks",
            )
            for line in lines:
                check(line["move"], line["pv"][0], "PV")
                p = pos
                for m in line["pv"]:
                    p = p.play(m)
            picks = {line["move"] for line in lines}
            check(len(picks), len(lines), "distinct principal variations")
            counts[f"{kind}.d{depth}"].update(
                n=1, top1=int(lines[0]["move"] == move), top3=int(move in picks)
            )
    check(records, s["records"], "independent records")
    check(dict(counts), s["counts"], "independent ranks")
    return {
        **params,
        "counts": s["counts"],
        "distinct_history_moves": len({(p.start_fen, p.moves, m) for _, p, m in cases}),
    }


def matches(directory):
    r = read(directory / "results.json")
    check(digest(directory / "games.jsonl"), r["inputs"]["transcript"], "paired series")
    check(digest(directory / "games.d16.events.json"), r["events"], "paired decisions")
    rows = list(arena.read_jsonl(directory / "games.jsonl"))
    seeds = {row["seed"] for row in rows}
    check(len(rows), len(seeds) * 4, "seed budget")
    check(len({tuple(row["moves"]) for row in rows}), r["unique_games"], "duplicates")
    report = select(
        r,
        "games",
        "unique_games",
        "termination",
        "decisions",
        "candidates",
        "unique_d16",
        "unique_d20",
        "d20_transitions",
        "actions",
    )
    config = r["inputs"]["config"]
    check(set(config["seeds"]), seeds, "seed list")
    check(len(rows), r["games"], "number of games")
    check(Counter(row["reason"] for row in rows), r["termination"], "terminations")
    check(sum(row["decisions"] for row in rows), r["decisions"], "turn count")
    for key, path in (("weights", "best.safetensors"), ("ranker", "ranker.json")):
        check(config[key], digest(directory.parents[1] / "pilot/student" / path), key)
    book = (
        directory.parent / "book.json"
        if directory.parent.name != "stress"
        else directory.parents[1] / "route-confirm/book.json"
    )
    check(config["book"], digest(book), "repertoire")
    report.update(paired_outcomes(rows, config["seeds"]))
    report["plies"] = sum(len(row["moves"]) for row in rows)
    report["transcript_sha256"] = r["inputs"]["transcript"]
    report["seed_range"] = [min(seeds), max(seeds)]
    report["opponent"] = r["inputs"]["config"]["opponent"]
    report["book_sha256"] = r["inputs"]["config"]["book"]
    for name in ("d16", "strict_d16", "strict_d16_without_known", "strict_d16_partial_d20"):
        sample = r[name]
        hist = sample["observed_win_and_offer_difference_per_seed"]
        variants = sample["variants"]
        counts = [
            variants[v]["style"]["winning_games_with_proxy"] for v in ("control", "style")
        ]
        check(
            sum(int(k) * n for k, n in hist.items()), counts[1] - counts[0], "seed differences"
        )
        check(sum(hist.values()), len(seeds), "seed counts")
        report[name] = {
            "variants": {k: stats(v) for k, v in variants.items()},
            "paired": select(
                sample["paired"],
                "pairs",
                "changed_pairs",
                "win_rate_delta_bounds",
                "score_rate_delta_bounds",
                "win_and_proxy_rate_delta_bounds",
            ),
            "seed_difference": hist,
            "paired_descriptive_p": paired_test(hist)
            if not any(v["censored"] for v in variants.values())
            else None,
        }
    return report


def challenges(runs):
    tactical = {}
    for name in ("dev", "confirm"):
        root = runs / name
        v = read(root / "tactical.json")
        check(digest(root / "challenge.jsonl"), v["params"]["source"], "blind positions")
        check(digest(root / "reviewed-d12.jsonl"), v["labels"], "reference")
        check(
            digest(root / "ranked-predictions.json"), v["predictions"], "recorded predictions"
        )
        tactical[name] = select(v, "params", "predictions", "changed_roots", "counts")
    extra = read(runs / "confirm/coverage-d16.json")
    check(
        extra["origin"]["predictions_sha256"],
        tactical["confirm"]["predictions"],
        "complete coverage",
    )
    counts = extra["counts"]
    covered = {}
    for group, g in counts.items():
        covered[group] = {}
        for screen, t in g.items():
            covered[group][screen] = {
                **select(t, "positions", "unique_moves", "first", "final"),
                "learned_vs_forcing": {
                    k: t[k + "_learned_vs"]["forcing"] for k in ("first", "final")
                },
            }
    return {
        "d12": tactical,
        "d16_all_proposals": covered,
        "d16_rows_sha256": extra["rows_sha256"],
    }


def middle(runs):
    data = {
        stage: read(runs / stage / "temporary.json")["outcomes"]
        for stage in ("aug", "jul", "replay")
    }
    deep = read(runs / "pilot/temporary-deeper.json")
    return {
        **data,
        "d16_to_d20": dict(Counter(r["d16"] + " -> " + r["d20"] for r in deep.values())),
    }


def mechanism(runs, matches):
    """Cross-check post-hoc replays without pooling their selected trials."""
    folder = runs / "ablation"
    summary = read(folder / "summary.json")
    for name in ("plan.json", "games.jsonl", "games.d16.events.json", "games.d16.pgn"):
        check(digest(folder / name), summary["files"][name], name)
    plan = read(folder / "plan.json")
    aggregate = summary["aggregate"]
    check(len(plan["plan"]), aggregate["new_games"], "number of ablation branches")
    check(
        sum(1 for _ in arena.read_jsonl(folder / "games.jsonl")),
        aggregate["new_games"],
        "replayed branches",
    )
    replay = read(runs / "practice-replay.json")
    n = 0
    for elo, stage in (("500", "route-confirm"), ("1500", "stress")):
        level = aggregate["levels"][elo]
        arms = matches[stage]["strict_d16"]["variants"]
        source_hash = matches[stage]["transcript_sha256"]
        check(source_hash, plan["sources"][elo]["transcript"], "ablation source")
        check(source_hash, replay[stage]["transcript"], "practice replay source")
        for key, arm, mode in (("control", "control", "proof"), ("full", "style", "opening")):
            for field in (
                "games",
                "wins",
                "draws",
                "losses",
                "censored",
                "decisions",
                "winning_games_with_proxy",
            ):
                check(level[key][field], arms[arm][field], "original outcomes")
            for field in ("games", "decisions"):
                check(
                    replay[stage]["verified"][mode][field], arms[arm][field], "practice replay"
                )
        for name in ("setup_only", "setup_target"):
            data = level[name]
            n += data["replayed"]
            check(data["replayed"] + data["reused"], level["full"]["games"], "reused games")
            for field, value in data["reconstructed"].items():
                check(
                    level["full"][field]
                    - data["changed_original"][field]
                    + data["changed_replay"][field],
                    value,
                    "ablation reconstruction",
                )
    check(n, aggregate["new_games"], "reconstructed branches")
    return aggregate, replay


def learning_curve(runs):
    folder = runs / "curve"
    curve = read(folder / "results.json")
    training = read(folder / "training.json")
    check(
        digest(runs / "pilot/labels.jsonl"),
        training["data"]["source_sha256"],
        "training source",
    )
    check(curve["subsets"], training["data"]["subsets"], "training sizes")
    for name in (
        "training.json",
        "panel.jsonl",
        "predictions.jsonl",
        "labels.jsonl",
        "d16/manifest.json",
    ):
        check(curve["inputs"][name], digest(folder / name), name)
    for name, trial in training["trials"].items():
        check(
            digest(folder / "models" / name / "best.safetensors"),
            trial["file_sha256"],
            "curve weights",
        )
        check(curve["best_epochs"][name], trial["best_epoch"], "curve epoch")
    return curve


def summarize(runs):
    pilot = runs / "pilot"
    data, keys = datasets(runs)
    lab = read(pilot / "labels.manifest.json")
    a = read(runs / "route/continuations.json")
    b = read(runs / "route-confirm/book.json")
    check(a["book"], b["book"], "opening experiment")
    check(b["responses"], digest(runs / "route-confirm/responses.json"), "reply verification")
    games = {
        stage: matches(runs / stage / "match") for stage in ("route", "route-confirm", "stress")
    }
    ablation, replay = mechanism(runs, games)
    reach = read(runs / "reachability.json")
    check(
        reach["inputs"]["book"],
        games["route-confirm"]["book_sha256"],
        "repertoire reachability",
    )
    for kind, n in b["counts"].items():
        check(n, reach[kind]["registered"], "registered routes")
    first = phase1(pilot, keys)
    schedule = sum(
        sum(v["games"] for v in s["d16"].values()) for s in first["schedules"].values()
    )
    schedule += sum(m["games"] for m in games.values())
    return {
        "scheduled_games": schedule,
        "study": "BrilliantFish CPU pilot",
        "unit": "positions or scheduled games as indicated",
        "protocol": "offer-v1",
        "datasets": data,
        "labels": select(
            lab,
            "teacher",
            "executable_sha256",
            "criteria",
            "positive_moves",
            "by_source",
            "depths",
            "sha256",
        ),
        "screen": deep(pilot),
        "training": models(pilot),
        "challenges": challenges(runs),
        "opportunities": read(pilot / "opportunities-d10.json")["counts"],
        "pilot_matches": first,
        "learning_curve": learning_curve(runs),
        "temporary": middle(runs),
        "opening": {
            "proposals": read(runs / "route/proposals.json")["counts"],
            "screen": read(runs / "route/screen.json")["counts"],
            "exposure": read(runs / "route/exposure.json"),
            "continuations": a,
            "repertoire": b["counts"],
            "reachability": reach,
            "corrections": dict(
                Counter(e["status"] for e in read(runs / "route-confirm/responses.json"))
            ),
            "repetition": read(runs / "route-confirm/repetition.json")["counts"],
        },
        "games": games,
        "posthoc_ablation": ablation,
        "practice_replay": replay,
        "second_engine": check_second_engine(runs),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("runs/cpu-results.json"))
    args = parser.parse_args()
    result = summarize(args.runs)
    if (
        args.out.resolve().is_relative_to((args.runs / "pilot/student").resolve())
        or args.out.suffix != ".json"
        or args.out.is_symlink()
    ):
        parser.error("specify a separate .json result")
    if args.out.exists() and read(args.out) != result:
        parser.error("a different result already exists")
    write_json(args.out, result)
    print(digest(args.out))
