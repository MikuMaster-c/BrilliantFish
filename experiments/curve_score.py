"""Score the prespecified April panel after the blind decision files are frozen."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import fmean, median

import numpy as np

from brilliantfish.fetch import digest
from brilliantfish.learn import _average_precision
from brilliantfish.prepare import restore
from brilliantfish.teacher import Line

from .coverage_audit import code_pins, fingerprint
from .curve_audit import inputs, moves_for
from .curve_predict import METHODS
from .curve_train import SEEDS, VARIANTS, freeze, read


def compare(reference, chosen):
    """A larger cp is better for this mover. Avoid converting mate scores to cp."""

    def kind(line):
        return "cp" if line.cp is not None else ("mates" if line.mate > 0 else "gets_mated")

    if reference.cp is None or chosen.cp is None:
        return kind(reference) + "->" + kind(chosen), None
    return "cp->cp", chosen.cp - reference.cp


def changes(deltas):
    signs = Counter()
    cp = []
    for category, difference in deltas:
        signs[category] += 1
        if difference is not None:
            cp.append(difference)
    return dict(
        n=len(deltas),
        comparisons=dict(signs),
        cp_only=dict(
            better=sum(x > 0 for x in cp),
            same=sum(x == 0 for x in cp),
            worse=sum(x < 0 for x in cp),
            sum=sum(cp),
            median=median(cp) if cp else None,
            minimum=min(cp, default=None),
            maximum=max(cp, default=None),
        ),
    )


def join(runs):
    root = runs / "curve"
    sha, rows = inputs(runs)
    source = root / "labels.jsonl"
    labels = read(source.with_suffix(".manifest.json"))
    audits = read(root / "d16/manifest.json")
    protocol = audits["origin"]
    if (
        labels["sha256"] != digest(source)
        or labels["source_sha256"] != digest(root / "panel.jsonl")
        or labels["executable_sha256"] != protocol["teacher"]
        or labels["verify"] != 12
        or labels["depth"] != 12
        or protocol["predictions"] != sha
        or protocol["depth"] != 16
        or protocol["coverage_code"] != code_pins()
    ):
        raise ValueError("incorrect teacher or panel provenance")
    buckets = {"natural": [], "offer": []}
    seen = set()
    with source.open("rb") as file:
        for i, ((sample, pred), raw) in enumerate(zip(rows, file, strict=True)):
            lab = json.loads(raw)
            if any(lab[k] != v for k, v in sample.items()):
                raise ValueError("mismatched labels")
            pos = restore(sample)
            if list(pos.legal) != pred["legal"]:
                raise ValueError("mismatched legal moves")
            moves = moves_for(pred)
            audit = None
            if len(moves) > 1:
                record = read(root / f"d16/{i:04d}.json")
                audit = record["data"]
                if (
                    fingerprint([protocol, i, moves]) != record["pin"]
                    or fingerprint(audit) != record["sha256"]
                    or record["sha256"] != audits["rows"][str(i)]
                    or set(audit["audits"]) != set(moves)
                ):
                    raise ValueError("incomplete depth-16 audit")
                seen.add(str(i))
            candidates = lab["candidates"]
            if (
                not candidates
                or any(c["depth"] != 12 for c in candidates)
                or not {c["move"] for c in candidates}.issubset(pos.legal)
            ):
                raise ValueError("invalid labels")
            buckets[sample["stratum"]].append((pred, candidates, audit))
    if seen != set(audits["rows"]):
        raise ValueError("wrong number of changed roots")
    return buckets


def summary(rows, tag):
    count = Counter()
    errors = []
    known = []
    differences = []
    net = tag != "search"
    for rec, labels, audit in rows:
        reference = rec["trials"]["search"]["move"]
        decision = rec["trials"][tag]
        chosen = decision["move"]
        target = labels[0]["move"]
        count.update(
            search_hits=int(chosen == target),
            changed=int(chosen != reference),
            known_hits=int(any(c["move"] == chosen and c["style"] for c in labels)),
            nodes=decision["nodes"],
            completed_two=int(decision["depth"] == 2),
        )
        if net:
            top = decision["top"]
            if (
                len(top) != min(3, len(rec["legal"]))
                or len(top) != len(set(top))
                or not set(top).issubset(rec["legal"])
                or not 0 <= decision["expected"] <= 1
            ):
                raise ValueError("invalid prediction")
            errors.append(abs(decision["expected"] - Line.from_dict(labels[0]).expected))
            count.update(top1=int(top[0] == target), top3=int(target in top))
            scores = decision["style"]
            if tag.startswith("no_style-"):
                if scores is not None:
                    raise ValueError("untrained style head")
            else:
                style = dict(zip(rec["legal"], scores, strict=True))
                known.extend(
                    (style[c["move"]], c["style"]) for c in labels if c["style"] is not None
                )
        if chosen != reference:
            if not audit:
                raise ValueError("changed choice missing a deep review")
            lines = {v["move"]: Line.from_dict(v) for v in audit["root"]}
            differences.append(compare(lines[reference], lines[chosen]))
            verdict = audit["audits"]
            old = verdict[reference]["strict"] == "sound_offer"
            new = verdict[chosen]["strict"] == "sound_offer"
            count.update(gained=int(new and not old), lost=int(old and not new))
    n = len(rows)
    result = dict(
        n=n,
        final_top1=count["search_hits"] / n,
        final_hits=count["search_hits"],
        final_known_offers=count["known_hits"],
        strict_added=count["gained"],
        strict_lost=count["lost"],
        completed_two=count["completed_two"],
        nodes=count["nodes"],
        changes_vs_search=changes(differences),
    )
    if count["changed"] != len(differences):
        raise ValueError("changed-root count")
    if net:
        ap = None
        if known:
            scores, targets = zip(*known, strict=True)
            ap = _average_precision(np.asarray(scores), np.asarray(targets))
        result.update(
            top1=count["top1"] / n,
            top3=count["top3"] / n,
            expected_mae=fmean(errors),
            style_ap=ap,
        )
    return result


def distribution(xs):
    return {"mean": fmean(xs), "min": min(xs), "max": max(xs)}


def grouped(trials, left, right=None):
    result = {}
    for key in (
        "top1",
        "top3",
        "expected_mae",
        "style_ap",
        "final_top1",
        "final_hits",
        "final_known_offers",
        "strict_added",
        "strict_lost",
    ):
        values = [trials[f"{left}-{seed}"][key] for seed in SEEDS]
        if any(v is None for v in values):
            continue
        if right:
            paired = [trials[f"{right}-{seed}"][key] for seed in SEEDS]
            if any(v is None for v in paired):
                continue
            values = [a - b for a, b in zip(values, paired, strict=True)]
        result[key] = distribution(values)
    return result


def score(rows):
    trials = {tag: summary(rows, tag) for tag in METHODS}
    return {
        "n": len(rows),
        "known_candidates": sum(
            c["style"] is not None for _, labels, _ in rows for c in labels
        ),
        "positive_moves": sum(c["style"] is True for _, labels, _ in rows for c in labels),
        "positive_positions": sum(any(c["style"] for c in labels) for _, labels, _ in rows),
        "changed_roots_d16": sum(audit is not None for _, _, audit in rows),
        "by_model": trials,
        "four_seeds": {v: grouped(trials, v) for v in VARIANTS},
        "paired_full_minus": {v: grouped(trials, "full", v) for v in VARIANTS if v != "full"},
    }


def run(runs):
    root = runs / "curve"
    buckets = join(runs)
    train = read(root / "training.json")
    samples = read(root / "panel.manifest.json")
    result = {
        "protocol": "cpu-curve-v1",
        "inputs": {
            k: digest(root / k)
            for k in (
                "training.json",
                "panel.jsonl",
                "predictions.jsonl",
                "labels.jsonl",
                "d16/manifest.json",
            )
        },
        "subsets": train["data"]["subsets"],
        "best_epochs": {k: v["best_epoch"] for k, v in train["trials"].items()},
        "sampling": {
            k: samples[k]
            for k in (
                "eligible_games",
                "eligible_decisions",
                "selected",
                "sampling",
                "input_sha256",
                "excluded",
            )
        },
        "strata": {k: score(v) for k, v in buckets.items()},
    }
    freeze(root / "results.json", result)
    for k, t in result["strata"].items():
        print(k, t["n"], t["positive_moves"], t["changed_roots_d16"])
        for key, value in t["four_seeds"].items():
            print(key, {m: round(x["mean"], 5) for m, x in value.items()})
        for tag in ("search", "original"):
            print(tag, t["by_model"][tag])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    run(parser.parse_args().runs)
