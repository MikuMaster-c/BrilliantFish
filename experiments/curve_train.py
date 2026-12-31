"""Train the prespecified nested learning curve. Does not access the April panel."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from brilliantfish.fetch import digest, write_bytes, write_json
from brilliantfish.learn import TrainConfig, train
from brilliantfish.packed import pack
from brilliantfish.student import Student

from .holdout import fingerprint

SEEDS = (901, 902, 903, 904)
FRACTIONS = {"quarter": 1 << 30, "half": 1 << 31, "full": 1 << 32}
VARIANTS = (*FRACTIONS, "no_style")
TAGS = tuple(f"{v}-{seed}" for seed in SEEDS for v in VARIANTS)


def read(path):
    return json.loads(path.read_bytes())


def bucket(group):
    return int(hashlib.sha256(f"scale-v1:{group}".encode()).hexdigest()[:8], 16)


def include(row, limit):
    if row["split"] == "valid":
        return True
    if row["split"] == "test":
        return False
    if row["split"] != "train":
        raise ValueError("unknown split")
    return bucket(row["group"]) < limit


def freeze(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError(f"incompatible prior result in {path.name}")
    else:
        write_json(path, data)


def prepare(runs: Path):
    source = runs / "pilot/labels.jsonl"
    root = runs / "curve"
    inputs = root / "inputs"
    sha = digest(source)
    if sha != read(source.with_suffix(".manifest.json"))["sha256"]:
        raise ValueError("changed source labels")
    all_lines = source.read_bytes().splitlines(keepends=True)
    rows = list(map(json.loads, all_lines))
    if Counter(r["split"] for r in rows) != {"train": 6546, "valid": 849, "test": 796}:
        raise ValueError("expected the registered pilot split")
    manifest = {"source_sha256": sha, "subsets": {}}
    for name, limit in FRACTIONS.items():
        path = inputs / (name + ".jsonl")
        keep = [include(r, limit) for r in rows]
        data = b"".join(line for line, ok in zip(all_lines, keep, strict=True) if ok)
        if not path.exists():
            write_bytes(path, data)
        if digest(path) != hashlib.sha256(data).hexdigest():
            raise ValueError("different prior subset")
        folder = inputs / name
        if not folder.exists():
            pack(path, folder)
        info = read(folder / "manifest.json")
        training = [r for r, ok in zip(rows, keep, strict=True) if ok and r["split"] == "train"]
        if info["sha256"] != digest(path) or info["counts"] != {
            "train": len(training),
            "valid": 849,
            "test": 0,
        }:
            raise ValueError("incorrect packed subset")
        manifest["subsets"][name] = dict(
            sha256=info["sha256"],
            counts=info["counts"],
            groups=len({r["group"] for r in training}),
            sources=dict(Counter(r["source"] for r in training)),
            positive_moves=sum(c["style"] is True for r in training for c in r["candidates"]),
        )
    freeze(root / "subsets.json", manifest)
    return manifest


def job(args):
    root, tag = args
    name, seed = tag.rsplit("-", 1)
    source = root / "inputs" / ("full" if name == "no_style" else name)
    output = root / "models" / tag
    cfg = TrainConfig(seed=int(seed), style_weight=0.0 if name == "no_style" else 0.2)
    identity = output / "identity.json"
    weights = output / "best.safetensors"
    if not identity.exists():
        train(source, output, cfg, resume=(output / "resume.safetensors").is_file())
    report = read(output / "metrics.json")
    if (
        report["config"] != asdict(cfg)
        or len(report["history"]) != cfg.epochs
        or report["sha256"] != read(source / "manifest.json")["sha256"]
        or report["best_epoch"]
        != min(report["history"], key=lambda h: h["valid"]["overall"]["policy_loss"])["epoch"]
    ):
        raise ValueError("inconsistent curve training or validation selection")
    info = {
        "tensors": fingerprint(Student.load(weights)),
        "file_sha256": digest(weights),
        "source_sha256": report["sha256"],
        "config": asdict(cfg),
        "best_epoch": report["best_epoch"],
    }
    freeze(identity, info)
    return tag, info


def run(runs, workers):
    manifest = prepare(runs)
    print(manifest, flush=True)
    root = runs / "curve"
    trials = {}
    with ProcessPoolExecutor(workers) as pool:
        for tag, record in pool.map(job, [(root, tag) for tag in TAGS]):
            trials[tag] = record
            print(tag, record["best_epoch"], record["tensors"][:12], flush=True)
    if len({v["tensors"] for v in trials.values()}) != len(TAGS):
        raise ValueError("repeated trained network")
    freeze(root / "training.json", {"data": manifest, "trials": trials})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    run(args.runs, args.workers)
