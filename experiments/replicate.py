"""Verify exact resumed CPU training against the original JSONL run."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from brilliantfish.fetch import digest, write_json
from brilliantfish.learn import TrainConfig, train
from brilliantfish.packed import pack
from brilliantfish.student import Student

from .holdout import fingerprint


def compare(original, replay):
    one, two = load_file(original), load_file(replay)
    if one.keys() != two.keys():
        return False
    return all(
        v.dtype == two[k].dtype and v.shape == two[k].shape and torch.equal(v, two[k])
        for k, v in one.items()
    )


def replicate(pilot):
    labels = pilot / "labels.jsonl"
    reference = pilot / "student"
    cache = pilot / "cpu-cache"
    trial = pilot / "cpu-replica"
    if not cache.exists():
        pack(labels, cache)
    manifest = json.loads((cache / "manifest.json").read_bytes())
    original = json.loads((reference / "metrics.json").read_bytes())
    if manifest["sha256"] != digest(labels) or original["sha256"] != manifest["sha256"]:
        raise ValueError("inconsistent reference and packed source")
    config = original["config"]
    if config["epochs"] < 3:
        raise ValueError("at least three epochs needed for this check")
    if not trial.exists():
        train(cache, trial, TrainConfig(**(config | {"epochs": 2})))
    result = train(cache, trial, TrainConfig(**config), resume=True)
    fields = {}
    for tag in ["best", "latest", "resume"]:
        file = tag + ".safetensors"
        fields[tag + "_identical"] = compare(reference / file, trial / file)
    key = fingerprint(Student.load(trial / "best.safetensors"))
    data = {
        "cache": manifest,
        "seconds_per_epoch": [h["seconds"] for h in result["history"]],
        "best_epoch": result["best_epoch"],
        "tensors": key,
        **fields,
    }
    if not all(fields.values()) or result["best_epoch"] != original["best_epoch"]:
        raise RuntimeError("resume or snapshot mismatch")
    write_json(pilot / "replicated-cache.json", data)
    print(key, fields, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path("runs/pilot"))
    replicate(parser.parse_args().pilot)
