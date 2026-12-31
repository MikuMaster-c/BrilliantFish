"""Collect predictions for every legal move before looking at the April labels."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from brilliantfish import player, rules, student
from brilliantfish.fetch import digest, write_bytes
from brilliantfish.player import choose
from brilliantfish.prepare import restore
from brilliantfish.student import Student

from .curve_train import TAGS, freeze, read

METHODS = ("search", "original", *TAGS)
BATCH = 12


def files(runs):
    root = runs / "curve"
    paths = {"original": runs / "pilot/student/best.safetensors"}
    paths.update({tag: root / "models" / tag / "best.safetensors" for tag in TAGS})
    return paths


def origin(runs):
    root = runs / "curve"
    panel = root / "panel.jsonl"
    training = read(root / "training.json")
    params = training["trials"]
    if params.keys() != set(TAGS):
        raise ValueError("unexpected trials")
    expected = {tag: v["file_sha256"] for tag, v in params.items()}
    expected["original"] = read(runs / "pilot/held-out.json")["student"]["file_sha256"]
    if expected != {k: digest(p) for k, p in files(runs).items()}:
        raise ValueError("unexpected weights")
    if digest(panel) != read(panel.with_suffix(".manifest.json"))["sha256"]:
        raise ValueError("unexpected April sample")
    return dict(
        panel=digest(panel),
        training=digest(root / "training.json"),
        weights=expected,
        depth=2,
        nodes=6000,
        style=False,
        chunk=BATCH,
        code={
            path.name: hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()
            for path in (Path(__file__), *(Path(m.__file__) for m in (player, rules, student)))
        },
    )


class AtRoot:
    """Use one exact call to the original predictor for policy and search."""

    def __init__(self, pos, model):
        self.pos = pos
        self.prediction = model.predict(pos)

    def predict(self, pos):
        if pos is not self.pos:
            raise ValueError("unexpected leaf prediction")
        return self.prediction


def decisions(pos, models):
    result = {}
    for tag, model in models.items():
        fixed = AtRoot(pos, model) if model is not None else None
        choice = choose(pos, model=fixed, depth=2, nodes=6000, style=False)
        if choice.move not in pos.legal or not 0 < choice.nodes <= 6000:
            raise ValueError("bad decision or budget")
        record = dict(move=choice.move, depth=choice.depth, nodes=choice.nodes)
        if fixed:
            policy, (w, d, _), style = fixed.predict(pos)
            if set(policy) != set(pos.legal) or set(style) != set(pos.legal):
                raise ValueError("incomplete legal policy or style head")
            record.update(
                top=sorted(policy, key=policy.get, reverse=True)[:3],
                expected=w + d / 2,
                style=None if tag.startswith("no_style-") else [style[m] for m in pos.legal],
            )
        result[tag] = record
    return {"legal": list(pos.legal), "trials": result}


def init(runs):
    global models
    torch.set_num_threads(1)
    models = {"search": None}
    models.update({k: Student.load(path) for k, path in files(runs).items()})


def predict_chunk(job):
    path, signature, offset, records = job
    if not path.exists() or not path.with_suffix(".sha256").exists():
        rows = []
        for r in records:
            pos = restore(r)
            rows.append(decisions(pos, models))
        raw = (
            "\n".join(json.dumps(row, separators=(",", ":"), allow_nan=False) for row in rows)
            + "\n"
        ).encode()
        write_bytes(path, raw)
        write_bytes(
            path.with_suffix(".sha256"), hashlib.sha256(signature + raw).hexdigest().encode()
        )
    raw = path.read_bytes()
    if hashlib.sha256(signature + raw).hexdigest() != path.with_suffix(".sha256").read_text(
        "ascii"
    ) or len(raw.splitlines()) != len(records):
        raise ValueError(f"incomplete or changed predictions in chunk {offset}")
    return digest(path)


def predict(runs, workers):
    root = runs / "curve"
    inputs = origin(runs)
    folder = root / "chunks"
    path = folder / "inputs.json"
    freeze(path, inputs)
    pin = digest(path)
    source = [json.loads(line) for line in (root / "panel.jsonl").read_bytes().splitlines()]
    counts = dict(Counter(r["stratum"] for r in source))
    if not (
        counts.keys() == {"natural", "offer"}
        and counts["natural"] <= 1024
        and counts["offer"] <= 512
    ):
        raise ValueError("unexpected sample strata")
    jobs = [
        (folder / f"{i:04d}.jsonl", f"{pin}.{i}.".encode(), i, source[i : i + BATCH])
        for i in range(0, len(source), BATCH)
    ]
    with ProcessPoolExecutor(workers, initializer=init, initargs=(runs,)) as pool:
        hashes = []
        for i, sha in enumerate(pool.map(predict_chunk, jobs), 1):
            hashes.append(sha)
            if i % 8 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)}", flush=True)
    if inputs != origin(runs) or hashes != [digest(j[0]) for j in jobs]:
        raise ValueError("curve inputs changed during prediction")
    raw = b"".join(j[0].read_bytes() for j in jobs)
    output = root / "predictions.jsonl"
    if not output.exists():
        write_bytes(output, raw)
    if digest(output) != hashlib.sha256(raw).hexdigest():
        raise ValueError("refusing to change an earlier prediction")
    freeze(
        output.with_suffix(".manifest.json"),
        dict(inputs=inputs, counts=counts, sha256=digest(output)),
    )
    print("frozen", digest(output), counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=3)
    args = parser.parse_args()
    predict(args.runs, args.workers)
