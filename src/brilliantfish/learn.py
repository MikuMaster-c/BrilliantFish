"""Deterministic CPU distillation on local JSONL labels.

Only the training split receives gradient updates. Validation policy cross
entropy selects the exported best network. A separate evaluation call is
required for test labels. All metrics are per position except style, which
is per explicitly classified move. Style precision and recall use p >= 0.5.
Average precision groups tied logits at a single threshold. Training metrics
are measured online.

Each epoch is a transaction. resume.safetensors contains the latest and
best networks, AdamW moments and JSON report. The smaller inference exports
and metrics.json can all be regenerated from this one committed file.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file
from torch import Tensor, nn

from .prepare import canonical
from .rules import Position
from .student import Student, _atomic_path, _check_architecture, encode

_SPLITS = ("train", "valid", "test")
_SOURCES = ("game", "puzzle", "selfplay")
_CHECKPOINT = "brilliantfish.learn.v1"


def _check_runtime(batch_size: int, threads: int) -> None:
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("expected a positive integer batch_size")
    if type(threads) is not int or not 1 <= threads <= 256:
        raise ValueError("threads must be an integer in [1, 256]")


@dataclass(frozen=True)
class TrainConfig:
    """Epochs is the desired total, including any completed before resume."""

    epochs: int = 8
    batch_size: int = 64
    width: int = 32
    blocks: int = 3
    lr: float = 0.002
    seed: int = 42
    threads: int = 2
    value_weight: float = 1.0
    style_weight: float = 0.2

    def __post_init__(self) -> None:
        _check_runtime(self.batch_size, self.threads)
        _check_architecture(self.width, self.blocks)
        if type(self.epochs) is not int or self.epochs < 1:
            raise ValueError("expected a positive integer epochs")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")
        for name in ("lr", "value_weight", "style_weight"):
            value = getattr(self, name)
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError(f"expected a finite nonnegative {name}")
        if self.lr == 0:
            raise ValueError("lr must be positive")


def _score(candidate: dict) -> tuple[int, float]:
    wdl = candidate["wdl"]
    if (
        not isinstance(wdl, (list, tuple))
        or len(wdl) != 3
        or any(type(x) is not int or x < 0 for x in wdl)
        or sum(wdl) != 1000
    ):
        raise ValueError("expected WDL per mille summing to 1000")
    cp, mate = candidate.get("cp"), candidate.get("mate")
    if type(mate) is int and mate != 0 and cp is None:
        # Compare distances only within one mate class. Win sooner, lose later.
        return (1 if mate > 0 else -1), -0.5 * mate
    if type(cp) is int and mate is None:
        expected = (wdl[0] + wdl[1] * 0.5) / 1000
        return 0, 6 * expected + 2 * math.asinh(cp / 150)
    raise ValueError("expected integer cp or nonzero mate, exclusively")


def teacher_policy(candidates: Sequence[dict]) -> np.ndarray:
    """Return probabilities in the teacher's original candidate order.

    Positive mates take precedence over finite scores, which take precedence
    over forced losses. Inside the chosen class, softmax uses -mate/2 or
    6 * expected points + 2 * asinh(cp/150). The latter keeps a smooth
    preference after WDL saturation. These are fixed distillation settings.
    """
    if not candidates:
        raise ValueError("empty candidate list")
    scores = [_score(c) for c in candidates]
    tier = max(t for t, _ in scores)
    logits = np.array([score if t == tier else -np.inf for t, score in scores])
    weights = np.exp(logits - logits.max())
    return (weights / weights.sum()).astype(np.float32)


@dataclass(slots=True)
class _Example:
    source: str
    board: np.ndarray
    moves: np.ndarray
    policy: np.ndarray
    best: int
    wdl: np.ndarray
    style: np.ndarray


def _example(row: dict, pos: Position) -> _Example:
    repetitions = row["repetitions"]
    if type(repetitions) is not int or repetitions not in (1, 2) or pos.outcome() is not None:
        raise ValueError("expected a nonterminal position and valid repetitions")
    candidates = row["candidates"]
    if not isinstance(candidates, list) or not candidates or len(candidates) > len(pos.legal):
        raise ValueError("expected ranked teacher candidates")
    indices = {move: i for i, move in enumerate(pos.legal)}
    # -1 identifies an unlisted candidate or unknown style label, respectively.
    policy = np.full(len(indices), -1, dtype=np.float32)
    style = np.full(len(indices), -1, dtype=np.int8)
    for c, probability in zip(candidates, teacher_policy(candidates), strict=True):
        i = indices.get(c["move"])
        if i is None or policy[i] >= 0:
            raise ValueError("duplicate or illegal teacher move")
        policy[i] = probability
        if c.get("style") is not None:
            if type(c["style"]) is not bool:
                raise ValueError("expected true, false or null for style")
            style[i] = c["style"]

    planes, actions = encode(pos, pos.legal, repetitions=repetitions)
    # Every input is an exact multiple of 0.01. Store bytes, expand per batch.
    board = np.rint(planes * 100).astype(np.uint8)
    best = indices[candidates[0]["move"]]
    wdl = np.array(candidates[0]["wdl"], dtype=np.float32) / 1000
    return _Example(row["source"], board, actions.astype(np.uint8), policy, best, wdl, style)


def _read(path: Path, selected: set[str]) -> tuple[str, dict, dict[str, Sequence[_Example]]]:
    """Check provenance across all splits, retaining only requested examples."""
    if Path(path).is_dir():
        from .packed import read

        return read(Path(path), selected)
    groups, keys = {}, {}
    counts = dict.fromkeys(_SPLITS, 0)
    data = {s: [] for s in selected}
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for number, line in enumerate(stream, 1):
            digest.update(line)
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                split, group = row["split"], row["group"]
                if split not in _SPLITS or row["source"] not in _SOURCES:
                    raise ValueError("invalid split or source")
                if type(group) is not str or not group.strip():
                    raise ValueError("empty group")
                pos = Position(row["fen"])
                if row["key"] != pos.key:
                    raise ValueError("key does not match position")
                if groups.setdefault(group, split) != split:
                    raise ValueError("group crosses splits")
                if keys.setdefault(canonical(pos), split) != split:
                    raise ValueError("position crosses splits")
                counts[split] += 1
                if split in selected:
                    data[split].append(_example(row, pos))
            except (ValueError, KeyError, TypeError, OverflowError) as exc:
                raise ValueError(f"invalid training row {number}: {exc}") from exc
    for split in sorted(selected):
        if not data[split]:
            raise ValueError(f"empty {split} split")
    return digest.hexdigest(), counts, data


class _Batch(NamedTuple):
    planes: Tensor
    actions: Tensor
    policy: Tensor
    best: Tensor
    wdl: Tensor
    style: Tensor


def _batch(rows: list[_Example]) -> _Batch:
    size, length = len(rows), max(len(r.moves) for r in rows)
    actions = np.zeros((size, length, 3), dtype=np.int64)
    policy = np.full((size, length), -1, dtype=np.float32)
    style = np.full_like(policy, -1)
    for i, row in enumerate(rows):
        n = len(row.moves)
        actions[i, :n], policy[i, :n], style[i, :n] = row.moves, row.policy, row.style
    return _Batch(
        torch.from_numpy(np.stack([r.board for r in rows])).float().div_(100),
        torch.from_numpy(actions),
        torch.from_numpy(policy),
        torch.tensor([r.best for r in rows]),
        torch.from_numpy(np.stack([r.wdl for r in rows])),
        torch.from_numpy(style),
    )


def _losses(
    model: Student, batch: _Batch, config: TrainConfig
) -> tuple[Tensor, dict[str, Tensor], Tensor]:
    policy, value, style = model(batch.planes, batch.actions)
    policy_loss = -(batch.policy.clamp_min(0) * policy.log_softmax(1)).sum(1)
    wdl_loss = -(batch.wdl * value.log_softmax(1)).sum(1)
    known = batch.style >= 0
    style_loss = nn.functional.binary_cross_entropy_with_logits(
        style, batch.style.clamp_min(0), reduction="none"
    ).masked_fill(~known, 0)
    loss = policy_loss.mean() + config.value_weight * wdl_loss.mean()
    if config.style_weight and known.any():
        loss = loss + config.style_weight * style_loss.sum() / known.sum()

    with torch.no_grad():
        ranks = policy.argsort(dim=1, descending=True, stable=True)
        legal_n = (batch.actions[:, :, 0] != batch.actions[:, :, 1]).sum(1)
        delta = value.softmax(1) - batch.wdl
        positive = batch.style == 1
        predicted = known & (style >= 0)
        stats = {
            "policy_loss": policy_loss,
            "top1": ranks[:, 0] == batch.best,
            "top3": (ranks[:, :3] == batch.best[:, None]).any(1),
            "uniform_top1": 1 / legal_n,
            "uniform_top3": (3 / legal_n).clamp(max=1),
            "teacher_mass": (policy.softmax(1) * (batch.policy >= 0)).sum(1),
            "wdl_loss": wdl_loss,
            "wdl_brier": delta.square().sum(1),
            "expected_mae": (delta[:, 0] + 0.5 * delta[:, 1]).abs(),
            "style_n": known.sum(1),
            "style_positive": positive.sum(1),
            "style_predicted": predicted.sum(1),
            "style_tp": (predicted & positive).sum(1),
            "style_loss": style_loss.sum(1),
        }
        return loss, stats, style.detach()


def _average_precision(scores: np.ndarray, positive: np.ndarray) -> float | None:
    """Sum precision times recall increase at each distinct score threshold."""
    if not positive.any():
        return None
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    ends = np.r_[np.flatnonzero(ranked[:-1] != ranked[1:]), len(ranked) - 1]
    hits = np.cumsum(positive[order], dtype=np.int64)[ends]
    precision = hits / (ends + 1)
    return float(np.dot(precision, np.diff(hits, prepend=0)) / hits[-1])


def _summarize(totals: Counter, ranking: np.ndarray) -> dict:
    result = {"n": totals["n"]}
    for name, total in totals.items():
        if name.startswith("style_"):
            if name != "style_loss":
                result[name] = int(total)
        elif name != "n":
            result[name] = total / totals["n"]
    n = totals["style_n"]
    result["style_loss"] = totals["style_loss"] / n if n else None
    result["style_prevalence"] = totals["style_positive"] / n if n else None
    result["style_ap"] = _average_precision(ranking[:, 0], ranking[:, 1])
    for metric, denominator in (("precision", "style_predicted"), ("recall", "style_positive")):
        n = totals[denominator]
        result[f"style_{metric}"] = totals["style_tp"] / n if n else None
    return result


def _epoch(
    model: Student,
    examples: Sequence[_Example],
    config: TrainConfig,
    optimizer: torch.optim.AdamW | None = None,
    epoch: int = 0,
) -> dict:
    training = optimizer is not None
    model.train(training)
    order = np.arange(len(examples))
    if training:
        # Derive the permutation from the epoch so resumes have identical order.
        np.random.default_rng([config.seed, epoch]).shuffle(order)
    totals = defaultdict(Counter)
    labeled = defaultdict(list)
    with torch.set_grad_enabled(training):
        for start in range(0, len(order), config.batch_size):
            rows = [examples[i] for i in order[start : start + config.batch_size]]
            batch = _batch(rows)
            loss, stats, style = _losses(model, batch, config)
            if not loss.isfinite():
                raise FloatingPointError("non-finite training or evaluation loss")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                optimizer.step()
            values = torch.stack(list(stats.values()), 1).detach().double().numpy()
            pairs = torch.stack((style, batch.style), 2).numpy()
            sources = np.array([r.source for r in rows])
            for source in _SOURCES:
                mask = sources == source
                if mask.any():
                    group = pairs[mask]
                    labeled[source].append(group[group[:, :, 1] >= 0])
                    totals[source]["n"] += int(mask.sum())
                    totals[source].update(
                        dict(zip(stats, values[mask].sum(0).tolist(), strict=True))
                    )
    overall = Counter()
    for counts in totals.values():
        overall.update(counts)
    rankings = {name: np.concatenate(parts) for name, parts in labeled.items()}
    return {
        "overall": _summarize(overall, np.concatenate(list(rankings.values()))),
        "by_source": {name: _summarize(t, rankings[name]) for name, t in totals.items()},
    }


@contextmanager
def _cpu(threads: int, seed: int) -> Iterator[None]:
    original = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    with torch.random.fork_rng(devices=[]):
        try:
            torch.set_num_threads(threads)
            torch.use_deterministic_algorithms(True)
            torch.random.default_generator.manual_seed(seed)
            yield
        finally:
            torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
            torch.set_num_threads(original)


def evaluate(
    path: Path, model: Student, *, split: str = "test", batch_size: int = 64, threads: int = 2
) -> dict:
    """Score one split in isolation. No optimizer or gradient updates."""
    if split not in _SPLITS:
        raise ValueError("invalid evaluation split")
    config = TrainConfig(batch_size=batch_size, threads=threads)
    digest, _, data = _read(path, {split})
    was_training = model.training
    try:
        with _cpu(threads, config.seed), torch.inference_mode():
            result = _epoch(model, data[split], config)
    finally:
        model.train(was_training)
    return {"sha256": digest, "split": split, **result}


def _tensors(
    model: Student, best: Student | None, optimizer: torch.optim.AdamW
) -> dict[str, Tensor]:
    tensors = {f"latest.{k}": v for k, v in model.state_dict().items()}
    if best is not None:
        tensors.update({f"best.{k}": v for k, v in best.state_dict().items()})
    for name, param in model.named_parameters():
        for slot, tensor in optimizer.state.get(param, {}).items():
            tensors[f"adam.{name}.{slot}"] = tensor
    return tensors


def _restore(
    path: Path, model: Student, optimizer: torch.optim.AdamW, config: TrainConfig, digest: str
) -> tuple[Student | None, dict]:
    """Copy only the exact tensors expected for this run. No object deserialization."""
    try:
        with safe_open(path, framework="pt", device="cpu") as data:
            metadata = data.metadata() or {}
            if metadata.get("format") != _CHECKPOINT:
                raise ValueError("unsupported training checkpoint")
            report = json.loads(metadata["report"])
            if report["sha256"] != digest:
                raise ValueError("training data changed since checkpoint")
            if {**report["config"], "epochs": config.epochs} != asdict(config):
                raise ValueError("only epochs can change when resuming")
            history = report["history"]
            if len(history) > config.epochs:
                raise ValueError("requested fewer epochs than already completed")
            if any(entry["epoch"] != i for i, entry in enumerate(history, 1)):
                raise ValueError("invalid checkpoint history")
            best = deepcopy(model) if history else None
            if history:
                index = report["best_epoch"] - 1
                if (
                    not 0 <= index < len(history)
                    or report["best_valid"] != history[index]["valid"]
                ):
                    raise ValueError("inconsistent best epoch")
                has_style = config.style_weight and history[0]["train"]["overall"]["style_n"]
                for name, param in model.named_parameters():
                    if name.startswith("style.") and not has_style:
                        continue
                    optimizer.state[param] = {
                        "step": torch.zeros(()),
                        "exp_avg": torch.empty_like(param),
                        "exp_avg_sq": torch.empty_like(param),
                    }
            expected = _tensors(model, best, optimizer)
            if set(data.keys()) != expected.keys():
                raise ValueError("unexpected checkpoint tensors")
            with torch.no_grad():
                for name, target in expected.items():
                    src = data.get_tensor(name)
                    if (
                        src.shape != target.shape
                        or src.dtype != target.dtype
                        or not src.isfinite().all()
                    ):
                        raise ValueError(f"invalid checkpoint tensor {name}")
                    target.copy_(src)
            report["config"] = asdict(config)
            return best, report
    except (SafetensorError, KeyError, TypeError, IndexError) as exc:
        raise ValueError("invalid training checkpoint") from exc


def _commit(
    output: Path,
    model: Student,
    best: Student | None,
    optimizer: torch.optim.AdamW,
    report: dict,
) -> None:
    tensors = _tensors(model, best, optimizer)
    if not all(t.isfinite().all() for t in tensors.values()):
        raise FloatingPointError("non-finite checkpoint tensors")
    text = json.dumps(report, allow_nan=False, indent=2, sort_keys=True)
    with _atomic_path(output / "resume.safetensors") as temp:
        save_file(tensors, temp, metadata={"format": _CHECKPOINT, "report": text})
    model.save(output / "latest.safetensors")
    if best is not None:
        best.save(output / "best.safetensors")
    with _atomic_path(output / "metrics.json") as temp:
        temp.write_text(text + "\n", encoding="utf-8")


def train(
    path: Path, output: Path, config: TrainConfig = TrainConfig(), *, resume: bool = False
) -> dict:
    """Train a fresh student or resume at the last committed epoch boundary.

    The compact byte-encoded in-memory cache is intended for CPU experiments
    with tens of thousands of positions. Only the active batch is expanded
    to float features and padded. Test labels are never used for selection.
    """
    output = Path(output)
    checkpoint = output / "resume.safetensors"
    if resume:
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
    elif any(
        (output / name).exists()
        for name in (checkpoint.name, "latest.safetensors", "best.safetensors", "metrics.json")
    ):
        raise FileExistsError("training output exists, choose a new directory or resume")

    digest, counts, data = _read(path, {"train", "valid"})
    with _cpu(config.threads, config.seed):
        model = Student(config.width, config.blocks)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
        if resume:
            best, report = _restore(checkpoint, model, optimizer, config, digest)
        else:
            best = None
            report = {
                "sha256": digest,
                "config": asdict(config),
                "counts": counts,
                "parameters": sum(p.numel() for p in model.parameters()),
                "initial_valid": _epoch(model, data["valid"], config),
                "history": [],
                "best_epoch": None,
                "best_valid": None,
                "selected_by": "minimum validation policy_loss",
            }
        # Also repairs interrupted exports if the requested epochs are complete.
        _commit(output, model, best, optimizer, report)
        for epoch in range(len(report["history"]) + 1, config.epochs + 1):
            start = time.perf_counter()
            training = _epoch(model, data["train"], config, optimizer, epoch)
            valid = _epoch(model, data["valid"], config)
            report["history"].append(
                {
                    "epoch": epoch,
                    "train": training,
                    "valid": valid,
                    "seconds": time.perf_counter() - start,
                }
            )
            if (
                best is None
                or valid["overall"]["policy_loss"]
                < report["best_valid"]["overall"]["policy_loss"]
            ):
                best = deepcopy(model)
                report["best_epoch"] = epoch
                report["best_valid"] = valid
            _commit(output, model, best, optimizer, report)
    return report
