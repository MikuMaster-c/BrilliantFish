"""A small learned filter for legal offers, trained only on the pilot training split.

It predicts membership of the teacher's *reviewed shortlist*. A low score is
not a refutation. No game metadata or analyzing engine is used at inference.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .fetch import digest, write_json
from .prepare import restore
from .rules import Position, index
from .tactics import Offer

VERSION = "offer-order-v1"
FEATURES = (
    "log_policy",
    "style_logit",
    "checks",
    "reply_log",
    "only_one_reply",
    "is_capture",
    "wins_on_acceptance",
    "exposed",
    "has_recapture",
    "min_risk",
    "largest_victim",
    "accepted_ways",
    "king_distance",
    "captured_value",
    "was_checked",
    "checking_with_few_replies",
    "king_is_taker",
    "king_zone",
    "piece_balance",
    "new_non_capture",
    "material_total",
)
VALUE = {"K": 0, "P": 1, "N": 3, "B": 3, "R": 5, "Q": 9}


def _distance(a, b):
    return max(abs(a % 8 - b % 8), abs(a // 8 - b // 8))


def features(
    pos: Position, move: str, policy: float, style: float, evidence: tuple[Offer, ...]
) -> tuple[float, ...]:
    strict = [o for o in evidence if o.credible and o.local_loss >= 2]
    if not strict:
        raise ValueError("expected an eligible offer")
    after = pos.play(move)
    reply_count = len(after.legal)
    captured = pos.capture_square(move)
    material = pos.fen.split()[0]
    white = sum(VALUE[c] for c in material if c.isupper())
    black = sum(VALUE[c.upper()] for c in material if c.islower())
    board = after.board
    king = next(i for i in range(64) if board.piece_at(i) == (6, int(after.turn == "b")))
    distance = _distance(king, index(move[2:4]))
    logit = math.log(max(1e-6, style)) - math.log(max(1e-6, 1 - style))
    return tuple(
        map(
            float,
            (
                math.log(max(1e-9, policy)),
                logit,
                after.in_check,
                math.log1p(reply_count),
                reply_count == 1,
                bool(captured),
                any(o.immediate_mate for o in strict),
                any(o.kind == "exposed" for o in strict),
                any(o.recaptures for o in strict),
                min(o.local_loss for o in strict),
                max(VALUE[o.victim.upper()] for o in strict),
                len(strict),
                distance,
                VALUE[pos.piece(captured).upper()] if captured else 0,
                pos.in_check,
                after.in_check and reply_count <= 3,
                any(index(o.reply[:2]) == king for o in strict),
                distance <= 2,
                (white - black) * (1 if pos.turn == "w" else -1),
                not captured and not after.in_check,
                white + black,
            ),
        )
    )


@dataclass(frozen=True)
class Ranker:
    center: tuple[float, ...]
    scale: tuple[float, ...]
    weights: tuple[float, ...]
    intercept: float

    def __post_init__(self):
        for vector in (self.center, self.scale, self.weights):
            if len(vector) != len(FEATURES) or not all(math.isfinite(v) for v in vector):
                raise ValueError("bad ranker coefficients")
        if not math.isfinite(self.intercept) or min(self.scale) <= 0:
            raise ValueError("bad ranker scale or intercept")

    def score(self, values):
        return self.intercept + sum(
            (x - avg) * w / s
            for x, avg, s, w in zip(values, self.center, self.scale, self.weights, strict=True)
        )

    def export(self, path: Path, meta: dict):
        write_json(
            path,
            {"format": VERSION, "features": FEATURES, "ranker": asdict(self), "training": meta},
        )

    @classmethod
    def load(cls, path: Path) -> Ranker:
        try:
            d = json.loads(path.read_bytes())
            if d.get("format") != VERSION or d.get("features") != list(FEATURES):
                raise ValueError("unsupported ranker file")
            r = d["ranker"]
            return cls(
                tuple(r["center"]), tuple(r["scale"]), tuple(r["weights"]), r["intercept"]
            )
        except (KeyError, TypeError, AttributeError, OverflowError) as exc:
            raise ValueError("invalid ranker file") from exc


def fit(x, y, penalty=2.0):
    """Deterministic full-batch Newton steps with a backtracking line search."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if (
        x.ndim != 2
        or x.shape != (len(y), len(FEATURES))
        or set(y) != {0, 1}
        or not np.isfinite(x).all()
        or not math.isfinite(penalty)
        or penalty <= 0
    ):
        raise ValueError("expected finite feature rows and both classes")
    center = x.mean(0)
    scale = x.std(0)
    scale[scale < 1e-8] = 1
    matrix = np.column_stack((np.ones(len(y)), (x - center) / scale))
    coef = np.zeros(matrix.shape[1])
    coef[0] = math.log(y.mean() / (1 - y.mean()))
    regularizer = np.eye(len(coef)) * penalty
    regularizer[0, 0] = 0

    def objective(w):
        z = matrix @ w
        return float((np.logaddexp(0, z) - y * z).sum() + 0.5 * w @ regularizer @ w)

    loss = objective(coef)
    for _ in range(40):
        prob = np.exp(-np.logaddexp(0, -matrix @ coef))
        gradient = matrix.T @ (prob - y) + regularizer @ coef
        curvature = (matrix.T * (prob * (1 - prob))) @ matrix + regularizer
        update = np.linalg.solve(curvature, gradient)
        step = 1.0
        while step > 1e-8 and objective(coef - step * update) > loss:
            step *= 0.5
        if step <= 1e-8:
            break
        coef -= step * update
        loss = objective(coef)
        if np.max(np.abs(update)) < 1e-8:
            break
    return Ranker(
        tuple(center.tolist()), tuple(scale.tolist()), tuple(coef[1:].tolist()), float(coef[0])
    )


def collect(path, net, progress=None):
    from .certified import propose
    from .tactics import offers

    rows = []
    labels = []
    n = ignored = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["split"] != "train":
                continue
            n += 1
            if progress and n % 500 == 0:
                progress(n)
            pos = restore(row)
            known = {c["move"]: c["style"] for c in row["candidates"]}
            for o in propose(pos, net):
                if o.move in known and known[o.move] is None:
                    ignored += 1
                    continue
                rows.append(features(pos, o.move, o.policy, o.style, offers(pos, o.move)))
                labels.append(int(bool(known.get(o.move))))
    return (
        rows,
        labels,
        {"positions": n, "eligible": len(rows), "unknown": ignored, "positive": sum(labels)},
    )


def train(path: Path, model: Path, output: Path, progress=None):
    from .matches import load_player

    if output.exists():
        raise FileExistsError(output)
    source_sha = digest(path)
    model_sha = digest(model)
    x, y, meta = collect(path, load_player(model), progress)
    if digest(path) != source_sha or digest(model) != model_sha:
        raise ValueError("changed ranker input")
    ranker = fit(x, y)
    meta.update(source_sha256=source_sha, model_sha256=model_sha, split="train", penalty=2.0)
    ranker.export(output, meta)
    return meta
