"""Exercise training with a handful of generated legal positions and mock labels."""

import json
import math
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from brilliantfish.rules import START_FEN, Position

torch = pytest.importorskip("torch")
safe = pytest.importorskip("safetensors.torch")

from brilliantfish import learn  # noqa: E402
from brilliantfish.learn import TrainConfig, evaluate, teacher_policy, train  # noqa: E402
from brilliantfish.student import Student, encode  # noqa: E402

TINY = TrainConfig(epochs=2, width=8, blocks=1, batch_size=2, threads=1, seed=74)


@pytest.fixture(scope="module", autouse=True)
def _one_thread():
    previous = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        try:
            torch.set_num_threads(1)
            torch.random.default_generator.manual_seed(74)
            yield
        finally:
            torch.set_num_threads(previous)


def _candidate(move: str, cp: int, style: bool | None) -> dict:
    return {
        "move": move,
        "cp": cp,
        "mate": None,
        "wdl": [500, 500, 0] if cp > 0 else [0, 800, 200],
        "pv": [move],
        "nodes": 100,
        "depth": 3,
        "style": style,
    }


def _row(pos: Position, split: str, group: str, source: str = "game") -> dict:
    return {
        "fen": pos.fen,
        "key": pos.key,
        "repetitions": pos.repetitions,
        "group": group,
        "source": source,
        "split": split,
        "candidates": [
            _candidate(pos.legal[-1], 100, True),
            _candidate(pos.legal[0], 0, False),
            _candidate(pos.legal[1], -50, None),
        ],
    }


def _rows() -> list[dict]:
    pos = Position()
    rows = []
    for i, move in enumerate(("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4")):
        split = "train" if i < 3 else "valid" if i < 5 else "test"
        rows.append(_row(pos, split, str(i), "game" if i % 2 else "puzzle"))
        pos = pos.play(move)
    return rows


def _write(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def test_soft_targets_saturating_wdl_and_mate_distance() -> None:
    def cp(score: int, wdl=(1000, 0, 0)) -> dict:
        return {"cp": score, "mate": None, "wdl": wdl}

    def mate(score: int) -> dict:
        return {"cp": None, "mate": score, "wdl": (1000, 0, 0) if score > 0 else (0, 0, 1000)}

    p = teacher_policy([cp(450), cp(250), cp(250, (500, 500, 0))])
    assert p.sum() == pytest.approx(1) and p[0] > p[1] > p[2] > 0
    p = teacher_policy([mate(3), mate(5), cp(5000), mate(-10)])
    assert p[0] > p[1] > 0 and p[2] == p[3] == 0
    assert p[0] / p[1] == pytest.approx(math.e)
    p = teacher_policy([mate(-5), mate(-1)])
    assert p[0] > p[1]
    assert teacher_policy([cp(-5000, (0, 0, 1000)), mate(-5)]).tolist() == [1, 0]


@pytest.mark.parametrize(
    "change",
    [
        {"wdl": [500, 500]},
        {"wdl": [500, -1, 501]},
        {"wdl": [1, 0, 0]},
        {"wdl": [True, 999, 0]},
        {"cp": None, "mate": 0},
        {"cp": 0, "mate": 1},
        {"cp": None, "mate": None},
        {"cp": True},
    ],
)
def test_malformed_teacher_scores_are_rejected(change: dict) -> None:
    with pytest.raises(ValueError):
        teacher_policy([{**_candidate("e2e4", 30, False), **change}])


def test_inputs_do_not_expose_candidates_source_or_played_move() -> None:
    pos = Position()
    for move in ("g1f3", "g8f6", "f3g1", "f6g8"):
        pos = pos.play(move)
    row = _row(pos, "train", "example")
    edited = deepcopy(row)
    edited.update(source="puzzle", sacrifice_theme=True, played="d2d4")
    edited["candidates"] = [_candidate("e2e4", 999, None)]
    examples = [learn._example(r, Position(r["fen"])) for r in (row, edited)]
    batch = learn._batch(examples)
    planes, moves = encode(pos, pos.legal)
    for i in (0, 1):
        np.testing.assert_array_equal(batch.planes[i].numpy(), planes)
        np.testing.assert_array_equal(batch.actions[i].numpy(), moves)
    assert batch.best.tolist() == [len(pos.legal) - 1, pos.legal.index("e2e4")]
    assert batch.wdl[0].tolist() == [0.5, 0.5, 0.0]
    assert (batch.policy[0] >= 0).sum() == 3
    assert batch.policy[0, -1] > batch.policy[0, 0] > batch.policy[0, 1] > 0


def test_auxiliary_gradient_only_uses_explicit_style_labels() -> None:
    rows = [_rows()[0], _rows()[2]]
    batch = learn._batch([learn._example(r, Position(r["fen"])) for r in rows])
    assert not batch.actions[0, -1].any()
    model = Student(8, 1)
    outputs = []

    def remember(_module, _args, out):
        out.retain_grad()
        outputs.append(out)

    hook = model.style.register_forward_hook(remember)
    loss, stats, _ = learn._losses(model, batch, TINY)
    hook.remove()
    loss.backward()
    grad = outputs[0].grad.squeeze(-1)
    assert (grad[batch.style < 0] == 0).all()
    assert (grad[batch.style == 0] > 0).all()
    assert (grad[batch.style == 1] < 0).all()
    assert stats["style_n"].tolist() == [2, 2]
    assert model.policy.weight.grad.abs().sum() > 0
    assert model.value.weight.grad.abs().sum() > 0
    assert all(p.grad.isfinite().all() for p in model.parameters())
    model.zero_grad(set_to_none=True)
    batch.style.fill_(-1)
    learn._losses(model, batch, TINY)[0].backward()
    assert model.style.weight.grad is None


def test_uniform_baseline_metrics_and_unlabeled_source(tmp_path: Path) -> None:
    rows = _rows()[-2:]
    for candidate in rows[0]["candidates"]:
        candidate["style"] = None
    path = _write(tmp_path / "toy.jsonl", rows)
    model = Student(8, 1)
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
    metrics = evaluate(path, model, threads=1)
    assert model.training and all(p.grad is None for p in model.parameters())
    all_rows = metrics["overall"]
    n = [len(Position(row["fen"]).legal) for row in rows]
    assert all_rows["n"] == 2
    assert all_rows["policy_loss"] == pytest.approx(sum(map(math.log, n)) / 2)
    assert all_rows["teacher_mass"] == pytest.approx(sum(3 / size for size in n) / 2)
    assert all_rows["uniform_top1"] == pytest.approx(all_rows["teacher_mass"] / 3)
    assert all_rows["top1"] == all_rows["top3"] == 0
    assert all_rows["wdl_loss"] == pytest.approx(math.log(3))
    assert all_rows["expected_mae"] == pytest.approx(0.25)
    assert all_rows["style_loss"] == pytest.approx(math.log(2))
    assert all_rows["style_n"] == 2 and all_rows["style_positive"] == 1
    assert all_rows["style_precision"] == 0.5 and all_rows["style_recall"] == 1
    assert all_rows["style_ap"] == all_rows["style_prevalence"] == 0.5
    assert metrics["by_source"]["game"]["style_loss"] is None
    assert metrics["by_source"]["game"]["style_ap"] is None
    assert metrics["by_source"]["game"]["style_prevalence"] is None
    assert metrics["by_source"]["puzzle"]["style_n"] == 2


def test_average_precision_groups_ties_and_handles_no_positives() -> None:
    ap = learn._average_precision
    scores = np.array([3, 2, 2, 1])
    # The second threshold admits a positive and a negative together.
    expected = (1 + 2 / 3) / 2
    assert ap(scores, np.array([1, 0, 1, 0])) == pytest.approx(expected)
    assert ap(scores, np.array([1, 1, 0, 0])) == pytest.approx(expected)
    assert ap(scores, np.zeros(4)) is None
    assert ap(np.array([]), np.array([])) is None
    assert ap(np.zeros(4), np.array([0, 0, 1, 0])) == 0.25


def test_student_can_fit_one_synthetic_position(tmp_path: Path) -> None:
    rows = _rows()
    path = _write(tmp_path / "toy.jsonl", [rows[0], rows[3]])
    report = train(path, tmp_path / "out", replace(TINY, epochs=5, lr=0.01))
    start = report["history"][0]["train"]["overall"]
    end = report["history"][-1]["train"]["overall"]
    for name in ("policy_loss", "wdl_loss", "style_loss"):
        assert end[name] < start[name]


@pytest.mark.parametrize(
    ("changed", "error"),
    [
        ("group", "group crosses"),
        ("clock", "position crosses"),
        ("reflection", "position crosses"),
        ("key", "key does not match"),
    ],
)
def test_check_all_splits_including_held_out_rows(
    tmp_path: Path, changed: str, error: str
) -> None:
    rows = _rows()
    if changed == "group":
        rows[-1]["group"] = rows[0]["group"]
    elif changed == "clock":
        rows[-1] = _row(Position(START_FEN.replace("0 1", "8 15")), "test", "unrelated")
    elif changed == "reflection":
        rows[-1] = _row(Position(START_FEN.replace(" w ", " b ")), "test", "unrelated")
    else:
        rows[-1]["key"] = "fabricated"
    with pytest.raises(ValueError, match=error):
        train(_write(tmp_path / "toy.jsonl", rows), tmp_path / "out", TINY)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "change",
    [{"move": "e2e5"}, {"move": "a2a3"}, {"style": 0}, {"style": "false"}],
)
def test_bad_move_duplicate_and_implicit_styles_fail(tmp_path: Path, change: dict) -> None:
    rows = _rows()
    rows[0]["candidates"][0].update(change)
    with pytest.raises(ValueError, match="row 1"):
        train(_write(tmp_path / "toy.jsonl", rows), tmp_path / "out", TINY)


def _same_tensors(path1: Path, path2: Path) -> None:
    a, b = safe.load_file(path1), safe.load_file(path2)
    assert a.keys() == b.keys()
    for key in a:
        assert torch.equal(a[key], b[key]), key


def test_training_resume_and_selection_are_reproducible(tmp_path: Path) -> None:
    path = _write(tmp_path / "toy.jsonl", _rows())
    direct, resumed = tmp_path / "direct", tmp_path / "resumed"
    initial_rng = torch.get_rng_state()
    first = train(path, direct, TINY)
    assert torch.equal(initial_rng, torch.get_rng_state())
    assert first["counts"] == {"train": 3, "valid": 2, "test": 2}
    assert first["history"][0]["train"]["overall"]["style_n"] == 6
    assert (
        first["best_epoch"]
        == min(first["history"], key=lambda h: h["valid"]["overall"]["policy_loss"])["epoch"]
    )
    assert first == json.loads((direct / "metrics.json").read_text(encoding="utf-8"))
    best = Student.load(direct / "best.safetensors")
    valid = evaluate(path, best, split="valid", threads=1, batch_size=TINY.batch_size)
    assert valid["overall"] == first["best_valid"]["overall"] and not best.training
    train(path, resumed, replace(TINY, epochs=1))
    second = train(path, resumed, TINY, resume=True)
    for filename in ("latest.safetensors", "best.safetensors", "resume.safetensors"):
        _same_tensors(direct / filename, resumed / filename)
    for result in (first, second):
        for entry in result["history"]:
            assert entry.pop("seconds") >= 0
    assert first == second


def test_interrupt_between_checkpoint_and_exports_recovers(tmp_path: Path, monkeypatch) -> None:
    path = _write(tmp_path / "toy.jsonl", _rows())
    output = tmp_path / "recovered"
    save = Student.save

    def interrupt(model: Student, target: Path) -> None:
        if target.name == "best.safetensors":
            raise KeyboardInterrupt
        save(model, target)

    with monkeypatch.context() as patch:
        patch.setattr(Student, "save", interrupt)
        with pytest.raises(KeyboardInterrupt):
            train(path, output, TINY)
    assert not (output / "best.safetensors").exists()
    repaired = train(path, output, replace(TINY, epochs=1), resume=True)
    assert repaired["best_epoch"] == 1 and len(repaired["history"]) == 1
    assert Student.load(output / "best.safetensors").predict(Position())[0]
    assert repaired == json.loads((output / "metrics.json").read_text(encoding="utf-8"))


def test_mid_epoch_interrupt_replays_only_uncommitted_work(tmp_path: Path, monkeypatch) -> None:
    path = _write(tmp_path / "toy.jsonl", _rows())
    direct, interrupted = tmp_path / "direct", tmp_path / "interrupted"
    config = replace(TINY, threads=2)
    train(path, direct, config)
    original = learn._losses
    steps = 0

    def break_during_second_epoch(model, batch, config):
        nonlocal steps
        if model.training:
            steps += 1
            if steps == 4:  # One AdamW update into epoch 2.
                raise KeyboardInterrupt
        return original(model, batch, config)

    with monkeypatch.context() as patch:
        patch.setattr(learn, "_losses", break_during_second_epoch)
        with pytest.raises(KeyboardInterrupt):
            train(path, interrupted, config)
    assert torch.get_num_threads() == 1
    saved = json.loads((interrupted / "metrics.json").read_text(encoding="utf-8"))
    assert len(saved["history"]) == 1
    report = train(path, interrupted, config, resume=True)
    assert report["history"][0] == saved["history"][0]
    _same_tensors(direct / "resume.safetensors", interrupted / "resume.safetensors")


def test_held_out_labels_cannot_affect_training_and_unknown_styles_resume(
    tmp_path: Path,
) -> None:
    rows = _rows()
    for row in rows:
        for candidate in row["candidates"]:
            candidate["style"] = None
    a, b = tmp_path / "a", tmp_path / "b"
    path = _write(tmp_path / "toy.jsonl", rows)
    train(path, a, replace(TINY, epochs=1))
    report = train(path, a, TINY, resume=True)
    assert report["history"][1]["train"]["overall"]["style_loss"] is None
    for row in rows:
        if row["split"] == "test":
            row.pop("candidates")
    other = train(_write(tmp_path / "blind.jsonl", rows), b, TINY)
    _same_tensors(a / "resume.safetensors", b / "resume.safetensors")
    assert other["best_valid"] == report["best_valid"]


def test_refuse_accidental_overwrite_and_changed_resume(tmp_path: Path) -> None:
    path = _write(tmp_path / "toy.jsonl", _rows())
    output = tmp_path / "out"
    with pytest.raises(FileNotFoundError):
        train(path, output, TINY, resume=True)
    train(path, output, TINY)
    with pytest.raises(FileExistsError):
        train(path, output, TINY)
    with pytest.raises(ValueError, match="only epochs"):
        train(path, output, replace(TINY, lr=0.01), resume=True)
    with pytest.raises(ValueError, match="fewer epochs"):
        train(path, output, replace(TINY, epochs=1), resume=True)
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="data changed"):
        train(path, output, TINY, resume=True)


def test_resume_rejects_invalid_optimizer_without_overwriting_export(tmp_path: Path) -> None:
    path = _write(tmp_path / "toy.jsonl", _rows())
    output = tmp_path / "out"
    train(path, output, TINY)
    before = (output / "latest.safetensors").read_bytes()
    checkpoint = output / "resume.safetensors"
    with safe.safe_open(checkpoint, framework="pt") as data:
        meta = data.metadata()
        tensors = {name: data.get_tensor(name).clone() for name in data.keys()}
    tensors["adam.policy.weight.exp_avg"].fill_(math.nan)
    safe.save_file(tensors, checkpoint, metadata=meta)
    with pytest.raises(ValueError, match="checkpoint tensor"):
        train(path, output, TINY, resume=True)
    assert (output / "latest.safetensors").read_bytes() == before


@pytest.mark.parametrize(
    "change",
    [
        {"epochs": 0},
        {"batch_size": True},
        {"threads": 0},
        {"width": -1},
        {"blocks": 10000},
        {"seed": -1},
        {"lr": 0},
        {"value_weight": -1},
        {"style_weight": math.nan},
    ],
)
def test_reject_invalid_configuration(change: dict) -> None:
    with pytest.raises(ValueError):
        TrainConfig(**change)
