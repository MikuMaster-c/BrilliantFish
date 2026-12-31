"""Synthetic positions for the optional CPU network."""

from pathlib import Path

import numpy as np
import pytest

from brilliantfish.rules import Position

torch = pytest.importorskip("torch")
safe = pytest.importorskip("safetensors.torch")

from brilliantfish.student import Student, encode  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _one_thread():
    previous = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        try:
            torch.set_num_threads(1)
            torch.random.default_generator.manual_seed(73)
            yield
        finally:
            torch.set_num_threads(previous)


def test_mover_perspective_reflects_ranks_and_preserves_files() -> None:
    white = Position("r3k2r/8/8/3pP3/8/8/8/R3K2R w Kq d6 0 17")
    black = Position("r3k2r/8/8/8/3Pp3/8/8/R3K2R b Qk d3 0 18")
    x, a = encode(white, ("e5d6", "e1g1", "a1a2"))
    y, b = encode(black, ("e4d3", "e8g8", "a8a7"))
    assert x.shape == (20, 8, 8) and x.dtype == np.float32
    np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(a, b)
    assert a.tolist() == [[28, 19, 0], [60, 62, 0], [56, 48, 0]]
    assert x[0, 3, 4] == x[6, 3, 3] == 1
    assert x[12:16, 0, 0].tolist() == [1, 0, 0, 1]
    assert x[16].sum() == x[16, 2, 3] == 1


def test_history_clock_check_and_uncapturable_ep() -> None:
    pos = Position()
    for move in ("g1f3", "g8f6", "f3g1", "f6g8"):
        pos = pos.play(move)
    planes, _ = encode(pos, pos.legal)
    fresh, _ = encode(Position(pos.fen), pos.legal)
    restored, _ = encode(Position(pos.fen), pos.legal, repetitions=2)
    assert np.all(planes[17] == 0.04)
    assert np.all(planes[18] == 0.5) and not fresh[18].any()
    np.testing.assert_array_equal(planes, restored)
    ghost = Position().play("e2e4")
    assert " e3 " in ghost.fen and not encode(ghost, ())[0][16].any()
    check = Position("4k3/8/8/8/8/8/4r3/4K3 w - - 7 20")
    assert encode(check, ())[0][19].all()


def test_promotion_actions_are_distinct_and_checked() -> None:
    pos = Position("7k/P7/8/8/8/8/8/7K w - - 0 1")
    _, actions = encode(pos, tuple("a7a8" + p for p in "nbrq"))
    assert actions.tolist() == [[8, 0, i] for i in range(1, 5)]
    for invalid in [("a7a8",), ("a7a8q", "a7a8q"), ("a7a8k",), ("0000",)]:
        with pytest.raises(ValueError, match="legal"):
            encode(pos, invalid)
    with pytest.raises(ValueError, match="repetitions"):
        encode(pos, pos.legal, repetitions=0)


def test_padding_and_action_order_do_not_affect_legal_logits() -> None:
    model = Student(width=8, blocks=1)
    pos = Position().play("e2e4")
    planes, actions = encode(pos, pos.legal)
    x = torch.from_numpy(planes[None])
    a = torch.from_numpy(actions[None])
    policy, wdl, style = model(x, a)
    assert policy.shape == style.shape == (1, len(pos.legal)) and wdl.shape == (1, 3)
    padded = torch.cat((a.flip(1), torch.zeros((1, 4, 3), dtype=torch.long)), 1)
    p, v, s = model(x, padded)
    torch.testing.assert_close(p[:, :-4].flip(1), policy)
    torch.testing.assert_close(s[:, :-4].flip(1), style)
    torch.testing.assert_close(v, wdl)
    assert not p.softmax(1)[:, -4:].any()
    assert not s[:, -4:].any()
    assert model(x, a[:, :0])[0].shape == (1, 0)


def test_predict_returns_legal_probabilities_and_handles_game_end() -> None:
    model = Student(7, 0)
    pos = Position().play("d2d4")
    policy, wdl, style = model.predict(pos)
    assert policy.keys() == style.keys() == set(pos.legal)
    assert sum(policy.values()) == pytest.approx(1.0)
    assert sum(wdl) == pytest.approx(1.0)
    assert all(0 <= p <= 1 for p in (*policy.values(), *wdl, *style.values()))
    mate = Position("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")
    stale = Position("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    assert model.predict(mate) == ({}, (0, 0, 1), {})
    assert model.predict(stale) == ({}, (0, 1, 0), {})


def test_safetensors_roundtrip_and_failed_export_preserves_previous(tmp_path: Path) -> None:
    path = tmp_path / "subdir" / "net.safetensors"
    model = Student(8, 1)
    model.save(path)
    rng_state = torch.get_rng_state()
    loaded = Student.load(path)
    assert torch.equal(rng_state, torch.get_rng_state())
    assert not loaded.training and (loaded.width, loaded.blocks) == (8, 1)
    assert all(p.device.type == "cpu" for p in loaded.parameters())
    assert loaded.predict(Position()) == model.predict(Position())
    loaded.save(path)
    before = path.read_bytes()
    with torch.no_grad():
        model.style.weight[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        model.save(path)
    assert path.read_bytes() == before


def test_load_rejects_wrong_format_or_malformed_weights(tmp_path: Path) -> None:
    path = tmp_path / "net.safetensors"
    path.write_bytes(b"not a safetensors file")
    with pytest.raises(ValueError):
        Student.load(path)
    model = Student(4, 1)
    model.save(path)
    with safe.safe_open(path, framework="pt") as file:
        meta = file.metadata()
    for key, value in (("width", "9999999"), ("format", "unknown")):
        safe.save_file(model.state_dict(), path, metadata={**meta, key: value})
        with pytest.raises(ValueError):
            Student.load(path)
    state = model.state_dict()
    state["value.bias"] = torch.ones(1)
    safe.save_file(state, path, metadata=meta)
    with pytest.raises(ValueError, match="tensor"):
        Student.load(path)


@pytest.mark.parametrize(
    "fen", ["7k/8/8/8/8/8/8/K7 w - - 0 1", "7k/8/8/8/8/8/2Q5/K7 w - - 150 100"]
)
def test_predict_automatic_draw_with_legal_continuations(fen):
    position = Position(fen)
    assert position.legal
    assert Student().predict(position) == ({}, (0.0, 1.0, 0.0), {})
