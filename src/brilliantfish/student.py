"""A small CPU chess model with a variable-length legal move list.

All planes use the mover's perspective, with own home rank on row 7 and
file a on column 0. Channels 0..11 are PNBRQK for self then opponent,
12..15 are king/queen-side rights in the same order, 16 is legal en
passant, 17 the halfmove clock / 100, 18 previous occurrences / 2 and
19 check. The last two counters saturate at the claim thresholds.

Actions are [from, to, promotion], with row-major square indices and
promotion indices 0..4 for none, N, B, R, Q. [0, 0, 0] is padding.
No engine, game metadata, future moves or labels are inputs.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from math import gcd
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file
from torch import Tensor, nn

from .rules import Position, index

_FORMAT = "brilliantfish.student.v1"
_PROMOTION = {"": 0, "n": 1, "b": 2, "r": 3, "q": 4}
_PLANES = 20


def encode(
    pos: Position, moves: Sequence[str], *, repetitions: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Encode the pre-move position and a sequence of distinct legal moves.

    An explicit occurrence count restores information lost in a standalone
    training FEN. At inference the position's own history is used.
    """
    if repetitions is None:
        repetitions = pos.repetitions
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("expected positive repetitions")
    if moves is not pos.legal:
        legal = set(pos.legal)
        if any(type(m) is not str or m not in legal for m in moves) or len(set(moves)) != len(
            moves
        ):
            raise ValueError("expected distinct legal moves")

    flip = 56 if pos.turn == "w" else 0  # a1-based numbering to row-major
    planes = np.empty((_PLANES, 8, 8), dtype=np.float32)
    planes[:16] = pos.board.to_tensor(canonical=True)[:16]
    planes[16].fill(0)
    ep = pos.key.rsplit(" ", 1)[1]
    if ep != "-":
        planes[16].flat[index(ep) ^ flip] = 1
    planes[17].fill(min(pos.halfmove, 100) / 100)
    planes[18].fill(min(repetitions - 1, 2) / 2)
    planes[19].fill(pos.in_check)
    actions = np.array(
        [(index(m[:2]) ^ flip, index(m[2:4]) ^ flip, _PROMOTION[m[4:]]) for m in moves],
        dtype=np.int64,
    )
    return planes, actions.reshape(-1, 3)


def _check_architecture(width: int, blocks: int) -> None:
    if type(width) is not int or not 1 <= width <= 256:
        raise ValueError("width must be an integer in [1, 256]")
    if type(blocks) is not int or not 0 <= blocks <= 16:
        raise ValueError("blocks must be an integer in [0, 16]")


@contextmanager
def _atomic_path(path: Path) -> Iterator[Path]:
    """Keep the previous complete file until its replacement is closed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        temp = Path(handle.name)
    try:
        yield temp
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _conv(channels: int, width: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(channels, width, kernel_size=3, padding=1, bias=False),
        nn.GroupNorm(gcd(4, width), width),
    )


class _Residual(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.body = nn.Sequential(_conv(width, width), nn.SiLU(), _conv(width, width))

    def forward(self, x: Tensor) -> Tensor:
        return nn.functional.silu(x + self.body(x))


class Student(nn.Module):
    """Residual board encoder and shared, order-independent move scorer."""

    def __init__(self, width: int = 32, blocks: int = 3):
        super().__init__()
        _check_architecture(width, blocks)
        self.width, self.blocks = width, blocks
        self.board = nn.Sequential(
            _conv(_PLANES, width), nn.SiLU(), *(_Residual(width) for _ in range(blocks))
        )
        self.context = nn.Sequential(nn.Linear(2 * width + 12, width), nn.SiLU())
        self.value = nn.Linear(width, 3)
        # Origin and destination include direct occupancy and EP information.
        self.move = nn.Sequential(nn.Linear(2 * (width + 13) + width + 6, width), nn.SiLU())
        self.policy = nn.Linear(width, 1)
        self.style = nn.Linear(width, 1)
        xy = torch.tensor([divmod(i, 8) for i in range(64)], dtype=torch.float32) / 7
        self.register_buffer("xy", xy, persistent=False)
        self.register_buffer("promotion", torch.eye(5)[:, 1:], persistent=False)

    def forward(self, planes: Tensor, actions: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Map [B,20,8,8] and [B,L,3] to policy [B,L], WDL [B,3], style [B,L]."""
        x = self.board(planes)
        counts = planes[:, :12].sum((2, 3)) / 8
        context = self.context(torch.cat((x.mean((2, 3)), x.amax((2, 3)), counts), 1))
        squares = torch.cat((x, planes[:, :12], planes[:, 16:17]), 1).flatten(2).transpose(1, 2)
        src, dst, promo = actions.long().unbind(-1)

        def gather(indices: Tensor) -> Tensor:
            return squares.gather(1, indices.unsqueeze(-1).expand(-1, -1, squares.size(2)))

        features = torch.cat(
            (
                gather(src),
                gather(dst),
                context[:, None, :].expand(-1, src.size(1), -1),
                self.xy[dst] - self.xy[src],
                self.promotion[promo],
            ),
            dim=2,
        )
        moves = self.move(features)
        pad = src == dst
        logits = self.policy(moves).squeeze(-1)
        # Finite floor avoids 0 * -inf in soft-target cross entropy.
        policy = logits.masked_fill(pad, torch.finfo(logits.dtype).min)
        style = self.style(moves).squeeze(-1).masked_fill(pad, 0)
        return policy, self.value(context), style

    @torch.inference_mode()
    def predict(
        self, pos: Position
    ) -> tuple[dict[str, float], tuple[float, float, float], dict[str, float]]:
        """Return legal policy, mover W/D/L and independent style probabilities."""
        moves = pos.legal
        if end := pos.outcome(claim=False):
            return {}, (0.0, 1.0, 0.0) if end == "1/2-1/2" else (0.0, 0.0, 1.0), {}
        planes, actions = encode(pos, moves)
        policy, value, style = self(
            torch.from_numpy(planes[None]), torch.from_numpy(actions[None])
        )
        win, draw, loss = value[0].softmax(-1).tolist()
        return (
            dict(zip(moves, policy[0].softmax(-1).tolist(), strict=True)),
            (win, draw, loss),
            dict(zip(moves, style[0].sigmoid().tolist(), strict=True)),
        )

    def save(self, path: Path) -> None:
        """Atomically export just the network, without executable objects."""
        weights = {
            k: t.detach().cpu().float().contiguous() for k, t in self.state_dict().items()
        }
        if not all(t.isfinite().all() for t in weights.values()):
            raise ValueError("non-finite student weights")
        metadata = {"format": _FORMAT, "width": str(self.width), "blocks": str(self.blocks)}
        with _atomic_path(Path(path)) as temp:
            save_file(weights, temp, metadata=metadata)

    @classmethod
    def load(cls, path: Path) -> Student:
        """Load a versioned, shape-checked CPU model in evaluation mode."""
        try:
            with safe_open(path, framework="pt", device="cpu") as data:
                meta = data.metadata() or {}
                if meta.get("format") != _FORMAT:
                    raise ValueError("unsupported student format")
                with torch.random.fork_rng(devices=[]):
                    model = cls(int(meta["width"]), int(meta["blocks"]))
                expected = model.state_dict()
                if set(data.keys()) != expected.keys():
                    raise ValueError("unexpected student weights")
                with torch.no_grad():
                    for name, target in expected.items():
                        src = data.get_tensor(name)
                        if (
                            src.shape != target.shape
                            or src.dtype != target.dtype
                            or not src.isfinite().all()
                        ):
                            raise ValueError(f"invalid student tensor {name}")
                        target.copy_(src)
        except (SafetensorError, KeyError) as exc:
            raise ValueError("invalid student file") from exc
        return model.eval()
