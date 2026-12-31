"""Optional local practice table. Entries never apply outside their exact histories."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .fetch import digest
from .player import MATE_THRESHOLD, Decision
from .rules import START_FEN, Position

_FORMAT = "opening-confirmation-1"


@dataclass(frozen=True)
class Entry:
    base: str
    move: str
    kind: str


class Repertoire:
    def __init__(self, rows: list[dict]):
        if not isinstance(rows, list) or not 0 < len(rows) <= 4096:
            raise ValueError("invalid repertoire size")
        self.entries: dict[tuple[str, ...], Entry] = {}
        for row in rows:
            if not isinstance(row, dict) or row.keys() != {"history", "move", "base", "kind"}:
                raise ValueError("invalid opening row")
            history = row["history"]
            if not isinstance(history, list) or len(history) > 13:
                raise ValueError("invalid opening prefix")
            pos = Position()
            for mv in history:
                if pos.outcome() or not isinstance(mv, str) or mv not in pos.legal:
                    raise ValueError("illegal opening history")
                pos = pos.play(mv)
            entry = Entry(row["base"], row["move"], row["kind"])
            if (
                entry.kind not in ("setup", "target", "follow")
                or (entry.kind != "follow" and len(history) > 11)
                or pos.outcome()
                or pos.moves in self.entries
                or entry.move not in pos.legal
                or entry.base not in pos.legal
            ):
                raise ValueError("invalid or conflicting opening action")
            self.entries[pos.moves] = entry
        for h, entry in self.entries.items():
            ancestors = [
                n
                for n in range(len(h) % 2, len(h), 2)
                if (
                    (prev := self.entries.get(h[:n]))
                    and prev.kind == "target"
                    and prev.move == h[n]
                )
            ]
            if entry.kind == "follow":
                if ancestors != [len(h) - 2]:
                    raise ValueError("follow-up requires the immediately preceding target")
            elif ancestors:
                raise ValueError("cannot continue a repertoire past its target")

    @classmethod
    def load(cls, path: Path, model: Path, ranker: Path) -> Repertoire:
        if path.stat().st_size > 2_000_000:
            raise ValueError("repertoire file too large")
        try:
            data = json.loads(path.read_bytes())
        except (ValueError, RecursionError) as exc:
            raise ValueError("invalid repertoire JSON") from exc
        if not isinstance(data, dict) or data.get("protocol") != _FORMAT:
            raise ValueError("unsupported repertoire format")
        for key, file in (("model_sha256", model), ("ranker_sha256", ranker)):
            if key in data and digest(file) != data[key]:
                raise ValueError(f"practice table does not match {key}")
        return cls(data.get("entries"))

    def lookup(self, pos: Position, base: Decision) -> Entry | None:
        if (
            pos.start_fen != START_FEN
            or len(pos.moves) > 13
            or base.cp >= MATE_THRESHOLD
            or base.reason in ("proved_offer", "proof_continuation")
        ):
            return None
        entry = self.entries.get(pos.moves)
        if entry and entry.base == base.move and entry.move != base.move:
            return entry
        return None
