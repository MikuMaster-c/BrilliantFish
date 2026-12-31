"""Stream local Lichess puzzle CSV and standard rated game PGN exports.

Use plain files, complete .zst archives, or .part.zst byte prefixes. Incomplete
records at a prefix boundary do not count toward the record limit. A shared
digest of the case-sensitive game ID enables grouping without saving PGN tags.
"""

from __future__ import annotations

import csv
import hashlib
import random
import re
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import BinaryIO

import zstandard

from .rules import Position


@dataclass(frozen=True, slots=True)
class Sample:
    """One legal decision with the known history before the move."""

    group: str
    source: str
    position: Position
    move: str
    tags: tuple[str, ...] = ()


@dataclass
class SourceStats:
    """Optional cumulative counters. Each skipped record gets one reason."""

    records: int = 0
    accepted: int = 0
    samples: int = 0
    reasons: Counter[str] = field(default_factory=Counter)

    @property
    def skipped(self) -> int:
        return self.records - self.accepted

    def as_dict(self) -> dict[str, int | dict[str, int]]:
        return {
            "records": self.records,
            "accepted": self.accepted,
            "skipped": self.skipped,
            "samples": self.samples,
            "reasons": dict(self.reasons),
        }


class _Skip(Exception):
    """Reject one record with a fixed reason that contains no source text."""


_GAME_URL = re.compile(
    r"(?:https?://)?lichess\.org/(?:game/)?([a-zA-Z0-9]{8})(?:/(?:black|white))?(?:#[0-9]+)?"
)
_HEADER = re.compile(r'\[([A-Za-z0-9_]+) "((?:[^"\\]|\\["\\])*)"\]')
_RESULTS = {"1-0", "0-1", "1/2-1/2"}
_COMMENT = re.compile(r"\{[^{}]*\}")
_ANNOTATION = re.compile(r"[!?]{1,2}$")


def _group(url: str) -> str:
    match = _GAME_URL.fullmatch(url)
    if not match:
        raise _Skip("game_url")
    return hashlib.sha256(match[1].encode("ascii")).hexdigest()[:24]


def _zstd(stream: BinaryIO, partial: bool) -> Iterator[bytes]:
    # Check frame completion explicitly. The stream reader also returns EOF on
    # a short frame. Lichess pzstd files interleave skippable and data frames.
    context = zstandard.ZstdDecompressor()
    decoder = context.decompressobj()
    while data := stream.read(4096):
        while data:
            if decoder.eof:
                decoder = context.decompressobj()
            if block := decoder.decompress(data):
                yield block
            data = decoder.unused_data
    if not partial and not decoder.eof:
        raise ValueError("incomplete Zstandard frame (use .part.zst for a prefix)")


def _lines(path: Path) -> Iterator[str]:
    """Split bytes first so even a partial UTF-8 character is safe at a cut."""
    partial = path.name.endswith(".part.zst")
    with path.open("rb") as stream:
        if path.suffix != ".zst":
            for line in stream:
                yield line.decode("utf-8").rstrip("\r\n")
            return
        tail = b""
        for block in _zstd(stream, partial):
            lines = (tail + block).split(b"\n")
            tail = lines.pop()
            for line in lines:
                yield line.decode("utf-8").rstrip("\r")
        if tail and not partial:
            yield tail.decode("utf-8").rstrip("\r")


def _samples[T](
    records: Iterator[T],
    parse: Callable[[T], list[Sample]],
    limit: int | None,
    stats: SourceStats | None,
) -> Iterator[Sample]:
    stats = stats if stats is not None else SourceStats()
    for record in islice(records, limit):
        stats.records += 1
        try:
            batch = parse(record)
        except _Skip as exc:
            stats.reasons[str(exc)] += 1
            continue
        except ValueError:
            stats.reasons["illegal_position_or_move"] += 1
            continue
        stats.accepted += 1
        for sample in batch:
            stats.samples += 1
            yield sample


def _puzzle_rows(path: Path) -> Iterator[dict[str, str]]:
    lines = _lines(path)
    first = next(lines, None)
    if first is None and path.name.endswith(".part.zst"):
        return
    try:
        header = next(csv.reader([(first or "").removeprefix("\ufeff")], strict=True))
    except csv.Error as exc:
        raise ValueError("malformed puzzle header") from exc
    required = {"FEN", "Moves", "Themes", "GameUrl"}
    if len(header) != len(set(header)) or not required.issubset(header):
        raise ValueError("missing or duplicate Lichess puzzle columns")
    # Each official record occupies one physical line. A malformed quotation
    # must never consume the next record.
    for line in lines:
        try:
            values = next(csv.reader([line], strict=True))
        except csv.Error:
            values = []
        yield dict(zip(header, values)) if len(header) == len(values) else {}


def _puzzle(row: dict[str, str]) -> list[Sample]:
    if not row:
        raise _Skip("csv")
    group = _group(row["GameUrl"])
    moves = row["Moves"].split()
    if len(moves) < 2 or len(moves) % 2:
        raise _Skip("incomplete_line")
    tags = tuple(row["Themes"].split())
    position = Position(row["FEN"])
    samples = []
    for index, move in enumerate(moves):
        if position.outcome(claim=False) is not None:
            raise _Skip("past_terminal")
        if index % 2:
            samples.append(Sample(group, "puzzle", position, move, tags))
        position = position.play(move)
    return samples


def iter_puzzles(
    path: Path, *, limit: int | None = None, stats: SourceStats | None = None
) -> Iterator[Sample]:
    """Read up to limit rows, including skips. Themes describe the full puzzle."""
    yield from _samples(_puzzle_rows(Path(path)), _puzzle, limit, stats)


def _games(path: Path) -> Iterator[list[str]]:
    record = []
    for line in _lines(path):
        line = line.removeprefix("\ufeff").strip()
        # Official games have a blank line after movetext. Also recognize
        # consecutive Event tags so a malformed game cannot absorb the next.
        if record and (
            line.startswith("[Event ") or (not line and not record[-1].startswith("["))
        ):
            yield record
            record = []
        if line:
            record.append(line)
    # A byte prefix may end anywhere in a header, UTF-8 character or movetext.
    if record and (
        not path.name.endswith(".part.zst") or record[-1].split()[-1] in _RESULTS | {"*"}
    ):
        yield record


def _headers(record: list[str]) -> tuple[dict[str, str], str]:
    headers = {}
    for i, line in enumerate(record):
        if not line.startswith("["):
            break
        tag = _HEADER.fullmatch(line)
        if not tag or tag[1] in headers:
            raise _Skip("header")
        headers[tag[1]] = tag[2]
    else:
        raise _Skip("missing_moves")
    if "Event" not in headers or "Site" not in headers:
        raise _Skip("header")
    if headers.get("Variant", "Standard") != "Standard":
        raise _Skip("variant")
    if "FEN" in headers or headers.get("SetUp", "0") != "0":
        raise _Skip("custom_start")
    if any(headers.get(key, "").upper() == "BOT" for key in ("WhiteTitle", "BlackTitle")):
        raise _Skip("bot")
    if headers.get("Termination", "Normal") not in {
        "Normal",
        "Time forfeit",
        "Insufficient material",
    }:
        raise _Skip("termination")
    return headers, " ".join(record[i:])


def _mainline(text: str, result: str) -> Iterator[str]:
    """Official SAN with brace comments and optional repeated black numbers."""
    tokens = _COMMENT.sub(" ", text).split()
    if not tokens or result not in _RESULTS or tokens.pop() != result:
        raise _Skip("result")
    i = ply = 0
    while i < len(tokens):
        if ply % 2 == 0 or tokens[i].endswith("."):
            dots = "..." if ply % 2 else "."
            if tokens[i] != f"{ply // 2 + 1}{dots}" or i + 1 == len(tokens):
                raise _Skip("move_number")
            i += 1
        yield _ANNOTATION.sub("", tokens[i])
        i += 1
        ply += 1


def _game(record: list[str], seed: int = 42, *, all_decisions: bool = False) -> list[Sample]:
    headers, text = _headers(record)
    group = _group(headers["Site"])
    result = headers.get("Result", "")
    rng = None if all_decisions else random.Random(f"{seed}:{group}")
    position = Position()
    samples = []
    eligible = 0
    # Buffer at most 112 decisions, or one uniform reservoir sample. Check the
    # entire game, including moves beyond the window, before releasing either.
    for ply, san in enumerate(_mainline(text, result)):
        outcome = position.outcome()
        if outcome is not None and position.outcome(claim=False) is not None:
            raise _Skip("past_terminal")
        move = position.parse_san(san)
        if 8 <= ply < 120 and len(position.legal) > 1 and outcome is None:
            eligible += 1
            if rng is None:
                samples.append(Sample(group, "game", position, move))
            elif rng.randrange(eligible) == 0:
                samples = [Sample(group, "game", position, move)]
        position = position.play(move)
    if len(position.moves) < 12:
        raise _Skip("short_game")
    if position.outcome(claim=False) not in (None, result):
        raise _Skip("result")
    if not samples:
        raise _Skip("no_eligible_ply")
    return samples


def iter_games(
    path: Path, *, limit: int | None = None, seed: int = 42, stats: SourceStats | None = None
) -> Iterator[Sample]:
    """Read up to limit games, including skips, sampling one move after 8–119 plies.

    Selection depends on the seed and game ID, so changing the order of games
    or splitting an archive across workers does not change the sampled ply.
    """
    yield from _samples(_games(Path(path)), lambda game: _game(game, seed), limit, stats)


def iter_game_decisions(
    path: Path, *, limit: int | None = None, stats: SourceStats | None = None
) -> Iterator[Sample]:
    """Yield every eligible move after 8–119 plies, in game and move order.

    Apply the same filters as iter_games. The limit counts games, including
    skips, while stats.samples counts individual decisions.
    """
    yield from _samples(
        _games(Path(path)), lambda game: _game(game, all_decisions=True), limit, stats
    )
