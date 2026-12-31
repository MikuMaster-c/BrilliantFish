"""Matched, reproducible CPU diagnostics for two chess selectors.

Each opening, opponent and seed is one four-game group. Both selectors play
both colors against freshly initialized copies of the same opponent. The
built-in opponents are diagnostics without a rating or a player model.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile
from typing import Any

from .rules import Position

Selector = Callable[[Position], str]
Factory = Callable[[int], Selector]
Record = dict[str, Any]
Reviews = Mapping[str, int | None]
_SLOTS = tuple((v, c) for v in ("control", "style") for c in ("w", "b"))
_FORFEITS = ("illegal_move", "timeout", "selector_error")
_RATES = ("win_rate", "score_rate")
_REVIEW_RATES = ("proxy_game_rate", "win_and_proxy_rate")


@dataclass(frozen=True)
class Opening:
    """Fixed UCI moves from the standard start. Related lines share a family."""

    name: str
    family: str
    moves: tuple[str, ...] = ()

    def position(self) -> Position:
        pos = Position()
        for move in self.moves:
            pos = pos.play(move)
            if pos.outcome() is not None:
                raise ValueError(f"terminal opening: {self.name}")
        return pos


# Hand-selected short lines for smoke tests. No balance or sampling claim.
OPENINGS = (
    Opening("start", "start"),
    Opening("open-game", "open", ("e2e4", "e7e5", "g1f3", "b8c6")),
    Opening("queens-gambit", "queen-pawn", ("d2d4", "d7d5", "c2c4")),
    Opening("sicilian", "sicilian", ("e2e4", "c7c5", "g1f3", "d7d6")),
    Opening("indian", "indian", ("d2d4", "g8f6", "c2c4", "g7g6")),
    Opening("french", "french", ("e2e4", "e7e6", "d2d4", "d7d5")),
    Opening("english", "english", ("c2c4", "e7e5", "b1c3")),
    Opening("caro-kann", "caro-kann", ("e2e4", "c7c6", "d2d4", "d7d5")),
    Opening("italian", "open", ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4")),
    Opening("slav", "queen-pawn", ("d2d4", "d7d5", "c2c4", "c7c6")),
)


class _Sampler:
    def __init__(self, seed: int, prefer_capture: bool):
        self.seed = seed
        self.prefer_capture = prefer_capture
        self.reset()

    def reset(self) -> None:
        self.rng = random.Random(self.seed)

    def __call__(self, pos: Position) -> str:
        moves = sorted(pos.legal)
        if self.prefer_capture:
            moves = [m for m in moves if pos.capture_square(m)] or moves
        # Use one draw per turn even if the two games branch.
        return moves[int(self.rng.random() * len(moves))]


def capture_opponent(seed: int) -> Selector:
    """Pick uniformly among captures when available, otherwise all legal moves."""
    return _Sampler(seed, True)


def random_opponent(seed: int) -> Selector:
    """Pick uniformly among legal moves."""
    return _Sampler(seed, False)


def _ending(pos: Position, remaining: int) -> tuple[str, str] | None:
    result = pos.outcome()
    if result is None:
        return ("*", "max_plies") if remaining == 0 else None
    if not pos.legal:
        return result, "checkmate" if pos.in_check else "stalemate"
    if pos.halfmove >= 100:
        return result, "fifty_move_rule"
    if pos.repetitions >= 3:
        return result, "threefold_repetition"
    return result, "insufficient_material"


def _forfeit(pos: Position, reason: str) -> tuple[str, str]:
    return ("0-1" if pos.turn == "w" else "1-0"), reason


def _score(result: str, color: str) -> float | None:
    if result == "*":
        return None
    if result == "1/2-1/2":
        return 0.5
    return float(result == ("1-0" if color == "w" else "0-1"))


def _digest(*parts: object) -> str:
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:24]


def _group(opening: Opening, opponent: str, seed: int, max_plies: int) -> Record:
    if not all(
        isinstance(s, str) and s.strip() for s in (opening.name, opening.family, opponent)
    ):
        raise ValueError("opening, family and opponent require names")
    if type(seed) is not int or seed < 0 or type(max_plies) is not int or max_plies <= 0:
        raise ValueError("expected a nonnegative integer seed and a positive ply limit")
    group = _digest(opening.name, opening.family, opening.moves, opponent, seed, max_plies)
    return dict(
        group=group,
        opening=opening.name,
        family=opening.family,
        opening_plies=len(opening.moves),
        opponent=opponent,
        seed=seed,
        max_plies=max_plies,
    )


def _record(
    group: Record,
    variant: str,
    color: str,
    pos: Position,
    ending: tuple[str, str],
    detail: str | None,
) -> Record:
    result, reason = ending
    n = group["opening_plies"]
    played = len(pos.moves) - n
    decisions = (played + int("wb"[n % 2] == color)) // 2
    # Reviews belong to played lines. Re-running a slot may change the line.
    game = _digest(group["group"], pos.moves, ending, detail)
    return dict(
        group,
        id=f"{game}:{variant}:{color}",
        variant=variant,
        color=color,
        moves=list(pos.moves),
        decisions=decisions,
        final_fen=pos.fen,
        result=result,
        reason=reason,
        detail=detail,
        score=_score(result, color),
    )


def _play(
    group: Record, variant: str, color: str, pos: Position, player: Selector, opponent: Selector
) -> Record:
    for selector in (player, opponent):
        if not callable(selector):
            raise TypeError("expected a callable chess selector")
        reset = getattr(selector, "reset", None)
        if reset is not None:
            reset()
    limit = group["opening_plies"] + group["max_plies"]
    detail = None
    while (ending := _ending(pos, limit - len(pos.moves))) is None:
        selector = player if pos.turn == color else opponent
        try:
            move = selector(pos)
        except Exception as exc:
            reason = "timeout" if isinstance(exc, TimeoutError) else "selector_error"
            ending, detail = _forfeit(pos, reason), type(exc).__name__
            break
        if type(move) is not str or move not in pos.legal:
            ending = _forfeit(pos, "illegal_move")
            detail = move if type(move) is str else None
            break
        pos = pos.play(move)
    return _record(group, variant, color, pos, ending, detail)


def _start(opening: Opening, families: dict[str, str] | None) -> Position:
    pos = opening.position()
    if families is not None and families.setdefault(pos.key, opening.family) != opening.family:
        raise ValueError("transposed openings must share a family")
    return pos


def paired_games(
    players: Mapping[str, Selector],
    *,
    openings: Sequence[Opening] = OPENINGS,
    opponents: Mapping[str, Factory] | None = None,
    seeds: Sequence[int] = (42,),
    max_plies: int = 200,
) -> Iterator[Record]:
    """Yield four rows in seeded shuffled order per opening/opponent/seed.

    Selectors must be deterministic and stateless or provide reset(). Factories
    receive the same seed anew for each game. The cap counts post-opening plies.
    Selector exceptions forfeit. Setup failures propagate to invalidate the run.
    A selector is responsible for enforcing any clock and raising TimeoutError.
    """
    if opponents is None:
        opponents = {"capture": capture_opponent}
    if set(players) != {"control", "style"} or not all(map(callable, players.values())):
        raise ValueError("expected control and style selectors")
    if not openings or not opponents or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("expected openings, opponents and unique seeds")
    if len({o.name for o in openings}) != len(openings):
        raise ValueError("opening names must be unique")
    families = {}
    prepared = [(o, _start(o, families)) for o in openings]
    for opening, start in prepared:
        for name, factory in opponents.items():
            for seed in seeds:
                group = _group(opening, name, seed, max_plies)
                slots = list(_SLOTS)
                random.Random(group["group"]).shuffle(slots)
                for variant, color in slots:
                    yield _play(group, variant, color, start, players[variant], factory(seed))


def _reconstruct(
    row: Record,
    *,
    trace: list[tuple[Position, str]] | None = None,
    families: dict[str, str] | None = None,
) -> Position:
    """Validate history, end condition and all derived record fields."""
    try:
        moves, n = row["moves"], row["opening_plies"]
        variant, color = row["variant"], row["color"]
        if (variant, color) not in _SLOTS or not isinstance(moves, list):
            raise ValueError("invalid slot or moves")
        if type(n) is not int or not 0 <= n <= len(moves):
            raise ValueError("invalid opening length")
        opening = Opening(row["opening"], row["family"], tuple(moves[:n]))
        group = _group(opening, row["opponent"], row["seed"], row["max_plies"])
        remaining = row["max_plies"] - (len(moves) - n)
        if remaining < 0:
            raise ValueError("ply limit exceeded")
        pos = _start(opening, families)
        for move in moves[n:]:
            if pos.outcome() is not None:
                raise ValueError("move after game ended")
            if trace is not None and pos.turn == color:
                trace.append((pos, move))
            pos = pos.play(move)
        ending = _ending(pos, remaining)
        detail = None
        if ending is None:
            reason, detail = row["reason"], row["detail"]
            if reason not in _FORFEITS:
                raise ValueError("no terminal event or ply limit")
            if reason == "illegal_move":
                if detail is not None and (type(detail) is not str or detail in pos.legal):
                    raise ValueError("invalid illegal move evidence")
            elif type(detail) is not str or not detail:
                raise ValueError("missing selector exception type")
            ending = _forfeit(pos, reason)
        expected = _record(group, variant, color, pos, ending, detail)
        for field, value in expected.items():
            if type(row[field]) is not type(value) or row[field] != value:
                raise ValueError(f"inconsistent {field}")
    except (KeyError, TypeError) as exc:
        raise ValueError("malformed arena record") from exc
    return pos


def replay(row: Record) -> Position:
    """Verify a game and return its final position. Selector errors are logged events."""
    return _reconstruct(row)


def decisions(row: Record) -> Iterator[tuple[Position, str]]:
    """Yield verified pre-move positions and UCI moves of the tested selector only."""
    trace = []
    _reconstruct(row, trace=trace)
    yield from trace


def write_jsonl(path: str | Path, records: Iterable[Record]) -> None:
    """Write replayable UTF-8 JSONL, replacing the destination only on success."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    output = NamedTemporaryFile(
        "w", dir=path.parent, encoding="utf-8", newline="\n", delete=False
    )
    temp = Path(output.name)
    try:
        with output:
            for row in records:
                replay(row)
                output.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def read_jsonl(path: str | Path) -> Iterator[Record]:
    """Read and validate one game at a time, with line numbers on errors."""
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                replay(row)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
            yield row


def _review_stats(rows: list[Record], counts: Reviews) -> Record:
    # A reviewed positive remains positive if an unfinished game continues.
    reviewed = [r for r in rows if counts.get(r["id"]) is not None]
    by_score = Counter(r["score"] for r in reviewed if counts[r["id"]])
    hits = by_score.total()
    known_zero = [
        r
        for r in rows
        if r["score"] is not None and (not r["decisions"] or counts.get(r["id"]) == 0)
    ]
    won = sum(r["score"] == 1 for r in rows)
    caps = sum(r["score"] is None for r in rows)
    hit_wins = by_score[1]
    zero_wins = sum(r["score"] == 1 for r in known_zero)
    n = len(rows)
    total = sum(counts[r["id"]] or 0 for r in reviewed)
    moves = sum(r["decisions"] for r in rows)
    unknown_moves = moves - sum(r["decisions"] for r in reviewed)
    return dict(
        reviewed_games=len(reviewed),
        unreviewed_games=n - len(reviewed),
        verified_count=total,
        games_with_proxy=hits,
        winning_games_with_proxy=hit_wins,
        drawn_games_with_proxy=by_score[0.5],
        lost_games_with_proxy=by_score[0],
        censored_games_with_proxy=by_score[None],
        proxy_game_rate=hits / n if hits + len(known_zero) == n else None,
        proxy_game_rate_bounds=[hits / n, (n - len(known_zero)) / n],
        win_and_proxy_rate=hit_wins / n if hit_wins + zero_wins == won and not caps else None,
        win_and_proxy_rate_bounds=[hit_wins / n, (won + caps - zero_wins) / n],
        proxy_rate_in_wins=hit_wins / won if won and hit_wins + zero_wins == won else None,
        proxy_per_1000_decisions=1000 * total / moves if moves and not unknown_moves else None,
        proxy_per_1000_decisions_bounds=(
            [1000 * total / moves, 1000 * (total + unknown_moves) / moves] if moves else None
        ),
        proxy_per_game=total / n if not unknown_moves and not caps else None,
    )


def _stats(rows: list[Record], counts: Reviews | None) -> Record:
    n = len(rows)
    scores = Counter(r["score"] for r in rows)
    wins, draws, losses, caps = (scores[s] for s in (1, 0.5, 0, None))
    points = wins + 0.5 * draws
    scored = n - caps
    return dict(
        games=n,
        scored=scored,
        censored=caps,
        wins=wins,
        draws=draws,
        losses=losses,
        win_rate=wins / scored if scored else None,
        loss_rate=losses / scored if scored else None,
        score_rate=points / scored if scored else None,
        win_rate_bounds=[wins / n, (wins + caps) / n],
        score_rate_bounds=[points / n, (points + caps) / n],
        decisions=sum(r["decisions"] for r in rows),
        forfeit_losses=sum(r["reason"] in _FORFEITS and r["score"] == 0 for r in rows),
        forfeit_wins=sum(r["reason"] in _FORFEITS and r["score"] == 1 for r in rows),
        style=_review_stats(rows, counts) if counts is not None else None,
    )


def _partition(rows: list[Record], key: str) -> dict[str, list[Record]]:
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return dict(sorted(groups.items()))


def _family(rows: list[Record], complete: set[str], counts: Reviews | None) -> Record:
    arms = _partition(rows, "variant")
    stats = {v: _stats(rs, counts) for v, rs in arms.items()}
    matched = [r for r in rows if r["group"] in complete]
    observed = {v: _stats(rs, counts) for v, rs in _partition(matched, "variant").items()}
    result = dict(stats, groups=len(rows) // 4, complete_groups=len(matched) // 4)
    for metric in _RATES + (_REVIEW_RATES if counts is not None else ()):
        review = metric in _REVIEW_RATES
        delta = metric + "_delta"
        a, b = (stats[v]["style"] if review else stats[v] for v in ("control", "style"))
        lower_a, upper_a = a[metric + "_bounds"]
        lower_b, upper_b = b[metric + "_bounds"]
        result[delta + "_bounds"] = [lower_b - upper_a, upper_b - lower_a]
        result[delta] = None
        if matched:
            a, b = (
                observed[v]["style"] if review else observed[v] for v in ("control", "style")
            )
            if a[metric] is not None and b[metric] is not None:
                result[delta] = b[metric] - a[metric]
    return result


def _paired(rows: list[Record], counts: Reviews | None) -> Record:
    complete = set()
    changed = Counter()
    for group, games in _partition(rows, "group").items():
        slots = {(r["variant"], r["color"]): r for r in games}
        if len(games) != 4 or set(slots) != set(_SLOTS):
            raise ValueError(f"incomplete or duplicated four-game group: {group}")
        if all(r["score"] is not None for r in games):
            complete.add(group)
        for color in ("w", "b"):
            a, b = (slots[v, color]["moves"] for v in ("control", "style"))
            # Once lines branch subsequent decisions need not share a position.
            for ply, (left, right) in enumerate(zip(a, b)):
                if left != right:
                    changed["player" if "wb"[ply % 2] == color else "opponent"] += 1
                    break
    families = {
        k: _family(rs, complete, counts) for k, rs in _partition(rows, "family").items()
    }
    result = dict(
        pairs=len(rows) // 2,
        changed_pairs=changed["player"],
        opponent_changed_first=changed["opponent"],
        complete_groups=len(complete),
        by_family=families,
        estimand="style minus control, equal family weight across complete quartets",
        bounds="extreme unresolved outcomes or reviews across all quartets",
        represented_families=sum(f["complete_groups"] > 0 for f in families.values()),
        complete_families=sum(f["complete_groups"] == f["groups"] for f in families.values()),
    )
    for metric in _RATES + (_REVIEW_RATES if counts is not None else ()):
        delta = metric + "_delta"
        available = [f[delta] for f in families.values() if f["complete_groups"]]
        bounds = delta + "_bounds"
        result[bounds] = [fmean(f[bounds][i] for f in families.values()) for i in (0, 1)]
        # Incomplete reviews cannot be silently dropped from a point estimate.
        result[delta] = fmean(available) if available and None not in available else None
        if result[delta] is not None:
            result[delta + "_nonzero_families"] = sum(d != 0 for d in available)
            if len(available) > 1:
                total = sum(available)
                result[delta + "_leave_one_out_range"] = [
                    (total - d) / (len(available) - 1) for d in (max(available), min(available))
                ]
    return result


def summarize(records: Iterable[Record], *, style_counts: Reviews | None = None) -> Record:
    """Summarize complete *schedules*, keeping unfinished games explicit.

    Raw rates use scored games. Paired point estimates use complete quartets
    within each family, then weight represented families equally. Bounds use
    every scheduled game. No confidence or rating inference is made.

    Optional style_counts maps game IDs to externally reviewed, deduplicated
    proxy counts on recorded decisions. Missing or None means unknown. Density
    covers observed moves only. A capped game can still acquire a first proxy
    or win, so bounds on final game rates include those possibilities.
    """
    rows = list(records)
    if not rows:
        raise ValueError("no games")
    families = {}
    for row in rows:
        _reconstruct(row, families=families)
        if style_counts is not None:
            count = style_counts.get(row["id"])
            if count is not None and (
                type(count) is not int or not 0 <= count <= row["decisions"]
            ):
                raise ValueError(f"invalid style count for {row['id']}")
    if style_counts is not None and set(style_counts) - {r["id"] for r in rows}:
        raise ValueError("unknown game in style counts")
    paired = _paired(rows, style_counts)
    variants = {}
    for variant, games in _partition(rows, "variant").items():
        stats = _stats(games, style_counts)
        for key in ("color", "opponent"):
            stats["by_" + key] = {
                k: _stats(rs, style_counts) for k, rs in _partition(games, key).items()
            }
        variants[variant] = stats
    return dict(
        games=len(rows),
        groups=len(rows) // 4,
        families=len(paired["by_family"]),
        reasons=dict(Counter(r["reason"] for r in rows)),
        variants=variants,
        paired=paired,
    )
