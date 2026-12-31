"""Export validated local games as portable, mainline-only PGN."""

from __future__ import annotations

import json
import re
from pathlib import Path

from . import arena
from .fetch import write_bytes
from .judge import VERSION
from .rules import Position
from .tactics import offers

_PLAYERS = {"control": "BrilliantFish A (control)", "style": "BrilliantFish B (style)"}
_TERMINATION = {
    "max_plies": "unterminated",
    "timeout": "time forfeit",
    "illegal_move": "rules infraction",
    "selector_error": "abandoned",
}
_COMMENT = "{Offer passed the local audit.}"


def _label(text: str) -> str:
    # A user-supplied engine label may accidentally contain a local path.
    if re.search(r"[A-Za-z]:[\\/]|(?:^|\s)[\\/]|[\\/].+[\\/]", text):
        return "?"
    return text


def _tag(name: str, value: str | int) -> str:
    text = re.sub(r"[^\x20-\x7e]", "?", str(value))
    text = text.replace("\\", "\\\\").replace('"', '\\"')
    line = f'[{name} "{text}"]'
    if len(line) > 254:
        raise ValueError(f"PGN tag too long: {name}")
    return line


def _headers(row: dict, number: int) -> str:
    player = _PLAYERS[row["variant"]]
    opponent = f"Opponent ({_label(row['opponent'])})"
    white, black = (player, opponent) if row["color"] == "w" else (opponent, player)
    tags = {
        "Event": "BrilliantFish local match",
        "Site": "?",
        "Date": "????.??.??",
        "Round": number,
        "White": white,
        "Black": black,
        "Result": row["result"],
        "GameId": row["id"],
        "Opening": _label(row["opening"]),
        "OpeningPlyCount": row["opening_plies"],
        "PlyCount": len(row["moves"]),
        "Seed": row["seed"],
        "Termination": _TERMINATION.get(row["reason"], "normal"),
        "TerminationReason": row["reason"],
    }
    return "\n".join(_tag(k, v) for k, v in tags.items())


def _index(path: Path) -> dict[str, dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("expected a list of game reviews")
    index = {}
    for review in data:
        if not isinstance(review, dict) or not isinstance(review.get("id"), str):
            raise ValueError("missing game review ID")
        if review["id"] in index:
            raise ValueError("duplicate game review")
        index[review["id"]] = review
    return index


def _reviewed_plies(row: dict, review: dict) -> dict[int, dict]:
    if review.get("variant") != row["variant"] or not isinstance(review.get("events"), list):
        raise ValueError("invalid game review or mismatched variant")
    by_ply = {}
    for item in review["events"]:
        if not isinstance(item, dict) or item.get("protocol") != VERSION:
            raise ValueError("unrecognized review protocol")
        ply = item.get("ply")
        if (
            type(ply) is not int
            or ply in by_ply
            or not row["opening_plies"] <= ply < len(row["moves"])
            or "wb"[ply % 2] != row["color"]
        ):
            raise ValueError("review must refer to a unique post-opening player decision")
        if (
            not isinstance(item.get("verdict"), str)
            or item.get("passed") is not (item["verdict"] == "sound_offer")
            or type(item.get("counted")) is not bool
            or (item["counted"] and not item["passed"])
        ):
            raise ValueError("inconsistent review verdict")
        by_ply[ply] = item
    for key, field in (("verified", "passed"), ("distinct", "counted")):
        if type(review.get(key)) is not int or review[key] != sum(
            e[field] for e in by_ply.values()
        ):
            raise ValueError("inconsistent game review totals")
    return by_ply


def _movetext(row: dict, reviews: dict[int, dict]) -> str:
    pos = Position()
    tokens = []
    after_comment = False
    for ply, move in enumerate(row["moves"]):
        if pos.turn == "w":
            prefix = f"{pos.fullmove}. "
        else:
            prefix = f"{pos.fullmove}... " if after_comment else ""
        tokens.append(prefix + pos.san(move))
        after_comment = False
        if ply in reviews:
            review = reviews[ply]
            if review.get("move") != move or review.get("fen") != pos.fen:
                raise ValueError("review move or FEN disagrees with the transcript")
            if review["counted"]:
                if not any(o.credible for o in offers(pos, move)):
                    raise ValueError("counted event lacks a material offer")
                tokens.append(_COMMENT)
                after_comment = True
        pos = pos.play(move)
    tokens.append(row["result"])

    # Keep each move number with its SAN, and each comment on a single line.
    lines = [""]
    for token in tokens:
        if len(lines[-1]) + len(token) + 1 > 79:
            lines.append("")
        lines[-1] = f"{lines[-1]} {token}".lstrip()
    return "\n".join(lines)


def export(path: Path, output: Path, *, events: Path | None = None) -> dict:
    """Write every legal ply including the opening, in transcript order.

    When given an inspect_match events file, require the same set of game
    IDs and mark only deduplicated offers passing that local audit. The
    exporter checks the position and material evidence without rerunning
    an engine. It never copies free-form review text into the PGN.
    """
    for source in (path, events):
        if source is not None and (
            source.resolve() == output.resolve()
            or (output.exists() and output.samefile(source))
        ):
            raise ValueError("PGN output conflicts with an input")
    pending = _index(events) if events is not None else None
    seen = set()
    games = []
    plies = censored = annotated = 0
    for number, row in enumerate(arena.read_jsonl(path), 1):
        game_id = row["id"]
        if game_id in seen:
            raise ValueError("duplicate game in transcript")
        seen.add(game_id)
        reviews = {}
        if pending is not None:
            if game_id not in pending:
                raise ValueError("missing game review")
            reviews = _reviewed_plies(row, pending.pop(game_id))
        games.append(_headers(row, number) + "\n\n" + _movetext(row, reviews))
        plies += len(row["moves"])
        censored += row["result"] == "*"
        annotated += sum(e["counted"] for e in reviews.values())
    if not games:
        raise ValueError("empty transcript")
    if pending:
        raise ValueError("unmatched game review")
    write_bytes(output, ("\n\n".join(games) + "\n\n").encode("ascii"))
    return dict(games=len(games), plies=plies, censored=censored, annotated_offers=annotated)
