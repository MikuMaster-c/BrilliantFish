import json
import re
from types import SimpleNamespace

import pytest

from brilliantfish import arena, matches, pgn
from brilliantfish.judge import Review
from brilliantfish.rules import Position
from brilliantfish.tactics import offers

MATE = "f2f3 e7e5 g2g4 d8h4"
WHITE_OFFER = "e2e4 e7e5 f1c4 b8c6 c4f7 e8f7"
BLACK_OFFER = "e2e4 e7e5 g1f3 f8c5 b1c3 c5f2 e1f2"


def _games(line=MATE, *, fixed=2, opponent="fixture", opening="test"):
    moves = tuple(line.split())

    def script(pos):
        return moves[len(pos.moves)]

    return list(
        arena.paired_games(
            {"control": script, "style": script},
            openings=(arena.Opening(opening, "test", moves[:fixed]),),
            seeds=(913,),
            opponents={opponent: lambda seed: script},
            max_plies=len(moves) - fixed,
        )
    )


def _review(row, ply=4, verdict="sound_offer", counted=True):
    # Synthetic audit outcomes test the file format without invoking an engine.
    pos = Position()
    for move in row["moves"][:ply]:
        pos = pos.play(move)
    move = row["moves"][ply]
    audit = Review(move, verdict, (), offers(pos, move))
    event = dict(
        audit.as_dict(), ply=ply, counted=counted, fen=pos.fen, ids=["ignored } 1-0 {"]
    )
    return dict(
        id=row["id"],
        variant=row["variant"],
        verified=int(audit.passed),
        distinct=int(counted),
        events=[event],
    )


def _parse(text):
    chunks = text.rstrip().split("\n\n")
    for headers, body in zip(chunks[::2], chunks[1::2], strict=True):
        tags = {}
        for line in headers.splitlines():
            match = re.fullmatch(r'\[([A-Za-z0-9]+) ("(?:[^"\\]|\\["\\])*")\]', line)
            assert match and match[1] not in tags
            tags[match[1]] = json.loads(match[2])
        assert list(tags)[:7] == ["Event", "Site", "Date", "Round", "White", "Black", "Result"]
        assert all(len(line) < 80 for line in body.splitlines())
        tokens = re.sub(r"\{[^{}]*\}", "", body).split()
        assert tokens.pop() == tags["Result"]
        pos = Position()
        for token in tokens:
            if not re.fullmatch(r"\d+\.(?:\.\.)?", token):
                pos = pos.play(pos.parse_san(token))
        assert len(pos.moves) == int(tags["PlyCount"])
        yield tags, body, pos


def test_export_complete_games_and_replay_san(tmp_path):
    source, output = tmp_path / "input.jsonl", tmp_path / "nested" / "replay.pgn"
    rows = _games()
    rows += _games("g1f3 g8f6 f3g1 f6g8 " * 2, fixed=4)
    rows += _games(
        "e2e4 a7a6 e4e5 d7d5 e5d6 c7d6 g1f3 g8f6 f1c4 e7e6 e1g1 f8e7 "
        "d2d4 e8g8 b1c3 b8c6 c1f4 h7h6 h2h3 b7b5 c4d3 c8b7 f1e1 d8c7 a2a3 a6a5"
    )
    rows += _games("a2a4 h7h5 a4a5 h5h4 a5a6 h4h3 a6b7 h3g2 b7a8q g2h1q")
    arena.write_jsonl(source, rows)
    result = pgn.export(source, output)
    assert result == dict(games=16, plies=192, censored=8, annotated_offers=0)
    text = output.read_text(encoding="ascii")
    assert "1. f3 e5 2. g4 Qh4# 0-1" in text
    assert "1/2-1/2" in text and "exd6" in text and "O-O" in text and "bxa8=Q" in text
    assert "{" not in text
    for i, (row, (tags, body, pos)) in enumerate(zip(rows, _parse(text), strict=True), 1):
        assert tags["Round"] == str(i)
        assert tags["GameId"] == row["id"] and tags["Result"] == row["result"]
        assert tags["Opening"] == "test" and tags["Seed"] == "913"
        assert tags["OpeningPlyCount"] == str(row["opening_plies"])
        assert tags["TerminationReason"] == row["reason"]
        assert tags["Termination"] == ("unterminated" if row["result"] == "*" else "normal")
        tested, other = ("White", "Black") if row["color"] == "w" else ("Black", "White")
        assert row["variant"] in tags[tested] and "fixture" in tags[other]
        assert list(pos.moves) == row["moves"] and pos.fen == row["final_fen"]


def test_counted_offers_only_and_reordered_reviews(tmp_path):
    source, output, events = (
        tmp_path / "r.jsonl",
        tmp_path / "r.pgn",
        tmp_path / "r.d12.events.json",
    )
    white = [r for r in _games(WHITE_OFFER) if r["color"] == "w"]
    black = [r for r in _games(BLACK_OFFER) if r["color"] == "b"]
    arena.write_jsonl(source, white + black)
    reviews = [
        _review(white[0]),
        _review(white[1], counted=False),
        _review(black[0], 5),
        _review(black[1], 5, "score_loss", False),
    ]
    events.write_text(json.dumps(reviews[::-1]), encoding="utf-8")
    assert pgn.export(source, output, events=events)["annotated_offers"] == 2
    text = output.read_text(encoding="ascii")
    assert "!!" not in text and "$" not in text and "ignored" not in text
    bodies = [" ".join(body.split()) for _, body, _ in _parse(text)]
    assert "Bxf7+ {Offer passed the local audit.} 3... Kxf7 *" in bodies[0]
    assert "Bxf2+ {Offer passed the local audit.} 4. Kxf2 *" in bodies[2]
    assert "{" not in bodies[1] + bodies[3]


def test_inspector_to_export_with_synthetic_verdicts(tmp_path, monkeypatch):
    source, output = tmp_path / "sample.jsonl", tmp_path / "sample.pgn"
    arena.write_jsonl(source, _games(WHITE_OFFER))
    teacher = SimpleNamespace(name="synthetic", path=tmp_path / "fixture.txt")
    teacher.path.write_text("fixture", encoding="ascii")

    def review(engine, pos, move, *, depth, evidence):
        return Review(move, "sound_offer", (), evidence)

    monkeypatch.setattr(matches, "review", review)
    matches.inspect_match(source, teacher, depth=12)
    result = pgn.export(source, output, events=source.with_suffix(".d12.events.json"))
    assert result["games"] == 4 and result["annotated_offers"] == 2
    assert "synthetic" not in output.read_text(encoding="ascii")


def test_unsafe_tags_and_ignored_metadata(tmp_path):
    source, output = tmp_path / "private.jsonl", tmp_path / "replay.pgn"
    name = 'unit "4"\\test\r\n[Result "1-0"]\t\u2028\u2603'
    rows = _games(opponent=name, opening=r"C:\Users\private\line.pgn")
    rows[0]["author"] = "private author"
    arena.write_jsonl(source, rows)
    pgn.export(source, output)
    text = output.read_bytes().decode("ascii")
    assert "private" not in text and "\r" not in text and "\t" not in text
    assert r"unit \"4\"\\test" in text
    for tags, _, _ in _parse(text):
        assert tags["Result"] == "0-1" and tags["Opening"] == "?"
        assert "Annotator" not in tags


def test_forfeit_preserves_legal_prefix_and_hides_failure_detail(tmp_path):
    source, output = tmp_path / "r.jsonl", tmp_path / "r.pgn"

    def illegal(pos):
        return "private debug information"

    rows = list(
        arena.paired_games({"control": illegal, "style": illegal}, openings=arena.OPENINGS[:1])
    )
    arena.write_jsonl(source, rows)
    pgn.export(source, output)
    text = output.read_text(encoding="ascii")
    assert "private" not in text
    for row, (tags, _, pos) in zip(rows, _parse(text), strict=True):
        assert tags["Termination"] == "rules infraction"
        assert tags["Result"] == ("0-1" if row["color"] == "w" else "1-0")
        assert list(pos.moves) == row["moves"]


def test_conflicting_or_stale_reviews_leave_prior_output_intact(tmp_path):
    source, output, events = (
        tmp_path / "r.jsonl",
        tmp_path / "r.pgn",
        tmp_path / "r.events.json",
    )
    row = next(r for r in _games(WHITE_OFFER) if r["color"] == "w")
    arena.write_jsonl(source, [row])
    output.write_text("old PGN", encoding="utf-8")
    review = _review(row)
    event = review["events"][0]
    invalid = [
        {},
        [],
        [review, review],
        [review, dict(review, id="other")],
        [dict(review, variant="other")],
        [dict(review, distinct=0)],
        [dict(review, events=[event, event])],
        [_review(row, 0)],
        [_review(row, 5)],
        [_review(row, 2)],
    ]
    for change in (
        {"fen": event["fen"] + "0"},
        {"move": "c4e6"},
        {"ply": True},
        {"passed": False},
        {"counted": 1},
        {"verdict": "forced"},
        {"protocol": "unknown"},
    ):
        invalid.append([dict(review, events=[dict(event, **change)])])
    for bad in invalid:
        events.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError):
            pgn.export(source, output, events=events)
        assert output.read_text(encoding="utf-8") == "old PGN"


def test_inputs_protected_and_transcript_validated(tmp_path):
    source, output, events = (
        tmp_path / "r.jsonl",
        tmp_path / "r.pgn",
        tmp_path / "r.events.json",
    )
    row = next(r for r in _games(WHITE_OFFER) if r["color"] == "w")
    arena.write_jsonl(source, [row])
    events.write_text(json.dumps([_review(row)]), encoding="utf-8")
    original = source.read_bytes(), events.read_bytes()
    for target in (source, events, tmp_path / "other" / ".." / source.name):
        with pytest.raises(ValueError, match="conflicts"):
            pgn.export(source, target, events=events)
    assert (source.read_bytes(), events.read_bytes()) == original
    for data in ("", json.dumps(dict(row, result="1-0")), (json.dumps(row) + "\n") * 2):
        source.write_text(data, encoding="utf-8")
        with pytest.raises(ValueError):
            pgn.export(source, output)
        assert not output.exists()
