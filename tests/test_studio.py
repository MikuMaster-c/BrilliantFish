"""Validate every diagram and the portable PGN embedded in the practice board."""

import json
from importlib.resources import files

from brilliantfish.proof import prove, verify
from brilliantfish.rules import Position


def test_study_frames_and_export():
    page = files("brilliantfish").joinpath("studio.html").read_text(encoding="utf8")
    stories, _ = json.JSONDecoder().raw_decode(page.partition("const BOOK = ")[2])
    assert len(stories) >= 8 and "const FIELD = [];" in page
    assert "__CASES__" not in page
    assert "<script src=" not in page and 'fetch("https:' not in page
    for s in stories:
        assert 1 <= len(s["lines"]) <= 2
        for line in s["lines"]:
            pos = Position(s["fen"])
            frames = [[pos.fen, pos.in_check, pos.outcome()]]
            for move, san in zip(line["moves"], line["san"], strict=True):
                assert pos.outcome() is None and pos.san(move) == san
                pos = pos.play(move)
                frames.append([pos.fen, pos.in_check, pos.outcome()])
            assert frames == line["frames"]
            result = pos.outcome() or "*"
            pgn = line["pgn"]
            assert f'[Result "{result}"]' in pgn
            assert f'[FEN "{s["fen"]}"]' in pgn
            assert pgn.rstrip().endswith(" " + result)
            body = pgn.split("\n\n", 1)[1].split()
            assert [token for token in body[:-1] if not token.endswith(".")] == line["san"]
        if s["tag"] == "将杀证明":
            root = Position(s["fen"])
            result = prove(root, s["lines"][0]["moves"][0], max_moves=4, nodes=3000)
            assert result.certificate and verify(root, result.certificate)
            for line in s["lines"]:
                assert line["frames"][-1][-1] == "0-1"
