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


def test_risk_studies_are_playable_transpositions():
    from brilliantfish import practice, risk
    from brilliantfish.certified import ProofPlayer
    from experiments.risk_studies import LIMITS, cases, opening

    page = files("brilliantfish").joinpath("studio.html").read_text("utf8")
    assert 'id="risk-dial"' in page and f'max="{risk.MAX_RISK}"' in page
    assert "brilliance_risk: budget()" in page
    for key, example in cases().items():
        start = opening(key, example).position()
        assert start.turn == ("w" if key in {"bishop", "forkWhite"} else "b")
        assert 1 <= LIMITS[key] <= risk.MAX_RISK
        if key in {"queen", "forkWhite"}:
            continue  # These two are offered only with optional student weights.
        request = dict(
            moves=list(start.moves),
            human="b" if start.turn == "w" else "w",
            mode="control",
            play=True,
            brilliance_risk=LIMITS[key],
        )
        result = practice._turn(request, None, ProofPlayer("forcing"))
        detail = result["decision"]["risk"]
        assert detail["status"] == "selected" and detail["required_pp"] == LIMITS[key]
        assert (
            start.play(result["decision"]["move"]).san(example["reply"]) == detail["acceptance"]
        )
        reply = request | {"moves": [*result["moves"], example["reply"]]}
        outcome = practice._turn(reply, None, ProofPlayer("forcing"))
        assert outcome["san"][-1] == detail["follow"]


def test_offline_slider_renders_real_priced_moves_without_the_weights():
    from brilliantfish import practice
    from experiments import risk_preview as preview

    summary = json.loads(preview.SUMMARY.read_bytes())["practice"]["results"]
    stories = []
    with practice.make_server(None) as server:
        for name, sample in preview.cases().items():
            if name in ("queen", "forkWhite"):
                continue
            record = preview.record(name, sample, summary[name], server)
            first, second = record["lines"]
            price = record["risk"]
            assert first["san"][0] == price["base_san"]
            assert second["san"] == [price[k] for k in ("offer_san", "acceptance", "follow")]
            assert record["passed"] == (name != "bishop")
            for line in record["lines"]:
                assert f'[FEN "{record["fen"]}"]' in line["pgn"]
                assert len(line["frames"]) == len(line["moves"]) + 1
                assert line["pgn"].endswith(" *\n\n")
            stories.append(record)

    page = files("brilliantfish").joinpath("studio.html").read_text("utf8")
    result = preview.render(page, stories)
    embedded, _ = json.JSONDecoder().raw_decode(result.partition("const BOOK = ")[2])
    assert embedded == stories
    assert 'id="preview-dial"' in result and 'id="terms"' in result
    assert 'href="https://' not in result
    assert (preview.ROOT / "LICENSE").read_text("utf8").splitlines()[0] in result
