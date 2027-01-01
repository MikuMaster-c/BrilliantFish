"""Synthetic practice games over short-lived loopback HTTP connections."""

import json
from contextlib import closing, contextmanager
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread
from unittest.mock import Mock

import pytest

from brilliantfish import practice
from brilliantfish.proof import prove
from brilliantfish.rules import Position

PAGE = b"<!doctype html><title>Test</title>"
START = {"moves": [], "human": "w", "mode": "proof", "play": False}
MATE_SETUP = (
    "e2e4 e7e5 f2f4 f8b4 f4f5 g8f6 g1f3 e8g8 f3h4 f6d5 "
    "h4g6 c7c6 d1h5 d8c7 f1c4 a7a6 h1f1 b7b6 f1f3 b4e7"
).split()


@contextmanager
def _running(model=None, ranker=None, page=PAGE):
    with practice.make_server(model, ranker, page=page) as server:
        assert server.server_address == ("127.0.0.1", server.server_port)
        assert server.server_port > 0
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join(timeout=5)
            assert not thread.is_alive()


@pytest.fixture
def server():
    with _running() as local:
        yield local


def _request(server, method, path, body=None, **headers):
    with closing(HTTPConnection(*server.server_address, timeout=5)) as conn:
        conn.request(method, path, body=body, headers=headers)
        with conn.getresponse() as res:
            data = res.read()
            assert "Access-Control-Allow-Origin" not in res.headers
            assert res.headers["Cache-Control"] == "no-store"
            if res.headers.get_content_type() == "application/json":
                data = json.loads(data)
            if res.status != 200:
                assert data.keys() == {"error"} and isinstance(data["error"], str)
            return res.status, data


def _post(server, value):
    return _request(
        server,
        "POST",
        "/api/turn",
        value if isinstance(value, bytes) else json.dumps(value),
        Origin="http://" + server.host,
        **{"Content-Type": "application/json; charset=UTF-8"},
    )


def _turn(server, **updates):
    status, body = _post(server, START | updates)
    assert status == 200, body
    return body


def test_local_routes(server, capsys):
    assert _request(server, "GET", "/") == (200, PAGE)
    assert _request(server, "GET", "/api/info") == (200, {"model": False, "learned": False})
    assert _request(server, "GET", "/api/info", Host="localhost")[0] == 403
    assert _request(server, "GET", "/practice.py")[0] == 404
    assert _request(server, "GET", "/api/turn?fen=other")[0] == 404
    assert _request(server, "OPTIONS", "/api/turn")[0] >= 400
    assert capsys.readouterr() == ("", "")


def test_origin_and_framing(server):
    def status(**changes):
        headers = {"Origin": "http://" + server.host, "Content-Type": "application/json"}
        headers.update(changes)
        return _request(server, "POST", "/api/turn", json.dumps(START), **headers)[0]

    assert status() == 200
    assert status(Origin="null") == 403
    assert status(Origin="https://" + server.host) == 403
    assert status(Host="127.0.0.1") == 403
    assert _request(server, "POST", "/api/turn", b"{}")[0] == 403
    assert status(**{"Content-Type": "text/plain"}) == 415
    assert status(**{"Content-Type": "application/json; charset=gbk"}) == 415
    assert status(**{"Content-Length": "-1"}) == 400
    assert status(**{"Content-Length": "50000"}) == 413
    assert status(**{"Transfer-Encoding": "chunked", "Content-Length": "2"}) == 400


def test_invalid_input(server):
    for invalid in [
        b"{",
        b"\xff",
        b'{"moves":[],"moves":[],"human":"w","mode":"proof","play":false}',
        [],
        {},
        START | {"fen": Position().fen},
        START | {"moves": "e2e4"},
        START | {"moves": [None]},
        START | {"moves": ["0000"]},
        START | {"moves": ["e2e4", "e2e3"]},
        START | {"moves": ["f2f3", "e7e5", "g2g4", "d8h4", "e1f2"]},
        START | {"moves": ["g1f3"] * (practice._MAX_PLIES + 1)},
        START | {"play": 1},
        START | {"mode": "random"},
        START | {"human": ["w"]},
    ]:
        assert _post(server, invalid)[0] == 400
    assert _turn(server)["fen"] == Position().fen


@pytest.mark.parametrize("mode,human,moves", [("control", "b", []), ("proof", "w", ["e2e4"])])
def test_one_cpu_move(server, mode, human, moves):
    pos = Position()
    for move in moves:
        pos = pos.play(move)
    preview = _turn(server, moves=moves, mode=mode, human=human)
    assert preview["fen"] == pos.fen and preview["legal"] == list(pos.legal)
    assert preview["decision"] is preview["reason"] is preview["outcome"] is None
    result = _turn(server, moves=moves, mode=mode, human=human, play=True)
    decision = result["decision"]
    assert decision.keys() == {"move", "depth", "nodes", "reason"}
    assert decision["depth"] == 2 and 0 < decision["nodes"] <= 6000
    assert result["moves"] == [*moves, decision["move"]]
    assert result["san"] == [*preview["san"], pos.san(decision["move"])]
    assert result["fen"] == pos.play(decision["move"]).fen
    assert result["turn"] == human
    assert result["pgn"].endswith(" *\n\n")
    again = _turn(server, moves=result["moves"], mode=mode, human=human, play=True)
    assert again == result | {"decision": None}


def test_claim_and_checkmate(server):
    moves = ["g1f3", "g8f6", "f3g1", "f6g8"] * 2
    draw = _turn(server, moves=moves, human="b", play=True)
    assert draw["outcome"] == "1/2-1/2" and draw["reason"] == "threefold_repetition"
    assert draw["legal"] == [] and draw["decision"] is None
    assert _post(server, START | {"moves": [*moves, "e2e4"]})[0] == 400
    mate = _turn(server, moves=["f2f3", "e7e5", "g2g4", "d8h4"], human="b", play=True)
    assert mate["check"] and mate["reason"] == "checkmate" and mate["outcome"] == "0-1"
    assert mate["legal"] == [] and mate["decision"] is None
    assert '[White "BrilliantFish"]\n[Black "Human"]\n[Result "0-1"]' in mate["pgn"]
    assert mate["pgn"].endswith("\n\n1. f3 e5 2. g4 Qh4# 0-1\n\n")


def test_promotion_and_en_passant(server):
    moves = "a2a4 h7h5 a4a5 h5h4 a5a6 h4h3 a6b7 h3g2".split()
    choices = _turn(server, moves=moves)["legal"]
    assert {m for m in choices if m.startswith("b7a8")} == {"b7a8" + x for x in "qrbn"}
    assert _turn(server, moves=[*moves, "b7a8n"])["san"][-1] == "bxa8=N"
    ep = _turn(server, moves="e2e4 a7a5 e4e5 d7d5 e5d6".split())
    assert ep["san"][-1] == "exd6"


def test_proof_plays_a_complete_strategy_across_turns(server):
    # Composed setup. The quiet final rook move is beyond the base horizon
    # when Black interposes the bishop with check.
    result = _turn(server, moves=MATE_SETUP, human="b", play=True)
    assert result["decision"]["reason"] == "proved_offer"
    assert result["san"][-1] == "Qxh7+"
    for defence, reply in [("g8h7", "f3h3"), ("e7h4", "h3h4"), ("h7g8", "h4h8")]:
        preview = _turn(server, moves=result["moves"], human="b")
        assert defence in preview["legal"] and preview["decision"] is None
        result = _turn(server, moves=[*preview["moves"], defence], human="b", play=True)
        assert result["decision"]["reason"] == "proof_continuation"
        assert result["decision"]["move"] == reply
        assert result["decision"]["nodes"] == 0
    assert result["outcome"] == "1-0" and result["san"][-1] == "Rh8#"
    assert "11. Qxh7+ Kxh7 12. Rh3+ Bh4+ 13. Rxh4+ Kg8 14. Rh8# 1-0" in " ".join(
        result["pgn"].split()
    )


def test_proof_only_with_matching_history(server):
    prefix = ["f2f4", "h7h5", "b1c3", "e7e5", "h2h3"]
    root = Position()
    for move in prefix:
        root = root.play(move)
    certificate = prove(root, "d8h4", max_moves=2).certificate
    assert certificate
    transposition = ["b1c3", "h7h5", "f2f4", "e7e5", "h2h3"]
    assert _turn(server, moves=transposition)["fen"] == root.fen
    for reset in ({"moves": transposition}, {"moves": prefix, "mode": "control"}, {}):
        server.proof.plan.remember(root, certificate)
        _turn(server, **reset)
        assert server.proof.plan.follow(root) is None


def test_model_ranker_and_resource(monkeypatch):
    resource = Mock()
    resource.return_value.joinpath.return_value.read_bytes.return_value = PAGE
    load_model = Mock()
    load_model.return_value.predict.return_value = ({}, (0.5, 0.0, 0.5), {})
    load_ranker = Mock()
    load_ranker.return_value.score.return_value = 0.0
    monkeypatch.setattr(practice, "files", resource)
    monkeypatch.setattr(practice.matches, "load_player", load_model)
    monkeypatch.setattr(practice.Ranker, "load", load_ranker)
    with _running(Path("student"), Path("ranker"), page=None) as local:
        assert _request(local, "GET", "/") == (200, PAGE)
        assert _request(local, "GET", "/api/info") == (200, {"model": True, "learned": True})
        assert local.proof.ranker is load_ranker.return_value
        result = _turn(local, moves=MATE_SETUP, human="b", play=True)
        assert result["decision"]["reason"] == "proved_offer"
        load_ranker.return_value.score.assert_called()
    load_model.assert_called_once_with(Path("student"))
    load_ranker.assert_called_once_with(Path("ranker"))
    resource.return_value.joinpath.assert_called_once_with("studio.html")


def test_model_error_is_private(server, monkeypatch):
    monkeypatch.setattr(practice, "choose", Mock(side_effect=ValueError("private path")))
    status, body = _post(server, START | {"mode": "control", "human": "b", "play": True})
    assert status == 500 and "private" not in body["error"]
    assert _turn(server)["moves"] == []


def test_invalid_configuration():
    with pytest.raises(ValueError):
        practice.make_server(None, Path("ranker"), page=PAGE)
    with pytest.raises(ValueError):
        practice.make_server(None, port=-1, page=PAGE)


def test_run_without_browser(monkeypatch, capsys):
    with practice.make_server(None, page=PAGE) as local:
        monkeypatch.setattr(practice, "make_server", Mock(return_value=local))
        monkeypatch.setattr(local, "serve_forever", Mock(side_effect=KeyboardInterrupt))
        browser = Mock()
        monkeypatch.setattr(practice.webbrowser, "open", browser)
        practice.run(None, open_browser=False)
        browser.assert_not_called()
        assert capsys.readouterr().out.strip() == "http://" + local.host + "/"
        assert local.socket.fileno() == -1


def test_playing_other_tabs_does_not_clear_a_mate_plan(server):
    def turn(tab, **options):
        return _request(
            server,
            "POST",
            "/api/turn",
            json.dumps(START | options),
            Origin="http://" + server.host,
            **{"Content-Type": "application/json", "X-Practice-Tab": tab},
        )

    assert turn("invalid")[0] == 400
    first, second = "a" * 32, "b" * 32
    code, row = turn(first, moves=MATE_SETUP, human="b", play=True)
    assert code == 200 and row["decision"]["reason"] == "proved_offer"
    assert turn(second)[0] == 200
    joined = [*row["moves"], "g8h7"]
    assert (
        turn(first, moves=joined, human="b", play=True)[1]["decision"]["reason"]
        == "proof_continuation"
    )
    assert (
        turn(second, moves=joined, human="b", play=True)[1]["decision"]["reason"]
        != "proof_continuation"
    )
    for i in range(17):
        server.player(f"{i:032x}")
    assert len(server.tabs) == 16


def test_change_risk_during_play(server):
    opening = (
        "e2e4 e7e5 b1c3 b8c6 f1c4 f7f5 d2d3 g8f6 c1g5 f8c5 g1f3 c6d4 f3d4 c5d4 c3d5 d4f2 e1f1 f2c5 b2b4"
    ).split()
    opts = dict(moves=opening, play=True, mode="control")
    zero = _turn(server, **opts)
    assert _turn(server, **opts, brilliance_risk=0) == zero
    assert "risk" not in zero["decision"]
    low = _turn(server, **opts, brilliance_risk=2)
    high = _turn(server, **opts, brilliance_risk=3)
    assert low["moves"] == zero["moves"] and low["san"][-1] == "Bd4"
    assert high["san"][-1] == "Nxd5" and "10. b4 Nxd5" in high["pgn"]
    assert low["decision"]["risk"]["status"] == "over_budget"
    assert high["decision"]["risk"]["status"] == "selected"
    for key in ("comparisons", "base_san", "offer_san", "loss_pp", "nodes"):
        assert low["decision"]["risk"][key] == high["decision"]["risk"][key]
    assert high["decision"]["nodes"] <= 30000
    assert _turn(server, **opts) == zero
    # The requesting tab can explicitly override a launch-time default.
    server.default_risk = 3
    assert _request(server, "GET", "/api/info")[1]["brilliance_risk"] == 3
    assert _turn(server, **opts) == high
    assert _turn(server, **opts, brilliance_risk=0) == zero
    for value in (-1, True, False, 21, 1.5, "3", None):
        assert _post(server, START | {"brilliance_risk": value})[0] == 400
    assert _post(server, START | {"brilliance_risk": 10, "risk": 2})[0] == 400


def test_risk_cannot_replace_a_proved_mate_or_its_followup(server):
    base = dict(human="b", play=True, brilliance_risk=20)
    result = _turn(server, moves=MATE_SETUP, **base)
    assert result["decision"]["reason"] == "proved_offer"
    assert result["decision"]["risk"]["status"] == "protected"
    next_move = _turn(server, moves=[*result["moves"], "g8h7"], **base)
    assert next_move["decision"]["reason"] == "proof_continuation"
    assert next_move["decision"]["move"] == "f3h3"
    assert next_move["decision"]["nodes"] == 0


def test_prepared_opening_requires_a_book_and_prices_the_target(server):
    prefix = "e2e4 e7e5 g1f3 b8c6 b1c3 g8f6 f1c4".split()
    options = dict(moves=prefix, human="w", play=True, mode="prepare")
    assert _post(server, options)[0] == 400
    server.book = practice.Repertoire(
        [dict(history=prefix, base="d7d6", move="f6e4", kind="target")]
    )
    normal = _turn(server, **(options | {"mode": "opening"}), brilliance_risk=1)
    assert normal["decision"]["reason"] == "book_target"
    below = _turn(server, **options, brilliance_risk=15)
    above = _turn(server, **options, brilliance_risk=16)
    assert below["san"][-1] == "d6" and below["decision"]["risk"]["required_pp"] == 16
    assert above["san"][-1] == "Nxe4" and above["decision"]["reason"] == "risk_offer"
    assert _turn(server, **options)["san"][-1] == "d6"
