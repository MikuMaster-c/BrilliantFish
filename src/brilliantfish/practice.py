"""Loopback-only practice games, replayed from the standard start on every turn."""

from __future__ import annotations

import json
import re
import webbrowser
from collections import OrderedDict
from contextlib import suppress
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.resources import files
from pathlib import Path
from socket import SHUT_WR
from socketserver import TCPServer

from . import matches
from .certified import ProofPlayer
from .conversion import protect
from .player import Predictor, choose
from .ranking import Ranker
from .repertoire import Repertoire
from .risk import apply_risk, validate_risk
from .rules import Position

_LOOPBACK = "127.0.0.1"
_MAX_BYTES = 32_768
_MAX_PLIES = 2048


class _BadTurn(ValueError):
    """A validation error safe to show to the player."""


def _pgn(san: list[str], human: str, result: str) -> str:
    white, black = ("Human", "BrilliantFish") if human == "w" else ("BrilliantFish", "Human")
    headers = (
        '[Event "BrilliantFish practice"]\n[Site "?"]\n[Date "????.??.??"]\n[Round "-"]\n'
        f'[White "{white}"]\n[Black "{black}"]\n[Result "{result}"]'
    )
    pairs = [f"{i // 2 + 1}. {' '.join(san[i : i + 2])}" for i in range(0, len(san), 2)]
    lines = [""]
    for token in [*pairs, result]:
        if len(lines[-1]) + 1 + len(token) > 79:
            lines.append("")
        lines[-1] = f"{lines[-1]} {token}".lstrip()
    return headers + "\n\n" + "\n".join(lines) + "\n\n"


def _reason(pos: Position) -> str:
    if not pos.legal:
        return "checkmate" if pos.in_check else "stalemate"
    if pos.halfmove >= 100:
        return "fifty_move_rule"
    if pos.repetitions >= 3:
        return "threefold_repetition"
    return "insufficient_material"


def _turn(
    data: object,
    model: Predictor | None,
    proof: ProofPlayer,
    book: Repertoire | None = None,
    *,
    default_risk: int = 0,
) -> dict:
    if not isinstance(data, dict) or data.keys() - {"brilliance_risk"} != {
        "moves",
        "human",
        "mode",
        "play",
    }:
        raise _BadTurn("Expected moves, human, mode, play and optional brilliance_risk.")
    try:
        risk_limit = validate_risk(data.get("brilliance_risk", default_risk))
    except ValueError as exc:
        raise _BadTurn(str(exc)) from exc
    moves, human, mode, play = data["moves"], data["human"], data["mode"], data["play"]
    repertoire = mode in ("opening", "prepare")
    if repertoire and book is None:
        raise _BadTurn("An opening repertoire is required.")
    if (
        human not in ("w", "b")
        or (mode not in ("control", "proof") and not repertoire)
        or type(play) is not bool
    ):
        raise _BadTurn("Invalid side, mode or play flag.")
    if not isinstance(moves, list) or len(moves) > _MAX_PLIES:
        raise _BadTurn("Invalid move list or game too long.")

    pos = previous = Position()
    san = []
    for i, move in enumerate(moves, 1):
        if pos.outcome() or type(move) is not str or move not in pos.legal:
            raise _BadTurn(f"Illegal move at ply {i}.")
        san.append(pos.san(move))
        previous, pos = pos, pos.play(move)

    # A board preview can occur between the CPU move and the human's reply.
    # Check the last CPU position in that case, with the entire history.
    if mode == "control" or not moves or pos.outcome():
        proof.reset()
    else:
        expected = proof.plan.follow(previous if pos.turn == human else pos)
        if expected is None or (pos.turn == human and expected.move != moves[-1]):
            proof.reset()

    decision = None
    if play and pos.turn != human and not pos.outcome():
        if len(moves) == _MAX_PLIES:
            raise _BadTurn("Game too long.")
        probes = 0
        entry = None
        if mode == "proof" or repertoire:
            trial = proof.decide(pos, model=model, depth=2, nodes=6000, shared_limit=True)
            choice, probes = trial.selected, trial.spent
            # Both variants in the paired confirmation share the repetition check.
            rescue = protect(pos, choice, model=model)
            choice = rescue.choice
            probes += rescue.extra_nodes
            if repertoire and book and not trial.certificate:
                entry = book.lookup(pos, choice)
                # The optional preparation supplies only the opening moves. Price
                # the sacrifice and search any response just like an unbooked turn.
                if mode == "prepare" and entry and entry.kind != "setup":
                    entry = None
        else:
            choice = choose(pos, model=model, style=False, depth=2, nodes=6000)
        detail = None
        if entry is None and risk_limit:
            choice, detail = apply_risk(
                pos, choice, risk_limit, model=model, ranker=proof.ranker
            )
        played = entry.move if entry else choice.move
        san.append(pos.san(played))
        pos = pos.play(played)
        decision = dict(
            move=played,
            reason="book_" + entry.kind if entry else choice.reason,
            depth=0 if entry else choice.depth,
            nodes=choice.nodes + probes,
        )
        if detail:
            decision["risk"] = detail

    result = pos.outcome()
    if result:
        proof.reset()
    return dict(
        moves=list(pos.moves),
        san=san,
        fen=pos.fen,
        turn=pos.turn,
        legal=[] if result else list(pos.legal),
        check=pos.in_check,
        outcome=result,
        reason=_reason(pos) if result else None,
        decision=decision,
        pgn=_pgn(san, human, result or "*"),
    )


def _unique(fields: list[tuple[str, object]]) -> dict:
    values = dict(fields)
    if len(values) != len(fields):
        raise ValueError("duplicate field")
    return values


class _Server(HTTPServer):
    # Serial requests share the CPU model but keep a separate plan per browser tab.
    model: Predictor | None
    proof: ProofPlayer
    book: Repertoire | None
    default_risk: int
    page: bytes
    tabs: OrderedDict[str, ProofPlayer]

    def player(self, tab: str | None) -> ProofPlayer:
        if tab is None:
            return self.proof
        if not re.fullmatch("[0-9a-f]{32}", tab):
            raise _BadTurn("Invalid practice tab.")
        if tab not in self.tabs:
            if len(self.tabs) >= 16:
                self.tabs.popitem(last=False)
            self.tabs[tab] = ProofPlayer(self.proof.method, self.proof.ranker)
        self.tabs.move_to_end(tab)
        return self.tabs[tab]

    def server_bind(self) -> None:
        # Use the numeric loopback address directly, without a reverse DNS lookup.
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address

    @property
    def host(self) -> str:
        return _LOOPBACK if self.server_port == 80 else f"{_LOOPBACK}:{self.server_port}"


class _Handler(BaseHTTPRequestHandler):
    server: _Server
    timeout = 3

    def log_message(self, format: str, *args) -> None:
        pass

    def handle(self) -> None:
        with suppress(ConnectionError):
            super().handle()

    def _send(self, status: int, body: bytes, media: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", media + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "same-origin")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'; "
            "script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; "
            "img-src 'self' data: blob:; font-src 'self' data:",
        )
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)
        if status >= 400 and self.command == "POST":
            # If a header was rejected, a body can still be arriving. Windows
            # may reset the connection before the client gets the JSON error.
            with suppress(OSError):
                self.connection.shutdown(SHUT_WR)
                self.connection.settimeout(0.05)
                self.rfile.read1(_MAX_BYTES)

    def _json(self, data: dict, status: int = 200) -> None:
        self._send(status, json.dumps(data).encode(), "application/json")

    def send_error(self, code: int, message=None, explain=None) -> None:
        # Avoid HTML errors, including for methods rejected by the stdlib.
        self._json({"error": HTTPStatus(code).phrase}, code)

    def do_GET(self) -> None:
        if self.headers.get_all("Host") != [self.server.host]:
            self.send_error(403)
        elif self.path == "/":
            self._send(200, self.server.page, "text/html")
        elif self.path == "/api/info":
            self._json(
                dict(
                    model=self.server.model is not None,
                    learned=self.server.proof.method == "learned",
                    **({"opening": True} if self.server.book else {}),
                    **(
                        {"brilliance_risk": self.server.default_risk}
                        if self.server.default_risk
                        else {}
                    ),
                )
            )
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        h = self.headers
        if h.get_all("Host") != [self.server.host] or h.get_all("Origin") != [
            "http://" + self.server.host
        ]:
            self.send_error(403)
            return
        if self.path != "/api/turn":
            self.send_error(404)
            return
        if (
            len(h.get_all("Content-Type", [])) != 1
            or h.get_content_type() != "application/json"
            or h.get_content_charset("utf-8") != "utf-8"
            or "Content-Encoding" in h
        ):
            self.send_error(415)
            return
        lengths = h.get_all("Content-Length", [])
        if not lengths:
            self.send_error(411)
            return
        if (
            "Transfer-Encoding" in h
            or len(lengths) != 1
            or not lengths[0].isascii()
            or not lengths[0].isdecimal()
        ):
            self.send_error(400)
            return
        if len(lengths[0]) > 8 or int(lengths[0]) > _MAX_BYTES:
            self.send_error(413)
            return
        size = int(lengths[0])
        try:
            raw = self.rfile.read(size)
            if len(raw) != size:
                raise ValueError("incomplete request")
            data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
        except TimeoutError:
            self.send_error(408)
            return
        except (ValueError, RecursionError):
            self.send_error(400)
            return
        proof = None
        try:
            if len(h.get_all("X-Practice-Tab", [])) > 1:
                raise _BadTurn("Duplicate practice tab.")
            proof = self.server.player(h.get("X-Practice-Tab"))
            result = _turn(
                data,
                self.server.model,
                proof,
                self.server.book,
                default_risk=self.server.default_risk,
            )
        except _BadTurn as exc:
            self._json({"error": str(exc)}, 400)
        except Exception:
            if proof:
                proof.reset()
            self.send_error(500)
        else:
            self._json(result)


def make_server(
    model_path: Path | None,
    ranker_path: Path | None = None,
    *,
    book_path: Path | None = None,
    port: int = 0,
    page: bytes | None = None,
    brilliance_risk: int = 0,
) -> HTTPServer:
    """Load optional CPU weights once, then bind a local practice server."""
    validate_risk(brilliance_risk)
    if type(port) is not int or not 0 <= port <= 65535:
        raise ValueError("invalid port")
    if ranker_path is not None and model_path is None:
        raise ValueError("a ranker requires a student model")
    if book_path is not None and (ranker_path is None or model_path is None):
        raise ValueError("a repertoire requires the student and the ranker")
    book = Repertoire.load(book_path, model_path, ranker_path) if book_path else None
    if page is None:
        page = files("brilliantfish").joinpath("studio.html").read_bytes()
    if not isinstance(page, bytes):
        raise ValueError("expected page bytes")
    model = matches.load_player(model_path)
    proof = (
        ProofPlayer("learned", Ranker.load(ranker_path))
        if ranker_path is not None
        else ProofPlayer("forcing")
    )
    server = _Server((_LOOPBACK, port), _Handler)
    server.model, server.proof, server.page = model, proof, page
    server.tabs = OrderedDict()
    server.book = book
    server.default_risk = brilliance_risk
    return server


def run(
    model_path: Path | None,
    ranker_path: Path | None = None,
    *,
    book_path: Path | None = None,
    port: int = 0,
    open_browser: bool = True,
    brilliance_risk: int = 0,
) -> None:
    """Run until Ctrl+C. No game files or access logs are written."""
    with make_server(
        model_path, ranker_path, book_path=book_path, port=port, brilliance_risk=brilliance_risk
    ) as server:
        url = f"http://{_LOOPBACK}:{server.server_port}/"
        print(url, flush=True)
        if open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
