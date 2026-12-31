"""Standard chess positions with validated FEN, legal moves and known history."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property
from itertools import product

import fastchess

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
_DRAW = "1/2-1/2"
_PIECES = (" PNBRQK", " pnbrqk")
_SQUARES = tuple(f"{f}{r}" for r in "12345678" for f in "abcdefgh")
_INDICES = {name: i for i, name in enumerate(_SQUARES)}
_JUMPS = tuple((r, f) for r, f in product((-2, -1, 1, 2), repeat=2) if abs(r) != abs(f))
_RAYS = tuple((r, f) for r, f in product((-1, 0, 1), repeat=2) if r or f)
_SAN = re.compile(
    r"(?:O-O(?:-O)?|(?:[a-h]x)?[a-h][1-8](?:=[NBRQ])?|[NBRQK][a-h]?[1-8]?x?[a-h][1-8])[+#]?"
)


def index(square: str) -> int:
    """Return the square's a1-based index."""
    if type(square) is not str or len(square) != 2 or square not in _INDICES:
        raise ValueError("invalid square name")
    return _INDICES[square]


def square(i: int) -> str:
    if type(i) is not int or not 0 <= i < 64:
        raise ValueError("invalid square index")
    return _SQUARES[i]


def _attackers(cells: list[str], king: str) -> list[int]:
    """Find geometric attacks before giving an input position to native code."""
    row, col = divmod(cells.index(king), 8)
    knight = "n" if king == "K" else "N"
    attackers = []
    for dr, df in _JUMPS:
        if 0 <= row + dr < 8 and 0 <= col + df < 8:
            sq = 8 * (row + dr) + col + df
            if cells[sq] == knight:
                attackers.append(sq)
    for dr, df in _RAYS:
        rank, file = row + dr, col + df
        while 0 <= rank < 8 and 0 <= file < 8:
            sq = rank * 8 + file
            piece = cells[sq]
            if piece != ".":
                kinds = "BQ" if dr and df else "RQ"
                if rank == row + dr and file == col + df:
                    kinds += "K"
                    if df and dr == (1 if king == "K" else -1):
                        kinds += "P"
                if piece in (kinds.lower() if king == "K" else kinds):
                    attackers.append(sq)
                break
            rank += dr
            file += df
    return attackers


def _validate_material(cells: list[str], white: bool) -> None:
    pieces = "".join(p for p in cells if p != "." and p.isupper() == white).upper()
    if len(pieces) > 16 or pieces.count("K") != 1:
        raise ValueError("expected one king and at most 16 pieces per side")
    # Extra pieces require missing pawns, including additional bishops on
    # the same square color.
    promoted = sum(max(0, pieces.count(p) - n) for p, n in (("Q", 1), ("R", 2), ("N", 2)))
    colors = {(i + i // 8) % 2 for i, p in enumerate(cells) if p == ("B" if white else "b")}
    if pieces.count("P") + promoted + pieces.count("B") - len(colors) > 8:
        raise ValueError("impossible pawn or promotion count")


def _validate_checks(cells: list[str], king: str) -> None:
    if _attackers(cells, king.swapcase()):
        raise ValueError("side that just moved is in check")
    checks = _attackers(cells, king)
    if len(checks) > 2:
        raise ValueError("more than two checking pieces")
    if len(checks) == 2:
        # At least one line must have opened on the last move. Two checks
        # from opposite ends of the same line are impossible.
        row, col = divmod(cells.index(king), 8)
        offsets = [(i // 8 - row, i % 8 - col) for i in checks]
        (a, b), (c, d) = offsets
        if a * d == b * c or not any(
            cells[i] in "BRQbrq" and max(abs(dr), abs(df)) > 1
            for i, (dr, df) in zip(checks, offsets)
        ):
            raise ValueError("impossible double check")


def _validate_fen(fen: str) -> None:
    if type(fen) is not str or len(fen) > 110 or not fen.isascii():
        raise ValueError("invalid FEN")
    fields = fen.split(" ")
    if len(fields) != 6:
        raise ValueError("expected six FEN fields")
    placement, turn, rights, ep, half, full = fields
    if turn not in ("w", "b") or not rights or not re.fullmatch(r"-|K?Q?k?q?", rights):
        raise ValueError("invalid turn or castling rights")
    # Leave headroom for increments in native signed counters.
    if not re.fullmatch(r"0|[1-9][0-9]{0,8}", half) or not re.fullmatch(
        r"[1-9][0-9]{0,8}", full
    ):
        raise ValueError("invalid move counters")
    ranks = placement.split("/")
    if len(ranks) != 8:
        raise ValueError("expected eight ranks")
    cells = []
    for number, row in enumerate(reversed(ranks), 1):
        if re.search(r"\d\d", row):
            raise ValueError("consecutive FEN digits")
        for char in row:
            if char in "12345678":
                cells.extend("." * int(char))
            elif char in "PNBRQKpnbrqk":
                cells.append(char)
            else:
                raise ValueError("invalid FEN piece")
        if len(cells) != number * 8:
            raise ValueError("invalid rank width")
    if any(p in "Pp" for p in cells[:8] + cells[-8:]):
        raise ValueError("pawn on promotion rank")
    _validate_material(cells, True)
    _validate_material(cells, False)
    for flag, k, r in (("K", 4, 7), ("Q", 4, 0), ("k", 60, 63), ("q", 60, 56)):
        pair = "KR" if flag.isupper() else "kr"
        if flag in rights and cells[k] + cells[r] != pair:
            raise ValueError("castling rights without king and rook")
    king = "K" if turn == "w" else "k"
    _validate_checks(cells, king)
    if ep != "-":
        target = index(ep)
        step = 8 if turn == "w" else -8
        pawn = "p" if turn == "w" else "P"
        if (
            ep[1] != ("6" if turn == "w" else "3")
            or half != "0"
            or cells[target] != "."
            or cells[target + step] != "."
            or cells[target - step] != pawn
        ):
            raise ValueError("invalid en passant target")
        cells[target - step], cells[target + step] = ".", pawn
        if _attackers(cells, king):
            raise ValueError("illegal position before double pawn push")


@dataclass(frozen=True, init=False, eq=False, repr=False)
class Position:
    """Immutable position with repetition history beginning at its input FEN.

    FEN checks cover structure, material and local legality. Composed positions
    are allowed without proof of reachability from the initial arrangement.
    """

    _board: fastchess.Board
    _prior: tuple[str, ...]
    start_fen: str
    moves: tuple[str, ...]

    def __init__(self, fen: str = START_FEN) -> None:
        _validate_fen(fen)
        self._initialize(fastchess.Board(fen), fen, (), ())

    def _initialize(
        self,
        board: fastchess.Board,
        start: str,
        moves: tuple[str, ...],
        prior: tuple[str, ...],
    ) -> None:
        object.__setattr__(self, "_board", board)
        object.__setattr__(self, "start_fen", start)
        object.__setattr__(self, "moves", moves)
        object.__setattr__(self, "_prior", prior)

    @property
    def board(self) -> fastchess.Board:
        """Native snapshot. Changes to it cannot affect this position."""
        return self._board.copy()

    @cached_property
    def fen(self) -> str:
        return self._board.fen()

    @cached_property
    def key(self) -> str:
        """Repetition identity includes only legally capturable EP targets."""
        key = self.fen.rsplit(" ", 2)[0]
        if self._board.ep_square != -1 and not self._board.has_legal_en_passant():
            return key[:-2] + "-"
        return key

    @property
    def turn(self) -> str:
        return "wb"[self._board.turn]

    @property
    def halfmove(self) -> int:
        return self._board.halfmove

    @property
    def fullmove(self) -> int:
        return self._board.fullmove

    @property
    def in_check(self) -> bool:
        return self._board.is_check()

    @cached_property
    def legal(self) -> tuple[str, ...]:
        return tuple(self._board.legal_moves_uci())

    @cached_property
    def repetitions(self) -> int:
        if len(self._prior) < 4:
            return 1
        return self._prior.count(self.key) + 1

    def piece(self, sq: str) -> str | None:
        piece = self._board.piece_at(index(sq))
        return _PIECES[piece[1]][piece[0]] if piece else None

    def _require_legal(self, move: str) -> None:
        if type(move) is not str or move not in self.legal:
            raise ValueError("illegal UCI move")

    def play(self, uci: str) -> Position:
        self._require_legal(uci)
        board = self._board.copy()
        board.push_uci(uci)
        # Repetition cannot cross an irreversible change.
        prior = (
            self._prior + (self.key,)
            if board.halfmove and board.castling == self._board.castling
            else ()
        )
        result = object.__new__(Position)
        result._initialize(board, self.start_fen, self.moves + (uci,), prior)
        return result

    def capture_square(self, move: str) -> str | None:
        self._require_legal(move)
        dst = move[2:4]
        if self._board.piece_at(_INDICES[dst]):
            return dst
        if self._board.ep_square == _INDICES[dst] and self.piece(move[:2]) in ("P", "p"):
            return move[2] + move[1]
        return None

    def san(self, uci: str) -> str:
        """Format one legal move, disambiguating only against legal alternatives."""
        capture = "x" if self.capture_square(uci) else ""
        src, dst = uci[:2], uci[2:4]
        mover = self._board.piece_at(_INDICES[src])
        piece = _PIECES[0][mover[0]]
        if piece == "K" and abs(ord(src[0]) - ord(dst[0])) == 2:
            text = "O-O" if dst[0] == "g" else "O-O-O"
        elif piece == "P":
            text = (src[0] + capture if capture else "") + dst
            if len(uci) == 5:
                text += "=" + uci[4].upper()
        else:
            others = [
                m
                for m in self.legal
                if m[2:4] == dst and m != uci and self._board.piece_at(_INDICES[m[:2]]) == mover
            ]
            qualifier = ""
            if others:
                if all(m[0] != src[0] for m in others):
                    qualifier = src[0]
                elif all(m[1] != src[1] for m in others):
                    qualifier = src[1]
                else:
                    qualifier = src
            text = piece + qualifier + capture + dst
        after = self._board.copy()
        after.push_uci(uci)
        if after.is_check():
            text += "+" if after.legal_moves_uci() else "#"
        return text

    def parse_san(self, san: str) -> str:
        """Accept canonical PGN SAN without annotations or null moves."""
        if type(san) is not str or not _SAN.fullmatch(san):
            raise ValueError("invalid SAN")
        move = self._board.copy().push_san(san)
        if self.san(move) != san:
            raise ValueError("noncanonical SAN")
        return move

    def _insufficient_material(self) -> bool:
        placement = self.fen.partition(" ")[0]
        if any(c in placement for c in "PpRrQq"):
            return False
        minors = sum(placement.count(p) for p in "NnBb")
        if minors <= 1:
            return True
        if "N" in placement or "n" in placement:
            return False
        colors = {
            (i + i // 8) % 2
            for i in range(64)
            if (p := self._board.piece_at(i)) and p[0] == fastchess.BISHOP
        }
        return len(colors) == 1

    def outcome(self, claim: bool = True) -> str | None:
        """Adjudicate now. Include threefold and 50-move claims by default."""
        if not self.legal:
            if self.in_check:
                return "0-1" if self.turn == "w" else "1-0"
            return _DRAW
        if (
            self.halfmove >= (100 if claim else 150)
            or self.repetitions >= (3 if claim else 5)
            or self._insufficient_material()
        ):
            return _DRAW
        return None

    def position_command(self) -> str:
        start = "startpos" if self.start_fen == START_FEN else "fen " + self.start_fen
        history = " moves " + " ".join(self.moves) if self.moves else ""
        return "position " + start + history
