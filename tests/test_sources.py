"""Synthetic Lichess-shaped records. No archive or engine is needed."""

import hashlib
import struct
from pathlib import Path

import pytest
import zstandard

from brilliantfish.rules import START_FEN
from brilliantfish.sources import SourceStats, iter_game_decisions, iter_games, iter_puzzles

_COLUMNS = (
    "PuzzleId,FEN,Moves,Rating,RatingDeviation,Popularity,NbPlays,Themes,GameUrl,OpeningTags"
)
_ROW = (
    f"abc01,{START_FEN},d2d4 d7d5 g1f3 g8f6,1000,80,90,25,"
    "fork sacrifice,https://lichess.org/game/Abcd1234/black#12,"
)
_MOVES = (
    "1. d4?! { [%clk 0:03:00] } 1... d5 2. Nf3 Nf6 3. e3 e6\n"
    "4. Bd3 Bd6 5. O-O { [%eval 0.05] } 5... O-O 6. c4 c5 1/2-1/2"
)
_UCI = "d2d4 d7d5 g1f3 g8f6 e2e3 e7e6 f1d3 f8d6 e1g1 e8g8 c2c4 c7c5".split()


def _game(moves: str = _MOVES, extra: str = "", game_id: str = "Abcd1234") -> str:
    return (
        '[Event "Rated Blitz game"]\n'
        f'[Site "https://lichess.org/{game_id}"]\n'
        '[White "FirstPlayer"]\n[Black "SecondPlayer"]\n'
        '[Result "1/2-1/2"]\n'
        f"{extra}\n\n{moves}\n\n"
    )


def _prefix(payload: bytes) -> bytes:
    # A flushed block without an end-of-frame marker simulates a byte range.
    writer = zstandard.ZstdCompressor().compressobj()
    return writer.compress(payload) + writer.flush(zstandard.COMPRESSOBJ_FLUSH_BLOCK)


def test_puzzle_solver_plies_and_shared_anonymous_group(tmp_path: Path) -> None:
    puzzles = tmp_path / "puzzles.csv"
    puzzles.write_text(f"\ufeff{_COLUMNS},DailyDate\n{_ROW},", encoding="utf-8")
    first, second = iter_puzzles(puzzles)
    assert first.source == "puzzle"
    assert first.tags == second.tags == ("fork", "sacrifice")
    assert first.position.moves == ("d2d4",)
    assert first.move == "d7d5"
    assert second.position.moves == ("d2d4", "d7d5", "g1f3")
    assert second.move == "g8f6"

    games = tmp_path / "games.pgn"
    games.write_text(_game().rstrip(), encoding="utf-8")
    (game,) = iter_games(games)
    assert game.source == "game" and game.tags == ()
    group = hashlib.sha256(b"Abcd1234").hexdigest()[:24]
    assert first.group == second.group == game.group == group
    assert "Player" not in repr(game) and "Abcd1234" not in repr(game)
    ply = len(game.position.moves)
    assert 8 <= ply < 12
    assert list(game.position.moves) == _UCI[:ply]
    assert game.move == _UCI[ply]


def test_puzzle_keeps_fen_history_and_en_passant(tmp_path: Path) -> None:
    fen = "4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 24"
    path = tmp_path / "puzzles.csv"
    row = _ROW.replace(START_FEN, fen).replace("d2d4 d7d5 g1f3 g8f6", "e2e4 d4e3")
    row = row.replace("https://lichess.org/game/", "lichess.org/")
    path.write_text(_COLUMNS + "\n" + row, encoding="utf-8")
    (sample,) = iter_puzzles(path)
    assert sample.position.start_fen == fen
    assert sample.position.moves == ("e2e4",)
    assert sample.position.capture_square(sample.move) == "e4"


def test_puzzle_rejects_entire_bad_line_and_counts_rows(tmp_path: Path) -> None:
    path = tmp_path / "puzzles.csv"
    rows = [
        _COLUMNS,
        _ROW.replace("g8f6", "g8g1"),
        _ROW.replace(START_FEN, "bad"),
        _ROW.replace(" g8f6", ""),
        _ROW.replace("lichess.org", "lichess.org.example"),
        '"broken',
        _ROW.replace("game/", ""),
        _ROW,
    ]
    path.write_text("\n".join(rows), encoding="utf-8")
    stats = SourceStats()
    assert len(list(iter_puzzles(path, limit=6, stats=stats))) == 2
    assert stats.as_dict() == {
        "records": 6,
        "accepted": 1,
        "skipped": 5,
        "samples": 2,
        "reasons": {
            "illegal_position_or_move": 2,
            "incomplete_line": 1,
            "game_url": 1,
            "csv": 1,
        },
    }
    assert not list(iter_puzzles(path, limit=0))
    with pytest.raises(ValueError):
        list(iter_puzzles(path, limit=-1))
    path.write_text("PuzzleId,Moves,FEN\n", encoding="utf-8")
    with pytest.raises(ValueError, match="columns"):
        list(iter_puzzles(path))


def test_multiframe_pzstd_and_partial_csv(tmp_path: Path) -> None:
    data = f"{_COLUMNS}\r\n{_ROW}\r\n".encode()
    path = tmp_path / "puzzles.zst"
    archive = b""
    for chunk in (data[:5], data[5:-20], data[-20:]):
        frame = zstandard.ZstdCompressor().compress(chunk)
        archive += struct.pack("<III", 0x184D2A50, 4, len(frame)) + frame
    path.write_bytes(archive)
    assert len(list(iter_puzzles(path))) == 2
    partial = tmp_path / "puzzles.part.zst"
    path.write_bytes(archive + _prefix(_ROW.encode() + b"\xe4"))
    with pytest.raises(ValueError, match="incomplete Zstandard"):
        list(iter_puzzles(path))
    partial.write_bytes(path.read_bytes())
    stats = SourceStats()
    assert len(list(iter_puzzles(partial, stats=stats))) == 2
    assert stats.records == 1
    partial.write_bytes(_prefix(data[:8]))
    assert not list(iter_puzzles(partial))


def test_truncated_game_ignored_and_limits_count_skips(tmp_path: Path) -> None:
    path = tmp_path / "standard.part.zst"
    payload = _game(extra='[WhiteTitle "BOT"]') + _game() + _game().split("6. c4")[0]
    path.write_bytes(_prefix(payload.encode()))
    assert not list(iter_games(path, limit=1))
    stats = SourceStats()
    assert len(list(iter_games(path, stats=stats))) == 1
    assert stats.records == 2 and stats.reasons == {"bot": 1}


def test_game_decisions_are_ordered_and_limit_counts_games(tmp_path: Path) -> None:
    path = tmp_path / "standard.part.zst"
    skipped = _game(extra='[WhiteTitle "BOT"]') + _game(_MOVES.replace("c5", ""))
    games = _game() + _game(game_id="abcd1234") + _game(game_id="XyZT6789")
    path.write_bytes(_prefix((skipped + games + _game().split("6. c4")[0]).encode()))
    stats = SourceStats()
    samples = list(iter_game_decisions(path, limit=4, stats=stats))
    assert stats.records == 4 and stats.accepted == 2 and stats.samples == 8
    assert stats.reasons == {"bot": 1, "short_game": 1}
    assert samples[0].group != samples[4].group
    for i, sample in enumerate(samples):
        ply = 8 + i % 4
        assert sample.group == samples[i // 4 * 4].group
        assert sample.source == "game" and sample.tags == ()
        assert sample.position.moves == tuple(_UCI[:ply])
        assert sample.move == _UCI[ply]
    assert len(list(iter_game_decisions(path))) == 12
    # Lock the per-game RNG sequence from the original single-sample iterator.
    assert [len(s.position.moves) for s in iter_games(path, seed=3701)] == [10, 9, 9]
    assert [len(s.position.moves) for s in iter_games(path)] == [11, 9, 11]


def test_reject_unsupported_and_inconsistent_games(tmp_path: Path) -> None:
    path = tmp_path / "games.pgn"
    records = [
        _game(extra='[BlackTitle "BOT"]'),
        _game(extra='[Variant "Chess960"]'),
        _game(extra='[SetUp "1"]'),
        _game(extra=f'[FEN "{START_FEN}"]'),
        _game(extra='[Termination "Abandoned"]'),
        _game(extra='[Result "1-0"]'),
        _game(_MOVES.replace("1/2-1/2", "1-0")),
        _game(_MOVES.replace("5...", "6...")),
        _game(_MOVES.replace("c5", "Qh5")),
        _game(_MOVES.replace("d5", "(1... a6) d5")),
        _game(_MOVES.replace("c5", "")),
        _game(game_id="abcd1234"),
    ]
    path.write_text("".join(records), encoding="utf-8")
    stats = SourceStats()
    (sample,) = iter_games(path, stats=stats)
    assert sample.group == hashlib.sha256(b"abcd1234").hexdigest()[:24]
    assert stats.records == len(records)
    assert stats.skipped == len(records) - 1
    assert stats.reasons["short_game"] == 1
    assert stats.reasons["custom_start"] == 2
    assert "Player" not in repr(stats)


def test_seed_is_stable_across_order_and_skips_forced_moves(tmp_path: Path) -> None:
    path = tmp_path / "games.pgn"
    forced = _game("1. f3 e5 2. a3 a6 3. b3 b6 4. c3 Qh4+ 5. g3 Qe7 6. d3 d6 1/2-1/2")
    path.write_text(forced, encoding="utf-8")
    plies = [len(next(iter_games(path, seed=i)).position.moves) for i in range(32)]
    # At ply index 8, g3 is White's only legal move.
    assert set(plies) == {9, 10, 11}
    assert [len(s.position.moves) for s in iter_game_decisions(path)] == [9, 10, 11]
    path.write_text(_game(game_id="XyZT6789") + forced, encoding="utf-8")
    earlier, later = iter_games(path, seed=0)
    assert earlier.group != later.group
    assert len(later.position.moves) == plies[0]


def test_validate_beyond_sampling_window(tmp_path: Path) -> None:
    path = tmp_path / "games.pgn"
    pairs = []
    for file in "abcdegh":
        for rank in (3, 4):
            pairs.extend(["Nf3 Nf6", "Ng1 Ng8"] * 2)
            pairs.append(f"{file}{rank} {file}{9 - rank}")
    moves = " ".join(f"{n}. {pair}" for n, pair in enumerate(pairs, 1))
    valid = _game(moves + " 1/2-1/2")
    invalid = _game(moves + " 71. e2 1/2-1/2")
    path.write_text(valid + invalid, encoding="utf-8")
    stats = SourceStats()
    (sample,) = iter_games(path, stats=stats)
    assert 8 <= len(sample.position.moves) < 120 and sample.position.outcome() is None
    assert stats.reasons == {"illegal_position_or_move": 1}
    # Every tenth ply ending in 8 is a claimable threefold repetition. The
    # invalid game must contribute no samples, even before its final bad move.
    stats = SourceStats()
    plies = [len(s.position.moves) for s in iter_game_decisions(path, stats=stats)]
    assert plies == [ply for ply in range(8, 120) if ply % 10 != 8]
    assert stats.accepted == 1 and stats.reasons == {"illegal_position_or_move": 1}


def test_reject_post_terminal_moves_and_incorrect_terminal_result(tmp_path: Path) -> None:
    # Eight full moves repeat the start position for the fifth time.
    shuffles = " ".join(f"{i}. Nf3 Nf6 {i + 1}. Ng1 Ng8" for i in (1, 3, 5, 7))
    path = tmp_path / "games.pgn.zst"
    extra_move = _game(shuffles + " 9. e4 1/2-1/2")
    wrong_result = _game(shuffles + " 1/2-1/2").replace("1/2-1/2", "1-0")
    path.write_bytes(zstandard.ZstdCompressor().compress((extra_move + wrong_result).encode()))
    stats = SourceStats()
    assert not list(iter_games(path, stats=stats))
    assert stats.reasons == {"past_terminal": 1, "result": 1}
