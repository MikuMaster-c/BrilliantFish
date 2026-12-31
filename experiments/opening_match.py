"""Frozen 24-seed opening-book diagnostic. See docs/research/opening-plan.md.

Pass an absolute, trusted Maia-3 UCI command after --command, with --seed {seed}.
Run play first, then audit. No examiner is opened while generating games.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

from brilliantfish import arena, matches, pgn
from brilliantfish.certified import ProofPlayer
from brilliantfish.external import ExternalOpponent
from brilliantfish.fetch import digest, write_json
from brilliantfish.judge import VERSION, review, strict_screen
from brilliantfish.player import MATE_THRESHOLD
from brilliantfish.ranking import Ranker
from brilliantfish.rules import Position
from brilliantfish.teacher import Stockfish

SEEDS = tuple(range(11101, 11125))
OPPONENT = "maia3-5m-500"
STUDENT = Path("runs/pilot/student")
ROOT = Path("runs/route")
LIMIT = 200
KNOWN = Position("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R b KQkq - 5 4").key


def _hash(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _code():
    src = Path(arena.__file__).parent
    names = (
        "arena",
        "certified",
        "external",
        "judge",
        "matches",
        "player",
        "proof",
        "ranking",
        "rules",
        "student",
        "tactics",
        "teacher",
    )
    return {
        p.name: digest(p) for p in [Path(__file__), *(src / (name + ".py") for name in names)]
    }


def _book(data):
    rows = data["entries"]
    if not isinstance(rows, list):
        raise ValueError("invalid route entries")
    book = {}
    for entry in rows:
        if not isinstance(entry["history"], list) or len(entry["history"]) > 11:
            raise ValueError("invalid opening history")
        pos = Position()
        for move in entry["history"]:
            if pos.outcome():
                raise ValueError("terminal opening history")
            pos = pos.play(move)
        if (
            pos.outcome()
            or pos.moves in book
            or entry["kind"] not in ("target", "setup")
            or entry["move"] not in pos.legal
            or entry["base"] not in pos.legal
        ):
            raise ValueError("invalid or duplicate route entry")
        book[pos.moves] = entry
    return book


def _decision(entry, base, protected, enabled):
    if not entry:
        return base, None
    if protected:
        return base, "mate_protected"
    if entry["base"] != base:
        return base, "base_mismatch"
    if not enabled:
        return base, "control"
    return entry["move"], "unchanged" if entry["move"] == base else "changed"


class RoutePlayer:
    """Only the experimental arm may use a route. Both play the same search first."""

    def __init__(self, model, proof, book, enabled):
        self.model, self.proof, self.book, self.enabled = model, proof, book, enabled
        self.reset()

    def reset(self):
        self.proof.reset()
        self.used = False
        self.log = []

    def __call__(self, pos):
        trial = self.proof.decide(pos, model=self.model, depth=2, nodes=6000, shared_limit=True)
        d = trial.selected
        protected = (
            bool(trial.certificate)
            or d.cp >= MATE_THRESHOLD
            or d.reason == "proof_continuation"
        )
        entry = None if self.used else self.book.get(pos.moves)
        move, status = _decision(entry, d.move, protected, self.enabled)
        kind = entry["kind"] if entry else None
        if kind == "target" and move == entry["move"]:
            self.used = True
        self.log.append(
            dict(
                ply=len(pos.moves),
                base=d.move,
                move=move,
                kind=kind,
                status=status,
                cp=d.cp,
                depth=d.depth,
                reason=d.reason,
                nodes=d.nodes + trial.spent,
            )
        )
        return move


def _check_games(rows, seed, book):
    if len(rows) != 4:
        raise ValueError("incomplete shard")
    for row in rows:
        if (
            row["seed"] != seed
            or row["opening"] != "start"
            or row["family"] != "start"
            or row["opening_plies"]
            or row["max_plies"] != LIMIT
            or row["opponent"] != OPPONENT
            or row["reason"] in ("illegal_move", "timeout", "selector_error")
        ):
            raise ValueError("invalid match or forfeit")
        used = False
        for (pos, played), d in zip(arena.decisions(row), row["trace"], strict=True):
            entry = None if used else book.get(pos.moves)
            protected = d["cp"] >= MATE_THRESHOLD or d["reason"] in (
                "proof_continuation",
                "proved_offer",
            )
            move, status = _decision(entry, d["base"], protected, row["variant"] == "style")
            kind = entry["kind"] if entry else None
            if (
                d["ply"] != len(pos.moves)
                or d["base"] not in pos.legal
                or played != move
                or d["move"] != move
                or d["status"] != status
                or d["kind"] != kind
                or not 0 <= d["nodes"] <= 6000
            ):
                raise ValueError("trace mismatch")
            used |= bool(kind == "target" and move == entry["move"])
    paired = arena.summarize(rows)["paired"]
    if paired["opponent_changed_first"]:
        raise ValueError("opponent diverged before a change of treatment")
    slots = {(g["variant"], g["color"]): g for g in rows}
    for c in "wb":
        a, b = slots["control", c], slots["style", c]
        for left, right in zip(a["trace"], b["trace"]):
            if left["move"] != right["base"]:
                raise ValueError("different base decisions before treatment")
            if left["move"] != right["move"]:
                if right["status"] != "changed":
                    raise ValueError("unexpected first difference")
                break


def _games(seed, book, model, ranker, opponent):
    players = {
        v: RoutePlayer(model, ProofPlayer("learned", ranker), book, v == "style")
        for v in ("control", "style")
    }
    rows = []
    for row in arena.paired_games(
        players,
        openings=arena.OPENINGS[:1],
        opponents={OPPONENT: opponent},
        seeds=[seed],
        max_plies=LIMIT,
    ):
        opponent.check()
        if row["reason"] in ("illegal_move", "timeout", "selector_error"):
            raise ValueError(f"failed game: {row['reason']} {row['detail']}")
        rows.append({**row, "trace": players[row["variant"]].log})
    _check_games(rows, seed, book)
    return rows


def _save(path, key, data):
    write_json(path, {"input": key, "sha256": _hash(data), "data": data})


def _load(path, key):
    saved = json.loads(path.read_bytes())
    if saved["input"] != key or _hash(saved["data"]) != saved["sha256"]:
        raise ValueError(f"stale or corrupt shard {path.name}")
    return saved["data"]


def _inputs(args):
    return {
        "book": digest(args.book),
        "weights": digest(args.model),
        "ranker": digest(args.ranker),
        "code": _code(),
    }


@lru_cache(maxsize=1)
def _players(model, ranker):
    return matches.load_player(model), Ranker.load(ranker)


def _seed(args, config, seed):
    file = args.output / "games" / f"{seed}.json"
    key = _hash([config, seed])
    book = _book(json.loads(args.book.read_bytes()))
    if file.is_file():
        rows = _load(file, key)
        _check_games(rows, seed, book)
    else:
        model, ranker = _players(args.model, args.ranker)
        with ExternalOpponent(args.command, timeout=120) as opponent:
            rows = _games(seed, book, model, ranker, opponent)
        _save(file, key, rows)
    return rows


def _parallel(workers, fn, *args):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(fn, *args, s): s for s in SEEDS}
        try:
            for i, job in enumerate(as_completed(jobs), 1):
                job.result()
                print(f"{fn.__name__} {i}/{len(jobs)} seed={jobs[job]}", flush=True)
        except BaseException:
            for job in jobs:
                job.cancel()
            raise
        return [job.result() for job in jobs]


def _configuration(args):
    cmd = args.command
    if not cmd:
        raise ValueError("play requires --command")
    required = {
        "--seed": "{seed}",
        "--device": "cpu",
        "--elo": "500",
        "--model": "maia3-5m",
        "--temperature": "1.0",
        "--top-p": "1.0",
        "--multipv": "1",
    }
    if (
        not all(
            cmd.count(k) == 1 and cmd[cmd.index(k) + 1 : cmd.index(k) + 2] == [v]
            for k, v in required.items()
        )
        or not {"--local-files-only", "--use-uci-history", "--checkpoint-path"}.issubset(cmd)
        or cmd[-1] == "--checkpoint-path"
    ):
        raise ValueError("expected frozen offline Maia-3 5M CPU settings")
    checkpoint = Path(cmd[cmd.index("--checkpoint-path") + 1])
    return dict(
        **_inputs(args),
        seeds=list(SEEDS),
        opponent=OPPONENT,
        command_hash=_hash(cmd),
        python=platform.python_version(),
        cpu_dependencies={
            name: importlib.metadata.version(name)
            for name in ("torch", "fastchess", "safetensors", "numpy")
        },
        checkpoint=digest(checkpoint),
        executable=digest(Path(cmd[0])),
        device="cpu",
        depth=2,
        shared_nodes=6000,
        proof_order="learned",
        max_plies=LIMIT,
    )


def play(args):
    config = _configuration(args)
    _book(json.loads(args.book.read_bytes()))
    path = args.output / "config.json"
    if path.exists() and json.loads(path.read_bytes()) != config:
        raise ValueError("another experiment already exists")
    write_json(path, config)
    batches = _parallel(args.workers, _seed, args, config)
    if _configuration(args) != config:
        raise ValueError("inputs changed during play")
    rows = [g for batch in batches for g in batch]
    games = args.output / "games.jsonl"
    arena.write_jsonl(games, rows)
    write_json(
        args.output / "games.summary.json",
        {
            "config": _hash(config),
            "transcript_sha256": digest(games),
            "outcomes": arena.summarize(rows),
        },
    )


def _score_events(events, field, exclude_known=False):
    """Apply the same repetition and piece-identity rule for each verdict stream."""
    seen, latest = set(), {}
    accepted = []
    for e in events:
        if e[field] != "sound_offer" or (exclude_known and e["known"]):
            continue
        repeated = e["key"] in seen or any(e["ply"] - latest.get(i, -10) <= 4 for i in e["ids"])
        seen.add(e["key"])
        latest.update({i: e["ply"] for i in e["ids"]})
        if not repeated:
            accepted.append(e)
    return accepted


def _inspect(row, sf, caches):
    d16, d20 = caches
    result = matches._review_row(sf, row, 16, d16)
    events = result["events"]
    for e in events:
        prefix = tuple(row["moves"][: e["ply"] + 1])
        pos = Position()
        for move in prefix[:-1]:
            pos = pos.play(move)
        e["key"] = pos.key
        e["known"] = pos.key == KNOWN and e["move"] == "f6e4"
        e["san"] = pos.san(e["move"])
        e["strict"] = strict_screen(pos, d16[prefix])
        e["d20"] = None
        e["mixed_strict"] = e["strict"]
        if e["verdict"] in ("sound_offer", "defence_disagrees"):
            if prefix not in d20:
                d20[prefix] = review(sf, pos, e["move"], depth=20, explain=True)
            checked = d20[prefix]
            e["mixed_strict"] = strict_screen(pos, checked)
            e["d20"] = {**checked.as_dict(), "strict": e["mixed_strict"]}
    if _score_events(events, "verdict") != [e for e in events if e["counted"]]:
        raise ValueError("d16 event attribution disagreement")
    return result


def _audit_seed(args, metadata, seed):
    path = args.output / "reviews" / f"{seed}.json"
    key = _hash([metadata, seed])
    batch = _load(args.output / "games" / f"{seed}.json", _hash([metadata["config"], seed]))
    if path.exists():
        result = _load(path, key)
    else:
        with Stockfish(args.stockfish, timeout=180) as sf:
            if sf.name != "Stockfish 19":
                raise ValueError("this diagnostic requires Stockfish 19")
            caches = ({}, {})
            result = [_inspect(g, sf, caches) for g in batch]
        _save(path, key, result)
    if [g["id"] for g in result] != [g["id"] for g in batch]:
        raise ValueError("review order mismatch")
    return result


def _count(rows, reports, field, exclude_known=False):
    choices = {r["id"]: _score_events(r["events"], field, exclude_known) for r in reports}
    counts = {key: len(value) for key, value in choices.items()}
    scores = arena.summarize(rows, style_counts=counts)
    summary = {}
    for v, variant in scores["variants"].items():
        games = [g for g in rows if g["variant"] == v]
        hits = [(g, e) for g in games for e in choices[g["id"]]]
        summary[v] = {k: y for k, y in variant.items() if k not in ("by_color", "by_opponent")}
        summary[v].update(
            by_color={
                k: {f: r[f] for f in ("wins", "draws", "losses", "censored", "style")}
                for k, r in variant["by_color"].items()
            },
            unique_position_moves=len({(e["key"], e["move"]) for _, e in hits}),
            known_events=sum(e["known"] for _, e in hits),
            winning_events=sum(g["score"] == 1 for g, _ in hits),
            changed_target_events=sum(
                any(
                    d["ply"] == e["ply"] and d["kind"] == "target" and d["status"] == "changed"
                    for d in g["trace"]
                )
                for g, e in hits
            ),
        )
    arms = {(g["seed"], g["color"], g["variant"]): g for g in rows}
    differences = Counter()
    for s in sorted({g["seed"] for g in rows}):
        h = []
        for v in ("control", "style"):
            games = [arms[s, c, v] for c in "wb"]
            h.append(sum(g["score"] == 1 and counts[g["id"]] > 0 for g in games))
        differences[str(h[1] - h[0])] += 1
    return {
        "variants": summary,
        "paired": {k: y for k, y in scores["paired"].items() if k != "by_family"},
        "observed_win_and_offer_difference_per_seed": dict(differences),
    }


def _describe(rows, reports):
    all_events = [(g, e) for g, r in zip(rows, reports, strict=True) for e in r["events"]]
    roots = {tuple(g["moves"][: e["ply"] + 1]): e for g, e in all_events}
    summary = dict(
        games=len(rows),
        unique_games=len({tuple(g["moves"]) for g in rows}),
        decisions=sum(g["decisions"] for g in rows),
        candidates=len(all_events),
        unique_d16=len(roots),
        unique_d20=sum(e["d20"] is not None for e in roots.values()),
        d20_transitions=dict(
            Counter(
                e["verdict"] + "->" + e["d20"]["verdict"]
                for e in roots.values()
                if e["d20"] is not None
            )
        ),
        termination=dict(Counter(g["reason"] for g in rows)),
    )
    actions = {}
    for v in ("control", "style"):
        games = [g for g in rows if g["variant"] == v]
        logs = [d for g in games for d in g["trace"] if d["kind"]]
        actions[v] = dict(
            unique_games=len({tuple(g["moves"]) for g in games}),
            book_lookups=dict(Counter(d["kind"] + "." + d["status"] for d in logs)),
            changed_games=sum(any(d["status"] == "changed" for d in g["trace"]) for g in games),
            search_reasons=dict(Counter(d["reason"] for g in games for d in g["trace"])),
        )
    return dict(
        **summary,
        actions=actions,
        d16=_count(rows, reports, "verdict"),
        strict_d16=_count(rows, reports, "strict"),
        strict_d16_without_known=_count(rows, reports, "strict", True),
        strict_d16_partial_d20=_count(rows, reports, "mixed_strict"),
    )


def audit(args):
    cfg = json.loads((args.output / "config.json").read_bytes())
    games = args.output / "games.jsonl"
    meta = json.loads((args.output / "games.summary.json").read_bytes())
    if (
        meta["config"] != _hash(cfg)
        or meta["transcript_sha256"] != digest(games)
        or any(cfg[k] != x for k, x in _inputs(args).items())
    ):
        raise ValueError("match configuration or transcript changed")
    rows = list(arena.read_jsonl(games))
    book = _book(json.loads(args.book.read_bytes()))
    batches = []
    for seed in SEEDS:
        batch = _load(args.output / "games" / f"{seed}.json", _hash([cfg, seed]))
        _check_games(batch, seed, book)
        batches.extend(batch)
    if batches != rows:
        raise ValueError("seed shards and transcript disagree")
    inputs = {
        "config": cfg,
        "engine": digest(args.stockfish),
        "protocol": VERSION,
        "transcript": digest(games),
        "depth": 16,
        "recheck": 20,
    }
    checked = _parallel(args.workers, _audit_seed, args, inputs)
    if (
        digest(games) != inputs["transcript"]
        or digest(args.stockfish) != inputs["engine"]
        or any(cfg[k] != x for k, x in _inputs(args).items())
    ):
        raise ValueError("inputs changed during audit")
    reports = [r for group in checked for r in group]
    summary = _describe(rows, reports)
    event_file = args.output / "games.d16.events.json"
    write_json(event_file, reports)
    pgn.export(games, args.output / "games.d16.pgn", events=event_file)
    write_json(
        args.output / "results.json", dict(inputs=inputs, events=digest(event_file), **summary)
    )
    for v, r in summary["d16"]["variants"].items():
        print(v, "wins", r["wins"], "win and offer", r["style"]["winning_games_with_proxy"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("play", "audit", "all"))
    p.add_argument("--book", type=Path, default=ROOT / "book.json")
    p.add_argument("--output", type=Path, default=ROOT / "match")
    p.add_argument("--model", type=Path, default=STUDENT / "best.safetensors")
    p.add_argument("--ranker", type=Path, default=STUDENT / "ranker.json")
    p.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    p.add_argument("--stockfish", type=Path, default=os.getenv("BRILLIANTFISH_STOCKFISH"))
    p.add_argument("--command", nargs=argparse.REMAINDER)
    args = p.parse_args()
    if args.stage != "play" and not args.stockfish:
        p.error("supply --stockfish or BRILLIANTFISH_STOCKFISH")
    if args.stage != "audit":
        play(args)
    if args.stage != "play":
        audit(args)


if __name__ == "__main__":
    main()
