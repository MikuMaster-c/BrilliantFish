"""Command line for the bounded, offline CPU pilot."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter

from . import __version__
from .fetch import digest, fetch_samples
from .rules import START_FEN, Position
from .teacher import Stockfish

RAW = Path("runs/raw")
PILOT = Path("runs/pilot")
LABELS = PILOT / "labels.jsonl"
POSITIONS = PILOT / "positions.jsonl"
STUDENT = PILOT / "student"


def _position(p):
    p.add_argument("--fen", default=START_FEN, help="six-field starting FEN")
    p.add_argument("--moves", nargs="*", default=[], metavar="UCI", help="moves after that FEN")


def _teacher(p):
    p.add_argument(
        "--stockfish",
        type=Path,
        default=os.getenv("BRILLIANTFISH_STOCKFISH"),
        help="path to Stockfish 19 (default BRILLIANTFISH_STOCKFISH)",
    )
    p.add_argument("--timeout", type=float, default=30, help="seconds per UCI exchange")


def _weights(p):
    p.add_argument(
        "--model", type=Path, help="CPU .safetensors, omit for heuristic search only"
    )


def _risk(p):
    p.add_argument(
        "--brilliance-risk",
        type=int,
        default=0,
        metavar="PP",
        help="maximum estimated win loss per extra sacrifice, 0..20 percentage points (0 keeps the original policy)",
    )


def _budget(p, *, uci=False):
    _risk(p)
    p.add_argument("--depth", type=int, default=3 if uci else 2)
    p.add_argument("--nodes", type=int, default=20000 if uci else 6000)
    _weights(p)
    p.add_argument(
        "--proof-order",
        choices=("forcing", "policy", "style", "joint", "learned"),
        help="enable verified offers instead of the tie rule",
    )
    p.add_argument("--ranker", type=Path, help="JSON for --proof-order learned")


def _parse():
    root = argparse.ArgumentParser(prog="brilliantfish", description=__doc__)
    root.add_argument("--version", action="version", version=__version__)
    sub = root.add_subparsers(dest="action", required=True)

    p = sub.add_parser("doctor", help="check dependencies, optional model and engine")
    _teacher(p)
    _weights(p)
    p = sub.add_parser("fetch", help="download only the pinned CC0 pilot prefixes (4 MiB)")
    p.add_argument("--raw", type=Path, default=RAW)
    p.add_argument(
        "--extension", action="store_true", help="get the four follow-up months instead"
    )
    p = sub.add_parser("prepare", help="group and deduplicate the pilot")
    p.add_argument("--raw", type=Path, default=RAW)
    p.add_argument("--output", type=Path, default=POSITIONS)
    for name, value in (
        ("games", 4608),
        ("sacrifices", 2304),
        ("other-puzzles", 1280),
        ("seed", 3701),
    ):
        p.add_argument("--" + name, type=int, default=value)

    p = sub.add_parser("label", help="analyse local samples or resume from verified batches")
    _teacher(p)
    p.add_argument("--input", type=Path, default=POSITIONS)
    p.add_argument("--output", type=Path, default=LABELS)
    p.add_argument("--depth", type=int, default=9)
    p.add_argument("--verify", type=int, default=12)
    p.add_argument("--chunk", type=int, default=64)

    p = sub.add_parser("pack", help="prepare a streaming training cache on disk")
    p.add_argument("--input", type=Path, default=LABELS)
    p.add_argument("--output", type=Path, default=PILOT / "packed")
    p = sub.add_parser("train", help="distill on the CPU, choose the best validation epoch")
    p.add_argument("--input", type=Path, default=LABELS)
    p.add_argument("--output", type=Path, default=STUDENT)
    p.add_argument(
        "--resume", action="store_true", help="continue to the specified total epochs"
    )
    for name, value in (
        ("epochs", 8),
        ("batch-size", 64),
        ("width", 32),
        ("blocks", 3),
        ("seed", 42),
        ("threads", 2),
        ("lr", 0.002),
        ("style-weight", 0.2),
        ("value-weight", 1.0),
    ):
        p.add_argument("--" + name, type=type(value), default=value)

    p = sub.add_parser(
        "train-ranker", help="fit the proposal order using the training split only"
    )
    p.add_argument("--input", type=Path, default=LABELS)
    p.add_argument("--model", type=Path, default=STUDENT / "best.safetensors")
    p.add_argument("--output", type=Path, default=STUDENT / "ranker.json")
    p = sub.add_parser("evaluate", help="score one fixed model on one split")
    p.add_argument("--input", type=Path, default=LABELS)
    p.add_argument("--model", type=Path, default=STUDENT / "best.safetensors")
    p.add_argument("--split", choices=["train", "valid", "test"], default="test")
    p.add_argument("--threads", type=int, default=2)

    p = sub.add_parser("audit", help="explain a local sacrifice, including actual defences")
    _teacher(p)
    _position(p)
    p.add_argument("--move", required=True, help="UCI move to review, e.g. e6e8")
    p.add_argument("--depth", type=int, default=12)

    p = sub.add_parser("opportunities", help="inspect setups for next-turn offers")
    _teacher(p)
    _position(p)
    for name, value in (("depth", 10), ("roots", 3), ("replies", 3), ("continuations", 3)):
        p.add_argument("--" + name, type=int, default=value)

    p = sub.add_parser("choose", help="play one move without the teacher")
    _position(p)
    _budget(p)
    p.set_defaults(nodes=None)
    p.add_argument("--style", action="store_true")
    p.add_argument("--movetime-ms", type=int)
    p = sub.add_parser("play", help="open the local practice board in a browser")
    _risk(p)
    _weights(p)
    p.add_argument("--ranker", type=Path, help="use this JSON ranker in proof mode")
    p.add_argument("--book", type=Path, help="optional local repertoire for opening practice")
    p.add_argument("--port", type=int, default=0, help="loopback port, default automatic")
    p.add_argument("--no-browser", action="store_true", help="only print the local URL")
    p = sub.add_parser("uci", help="serve an offline GUI on standard input and output")
    _budget(p, uci=True)
    p.add_argument("--style", action=argparse.BooleanOptionalAction, default=None)

    p = sub.add_parser("match", help="pair both variants in both colors, no live services")
    _budget(p)
    p.add_argument("output", type=Path, help="new .jsonl transcript")
    p.add_argument("--openings", type=int, default=10)
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--max-plies", type=int, default=200)
    p.add_argument(
        "--opponent", default="capture", help="capture, random or a distinct external label"
    )
    p.add_argument(
        "--command",
        nargs=argparse.REMAINDER,
        help="last option, absolute path of trusted opponent followed by arguments, accepts {seed}",
    )
    p = sub.add_parser("inspect-match", help="check completed games with a separate teacher")
    _teacher(p)
    p.add_argument("path", type=Path)
    p.add_argument("--depth", type=int, default=12)
    p = sub.add_parser("pgn", help="export an arena transcript to PGN for replay")
    p.add_argument("path", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--events", type=Path)
    return root


def _replay(args):
    pos = Position(args.fen)
    for move in args.moves:
        if pos.outcome(claim=False):
            raise ValueError("move after automatic game end")
        pos = pos.play(move)
    return pos


def _engine(args):
    if not args.stockfish:
        raise ValueError("supply --stockfish or set BRILLIANTFISH_STOCKFISH")
    return Stockfish(args.stockfish, timeout=args.timeout)


def _progress(index, total):
    print(f"{index}/{total}", file=sys.stderr, flush=True)


def _doctor(args):
    versions = {}
    for name in ("fastchess", "zstandard", "numpy", "torch", "safetensors"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    checks = {
        "version": __version__,
        "python": platform.python_version(),
        "dependencies": versions,
        "opening_moves": len(Position().legal),
        "training_device": "cpu",
    }
    if args.model:
        from .matches import load_player

        model = load_player(args.model)
        prob, _, _ = model.predict(Position())
        if len(prob) != 20 or abs(sum(prob.values()) - 1) > 1e-5:
            raise ValueError("invalid model output")
        checks["weights_sha256"] = digest(args.model)
    if args.stockfish:
        with _engine(args) as sf:
            checks["teacher"] = sf.name
            checks["sample_move"] = sf.analyse(Position(), depth=4, multipv=1)[0].move
    return checks


def _dispatch(a):
    cmd = a.action
    if hasattr(a, "brilliance_risk"):
        from .risk import validate_risk

        validate_risk(a.brilliance_risk)
    if cmd == "doctor":
        return _doctor(a)
    if cmd == "fetch":
        return fetch_samples(a.raw, extension=a.extension)
    if cmd == "prepare":
        from .prepare import Budget, prepare

        return prepare(a.raw, a.output, Budget(a.games, a.sacrifices, a.other_puzzles, a.seed))
    if cmd == "label":
        from .label import annotate

        with _engine(a) as sf:
            return annotate(
                a.input,
                a.output,
                sf,
                depth=a.depth,
                verify=a.verify,
                chunk=a.chunk,
                progress=_progress,
            )
    if cmd == "pack":
        from .packed import pack

        return pack(a.input, a.output)
    if cmd == "train":
        from .learn import TrainConfig, train

        cfg = TrainConfig(**{key: vars(a)[key] for key in TrainConfig.__dataclass_fields__})
        report = train(a.input, a.output, cfg, resume=a.resume)
        return {key: value for key, value in report.items() if key != "history"}
    if cmd == "train-ranker":
        from .ranking import train as train_ranker

        return train_ranker(
            a.input, a.model, a.output, lambda n: print(n, file=sys.stderr, flush=True)
        )
    if cmd == "evaluate":
        from .learn import evaluate
        from .student import Student

        return evaluate(a.input, Student.load(a.model), split=a.split, threads=a.threads)
    if cmd == "audit":
        from .judge import explain_move

        pos = _replay(a)
        with _engine(a) as sf:
            return explain_move(sf, pos, a.move, depth=a.depth)
    if cmd == "opportunities":
        from .opportunity import analyse_opportunities

        pos = _replay(a)
        with _engine(a) as sf:
            return analyse_opportunities(
                sf,
                pos,
                depth=a.depth,
                roots=a.roots,
                replies=a.replies,
                continuations=a.continuations,
            )
    if cmd == "choose":
        from .certified import make_player
        from .matches import load_player
        from .player import choose
        from .risk import EXTRA_NODES, apply_risk

        pos = _replay(a)
        proof = make_player(a.proof_order, a.ranker, a.model)
        model = load_player(a.model)
        options = dict(
            model=model,
            depth=a.depth,
            nodes=6000 if a.nodes is None else a.nodes,
            movetime_ms=a.movetime_ms,
        )
        deadline = None if a.movetime_ms is None else perf_counter() + a.movetime_ms / 1000
        more = {}
        probes = 0
        if proof:
            trial = proof.decide(pos, **options)
            move, probes = trial.selected, trial.spent
            more.update(
                proof_probes=probes, certificate=trial.certificate, attempts=trial.attempts
            )
        else:
            move = choose(pos, **options, style=a.style)
        if a.brilliance_risk:
            remaining = (
                EXTRA_NODES if a.nodes is None else max(0, a.nodes - move.nodes - probes)
            )
            move, more["risk"] = apply_risk(
                pos,
                move,
                a.brilliance_risk,
                model=model,
                ranker=proof.ranker if proof else None,
                nodes=remaining,
                deadline=deadline,
            )
        return {
            "fen": pos.fen,
            "san": pos.san(move.move) if move.move != "0000" else None,
            **move.as_dict(),
            **more,
        }
    if cmd == "play":
        from .practice import run

        return run(
            a.model,
            a.ranker,
            book_path=a.book,
            port=a.port,
            open_browser=not a.no_browser,
            brilliance_risk=a.brilliance_risk,
        )
    if cmd == "uci":
        from .uci import serve

        if not (1 <= a.depth <= 64 and 1 <= a.nodes <= 1_000_000):
            raise ValueError("require depth 1..64 and nodes 1..1000000")
        from .certified import make_player

        proof = make_player(a.proof_order, a.ranker, a.model)
        return serve(
            model_path=a.model,
            style=bool(proof) if a.style is None else a.style,
            depth=a.depth,
            nodes=a.nodes,
            proof=proof,
            brilliance_risk=a.brilliance_risk,
        )
    if cmd == "match":
        from .matches import play_match

        if a.command == []:
            raise ValueError("--command requires an executable")
        return play_match(
            a.output,
            weights=a.model,
            depth=a.depth,
            nodes=a.nodes,
            n_openings=a.openings,
            proof_order=a.proof_order,
            ranker=a.ranker,
            brilliance_risk=a.brilliance_risk,
            seeds=tuple(a.seeds),
            opponent=a.opponent,
            command=a.command,
            max_plies=a.max_plies,
            progress=_progress,
        )
    if cmd == "inspect-match":
        from .matches import inspect_match

        with _engine(a) as sf:
            return inspect_match(a.path, sf, depth=a.depth, progress=_progress)
    if cmd == "pgn":
        from .pgn import export

        return export(a.path, a.output, events=a.events)
    raise ValueError("unknown subcommand")


def main(argv=None):
    args = _parse().parse_args(argv)
    try:
        result = _dispatch(args)
        if result is not None:
            print(json.dumps(result, indent=2, allow_nan=False))
    except ModuleNotFoundError as exc:
        print(
            f"Missing dependency {exc.name}. For CPU models install the learn extra.",
            file=sys.stderr,
        )
        return 2
    except (OSError, RuntimeError, ValueError, KeyError, FloatingPointError) as exc:
        print(f"BrilliantFish: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return 130
    return 0


def _launcher_options(args, *, uci):
    """User overrides never inherit the adjacent pilot's ranker or opening repertoire."""
    flags = {arg.split("=", 1)[0] for arg in args}
    if "--model" in flags:
        return []
    model = os.getenv("BRILLIANTFISH_MODEL")
    if model:
        return ["--model", model]
    directory = Path(sys.argv[0]).resolve().parent
    student = directory / "brilliantfish.safetensors"
    ranker = directory / "brilliantfish-ranker.json"
    book = directory / "brilliantfish-openings.json"
    if not student.is_file():
        return []
    options = ["--model", str(student)]
    if ranker.is_file() and not {"--ranker", "--proof-order"} & flags:
        try:
            manifest = json.loads(ranker.read_bytes())
            expected = manifest["training"]["model_sha256"]
        except (OSError, ValueError, TypeError, KeyError, RecursionError):
            expected = None
        if expected != digest(student):
            print("Ignoring unpaired adjacent ranker and repertoire.", file=sys.stderr)
            return options
        options += ["--ranker", str(ranker)]
        if uci:
            options += ["--proof-order", "learned"]
            if not flags & {"--style", "--no-style"}:
                options.append("--no-style")
        elif book.is_file() and "--book" not in flags:
            options += ["--book", str(book)]
    return options


def gui():
    """Expose learned proof search through the GUI's initially unchecked Style box."""
    args = sys.argv[1:]
    return main(["uci", *_launcher_options(args, uci=True), *args])


def play():
    """Double-click launcher with optional adjacent pilot files."""
    args = sys.argv[1:]
    return main(["play", *_launcher_options(args, uci=False), *args])
