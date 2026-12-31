"""Run the frozen route-confirmation policy against Maia-3 5M at 1500.

Exactly 32 new paired seeds. See docs/research/stress-plan.md.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import os
import platform
from pathlib import Path

from brilliantfish.fetch import digest

_spec = importlib.util.spec_from_file_location(
    "_stress_confirmation", Path(__file__).with_name("route_confirm.py")
)
confirm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(confirm)
runner = confirm.runner
runner.SEEDS = tuple(range(13001, 13033))
runner.OPPONENT = "maia3-5m-1500"
BOOK = Path("runs/route-confirm/book.json")
OUTPUT = Path("runs/stress/match")


def _code():
    return confirm._code() | {Path(__file__).name: digest(Path(__file__))}


def _opponent(cmd):
    """Reject alternate ratings, duplicate switches and configuration overrides."""
    if not cmd or cmd[1:7] != ["-B", "-s", "-P", "-u", "-m", "maia3.uci"]:
        raise ValueError("use the isolated Python Maia-3 UCI command")
    expected = {
        "--model": "maia3-5m",
        "--local-files-only": True,
        "--device": "cpu",
        "--use-uci-history": True,
        "--seed": "{seed}",
        "--elo": "1500",
        "--temperature": "1.0",
        "--top-p": "1.0",
        "--multipv": "1",
    }
    options = {}
    it = iter(cmd[7:])
    for flag in it:
        if flag in options or (flag not in expected and flag != "--checkpoint-path"):
            raise ValueError("unexpected Maia-3 option")
        options[flag] = True if expected.get(flag) is True else next(it, None)
    checkpoint = options.pop("--checkpoint-path", None)
    if options != expected or not checkpoint:
        raise ValueError("the stress test requires the frozen 1500 configuration")
    return Path(checkpoint)


def _configuration(args):
    checkpoint = _opponent(args.command)
    return dict(
        **runner._inputs(args),
        seeds=list(runner.SEEDS),
        opponent=runner.OPPONENT,
        elo=1500,
        command_hash=runner._hash(args.command),
        python=platform.python_version(),
        cpu_dependencies={
            name: importlib.metadata.version(name)
            for name in ("torch", "fastchess", "safetensors", "numpy")
        },
        checkpoint=digest(checkpoint),
        executable=digest(Path(args.command[0])),
        device="cpu",
        depth=2,
        shared_nodes=6000,
        proof_order="learned",
        max_plies=runner.LIMIT,
        repeat_check_nodes=18000,
        repeat_check_depth=3,
        route_follow_plies=1,
    )


runner._code = _code
runner._configuration = _configuration


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("play", "audit", "all"))
    parser.add_argument("--stockfish", type=Path, default=os.getenv("BRILLIANTFISH_STOCKFISH"))
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    args.book = BOOK
    args.model = runner.STUDENT / "best.safetensors"
    args.ranker = runner.STUDENT / "ranker.json"
    if args.stage != "play" and not args.stockfish:
        parser.error("supply --stockfish or BRILLIANTFISH_STOCKFISH")
    if args.stage != "audit":
        runner.play(args)
    if args.stage != "play":
        runner.audit(args)


if __name__ == "__main__":
    main()
