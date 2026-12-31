"""Independent 96-seed confirmation. See docs/research/route-confirmation.md.

Reuse the first-round arena, UCI process isolation, seed shards, judge and PGN.
Only the decision rule, traces, schedule, book schema and paths change.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from brilliantfish import arena, conversion
from brilliantfish.conversion import protect
from brilliantfish.fetch import digest
from brilliantfish.player import MATE_THRESHOLD
from brilliantfish.rules import Position

# A private module instance isolates this schedule from the original one.
# Register it on Windows spawn too, so seed workers resolve the same functions.
_spec = importlib.util.spec_from_file_location(
    "_route_confirmation_arena", Path(__file__).with_name("opening_match.py")
)
runner = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = runner
_spec.loader.exec_module(runner)
_base_code = runner._code
_base_book = runner._book
_base_describe = runner._describe
_base_configuration = runner._configuration


def _code():
    files = (Path(__file__), Path(conversion.__file__))
    return _base_code() | {f.name: digest(f) for f in files}


def _configuration(args):
    return dict(
        **_base_configuration(args),
        repeat_check_nodes=18000,
        repeat_check_depth=3,
        route_follow_plies=1,
    )


def _book(data):
    entries = data["entries"]
    if not isinstance(entries, list):
        raise ValueError("invalid book")
    initial = [e for e in entries if e["kind"] != "follow"]
    book = _base_book({"entries": initial})
    for e in entries:
        if e["kind"] != "follow":
            continue
        if not isinstance(e["history"], list) or not 2 <= len(e["history"]) <= 13:
            raise ValueError("invalid follow-up history")
        pos = Position()
        for move in e["history"]:
            if pos.outcome():
                raise ValueError("terminal follow-up history")
            pos = pos.play(move)
        target = book.get(pos.moves[:-2])
        if (
            not target
            or target["kind"] != "target"
            or pos.moves[-2] != target["move"]
            or pos.outcome()
            or pos.moves in book
            or e["move"] not in pos.legal
            or e["base"] not in pos.legal
        ):
            raise ValueError("duplicate or invalid follow-up without its target")
        book[pos.moves] = e
    return book


def _entry(book, history, target):
    entry = book.get(history)
    if not entry:
        return None
    if target is None:
        return entry if entry["kind"] != "follow" else None
    # target includes the actual sacrifice. Only one opponent reply is allowed.
    return entry if entry["kind"] == "follow" and history[:-1] == target else None


def _protected(cp, reason):
    return cp >= MATE_THRESHOLD or reason in ("proved_offer", "proof_continuation")


class ConfirmPlayer(runner.RoutePlayer):
    def reset(self):
        super().reset()
        self.target = None

    def __call__(self, pos):
        trial = self.proof.decide(pos, model=self.model, depth=2, nodes=6000, shared_limit=True)
        original = trial.selected
        rescue = protect(pos, original, model=self.model)
        choice = rescue.choice
        if (
            trial.certificate or _protected(original.cp, original.reason)
        ) and choice != original:
            raise ValueError("conversion cannot override a mating line")
        entry = _entry(self.book, pos.moves, self.target)
        move, status = runner._decision(
            entry,
            choice.move,
            bool(trial.certificate) or _protected(choice.cp, choice.reason),
            self.enabled,
        )
        kind = entry["kind"] if entry else None
        if kind == "target" and move == entry["move"]:
            self.target = (*pos.moves, move)
        self.log.append(
            dict(
                ply=len(pos.moves),
                base=choice.move,
                move=move,
                kind=kind,
                status=status,
                cp=choice.cp,
                depth=choice.depth,
                reason=choice.reason,
                nodes=choice.nodes + trial.spent,
                original=original.as_dict(),
                tried=rescue.tried,
                extra_nodes=rescue.extra_nodes,
                proof_probes=trial.spent,
                converted_pv=list(choice.pv) if choice != original else None,
            )
        )
        return move


def _check_conversion(pos, d):
    orig = d["original"]
    if (
        orig["move"] not in pos.legal
        or type(d["tried"]) is not bool
        or type(d["extra_nodes"]) is not int
        or not 0 <= d["extra_nodes"] <= 18000
        or not 0 <= d["proof_probes"] <= 3000
        or orig["nodes"] < 0
        or orig["nodes"] + d["proof_probes"] != d["nodes"]
        or not 0 <= d["nodes"] <= 6000
    ):
        raise ValueError("invalid search budget or input")
    should_try = (
        orig["depth"] >= 2
        and 0 <= orig["cp"] < MATE_THRESHOLD
        and not _protected(orig["cp"], orig["reason"])
        and pos.repetitions >= 2
        and pos.play(orig["move"]).repetitions >= 2
    )
    if d["tried"] != should_try or (not should_try and d["extra_nodes"]):
        raise ValueError("invalid repetition check")
    if orig["move"] == d["base"]:
        if d["converted_pv"] is not None or any(
            orig[k] != d[k] for k in ("cp", "depth", "reason")
        ):
            raise ValueError("altered original trace")
        return
    if (
        not should_try
        or not d["extra_nodes"]
        or d["reason"] != "conversion"
        or d["depth"] != 3
        or d["cp"] < 100
        or not d["converted_pv"]
        or d["converted_pv"][0] != d["base"]
    ):
        raise ValueError("invalid conversion decision")
    after = pos.play(d["base"])
    bad = {"1/2-1/2", "0-1" if pos.turn == "w" else "1-0"}
    if (
        after.repetitions != 1
        or after.outcome() in bad
        or any(after.play(m).outcome() in bad for m in after.legal)
    ):
        raise ValueError("unsafe repetition conversion")


def _check_games(rows, seed, book):
    if len(rows) != 4:
        raise ValueError("incomplete shard")
    for row in rows:
        if (
            row["seed"] != seed
            or row["opening"] != "start"
            or row["family"] != "start"
            or row["opening_plies"]
            or row["max_plies"] != runner.LIMIT
            or row["opponent"] != runner.OPPONENT
            or row["reason"] in ("illegal_move", "timeout", "selector_error")
        ):
            raise ValueError("invalid match or forfeit")
        target = None
        for (pos, played), d in zip(arena.decisions(row), row["trace"], strict=True):
            _check_conversion(pos, d)
            entry = _entry(book, pos.moves, target)
            move, status = runner._decision(
                entry, d["base"], _protected(d["cp"], d["reason"]), row["variant"] == "style"
            )
            kind = entry["kind"] if entry else None
            if (
                d["ply"] != len(pos.moves)
                or d["base"] not in pos.legal
                or played != move
                or d["move"] != move
                or d["status"] != status
                or d["kind"] != kind
            ):
                raise ValueError("trace mismatch")
            if kind == "target" and move == entry["move"]:
                target = (*pos.moves, move)
    if arena.summarize(rows)["paired"]["opponent_changed_first"]:
        raise ValueError("opponent changed before treatment")
    slots = {(g["variant"], g["color"]): g for g in rows}
    for c in "wb":
        a, b = slots["control", c], slots["style", c]
        for x, y in zip(a["trace"], b["trace"]):
            if x["original"] != y["original"] or x["base"] != y["base"]:
                raise ValueError("different underlying searches before treatment")
            if x["move"] != y["move"]:
                if y["status"] != "changed":
                    raise ValueError("unexpected first difference")
                break


def _describe(rows, reports):
    result = _base_describe(rows, reports)
    for variant, stats in result["actions"].items():
        games = [r for r in rows if r["variant"] == variant]
        logs = [d for r in games for d in r["trace"]]
        stats["conversion"] = dict(
            tried=sum(d["tried"] for d in logs),
            changed=sum(d["reason"] == "conversion" for d in logs),
            changed_games=sum(
                any(d["reason"] == "conversion" for d in r["trace"]) for r in games
            ),
            extra_nodes=sum(d["extra_nodes"] for d in logs),
            max_extra_nodes=max((d["extra_nodes"] for d in logs), default=0),
            base_plus_proof_nodes=sum(d["nodes"] for d in logs),
            proof_probes=sum(d["proof_probes"] for d in logs),
        )
    return result


runner.__doc__ = __doc__
runner.ROOT = Path("runs/route-confirm")
runner.SEEDS = tuple(range(12001, 12097))
runner._code = _code
runner._book = _book
runner._configuration = _configuration
runner.RoutePlayer = ConfirmPlayer
runner._check_games = _check_games
runner._describe = _describe


if __name__ == "__main__":
    runner.main()
