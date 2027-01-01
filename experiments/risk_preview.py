"""Build a standalone, precomputed replay of the five slider examples."""

from __future__ import annotations

import argparse
import html
import json
import re
from importlib.resources import files
from pathlib import Path

from brilliantfish import practice, risk
from brilliantfish.fetch import digest, protect_outputs, write_bytes
from brilliantfish.player import choose

from .risk_studies import LIMITS, cases, opening

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "docs/results/brilliance-risk.json"
NOTES = {
    "queen": "白象吃黑后，黑马随即吃回白后。点「下一步」看两边怎样换后。",
    "knight": "白象吃后，黑马跳到 e3 将军。白王避将后，马还可以吃掉白后。",
    "bishop": "白象把黑王引出来，白后可以接着将军。但这手没通过深算，进攻也可能亏本。",
    "forkBlack": "白马吃回黑马后，黑兵走 d5，同时攻击白象和白马。",
    "forkWhite": "黑马吃回白马后，白兵走 d4，同时攻击黑象和黑马。",
}


def variation(pos, moves, label, note):
    start = pos.fen
    san, text = [], []
    frames = [[start, pos.in_check, pos.outcome()]]
    for i, mv in enumerate(moves):
        if pos.outcome() or mv not in pos.legal:
            raise ValueError("illegal branch in practice example")
        if pos.turn == "w" or i == 0:
            text.append(pos.fen.split()[5] + ("." if pos.turn == "w" else "..."))
        san.append(pos.san(mv))
        text.append(san[-1])
        pos = pos.play(mv)
        frames.append([pos.fen, pos.in_check, pos.outcome()])
    result = pos.outcome() or "*"
    pgn = (
        '[Event "BrilliantFish risk preview"]\n[Site "?"]\n[Date "????.??.??"]\n[Round "-"]\n'
        f'[White "White"]\n[Black "Black"]\n[Result "{result}"]\n[SetUp "1"]\n[FEN "{start}"]\n\n'
        + " ".join([*text, result])
        + "\n\n"
    )
    return dict(label=label, note=note, moves=list(moves), san=san, frames=frames, pgn=pgn)


def record(name, sample, evidence, server):
    pos = opening(name, sample).position()
    base = choose(pos, model=server.model, depth=2, nodes=6000)
    panel = risk.compare_offers(pos, base, model=server.model, ranker=server.proof.ranker)
    limit = LIMITS[name]
    data = evidence["first_move"]
    selected, detail = panel.pick(pos, limit)
    if (
        not detail
        or detail["status"] != "selected"
        or any(detail[k] != v for k, v in data.items())
    ):
        raise ValueError("changed teaching example")
    for budget in range(risk.MAX_RISK + 1):
        move, report = panel.pick(pos, budget)
        if move.move != (base.move if budget < limit else selected.move) or (
            budget and report.get("comparisons") != detail["comparisons"]
        ):
            raise ValueError("the preview needs more than two distinct lines")
    reply = sample["reply"]
    request = dict(
        human="b" if pos.turn == "w" else "w",
        mode="control",
        moves=[*pos.moves, selected.move, reply],
        play=True,
        brilliance_risk=limit,
    )
    actual = practice._turn(request, server.model, server.proof)
    if actual["san"][-2:] != [detail["acceptance"], detail["follow"]]:
        raise ValueError("different acceptance or response")
    passed = all(evidence["audits"][depth]["strict"] == "sound_offer" for depth in ("16", "20"))
    side = "白" if pos.turn == "w" else "黑"
    normal = variation(
        pos,
        base.pv[:2],
        "原着与预计回应",
        f"{side}方按原策略走 {detail['base_san']}。把滑块调到 {limit} 点，看看改走 {detail['offer_san']} 会发生什么。",
    )
    offer = variation(pos, actual["moves"][-3:], "弃子与应手", NOTES[name])
    return dict(
        name=f"{sample['name']} · {side}方 {limit} 点",
        kind="预先计算 · " + side + "方",
        title=sample["name"],
        tag="弃子复核通过" if passed else "弃子复核未通过",
        passed=passed,
        fen=pos.fen,
        risk=detail,
        lines=[normal, offer],
    )


def render(page, stories):
    """Use the same board and move player, with local license and no external link."""
    start = page.index("const BOOK = ") + len("const BOOK = ")
    _, n = json.JSONDecoder().raw_decode(page[start:])
    payload = json.dumps(stories, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    page = page[:start] + payload.replace("<", "\\u003c") + page[start + n :]
    legal = "\n\n".join((ROOT / f).read_text("utf8") for f in ("LICENSE", "NOTICE"))
    dialog = (
        '<dialog id="terms"><div class="row"><h2>MITFC-1.0</h2>'
        '<button class="icon close" aria-label="关闭"></button></div>'
        '<pre style="white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px">'
        + html.escape(legal)
        + "</pre></dialog>"
    )
    action = """<button id="license" class="ghost" onclick="document.getElementById('terms').showModal()">MITFC-1.0</button>"""
    page, count = re.subn(r'<a\s+id="license".*?</a>', action, page, flags=re.S)
    if count != 1 or page.count('<div id="toast"') != 1:
        raise ValueError("unexpected practice template")
    return page.replace('<div id="toast"', dialog + '\n    <div id="toast"')


def build(student, out):
    model = student / "best.safetensors"
    ranker = student / "ranker.json"
    protect_outputs(
        out,
        model,
        ranker,
        SUMMARY,
        ROOT / "LICENSE",
        ROOT / "NOTICE",
        ROOT / "src/brilliantfish/studio.html",
    )
    if out.suffix.lower() != ".html":
        raise ValueError("use an HTML output file")
    summary = json.loads(SUMMARY.read_bytes())
    if (
        digest(model) != summary["common"]["model_sha256"]
        or digest(ranker) != summary["common"]["ranker_sha256"]
    ):
        raise ValueError("use the two paired CPU release files")
    with practice.make_server(model, ranker) as server:
        stories = [
            record(name, sample, summary["practice"]["results"][name], server)
            for name, sample in cases().items()
        ]
    template = files("brilliantfish").joinpath("studio.html").read_text("utf8")
    write_bytes(out, render(template, stories).encode())
    print(out, digest(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--student", type=Path, default=Path("runs/pilot/student"))
    p.add_argument("--out", type=Path, default=Path("runs/BrilliantFish-Risk.html"))
    args = p.parse_args()
    build(args.student, args.out)
