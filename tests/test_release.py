"""Check the published aggregate, licensing and study navigation without private inputs."""

import hashlib
import json
import math
import re
import tomllib
from pathlib import Path

from brilliantfish import __version__, practice, risk
from experiments import risk_games, risk_report, risk_studies
from experiments.coverage_audit import fingerprint

ROOT = Path(__file__).resolve().parents[1]


def test_mitfc_release_and_upstream_attribution():
    manifest = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert manifest["version"] == __version__
    assert manifest["license"] == "LicenseRef-MITFC-1.0"
    originals = {
        "LICENSE": "e1c22c1df6866dd24691ef02cd6f1a1bfcdecee0a18a4aa30de4d38df922f479",
        "NOTICE": "2805156fa2a6507a9b5153853efd730775ee0a7ce1f98a84b1614bc9c64bfffe",
    }
    assert set(manifest["license-files"]) == set(originals)
    for name, expected in originals.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected


def test_local_handbook_links():
    for file in (
        ROOT / "README.md",
        ROOT / "docs/model-card.md",
        ROOT / "docs/research/cpu-results.md",
        ROOT / "docs/research/reproduce.md",
        ROOT / "docs/research/brilliance-risk.md",
        ROOT / "docs/research/reproduce-risk.md",
        ROOT / "docs/research/brilliance-risk-plan.md",
        ROOT / "docs/research/brilliance-recovery-plan.md",
    ):
        for url in re.findall(r"\]\(([^)]+)\)", file.read_text(encoding="utf-8")):
            if url.startswith(("https://", "#")):
                continue
            dest = (file.parent / url.split("#")[0]).resolve()
            assert dest.is_relative_to(ROOT) and dest.is_file(), (file, url)


def test_no_raw_games_or_local_identifiers_in_public_reports():
    def validate(v):
        if isinstance(v, dict):
            assert not v.keys() & {
                "fen",
                "start_fen",
                "pv",
                "pgn",
                "history",
                "username",
                "player",
                "password",
                "token",
                "command",
            }
            for value in v.values():
                validate(value)
        elif isinstance(v, list):
            for value in v:
                validate(value)
        elif isinstance(v, str):
            assert not re.search(
                r"(?:[a-z]:[\\/]|/home/|/users/|(?:[prnbqk1-8]+/){7})", v, re.I
            )

    for path in (ROOT / "docs/results").glob("*.json"):
        validate(json.loads(path.read_bytes()))


def test_public_aggregates_match_across_studies():
    r = json.loads((ROOT / "docs/results/cpu-results.json").read_bytes())
    data = r["datasets"]
    for key in ("positions", "mother_games"):
        assert sum(d[key] for d in data["splits"].values()) == data[key]
    assert data["positions"] == 15103 and data["mother_games"] == 14510
    assert sum(d["games"] for d in r["games"].values()) + 160 == r["scheduled_games"] == 768
    for stage, n, won, hits in [("route-confirm", 192, 192, 5), ("stress", 64, 51, 1)]:
        game = r["games"][stage]
        strict = game["strict_d16"]
        assert game["games"] == 2 * n
        assert strict["variants"]["style"]["wins"] == won
        assert strict["variants"]["style"]["winning_games_with_proxy"] == hits
        assert strict["variants"]["control"]["winning_games_with_proxy"] == 0
        assert (
            sum(v["decisions"] for v in r["practice_replay"][stage]["verified"].values())
            == game["decisions"]
        )
    assert r["posthoc_ablation"]["new_games"] == 9
    assert r["posthoc_ablation"]["levels"]["1500"]["setup_only"]["reconstructed"]["wins"] == 52
    assert r["opening"]["reachability"]["target"]["reachable"] == 7
    assert sum(s["changed_roots_d16"] for s in r["learning_curve"]["strata"].values()) == 133


def test_cpu_launch_does_not_need_pytest_to_supply_packaging():
    manifest = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    learn = manifest["optional-dependencies"]["learn"]
    assert {"packaging", "torch", "safetensors"} <= {item.split("==", 1)[0] for item in learn}


def test_risk_protocol_reproduces_all_pricing_checks_and_test_splits():
    folder = ROOT / "docs/results"
    r = json.loads((folder / "brilliance-risk.json").read_bytes())
    assert r["protocol"] == "brilliance-risk-0.2"
    assert r["common"]["extra"] == risk.EXTRA_NODES
    assert (
        r["selectors"]["defence"]
        == risk_report.DEFENCE
        == fingerprint(Path(risk.__file__).read_text("utf-8"))
    )
    for key in ("calibration", "auxiliary"):
        expected = r["common"][key + "_sha256"]
        assert hashlib.sha256((folder / f"win-{key}.json").read_bytes()).hexdigest() == expected
    assert r["panels"].keys() == risk_report.SCHEDULE.keys()
    for name, panel in r["panels"].items():
        assert set(panel["versions"]) == set(risk_report.SCHEDULE[name])
        for run in panel["versions"].values():
            n = run["decisions"]
            assert n == sum(run["statuses"].values()) == 3072
            assert run["price_checks"] == n * (1 + risk.MAX_RISK)
            for review in run["reviews"].values():
                assert review.keys() == {"natural", "offer"}
                for group in review.values():
                    last = 0
                    for cap in [0, 1, 3, 5, 10, 20]:
                        v = group[str(cap)]
                        assert 0 <= v["max_pp"] <= cap
                        assert 0 <= v["passed_strict"] <= v["changed"]
                        assert 0 <= v["outside_guard"] <= v["changed"]
                        assert last <= v["changed"] and (cap or not v["changed"])
                        last = v["changed"]
    for depth, target in [("16", [51, 9, 26]), ("20", [51, 7, 26])]:
        high = [
            group["20"]
            for name in ("october", "november")
            for group in r["panels"][name]["versions"]["defence"]["reviews"][depth].values()
        ]
        fields = ("changed", "passed_strict", "outside_guard")
        assert [sum(g[k] for g in high) for k in fields] == target


def test_public_pairs_and_teaching_thresholds():
    result = json.loads((ROOT / "docs/results/brilliance-risk.json").read_bytes())
    final = result["standard"]["defence"]
    assert final["replay"]["source"] == result["standard"]["recovery"]["rows"]
    assert final["replay"]["rows"] == final["rows"]
    totals = [v for group in final["results"].values() for v in group.values()]
    assert sum(r["games"] for r in totals) == final["replay"]["games"] == 768
    assert sum(r["decisions"] for r in totals) == final["replay"]["decisions"] == 23364
    assert sum(r["switches"] for r in totals) == 13
    assert sum(r["strict"] for r in totals) == 0
    demo = result["practice"]
    assert demo["config"]["cases"] == fingerprint(risk_studies.cases())
    assert demo["replay"]["games"] == 320
    for key, limit in risk_studies.LIMITS.items():
        record = demo["results"][key]
        move = record["first_move"]
        prices = [
            risk.Price(p["depth"], p["base_cp"], p["offer_cp"]) for p in move["comparisons"]
        ]
        assert [p.depth for p in prices] == [2, 3, 4]
        assert [p.as_dict() for p in prices] == move["comparisons"]
        cost = max(p.difference for p in prices)
        assert math.ceil(cost) == move["required_pp"] == limit
        assert round(cost, 4) == move["loss_pp"]
        for branch in record["examples"].values():
            assert sum(branch["below"].values()) == sum(branch["above"].values()) == 16
            assert branch["reactions"]["took"] == branch["reactions"]["played_follow"]


def test_current_board_matches_published_games_and_paired_defenses():
    r = json.loads((ROOT / "docs/results/brilliance-risk.json").read_bytes())
    checks = r["live_verification"]
    assert checks.keys() == {"confirmation", "studies", "preparation"}
    for suite, stage, n, decisions in [
        ("confirmation", r["standard"]["defence"], 768, 23364),
        ("studies", r["practice"], 320, 8372),
        ("preparation", r["prepared"]["16"], 1152, 34778),
    ]:
        v = checks[suite]
        assert v["games"] == n and v["decisions"] == decisions
        assert v["rows"] == stage["rows"]
        assert v["programs"]["brilliantfish.risk"] == risk_report.DEFENCE
        assert v["programs"]["brilliantfish.practice"] == fingerprint(
            Path(practice.__file__).read_text("utf8")
        )
        assert bool(v["setup"]) == (suite == "preparation")
    assert r["prepared_overlap"] == {
        "won_with_both": {"500": {"0": 0, "3": 0, "20": 4}, "1500": {"0": 0, "3": 0, "20": 13}},
        "distinct_strict_positions": 3,
    }
    for d, review in r["prepared"].items():
        assert review["rows"] == checks["preparation"]["rows"] and review["depth"] == int(d)
        assert review["config"]["opening_sha256"] == risk_games.BOOK
        assert review["config"]["base"] == "prepare"
        for rating, expected in [("500", [191, 191, 191]), ("1500", [141, 142, 149])]:
            results = review["results"][rating]
            assert [results[str(x)]["win"] for x in risk_games.LEVELS] == expected
            for cap, v in results.items():
                assert (
                    v["games"]
                    == sum(v.get(x, 0) for x in ("win", "draw", "loss", "unresolved"))
                    == 192
                )
                assert (
                    v["won_with_strict"] == r["prepared_overlap"]["won_with_both"][rating][cap]
                )
            assert (
                sum(review["changed_game_outcomes"][rating]["20"].values())
                == results["20"]["changed"]
            )
        assert review["changed_game_outcomes"]["1500"]["20"]["win_to_loss"] == 1
