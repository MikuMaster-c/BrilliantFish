"""Check the published aggregate, licensing and study navigation without private inputs."""

import hashlib
import json
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_mitfc_release_and_upstream_attribution():
    manifest = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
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
    ):
        for url in re.findall(r"\]\(([^)]+)\)", file.read_text(encoding="utf-8")):
            if url.startswith(("https://", "#")):
                continue
            dest = (file.parent / url.split("#")[0]).resolve()
            assert dest.is_relative_to(ROOT) and dest.is_file(), (file, url)


def test_public_aggregates_match_across_studies():
    r = json.loads((ROOT / "docs/results/cpu-results.json").read_bytes())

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

    validate(r)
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
