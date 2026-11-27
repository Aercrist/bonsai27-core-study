"""The budget table adds up, cites only keys that exist, regenerates byte for byte, and flags what is estimated."""
import json
import pathlib
import re

import pytest

from experiments import budget
from experiments.common import save_json

ROOT = pathlib.Path(__file__).resolve().parents[1]
B = json.loads((ROOT / "results" / "budget.json").read_text())
CLASSES = {"measured", "cited", "arithmetic", "estimated"}


def all_lines():
    yield from B["inputs"].values()
    for p in B["points"].values():
        for sec in ("time", "energy", "area"):
            yield from p[sec]


def source_keys() -> set:
    text = (ROOT / "docs" / "sources.md").read_text()
    return set(re.findall(r"^\| ([a-z0-9][a-z0-9-]*) \|", text, flags=re.M))


def test_totals_are_the_sum_of_their_lines():
    for pid, p in B["points"].items():
        for sec, tot in (("energy", "energy_total"), ("area", "area_total")):
            assert p[tot]["value"] == pytest.approx(sum(x["value"] for x in p[sec]), rel=1e-5), (pid, sec)


def test_every_line_has_value_unit_evidence_and_source():
    for ln in all_lines():
        assert isinstance(ln["value"], (int, float)), ln["key"]
        assert ln["unit"], ln["key"]
        assert ln["evidence"] in CLASSES, ln["key"]
        assert ln["source"], ln["key"]


def test_every_cited_key_is_in_sources():
    keys = source_keys()
    for ln in all_lines():
        for s in ln["source"]:
            if not s.startswith(("results/", "data/")):
                assert s in keys, f"{ln['key']}: source key {s!r} has no row in docs/sources.md"
        if ln["evidence"] == "cited":
            assert all(s in keys for s in ln["source"]), ln["key"]
    for w in B["what_ifs"]:
        assert w["source"] in keys, w["what"]
    assert all(s in keys for s in B["checks"]["reticle_source"])


def test_result_paths_exist():
    for ln in all_lines():
        for s in ln["source"]:
            if s.startswith("results/"):
                assert (ROOT / s.split(":")[0]).exists(), s


def test_estimated_lines_are_flagged():
    """Every line that uses the N = 1024 Hadamard unit is `estimated`, and so is any total that contains one."""
    for k in ("fwht1024_energy", "fwht1024_area_per_pair", "fwht1024_period"):
        assert B["inputs"][k]["evidence"] == "estimated"
    for pid, p in B["points"].items():
        for sec in ("time", "energy", "area"):
            for ln in p[sec]:
                uses = any("fwht_n64" in s or "fwht_n256" in s for s in ln["source"])
                if uses or ln["key"] in ("hadamard", "n_had"):
                    assert ln["evidence"] == "estimated", (pid, ln["key"])
        assert p["energy_total"]["evidence"] == "estimated" and p["area_total"]["evidence"] == "estimated"
        est = sum(x["value"] for x in p["energy"] if x["evidence"] == "estimated")
        assert p["estimated_share"]["energy"] == pytest.approx(est / p["energy_total"]["value"], rel=1e-4)


def test_regenerated_file_matches_the_committed_one(tmp_path):
    out = tmp_path / "budget.json"
    save_json(budget.build(), out)
    assert out.read_text() == (ROOT / "results" / "budget.json").read_text()


def test_exclusions_and_predictions():
    listed = " ".join(x["what"] for x in B["not_included"])
    for w in ("DeltaNet block in fixed point", "numerics", "vision tower", "prefill", "interconnect between dies",
              "control", "clock tree", "I/O", "test"):
        assert w in listed, w
    pr = B["predictions"]
    ids = [r["id"] for r in pr["tested"]] + [r["id"] for r in pr["not_tested"]]
    assert sorted(ids) == [f"P{i:02d}" for i in range(1, 44)]
    for r in pr["tested"]:
        assert r["verdict"] == ("inside" if r["low"] <= r["obtained"] <= r["high"] else ("above" if r["obtained"] > r["high"] else "below"))


def test_no_forbidden_framing():
    """No dollars, no cost per token, no break-even, no 'N times a GPU' headline."""
    text = (ROOT / "docs" / "02_budget.md").read_text().lower()
    for w in ("$", "dollar", "cost per token", "break-even", "times a gpu", "monte carlo"):
        assert w not in text, w
