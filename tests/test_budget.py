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
        for sec in ("time", "geometry", "energy", "area"):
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


def test_new_lines_are_in_the_totals():
    """The wires, the embedding table and the reduced D3 lanes are lines of their points, and the totals add them."""
    want = {"D1": {"energy": {"mem_embed"}},
            "D2": {"energy": {"mem_embed", "dist_weights", "dist_act", "dist_kv_state"}, "area": {"sram_embed"}},
            "D3": {"energy": {"mem_embed", "dist_act", "dist_kv_state", "lane_leak"}, "area": {"sram_embed", "lanes"}}}
    for pid, secs in want.items():
        p = B["points"][pid]
        for sec, keys in secs.items():
            have = {x["key"]: x["value"] for x in p[sec]}
            assert keys <= set(have), (pid, sec, keys - set(have))
            tot = p["energy_total" if sec == "energy" else "area_total"]["value"]
            rest = sum(v for k, v in have.items() if k not in keys)
            assert tot == pytest.approx(rest + sum(have[k] for k in keys), rel=1e-5), (pid, sec)
            assert all(have[k] > 0 for k in keys), (pid, sec)


def test_sram_area_and_die_counts():
    """SRAM area at the shipped-product density; bit cells give a smaller lower bound; the headline die count uses the first."""
    I = B["inputs"]
    dens = I["sram_shipped"]["value"]
    assert I["sram_shipped"]["evidence"] == "cited" and dens == pytest.approx(44e9 / 46225)
    for pid in ("D2", "D3"):
        p = B["points"][pid]
        for ln in p["area"]:
            if ln["key"].startswith("sram_"):
                assert ln["lower_bound"] < ln["value"]
        emb = next(x for x in p["area"] if x["key"] == "sram_embed")
        assert emb["value"] == pytest.approx(I["w_embed_bytes"]["value"] / dens, rel=1e-5)
        c = B["checks"][pid]
        assert c["dies"] == -(-p["area_total"]["value"] // I["reticle"]["value"])
        assert c["dies_lower_bound"] <= c["dies"]
    assert I["w_embed_bytes"]["value"] == 1271398400 * 28 // 128


def test_d3_lanes_without_input_registers():
    I = B["inputs"]
    F = [f"F{i}" for i in range(8)]
    red = [I[f"lane_{d}_area"]["value"] - I[f"lane_{d}_seq_area"]["value"] for d in F]
    lanes = next(x for x in B["points"]["D3"]["time"] if x["key"] == "lanes")["value"]
    ln = next(x for x in B["points"]["D3"]["area"] if x["key"] == "lanes")
    assert ln["value"] == pytest.approx(lanes * sum(red) / 8 * 1e-6, rel=1e-5)
    assert ln["as_measured"] > ln["value"]
    c = B["checks"]["D3"]
    assert c["dies_as_measured"] > c["dies"]
    lk = next(x for x in B["points"]["D3"]["energy"] if x["key"] == "lane_leak")
    assert lk["value"] < lk["as_measured"]


def test_wires_and_what_ifs():
    I = B["inputs"]
    assert I["wire_pj_bit_mm"]["value"] == pytest.approx(1.9 / 64)
    d2 = B["points"]["D2"]
    g = {x["key"]: x["value"] for x in d2["geometry"]}
    e = {x["key"]: x["value"] for x in d2["energy"]}
    assert e["dist_weights"] == pytest.approx(I["w_streamed"]["value"] * 8 * I["wire_pj_bit_mm"]["value"] * g["weight_distance"] * 1e-9, rel=1e-5)
    central = next(w for w in B["what_ifs"] if "one place" in w["what"])
    assert central["what_if"] > 5 * central["base"]
    assert not any("8 KB" in w["what"] for w in B["what_ifs"])


def test_batching_shares_only_the_weight_read():
    for r in B["batching"]["rows"]:
        p = B["points"][r["point"]]
        w = sum(x["value"] for x in p["energy"] if x["key"] in r["shared_lines"])
        assert r["energy_total"] == pytest.approx(p["energy_total"]["value"] - w + w / r["batch"], rel=1e-4)
    assert sorted({r["batch"] for r in B["batching"]["rows"]}) == [1, 8, 32]


def test_scale_multiplies_are_five_per_group():
    I = B["inputs"]
    assert I["w_scale_block"]["value"] == 4 * I["w_scale_group"]["value"]
    assert I["w_scale"]["value"] == I["w_scale_block"]["value"] + I["w_scale_group"]["value"]
    assert I["w_scale_group"]["value"] * 128 == I["w_ops"]["value"]
    for p in B["points"].values():
        keys = {x["key"] for x in p["energy"]}
        assert {"scale_block", "scale_group"} <= keys and "scale" not in keys


def test_only_p25_depends_on_the_estimate():
    dep = {r["id"] for r in B["predictions"]["tested"] if r.get("depends_on_estimate")}
    assert dep == {"P25"}
    for r in B["predictions"]["tested"]:
        assert ("estimate_test" in r) == (r["evidence"] == "estimated")
