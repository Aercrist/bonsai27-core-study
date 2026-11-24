"""The weight counts agree with the manifests, and the facts the design rests on hold."""
import csv
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
WT = json.loads((ROOT / "results" / "weights.json").read_text())
W = json.loads((ROOT / "results" / "workload.json").read_text())


def test_every_ternary_weight_was_counted():
    p = W["params"]
    assert WT["bonsai25_27b"]["weights"] == p["ternary_blocks"] + p["ternary_embedding"] + p["ternary_head"]
    for m in ("bonsai25_27b", "bonsai2_2b"):
        assert WT[m]["groups"] * 128 == WT[m]["weights"]
        assert abs(sum(WT[m]["share"].values()) - 1) < 1e-12


def test_counts_match_the_manifest_tensor_by_tensor():
    base = ROOT / "data" / "bonsai25_27b" / "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp"
    with open(f"{base}.tensors.csv") as f:
        sizes = {r["name"]: int(r["n_elements"]) for r in csv.DictReader(f) if r["type_name"] == "PTQ1_0"}
    with open(f"{base}.weights.csv") as f:
        counted = {r["name"]: int(r["minus"]) + int(r["zero"]) + int(r["plus"]) for r in csv.DictReader(f)}
    assert counted == sizes


def test_no_group_of_the_27b_holds_more_than_42_zeros():
    z = WT["bonsai25_27b"]["zeros_per_group"]
    assert (z["mode"], z["max"]) == (42, 42) and z["share_above_mode"] == 0
    assert z["share_at_mode"] > 0.97


def test_signs_are_balanced_and_scales_are_positive():
    for m in ("bonsai25_27b", "bonsai2_2b"):
        s = WT[m]["sign_balance"]
        assert abs(s["mean"]) < 0.2 and abs(s["sd"] / s["sd_of_fair_coins"] - 1) < 0.02
        assert WT[m]["scale"]["negative_groups"] == 0
    assert WT["bonsai25_27b"]["scale"]["zero_groups"] == 0


def test_measured_predictions_are_published():
    assert set(WT["predictions"]) == {"P01", "P02", "P03"}
