"""Workload invariants. These guard the facts that the frozen predictions rest on."""
import csv
import json
import pathlib

import pytest
import yaml

from sim.models.bonsai import BonsaiSpec

ROOT = pathlib.Path(__file__).resolve().parents[1]
W = json.loads((ROOT / "results" / "workload.json").read_text())
MODELS = yaml.safe_load((ROOT / "data" / "models.yaml").read_text())
FILES = [(key, name.removesuffix(".gguf")) for key, m in MODELS.items() for name in m["files"]]
MAIN = "Ternary-Bonsai-2.5-27B"

# The one published figure we do not reproduce. If it starts to pass, docs/01_workload.md is stale.
KNOWN_MISSES = {"vision projector, billions"}


def all_checks():
    return W["cross_checks"] + W["kv"]["cross_checks"] + W["draft_head"]["cross_checks"]


def test_published_figures_reproduced():
    missed = {c["what"] for c in all_checks() if not c["ok"]}
    assert missed == KNOWN_MISSES
    assert W["cross_checks_total"] == len(all_checks())


def test_full_precision_count_is_exact():
    assert W["params"]["full_precision"] == 26_238_464
    assert sum(e["params"] for e in W["params"]["full_precision_by_tensor"].values()) == 26_238_464


def test_block_pattern():
    c = W["config"]
    assert c["blocks"] == 64 and c["full_blocks"] == list(range(3, 64, 4))
    assert (c["heads"], c["kv_heads"], c["head_dim"]) == (24, 4, 256)
    assert (c["linear_key_heads"], c["linear_value_heads"], c["linear_head_dim"], c["conv_kernel"]) == (16, 48, 128, 4)


@pytest.mark.parametrize("key,stem", FILES)
def test_file_bytes_add_up(key, stem):
    """Header plus every tensor's bytes is the whole file, and each tensor is as large as its type says."""
    src = json.loads((ROOT / "data" / key / f"{stem}.source.json").read_text())
    with open(ROOT / "data" / key / f"{stem}.tensors.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == src["n_tensors"]
    assert src["data_start"] + sum(int(r["span_bytes"]) for r in rows) == src["file_bytes"]
    for r in rows:
        assert r["type_bytes"], f"{r['name']}: type {r['ggml_type']} has no size rule"
        assert 0 <= int(r["span_bytes"]) - int(r["type_bytes"]) < src["alignment"], r["name"]


def test_three_packings_hold_the_same_tensors():
    specs = [BonsaiSpec.load("data/bonsai25_27b", f"{MAIN}-{p}") for p in ("PTQ1_0", "PQ2_0", "Q2_0")]
    shapes = [{t.name: (t.dims, t.kind) for t in s.tensors} for s in specs]
    assert shapes[0] == shapes[1] == shapes[2]
    assert [s.group for s in specs] == [128, 128, 64]
    floats = [{t.name: t.nbytes for t in s.tensors if t.kind == "float"} for s in specs]
    assert floats[0] == floats[1] == floats[2]


def test_rotation_metadata():
    s = BonsaiSpec.load("data/bonsai25_27b", f"{MAIN}-PTQ1_0")
    meta = json.loads((ROOT / "data" / "bonsai25_27b" / f"{MAIN}-PTQ1_0.meta.json").read_text())
    by_name = {t.name: t for t in s.tensors}
    assert len(s.rotated) == 401 and s.rotated <= set(by_name)
    assert all(by_name[n].kind == "ternary" and by_name[n].in_dim % 1024 == 0 for n in s.rotated)
    widths = meta["prism.hadamard.sign_widths"]
    assert {by_name[n].in_dim for n in s.rotated} == set(widths)
    assert len(meta["prism.hadamard.sign_values"]) == sum(widths)
    # every ternary matrix of the model is rotated, and the embedding takes the inverse transform
    ternary = {t.name for t in s.select(roles=("block", "head"), kinds=("ternary",))}
    assert ternary == s.rotated and s.inverse_rotated == {"token_embd.weight"}


def test_per_token_counts():
    pt, p = W["per_token"], W["params"]
    assert pt["weight_ops_upper_bound"] == p["ternary_blocks"] + p["ternary_head"]
    # 5 scale multiplies per 128-weight group, as the runtime's ggml_vec_dot_ptq1_0_q8_0_generic does them:
    # 4 by the activation scale of each Q8_0 block of 32, 1 by the weight scale. (This pinned 1 per group
    # until the second claim audit found the activation-block multiplies missing.)
    assert pt["scale_multiplies_group"] * 128 == pt["weight_ops_upper_bound"]
    assert pt["scale_multiplies_activation_block"] * 32 == pt["weight_ops_upper_bound"]
    assert pt["scale_multiplies"] * 128 == 5 * pt["weight_ops_upper_bound"]
    assert pt["weight_bytes"] * 128 == pt["weight_ops_upper_bound"] * 28          # PTQ1_0: 28 bytes per 128 weights
    assert sum(e["weights"] for e in pt["weight_ops_by_tensor"].values()) == pt["weight_ops_upper_bound"]
    assert pt["state"]["values"] == 48 * 48 * 128 * 128
    assert pt["hadamard"]["blocks_shared"] < pt["hadamard"]["blocks_per_weight"]


def test_draft_head_accounts_for_the_larger_file():
    d = W["draft_head"]
    assert d["bytes"] + d["header_delta_bytes"] == d["file_delta_bytes"] == 238_984_096
    assert d["bits_per_weight"] == 4.5 and d["block_type"] == "full"


def test_release_diff_is_two_retyped_tensors():
    r = W["release_diff"]
    assert r["same_tensor_names"] and r["same_shapes"]
    assert set(r["retyped"]) == {"ssm_alpha.weight", "ssm_beta.weight"}
    assert r["retyped_byte_delta"] + r["header_delta_bytes"] == r["file_delta_bytes"]


def test_ladder_grows():
    rows = W["ladder"]
    assert [r["language_params"] for r in rows] == sorted(r["language_params"] for r in rows)
    assert all(r["full_blocks"] * 4 == r["blocks"] for r in rows)


def test_results_are_in_sync_with_inputs():
    """Re-running the experiment must not change the committed result."""
    import subprocess
    import sys
    before = (ROOT / "results" / "workload.json").read_text()
    subprocess.run([sys.executable, "-m", "experiments.workload"], cwd=ROOT, check=True, capture_output=True)
    assert before == (ROOT / "results" / "workload.json").read_text()
