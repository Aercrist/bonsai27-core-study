"""Workload of Ternary Bonsai 2.5 27B, derived from the GGUF headers.

Inputs (all committed):
  data/models.yaml                    the pinned files
  data/<model>/*.tensors.csv, *.meta.json, *.source.json   headers read by tools/fetch_gguf_manifest.py
  data/published.yaml                 figures that PrismML published (cross-checks only)

Output: results/workload.json. Docs are rendered from that file; no number is typed by hand.

Labels used in the output:
  "derived"   exact arithmetic on the file headers
  "published" quoted from a public source
  "napkin"    a first-order estimate that the simulator must later reproduce or correct
This is not the simulator. It runs before any simulation, to support the frozen predictions.
"""
from __future__ import annotations

import csv
import math
import pathlib

from experiments.common import RESULTS, read_yaml, save_json
from sim.models.bonsai import KV_BYTES_PER_VALUE, BonsaiSpec

ROOT = pathlib.Path(__file__).resolve().parents[1]
MAIN = ("data/bonsai25_27b", "Ternary-Bonsai-2.5-27B")
LADDER = [("data/bonsai2_2b", "Ternary-Bonsai-2-2B"), ("data/bonsai2_4b", "Ternary-Bonsai-2-4B"),
          ("data/bonsai2_9b", "Ternary-Bonsai-2-9B"), ("data/bonsai2_27b", "Ternary-Bonsai-2-27B"), MAIN]
CONTEXTS = [2_048, 8_192, 32_768, 102_400, 262_144]
TRUE_TERNARY_BITS = math.log2(3)


def exact(ours, published, what: str) -> dict:
    """A cross-check that must match to the last digit."""
    return {"what": what, "ours": ours, "published": published, "ok": bool(ours == published)}


def rounds_to(ours: float, published: float, digits: int, what: str) -> dict:
    """A cross-check against a figure published with `digits` decimals: ours must round to it."""
    return {"what": what, "ours": ours, "published": published,
            "ok": bool(abs(ours - published) <= 0.5 * 10 ** -digits * (1 + 1e-9))}


def params(s: BonsaiSpec) -> dict:
    full_prec = {}
    for t in s.select(roles=("block", "final_norm"), kinds=("float",)):
        key = t.leaf if t.block >= 0 else t.name
        e = full_prec.setdefault(key, {"dims": "x".join(map(str, t.dims)), "tensors": 0, "params": 0, "types": set()})
        e["tensors"] += 1
        e["params"] += t.n
        e["types"].add(t.type_name)
    for e in full_prec.values():
        e["types"] = sorted(e["types"])
    return {
        "label": "derived",
        "ternary_blocks": s.params(roles=("block",), kinds=("ternary",)),
        "ternary_embedding": s.params(roles=("embed",)),
        "ternary_head": s.params(roles=("head",)),
        "full_precision": s.params(roles=("block", "final_norm"), kinds=("float",)),
        "full_precision_by_tensor": full_prec,
        "language_model": s.language_params,
        "draft_head": s.draft_params(),
        "draft_head_by_type": {k: s.params(roles=("draft",), kinds=(k,)) for k in ("q4", "q8", "float", "ternary")},
    }


def storage(specs: dict, vision_params: int) -> dict:
    """Bytes of each packing, and the accounting that reproduces each published size."""
    out = {"label": "derived", "packings": {}}
    for pack, s in specs.items():
        tern, fp = s.params(kinds=("ternary",), roles=("block", "embed", "head")), s.params(roles=("block", "final_norm"), kinds=("float",))
        tern_bytes = s.stored_bytes(kinds=("ternary",), roles=("block", "embed", "head"))
        fp_bytes = s.stored_bytes(roles=("block", "final_norm"), kinds=("float",))
        lm = s.language_params
        out["packings"][pack] = {
            "file_bytes": s.source["file_bytes"], "header_bytes": s.source["data_start"],
            "ternary_bytes": tern_bytes, "ternary_bits_per_weight": 8 * tern_bytes / tern,
            "full_precision_bytes_as_stored": fp_bytes, "full_precision_bytes_at_bf16": 2 * fp,
            "bits_per_weight_packed_plus_bf16": 8 * (tern_bytes + 2 * fp) / lm,
            "gb_packed_plus_bf16": (tern_bytes + 2 * fp) / 1e9,
            "bits_per_weight_file": 8 * s.source["file_bytes"] / lm, "gb_file": s.source["file_bytes"] / 1e9,
        }
    s = next(iter(specs.values()))
    tern, fp = s.params(kinds=("ternary",), roles=("block", "embed", "head")), s.params(roles=("block", "final_norm"), kinds=("float",))
    ideal = tern * (TRUE_TERNARY_BITS + 16 / s.group) / 8
    out["true_ternary"] = {"bits_per_ternary_weight": TRUE_TERNARY_BITS + 16 / s.group, "bytes": ideal,
                           "gb_plus_bf16": (ideal + 2 * fp) / 1e9, "bits_per_weight_plus_bf16": 8 * (ideal + 2 * fp) / s.language_params}
    out["fp16_gb"] = 2 * (s.language_params) / 1e9
    out["vision_params"] = vision_params
    return out


def per_token(s: BonsaiSpec) -> dict:
    """One decoded token for one request, without the draft head."""
    by_kind = {}
    for t in s.decode_ternary():
        key = "head" if t.block < 0 else f"{s.block_type(t.block)}:{t.leaf.removesuffix('.weight')}"
        e = by_kind.setdefault(key, {"weights": 0, "bytes": 0})
        e["weights"] += t.n
        e["bytes"] += t.nbytes
    w_bytes, f_bytes = s.decode_weight_bytes(), s.decode_float_bytes()
    lin, full = len(s.linear_blocks), len(s.full_blocks)
    state = s.state_values()
    return {
        "label": "derived",
        "weight_ops_upper_bound": s.decode_weight_ops(),
        "weight_ops_by_tensor": by_kind,
        "scale_multiplies": s.decode_scale_multiplies(),
        "scale_multiplies_activation_block": s.decode_scale_multiplies_activation_block(),
        "scale_multiplies_group": s.decode_scale_multiplies_group(),
        "scale_multiplies_source": ("ggml_vec_dot_ptq1_0_q8_0_generic, ggml/src/ggml-cpu/quants.c, PrismML-Eng/llama.cpp at "
                                    "prism-b12178-03ec600: per 128-weight group, 4 multiplies by an activation-block scale "
                                    "(d1 * sumi_block) and 1 by the weight scale (d0)"),
        "weight_bytes": w_bytes, "full_precision_bytes": f_bytes, "streamed_bytes": w_bytes + f_bytes,
        "embedding_row_bytes": s.embedding_row_bytes(),
        "hadamard": {
            "block": s.hadamard_block, "rotated_tensors": len(s.rotated),
            "blocks_shared": s.hadamard_blocks_per_token(shared=True), "blocks_per_weight": s.hadamard_blocks_per_token(shared=False),
            "addsub_shared": s.hadamard_addsub_per_token(shared=True), "addsub_per_weight": s.hadamard_addsub_per_token(shared=False),
        },
        "attention": {"full_blocks": full, "macs_per_context_token": s.attention_macs_per_context_token(),
                      "macs_at": {str(c): s.attention_macs_per_context_token() * c for c in CONTEXTS}},
        "state": {"linear_blocks": lin, "values": state, "values_per_block": state // lin, "bytes_f32": 4 * state,
                  "conv_values": s.conv_state_values(),
                  # decay, key read-out, rank-one update, query read-out: one multiply per state element each
                  "multiplies_per_token": 4 * state, "passes": 4, "read_write_bytes_f32": 8 * state},
        "mlp_gate_multiplies": s.n_blocks * s.inter,
    }


def kv(s: BonsaiSpec, pub: dict) -> dict:
    per = {k: s.kv_bytes_per_token(k) for k in KV_BYTES_PER_VALUE}
    k100 = 100 * 1024
    return {
        "label": "derived", "values_per_token": s.kv_values_per_token(), "bytes_per_token": per,
        "gib_at": {k: {str(c): v * c / 2**30 for c in CONTEXTS} for k, v in per.items()},
        "cross_checks": [
            exact(per["f16"] / 1024, pub["f16_kib_per_token"], "KV cache, FP16, KiB per token"),
            rounds_to(per["q4_0"] / 1024, pub["q4_0_kib_per_token"], 0, "KV cache, 4-bit, KiB per token"),
            rounds_to(per["f16"] * k100 / 2**30, pub["f16_gib_at_100k"], 1, "KV cache, FP16, GiB at 102,400 tokens"),
            rounds_to(per["q4_0"] * k100 / 2**30, pub["q4_0_gib_at_100k"], 1, "KV cache, 4-bit, GiB at 102,400 tokens"),
        ],
    }


def crossovers(s: BonsaiSpec, pt: dict) -> dict:
    """Context lengths at which per-request data overtakes the weights. First-order."""
    stream, kvb = pt["streamed_bytes"], s.kv_bytes_per_token("f16")
    state_rw = pt["state"]["read_write_bytes_f32"]
    return {
        "label": "napkin",
        "kv_bytes_equal_weight_bytes_f16": stream / kvb,
        "kv_bytes_equal_weight_bytes_q4_0": stream / s.kv_bytes_per_token("q4_0"),
        "kv_plus_state_bytes_equal_weight_bytes_f16": (stream - state_rw) / kvb,
        "attention_macs_equal_weight_ops": pt["weight_ops_upper_bound"] / pt["attention"]["macs_per_context_token"],
        "attention_macs_equal_scale_multiplies": pt["scale_multiplies"] / pt["attention"]["macs_per_context_token"],
        "max_context": s.context,
    }


def ceilings(pt: dict) -> dict:
    """Decode speed for one request if nothing but weight delivery limited it. Bandwidths are round
    numbers for orientation, not sourced platform constants; the simulator uses sourced ones."""
    return {"label": "napkin", "tokens_per_s_per_tb_per_s": 1e12 / pt["streamed_bytes"],
            "tb_per_s_for": {str(r): r * pt["streamed_bytes"] / 1e12 for r in (100, 186, 1_000, 10_000)}}


def draft(plain: BonsaiSpec, mtp: BonsaiSpec, pub: dict) -> dict:
    tensors = {t.leaf: {"type": t.type_name, "dims": "x".join(map(str, t.dims)), "params": t.n, "bytes": t.nbytes}
               for t in mtp.select(roles=("draft",))}
    delta = mtp.source["file_bytes"] - plain.source["file_bytes"]
    header_delta = mtp.source["data_start"] - plain.source["data_start"]
    return {
        "label": "derived", "params": mtp.draft_params(), "bytes": mtp.draft_bytes(), "tensors": tensors,
        "block_type": mtp.block_type(mtp.n_blocks), "file_delta_bytes": delta, "header_delta_bytes": header_delta,
        "multiplies_per_pass": mtp.params(roles=("draft",), kinds=("q4", "q8")),
        "bits_per_weight": 8 * mtp.stored_bytes(roles=("draft",), kinds=("q4", "q8")) / max(1, mtp.params(roles=("draft",), kinds=("q4", "q8"))),
        "cross_checks": [
            {"what": "file growth equals the draft tensors plus header growth", "ours": mtp.draft_bytes() + header_delta,
             "published": delta, "ok": mtp.draft_bytes() + header_delta == delta},
            rounds_to(delta / 2**30, pub["extra_gib_on_disk"], 1, "draft head, GiB on disk"),
        ],
    }


def ladder() -> list[dict]:
    rows = []
    for d, name in LADDER:
        s = BonsaiSpec.load(d, f"{name}-PTQ1_0")
        rows.append({
            "name": name.replace("-", " "), "revision": s.source["revision"][:12], "hidden": s.hidden, "blocks": s.n_blocks,
            "full_blocks": len(s.full_blocks), "linear_blocks": len(s.linear_blocks), "inter": s.inter, "vocab": s.vocab,
            "tied_head": s.tied_head,
            "heads": s.n_heads, "kv_heads": s.n_kv_heads, "head_dim": s.head_dim,
            "language_params": s.language_params, "weight_ops_per_token": s.decode_weight_ops(),
            "streamed_bytes_per_token": s.decode_weight_bytes() + s.decode_float_bytes(),
            "kv_bytes_per_token_f16": s.kv_bytes_per_token("f16"), "state_values": s.state_values(),
            "file_bytes": s.source["file_bytes"],
        })
    return rows


def release_diff() -> dict:
    """What changed in the file between Bonsai 2 27B and Bonsai 2.5 27B, from the two headers."""
    a = BonsaiSpec.load("data/bonsai2_27b", "Ternary-Bonsai-2-27B-PTQ1_0")
    b = BonsaiSpec.load("data/bonsai25_27b", "Ternary-Bonsai-2.5-27B-PTQ1_0")
    ta, tb = {t.name: t for t in a.tensors}, {t.name: t for t in b.tensors}
    retyped = {}
    for name in sorted(set(ta) & set(tb)):
        if ta[name].type_name != tb[name].type_name:
            e = retyped.setdefault(tb[name].leaf, {"from": ta[name].type_name, "to": tb[name].type_name, "tensors": 0, "byte_delta": 0})
            e["tensors"] += 1
            e["byte_delta"] += tb[name].nbytes - ta[name].nbytes
    return {
        "label": "derived", "same_tensor_names": set(ta) == set(tb),
        "same_shapes": all(ta[n].dims == tb[n].dims for n in set(ta) & set(tb)),
        "retyped": retyped, "file_delta_bytes": b.source["file_bytes"] - a.source["file_bytes"],
        "retyped_byte_delta": sum(e["byte_delta"] for e in retyped.values()),
        "header_delta_bytes": b.source["data_start"] - a.source["data_start"],
    }


def main() -> None:
    pub = read_yaml("data/published.yaml")
    d, name = MAIN
    specs = {p: BonsaiSpec.load(d, f"{name}-{p}") for p in ("PTQ1_0", "PQ2_0", "Q2_0")}
    s, mtp = specs["PTQ1_0"], BonsaiSpec.load(d, f"{name}-PTQ1_0-mtp")
    # The projector file has no qwen35 keys, so count its parameters straight from its tensor table.
    with open(ROOT / d / f"{name}-mmproj-BF16.tensors.csv") as f:
        vision_params = sum(int(r["n_elements"]) for r in csv.DictReader(f))

    p, st, pt = params(s), storage(specs, vision_params), per_token(s)
    m, so = pub["model"], pub["storage"]
    blocks_all = p["ternary_blocks"] + p["full_precision"]
    emb_head = p["ternary_embedding"] + p["ternary_head"]
    pk = st["packings"]
    checks = [
        rounds_to(blocks_all / 1e9, m["params_language_blocks"] / 1e9, 2, "parameters in the 64 blocks, billions"),
        rounds_to(emb_head / 1e9, m["params_embedding_and_head"] / 1e9, 2, "embedding plus head, billions"),
        exact(p["full_precision"], int(m["full_precision_params"]), "parameters kept in full precision"),
        rounds_to(p["full_precision"] / p["language_model"], m["full_precision_share_of_language_model"], 6, "share kept in full precision"),
        rounds_to((p["language_model"] + vision_params) / 1e9, m["params_total"] / 1e9, 2, "language model plus vision projector, billions"),
        rounds_to(vision_params / 1e9, m["params_vision_tower"] / 1e9, 2, "vision projector, billions"),
        rounds_to(p["language_model"] / 1e9, m["language_model_params_for_bpw"] / 1e9, 1, "language-model parameters used for bits per weight, billions"),
        exact(s.n_blocks, int(m["blocks"]), "blocks"),
        exact(s.context, int(m["context_tokens"]), "context length"),
        exact(len(s.linear_blocks) / s.n_blocks, m["linear_attention_share"], "share of linear-attention blocks"),
        exact(s.hadamard_block, int(m["hadamard_block"]), "Hadamard block"),
        exact(s.group, int(m["group_size"]), "weights per scale"),
        rounds_to(pk["PTQ1_0"]["gb_packed_plus_bf16"], so["ptq1_0"]["gb"], 2, "PTQ1_0 size, GB: packed ternary plus full-precision tensors at BF16"),
        rounds_to(pk["PTQ1_0"]["bits_per_weight_packed_plus_bf16"], so["ptq1_0"]["bpw"], 2, "PTQ1_0 bits per weight, same accounting"),
        rounds_to(pk["PQ2_0"]["gb_file"], so["pq2_0"]["gb"], 2, "PQ2_0 size, GB: the whole file"),
        rounds_to(pk["PQ2_0"]["bits_per_weight_file"], so["pq2_0"]["bpw"], 2, "PQ2_0 bits per weight: the whole file"),
        rounds_to(st["true_ternary"]["gb_plus_bf16"], so["true_ternary"]["gb"], 2, "true ternary size, GB"),
        rounds_to(st["true_ternary"]["bits_per_weight_plus_bf16"], so["true_ternary"]["bpw"], 2, "true ternary bits per weight"),
        rounds_to(st["true_ternary"]["bits_per_ternary_weight"], so["ternary_tensors_only_bpw"], 2, "ternary tensors only, bits per weight"),
        rounds_to(st["fp16_gb"], so["fp16"]["gb"], 1, "FP16 size, GB"),
        rounds_to(2 * p["full_precision"] / 1e6, m["full_precision_mb_at_bf16"], 0, "full-precision tensors at BF16, MB"),
    ]
    pq = specs["PQ2_0"]
    m5 = pub["speed_energy_2026_09"]
    traffic = {
        "label": "derived from a published speed",
        "published_gb_per_s": m5["m5_pro_weight_traffic_gb_per_s"],
        "speed_times_file_size": m5["rows"][-1]["pq2_0_decode"] * pq.source["file_bytes"] / 1e9,
        "speed_times_streamed_bytes": m5["rows"][-1]["pq2_0_decode"] * (pq.decode_weight_bytes() + pq.decode_float_bytes()) / 1e9,
    }
    out = {
        "source": {k: specs[k].source for k in specs},
        "config": {"hidden": s.hidden, "inter": s.inter, "vocab": s.vocab, "context": s.context, "blocks": s.n_blocks,
                   "full_blocks": s.full_blocks, "full_interval": s.full_interval, "heads": s.n_heads, "kv_heads": s.n_kv_heads,
                   "head_dim": s.head_dim, "linear_key_heads": s.lin_k_heads, "linear_value_heads": s.lin_v_heads,
                   "linear_head_dim": s.lin_head_dim, "conv_kernel": s.conv_kernel, "group": s.group},
        "params": p, "storage": st, "per_token": pt, "kv": kv(s, pub["kv_cache"]),
        "draft_head": draft(s, mtp, pub["draft_head"]), "crossovers": crossovers(s, pt), "ceilings": ceilings(pt),
        "m5_pro_traffic": traffic, "ladder": ladder(), "release_diff": release_diff(),
        "cross_checks": checks,
    }
    out["cross_checks_passed"] = sum(c["ok"] for c in checks + out["kv"]["cross_checks"] + out["draft_head"]["cross_checks"])
    out["cross_checks_total"] = len(checks) + len(out["kv"]["cross_checks"]) + len(out["draft_head"]["cross_checks"])
    save_json(out, RESULTS / "workload.json")
    for c in checks + out["kv"]["cross_checks"] + out["draft_head"]["cross_checks"]:
        if not c["ok"]:
            print(f"  MISMATCH {c['what']}: ours {c['ours']}, published {c['published']}")
    print(f"workload: {out['cross_checks_passed']}/{out['cross_checks_total']} published figures reproduced; "
          f"{pt['weight_ops_upper_bound'] / 1e9:.2f}B weight terms and {pt['streamed_bytes'] / 1e9:.3f} GB per token")


if __name__ == "__main__":
    main()
