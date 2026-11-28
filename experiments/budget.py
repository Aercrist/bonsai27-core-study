"""The budget table: time, energy and area per decoded token for three design points, from the
measured blocks (results/lane.json, mult.json, fwht.json), the workload counts (results/workload.json)
and cited constants (data/budget_inputs.yaml, keys in docs/sources.md). Writes results/budget.json.

Plain arithmetic only: no simulator, no fitted model, no ranges in the totals. Every line carries its
value, its unit, its evidence class (measured, cited, arithmetic, estimated) and its sources. A line
is `estimated` when it depends on the Hadamard unit at N = 1024, which was not laid out.

The three points:
  D1  weights in HBM, streamed every token, reloadable lanes R1 (they unpack PTQ1_0 bytes as stored)
  D2  weights in on-die SRAM next to reloadable lanes R1
  D3  weights fixed as logic: one hard-wired lane per group of 128 weights (F0..F7 measured)
"""
from __future__ import annotations

import json
import math
import pathlib
import statistics

from experiments.common import RESULTS, ROOT, read_yaml, save_json

F_LANES = [f"F{i}" for i in range(8)]
ARITH = ("lanes", "scale_block", "scale_group", "hadamard", "attention", "state")     # arithmetic energy lines (prediction P22-P25)


def _load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def line(key, name, value, unit, evidence, sources, formula="", **extra) -> dict:
    assert evidence in ("measured", "cited", "arithmetic", "estimated"), evidence
    out = {"key": key, "name": name, "value": value, "unit": unit, "evidence": evidence,
           "source": list(sources), "formula": formula}
    out.update(extra)
    return out


def worst(*classes) -> str:
    """Evidence class of a line computed from inputs of these classes."""
    return "estimated" if "estimated" in classes else "arithmetic"


def inputs() -> dict:
    """Every constant the table uses, as lines: measured, cited, estimated, and the workload counts."""
    lane, mult, fwht, wl = _load("lane.json"), _load("mult.json"), _load("fwht.json"), _load("workload.json")
    cfg = read_yaml("data/budget_inputs.yaml")
    pt = wl["per_token"]
    L, M = "results/lane.json", "results/mult.json"
    I = {}

    def add(*a, **k):
        ln = line(*a, **k)
        I[ln["key"]] = ln

    # --- measured: lanes
    for d in ["R1", "R2"] + F_LANES:
        r = lane["designs"][d]
        cs = r["clock_search"]
        add(f"lane_{d}_period", f"lane {d}: clock period, the smallest that closed among those tried "
            f"({cs['grid_ps']} ps grid, at most {cs['max_runs']} runs)", r["clock_period_ps"], "ps", "measured",
            [f"{L}:designs.{d}.clock_period_ps"])
        add(f"lane_{d}_fail", f"lane {d}: nearest period tried below it that failed", cs["nearest_failing_period_ps"], "ps", "measured",
            [f"{L}:designs.{d}.clock_search.nearest_failing_period_ps"])
        add(f"lane_{d}_area", f"lane {d}: cell area (no fill, no tap cells)", r["cell_area_um2"], "um2", "measured",
            [f"{L}:designs.{d}.cell_area_um2"])
        add(f"lane_{d}_energy", f"lane {d}: energy per weight, real activations", r["energy_vcd_real"]["per_weight_fj"],
            "fJ/weight", "measured", [f"{L}:designs.{d}.energy_vcd_real.per_weight_fj"])
        add(f"lane_{d}_comb_area", f"lane {d}: combinational cell area", r["combinational_area_um2"], "um2", "measured",
            [f"{L}:designs.{d}.combinational_area_um2"])
        add(f"lane_{d}_leak", f"lane {d}: leakage power, real activations", r["power_vcd_real_w"]["leakage"], "W",
            "measured", [f"{L}:designs.{d}.power_vcd_real_w.leakage"])
        if d.startswith("F"):
            add(f"lane_{d}_seq_area", f"lane {d}: sequential cell area (its registers)", r["sequential_area_um2"], "um2", "measured",
                [f"{L}:designs.{d}.sequential_area_um2"])
            add(f"lane_{d}_seq_cells", f"lane {d}: flip-flops", r["sequential_cells"], "cells", "measured",
                [f"{L}:designs.{d}.sequential_cells"])
            add(f"lane_{d}_nonzero", f"lane {d}: nonzero weights of its group (inputs it registers)", r["weights"]["plus"] + r["weights"]["minus"],
                "weights", "arithmetic", [f"{L}:designs.{d}.weights"])
    # --- measured: multipliers
    m = mult["designs"]
    add("mult_period", "mult_s16x16: clock period, the smallest that closed among those tried", m["mult_s16x16"]["clock_period_ps"], "ps", "measured",
        [f"{M}:designs.mult_s16x16.clock_period_ps"])
    add("mult_area", "mult_s16x16: cell area", m["mult_s16x16"]["cell_area_um2"], "um2", "measured",
        [f"{M}:designs.mult_s16x16.cell_area_um2"])
    add("mult_energy_scale", "mult_s16x16: energy per multiply, operands of the real scale multiplies",
        m["mult_s16x16"]["stimuli"]["scale"]["energy_vcd"]["per_operation_fj"], "fJ/op", "measured",
        [f"{M}:designs.mult_s16x16.stimuli.scale.energy_vcd.per_operation_fj"])
    add("mult_energy_uniform", "mult_s16x16: energy per multiply, uniform random operands",
        m["mult_s16x16"]["stimuli"]["uniform"]["energy_vcd"]["per_operation_fj"], "fJ/op", "measured",
        [f"{M}:designs.mult_s16x16.stimuli.uniform.energy_vcd.per_operation_fj"])
    add("mac_period", "mac_s16x16: clock period, the smallest that closed among those tried", m["mac_s16x16"]["clock_period_ps"], "ps", "measured",
        [f"{M}:designs.mac_s16x16.clock_period_ps"])
    add("mac_area", "mac_s16x16: cell area", m["mac_s16x16"]["cell_area_um2"], "um2", "measured",
        [f"{M}:designs.mac_s16x16.cell_area_um2"])
    add("mac_energy", "mac_s16x16: energy per multiply-accumulate, Gaussian operands",
        m["mac_s16x16"]["stimuli"]["gaussian"]["energy_vcd"]["per_operation_fj"], "fJ/op", "measured",
        [f"{M}:designs.mac_s16x16.stimuli.gaussian.energy_vcd.per_operation_fj"])
    # --- measured: Hadamard N = 64 and 256; estimated: N = 1024
    pts = {}
    for n in (64, 256):
        d = fwht["designs"][f"fwht_n{n}"]
        src = f"results/fwht.json:designs.fwht_n{n}"
        e = d["stimuli"]["gaussian"]["energy_vcd"]["per_add_or_subtract_fj"]
        per_pair_area = d["cell_area_um2"] / d["add_subtract_pairs_in_hardware"]
        pts[n] = (e, per_pair_area, d["clock_period_ps"])
        add(f"fwht{n}_energy", f"Hadamard N = {n}: energy per add or subtract, Gaussian inputs", e, "fJ/op", "measured",
            [f"{src}.stimuli.gaussian.energy_vcd.per_add_or_subtract_fj"])
        add(f"fwht{n}_area_per_pair", f"Hadamard N = {n}: cell area per add/subtract pair in hardware", per_pair_area,
            "um2/pair", "measured", [f"{src}.cell_area_um2", f"{src}.add_subtract_pairs_in_hardware"])
        add(f"fwht{n}_period", f"Hadamard N = {n}: clock period, the smallest that closed among those tried", d["clock_period_ps"], "ps", "measured",
            [f"{src}.clock_period_ps"])

    def lin(i):  # straight line in log2 N through N = 64 and N = 256, read at N = 1024
        y64, y256 = pts[64][i], pts[256][i]
        return y256 + (y256 - y64) * (10 - 8) / (8 - 6)
    method = "straight line in log2 N through the N = 64 and N = 256 points, read at N = 1024"
    srcs = ["results/fwht.json:designs.fwht_n64", "results/fwht.json:designs.fwht_n256"]
    add("fwht1024_energy", "Hadamard N = 1024: energy per add or subtract", lin(0), "fJ/op", "estimated", srcs, method)
    add("fwht1024_area_per_pair", "Hadamard N = 1024: cell area per add/subtract pair", lin(1), "um2/pair", "estimated", srcs, method)
    add("fwht1024_period", "Hadamard N = 1024: clock period", lin(2), "ps", "estimated", srcs, method)
    add("fwht1024_pairs", "Hadamard N = 1024: add/subtract pairs in hardware (N/2)", 512, "pairs", "arithmetic",
        ["results/fwht.json:block"], "N/2, as in the folded unit at N = 64 and 256")
    add("fwht1024_clocks", "Hadamard N = 1024: clocks per transform (load + log2 N passes)", 11, "clocks", "arithmetic",
        ["results/fwht.json:stimulus.energy"], "log2(1024) + 1")
    # --- cited
    add("hbm_pj_bit", "HBM energy per bit (HBM2: probably low for HBM3E)", cfg["hbm_energy_pj_per_bit"]["value"], "pJ/bit", "cited",
        [cfg["hbm_energy_pj_per_bit"]["src"]], note=cfg["hbm_energy_pj_per_bit"]["note"])
    add("hbm_bw", "HBM3E bandwidth per stack", cfg["hbm_bandwidth_bytes_per_s_per_stack"]["value"], "B/s", "cited",
        [cfg["hbm_bandwidth_bytes_per_s_per_stack"]["src"]], note=cfg["hbm_bandwidth_bytes_per_s_per_stack"]["note"])
    add("sram_bitcell", "SRAM bit cell, N5 high density", cfg["sram_bitcell_um2"]["value"], "um2/bit", "cited",
        [cfg["sram_bitcell_um2"]["src"]], note=cfg["sram_bitcell_um2"]["note"])
    sd = cfg["sram_shipped_density"]
    add("sram_shipped", f"SRAM density of a shipped product (Cerebras WSE-3, {sd['node']}): on-die SRAM bytes / die area",
        sd["sram_bytes"] / sd["die_area_mm2"], "B/mm2", "cited", [sd["src"]],
        f"{sd['sram_bytes']:.3g} B / {sd['die_area_mm2']:,} mm2", note=sd["note"])
    add("wse3_area", "silicon area of the largest chip shipped (Cerebras WSE-3)", sd["die_area_mm2"], "mm2", "cited", [sd["src"]])
    add("sram_pj_64", "SRAM read energy, 7 nm, 1 MB array", cfg["sram_read_pj_per_64bit"]["value"], "pJ/64 bit", "cited",
        [cfg["sram_read_pj_per_64bit"]["src"]], note=cfg["sram_read_pj_per_64bit"]["note"])
    wi = cfg["on_chip_wire"]
    add("wire_pj_bit_mm", "on-chip wire energy per bit per mm", wi["value_pj_per_64bit_per_mm"] / 64, "pJ/bit/mm", "cited",
        [wi["src"], wi["basis_src"]], f"{wi['value_pj_per_64bit_per_mm']} pJ per 64 bits per mm / 64", note=wi["note"])
    rw, rh = cfg["reticle_mm"]["value"]
    add("reticle", "largest die: one exposure field", rw * rh, "mm2", "cited", [cfg["reticle_mm"]["src"]],
        f"{rw:g} mm x {rh:g} mm", note=cfg["reticle_mm"]["note"])
    # --- workload counts (exact arithmetic on the file headers)
    W = "results/workload.json:per_token"
    ctx = str(cfg["framing"]["context_tokens"])
    add("w_ops", "weight terms per token (upper bound on add/subtract)", pt["weight_ops_upper_bound"], "ops", "arithmetic",
        [f"{W}.weight_ops_upper_bound"])
    add("w_scale", "scale multiplies per token: 5 per group of 128 weights, as the runtime's dot product does them",
        pt["scale_multiplies"], "ops", "arithmetic", [f"{W}.scale_multiplies", "prism-llama-cpp"],
        "ggml_vec_dot_ptq1_0_q8_0_generic (ggml/src/ggml-cpu/quants.c, prism-b12178-03ec600): 4 x d1 * sumi_block + 1 x d0 per group")
    add("w_scale_block", "scale multiplies by an activation-block scale (4 per group: one per Q8_0 block of 32)",
        pt["scale_multiplies_activation_block"], "ops", "arithmetic", [f"{W}.scale_multiplies_activation_block", "prism-llama-cpp"])
    add("w_scale_group", "scale multiplies by the weight scale (1 per group of 128)", pt["scale_multiplies_group"], "ops", "arithmetic",
        [f"{W}.scale_multiplies_group", "prism-llama-cpp"])
    add("w_had", "Hadamard add/subtracts per token, transforms shared by tensors with one input", pt["hadamard"]["addsub_shared"],
        "ops", "arithmetic", [f"{W}.hadamard.addsub_shared"])
    add("w_had_blocks", "Hadamard transforms per token (shared)", pt["hadamard"]["blocks_shared"], "transforms", "arithmetic",
        [f"{W}.hadamard.blocks_shared"])
    add("w_act_values", "activation values a token feeds to the ternary matrices (one per input of each distinct input vector)",
        pt["hadamard"]["blocks_shared"] * pt["hadamard"]["block"], "values", "arithmetic",
        [f"{W}.hadamard.blocks_shared", f"{W}.hadamard.block"], "shared transforms x 1024: tensors that share an input share its vector")
    add("w_att", f"attention multiply-accumulates per token at {int(ctx):,} tokens of context", pt["attention"]["macs_at"][ctx],
        "ops", "arithmetic", [f"{W}.attention.macs_at.{ctx}"])
    add("w_att_per_ctx", "attention multiply-accumulates per token of context", pt["attention"]["macs_per_context_token"], "ops",
        "arithmetic", [f"{W}.attention.macs_per_context_token"])
    add("w_state", "DeltaNet state multiplies per token", pt["state"]["multiplies_per_token"], "ops", "arithmetic",
        [f"{W}.state.multiplies_per_token"])
    add("w_streamed", "bytes of weights and full-precision tensors read per token", pt["streamed_bytes"], "B", "arithmetic",
        [f"{W}.streamed_bytes"])
    add("w_wbytes", "bytes of ternary weights read per token (PTQ1_0)", pt["weight_bytes"], "B", "arithmetic", [f"{W}.weight_bytes"])
    st = wl["storage"]["packings"]["PTQ1_0"]
    add("w_embed_bytes", "bytes of the token embedding table (PTQ1_0), looked up, not multiplied",
        st["ternary_bytes"] - pt["weight_bytes"], "B", "arithmetic",
        ["results/workload.json:storage.packings.PTQ1_0.ternary_bytes", f"{W}.weight_bytes"],
        f"all ternary bytes - bytes multiplied per token = {wl['params']['ternary_embedding']:,} weights x 28 B / 128")
    add("w_embed_row", "bytes of the embedding row read per token", pt["embedding_row_bytes"], "B", "arithmetic",
        [f"{W}.embedding_row_bytes"])
    add("w_fp", "bytes of full-precision tensors read per token", pt["full_precision_bytes"], "B", "arithmetic",
        [f"{W}.full_precision_bytes"])
    add("w_state_rw", "bytes of DeltaNet state read and written per token (FP32)", pt["state"]["read_write_bytes_f32"], "B",
        "arithmetic", [f"{W}.state.read_write_bytes_f32"])
    add("w_state_bytes", "bytes of DeltaNet state held (FP32)", pt["state"]["bytes_f32"], "B", "arithmetic", [f"{W}.state.bytes_f32"])
    add("w_kv_tok", "KV cache bytes per token of context, FP16", wl["kv"]["bytes_per_token"]["f16"], "B", "arithmetic",
        ["results/workload.json:kv.bytes_per_token.f16"])
    return I


def build() -> dict:
    cfg = read_yaml("data/budget_inputs.yaml")
    I = inputs()
    v = {k: x["value"] for k, x in I.items()}
    T = cfg["framing"]["tokens_per_s"]
    ctx = cfg["framing"]["context_tokens"]
    F_e = [v[f"lane_{d}_energy"] for d in F_LANES]
    F_a = [v[f"lane_{d}_area"] for d in F_LANES]
    F_p = [v[f"lane_{d}_period"] for d in F_LANES]
    F_l = [v[f"lane_{d}_leak"] for d in F_LANES]
    F_r = [v[f"lane_{d}_area"] - v[f"lane_{d}_seq_area"] for d in F_LANES]              # lane without its registers
    F_lr = [v[f"lane_{d}_leak"] * r / v[f"lane_{d}_area"] for d, r in zip(F_LANES, F_r)]  # its leakage, by area share
    # flip-flops that hold the sums: all flip-flops minus 8 per registered (nonzero) input
    F_sum_ff = [v[f"lane_{d}_seq_cells"] - 8 * v[f"lane_{d}_nonzero"] for d in F_LANES]
    F_ff_area = [v[f"lane_{d}_seq_area"] / v[f"lane_{d}_seq_cells"] for d in F_LANES]
    sram_pj_bit = v["sram_pj_64"] / 64
    sram_bits_per_mm2 = 1e6 / v["sram_bitcell"]            # bit cells only: the lower bound
    sram_b_per_mm2 = v["sram_shipped"]                      # shipped product: the table's value
    embed = v["w_embed_bytes"]
    kv_bytes = int(v["w_kv_tok"]) * ctx          # read every token
    kv_traffic = kv_bytes + int(v["w_kv_tok"])   # plus the new token's entries, written once
    state_bytes = v["w_state_bytes"]

    def src(*keys):
        out = []
        for k in keys:
            for s in I[k]["source"]:
                if s not in out:
                    out.append(s)
        return out

    def ev(*keys):
        return worst(*(I[k]["evidence"] for k in keys))

    def ceil(x):
        return int(math.ceil(x - 1e-9))

    wire = v["wire_pj_bit_mm"]

    points = {}
    for pid in ("D1", "D2", "D3"):
        fixed = pid == "D3"
        time, energy, area, geometry = [], [], [], []
        # ------------------------------------------------------------------ time
        if fixed:
            period = max(F_p)
            lanes = int(v["w_ops"]) // 128
            time.append(line("clock", "clock (slowest fixed lane, F0..F7 share one clock)", 1e6 / period, "MHz", "arithmetic",
                             src(*[f"lane_{d}_period" for d in F_LANES]), f"1 / max(F0..F7 period) = 1 / {period:g} ps"))
            time.append(line("lanes", "lanes: one hard-wired lane per group of 128 weights", lanes, "lanes", "arithmetic",
                             src("w_ops"), "weight terms / 128; independent of tokens/s"))
            time.append(line("duty", f"share of clocks a fixed lane is busy at {T:,} tok/s", T * period * 1e-12, "share",
                             "arithmetic", src("w_ops", *[f"lane_{d}_period" for d in F_LANES]),
                             "each lane computes once per token: tok/s x period"))
        else:
            period = v["lane_R1_period"]
            need = v["w_ops"] * T / (128 * 1e12 / period)
            lanes = ceil(need)
            time.append(line("clock", "clock (lane R1)", 1e6 / period, "MHz", "arithmetic", src("lane_R1_period"),
                             f"1 / {period:g} ps"))
            time.append(line("lanes", f"lanes R1 for {T:,} tok/s", lanes, "lanes", "arithmetic", src("w_ops", "lane_R1_period"),
                             f"ceil(weight terms x tok/s / (128 weights per clock x clock)) = ceil({need:.2f})"))
        if pid == "D1":
            hbm_bytes = v["w_streamed"] + kv_traffic + v["w_state_rw"]
            bw = hbm_bytes * T
            time.append(line("hbm_bytes", f"HBM traffic per token: weights, KV cache at {ctx:,} tokens, DeltaNet state", hbm_bytes,
                             "B", "arithmetic", src("w_streamed", "w_kv_tok", "w_state_rw"),
                             f"streamed bytes + KV bytes/token x ({ctx:,} + 1) + state read and write"))
            time.append(line("hbm_bw_need", f"HBM bandwidth needed at {T:,} tok/s", bw / 1e12, "TB/s", "arithmetic",
                             src("w_streamed", "w_kv_tok", "w_state_rw"), "traffic per token x tok/s"))
            time.append(line("hbm_stacks", "HBM3E stacks needed", ceil(bw / v["hbm_bw"]), "stacks", "arithmetic",
                             src("w_streamed", "w_kv_tok", "w_state_rw", "hbm_bw"), f"ceil(bandwidth / {v['hbm_bw'] / 1e12:g} TB/s per stack)"))
            time.append(line("hbm_ceiling", "tok/s ceiling of those stacks (bandwidth only)", ceil(bw / v["hbm_bw"]) * v["hbm_bw"] / hbm_bytes,
                             "tok/s", "arithmetic", src("w_streamed", "w_kv_tok", "w_state_rw", "hbm_bw"), "stacks x bandwidth / traffic per token"))
        # unit counts for the shared multipliers and the Hadamard unit (sized to be busy at T)
        n_mult = ceil(v["w_scale"] * T * v["mult_period"] * 1e-12)
        n_mac_att = ceil(v["w_att"] * T * v["mac_period"] * 1e-12)
        n_mac_state = ceil(v["w_state"] * T * v["mac_period"] * 1e-12)
        had_busy = v["w_had_blocks"] * T * v["fwht1024_clocks"] * v["fwht1024_period"] * 1e-12
        n_had = ceil(had_busy)
        time.append(line("n_mult", "scale multipliers (mult_s16x16)", n_mult, "units", "arithmetic", src("w_scale", "mult_period"),
                         "ceil(scale multiplies (5 per group) x tok/s x period)"))
        time.append(line("n_mac_att", "attention multiply-accumulate units (mac_s16x16)", n_mac_att, "units", "arithmetic",
                         src("w_att", "mac_period"), "ceil(MACs x tok/s x period)"))
        time.append(line("n_mac_state", "DeltaNet state multiply-accumulate units (mac_s16x16)", n_mac_state, "units", "arithmetic",
                         src("w_state", "mac_period"), "ceil(multiplies x tok/s x period)"))
        time.append(line("n_had", "Hadamard units, N = 1024", n_had, "units", "estimated",
                         src("w_had_blocks", "fwht1024_period"), f"ceil(transforms x tok/s x 11 clocks x period) = ceil({had_busy:.4f})"))
        a_lane_used = statistics.mean(F_r) if fixed else v["lane_R1_area"]
        # ------------------------------------------------------------------ energy (mJ per token)
        if fixed:
            e_mean = statistics.mean(F_e)
            energy.append(line("lanes", "ternary lanes, fixed (mean of F0..F7), energy as measured, registers included", v["w_ops"] * e_mean * 1e-12,
                               "mJ/token", "arithmetic", src("w_ops", *[f"lane_{d}_energy" for d in F_LANES]),
                               f"weight terms x {e_mean:.2f} fJ/weight; kept as measured: the power report charges an input net's switching "
                               "to the register that drives it, so the data cannot split off the registers without also dropping the inputs' charging",
                               spread={"min": v["w_ops"] * min(F_e) * 1e-12, "max": v["w_ops"] * max(F_e) * 1e-12,
                                       "per_weight_fj": {"min": min(F_e), "mean": e_mean, "max": max(F_e)}}))
            leak = statistics.mean(F_lr)
            idle_t = 1 / T - period * 1e-12
            energy.append(line("lane_leak", f"fixed lanes without input registers leaking while idle, {T:,} tok/s", lanes * leak * idle_t * 1e3,
                               "mJ/token", "arithmetic",
                               src("w_ops", *[f"lane_{d}_leak" for d in F_LANES], *[f"lane_{d}_seq_area" for d in F_LANES]),
                               f"lanes x {leak * 1e9:.0f} nW x (1/tok/s - one period): measured leakage x (cell area - sequential area) / cell area, "
                               "mean F0..F7; no power gating designed",
                               spread={"min": lanes * min(F_lr) * idle_t * 1e3, "max": lanes * max(F_lr) * idle_t * 1e3},
                               as_measured=lanes * statistics.mean(F_l) * idle_t * 1e3,
                               evidence_detail="measured, adjusted (scaled by area share)"))
        else:
            energy.append(line("lanes", "ternary lanes R1", v["w_ops"] * v["lane_R1_energy"] * 1e-12, "mJ/token", "arithmetic",
                               src("w_ops", "lane_R1_energy"), f"weight terms x {v['lane_R1_energy']:.2f} fJ/weight"))
        for k, nm in (("block", "scale multiplies by the activation-block scales (4 per group)"),
                      ("group", "scale multiplies by the weight scale (1 per group)")):
            energy.append(line(f"scale_{k}", nm, v[f"w_scale_{k}"] * v["mult_energy_scale"] * 1e-12, "mJ/token", "arithmetic",
                               src(f"w_scale_{k}", "mult_energy_scale"),
                               f"{v[f'w_scale_{k}']:,} multiplies x {v['mult_energy_scale']:.1f} fJ (the same measured 16x16 multiplier for both)"))
        energy.append(line("hadamard", "Hadamard add/subtracts, N = 1024", v["w_had"] * v["fwht1024_energy"] * 1e-12, "mJ/token",
                           "estimated", src("w_had", "fwht1024_energy"), f"add/subtracts x {v['fwht1024_energy']:.1f} fJ (estimated)"))
        energy.append(line("attention", f"attention MACs at {ctx:,} tokens", v["w_att"] * v["mac_energy"] * 1e-12, "mJ/token",
                           "arithmetic", src("w_att", "mac_energy"), f"MACs x {v['mac_energy']:.1f} fJ"))
        energy.append(line("state", "DeltaNet state multiplies", v["w_state"] * v["mac_energy"] * 1e-12, "mJ/token", "arithmetic",
                           src("w_state", "mac_energy"), f"multiplies x {v['mac_energy']:.1f} fJ"))
        if pid == "D1":
            mem, pj, mk, where = "HBM", v["hbm_pj_bit"], "hbm_pj_bit", "HBM"
        else:
            mem, pj, mk, where = "SRAM", sram_pj_bit, "sram_pj_64", "on-die SRAM"
        wbytes = v["w_fp"] if fixed else v["w_streamed"]
        wname = "full-precision tensors read from SRAM (the ternary weights are logic)" if fixed else f"weights and full-precision tensors read from {where}"
        energy.append(line("mem_weights", wname, wbytes * 8 * pj * 1e-9, "mJ/token", "arithmetic",
                           src("w_fp" if fixed else "w_streamed", mk), f"{wbytes:,} B x 8 x {pj:.4g} pJ/bit"))
        energy.append(line("mem_embed", f"embedding row read, {where}", v["w_embed_row"] * 8 * pj * 1e-9, "mJ/token", "arithmetic",
                           src("w_embed_row", mk), f"{v['w_embed_row']:,} B x 8 x {pj:.4g} pJ/bit"))
        energy.append(line("mem_kv", f"KV cache read ({ctx:,} tokens) and written (1 token), {where}", kv_traffic * 8 * pj * 1e-9,
                           "mJ/token", "arithmetic", src("w_kv_tok", mk), f"{kv_traffic:,.0f} B x 8 x {pj:.4g} pJ/bit; a write costs a read"))
        energy.append(line("mem_state", f"DeltaNet state read and written, {where}", v["w_state_rw"] * 8 * pj * 1e-9, "mJ/token",
                           "arithmetic", src("w_state_rw", mk), f"{v['w_state_rw']:,} B x 8 x {pj:.4g} pJ/bit; a write costs a read"))
        # ------------------------------------------------------------------ moving bits on chip (mJ per token)
        if pid != "D1":
            g = geometry
            if not fixed:
                tile_b = v["w_wbytes"] / lanes
                tile_a = tile_b / sram_b_per_mm2
                side = math.sqrt(tile_a)
                g.append(line("tile_bytes", "SRAM tile per lane: its share of the ternary weights", tile_b, "B", "arithmetic",
                              src("w_wbytes", "w_ops", "lane_R1_period"), f"weight bytes / {lanes} lanes"))
                g.append(line("tile_area", "area of one tile", tile_a, "mm2", "arithmetic", src("w_wbytes", "sram_shipped"),
                              "tile bytes / shipped-product density"))
                g.append(line("tile_side", "side of one tile (square)", side, "mm", "arithmetic", src("w_wbytes", "sram_shipped"), "sqrt(tile area)"))
                g.append(line("weight_distance", "average distance a weight bit travels to its lane", side / 2, "mm", "arithmetic",
                              src("w_wbytes", "sram_shipped"), "half the side of one tile, the lane at its centre"))
                g.append(line("bcast_len", "wire length of one broadcast tree over all tiles", lanes * side, "mm", "arithmetic",
                              src("w_wbytes", "sram_shipped"), f"{lanes} tiles x one tile side"))
                energy.append(line("dist_weights", "weights and full-precision tensors moved from the banks of a tile to its lane",
                                   v["w_streamed"] * 8 * wire * side / 2 * 1e-9, "mJ/token", "arithmetic",
                                   src("w_streamed", "wire_pj_bit_mm", "sram_shipped"),
                                   f"{v['w_streamed']:,} B x 8 x {wire * 1e3:.1f} fJ/bit/mm x {side / 2:.2f} mm"))
                energy.append(line("dist_act", "activation vectors broadcast to every lane (int8)",
                                   v["w_act_values"] * 8 * wire * lanes * side * 1e-9, "mJ/token", "arithmetic",
                                   src("w_act_values", "wire_pj_bit_mm", "sram_shipped"),
                                   f"{v['w_act_values']:,} values x 8 bit x {wire * 1e3:.1f} fJ/bit/mm x {lanes * side:,.0f} mm of tree"))
            else:
                pitch = math.sqrt(a_lane_used) * 1e-3
                g.append(line("lane_pitch", "pitch of one fixed lane (square)", pitch, "mm", "arithmetic",
                              src(*[f"lane_{d}_area" for d in F_LANES]), f"sqrt({a_lane_used:.1f} um2)"))
                energy.append(line("dist_act", "activations run past the fixed lanes (int8): each column of lanes takes its 128 inputs",
                                   v["w_ops"] * 8 * wire * pitch * 1e-9, "mJ/token", "arithmetic",
                                   src("w_ops", "wire_pj_bit_mm", *[f"lane_{d}_area" for d in F_LANES]),
                                   f"weight terms x 8 bit x {wire * 1e3:.1f} fJ/bit/mm x {pitch * 1e3:.1f} um: a bundle of 128 x 8 wires runs "
                                   "the length of a column of lanes, one lane pitch per lane"))
            kv_side = math.sqrt(kv_bytes / n_mac_att / sram_b_per_mm2)
            st_side = math.sqrt(state_bytes / n_mac_state / sram_b_per_mm2)
            g.append(line("dist_kv", "average distance a KV bit travels: half the side of the KV tile of one attention MAC unit", kv_side / 2,
                          "mm", "arithmetic", src("w_kv_tok", "w_att", "mac_period", "sram_shipped"), f"KV bytes / {n_mac_att} units, square, half side"))
            g.append(line("dist_state", "average distance a state bit travels: half the side of the state tile of one state MAC unit", st_side / 2,
                          "mm", "arithmetic", src("w_state_bytes", "w_state", "mac_period", "sram_shipped"), f"state bytes / {n_mac_state} units, square, half side"))
            energy.append(line("dist_kv_state", "KV cache and DeltaNet state moved between their tiles and their MAC units",
                               (kv_traffic * kv_side / 2 + v["w_state_rw"] * st_side / 2) * 8 * wire * 1e-9, "mJ/token", "arithmetic",
                               src("w_kv_tok", "w_state_rw", "wire_pj_bit_mm", "sram_shipped"),
                               f"({kv_traffic:,.0f} B x {kv_side / 2:.3f} mm + {v['w_state_rw']:,} B x {st_side / 2:.3f} mm) x 8 x {wire * 1e3:.1f} fJ/bit/mm"))
        # ------------------------------------------------------------------ area (mm2, on the logic dies)
        if fixed:
            a_mean = statistics.mean(F_r)
            area.append(line("lanes", "fixed lanes without input registers (mean of F0..F7)", lanes * a_mean * 1e-6, "mm2", "arithmetic",
                             src("w_ops", *[f"lane_{d}_area" for d in F_LANES], *[f"lane_{d}_seq_area" for d in F_LANES]),
                             f"lanes x {a_mean:.1f} um2: measured cell area - sequential area; the inputs come from registers shared "
                             "across the lanes, and no sum registers are added (nothing in the data needs them: a lane computes once per token)",
                             spread={"min": lanes * min(F_r) * 1e-6, "max": lanes * max(F_r) * 1e-6,
                                     "per_weight_um2": {"min": min(F_r) / 128, "mean": a_mean / 128, "max": max(F_r) / 128}},
                             as_measured=lanes * statistics.mean(F_a) * 1e-6,
                             sum_registers=lanes * statistics.mean(n * a for n, a in zip(F_sum_ff, F_ff_area)) * 1e-6,
                             evidence_detail="D3: measured, adjusted (registers removed)"))
        else:
            area.append(line("lanes", "lanes R1", lanes * v["lane_R1_area"] * 1e-6, "mm2", "arithmetic", src("w_ops", "lane_R1_period", "lane_R1_area"),
                             f"{lanes} x {v['lane_R1_area']:.1f} um2"))
        if pid != "D1":
            wb = v["w_fp"] if fixed else v["w_streamed"]
            dens = f"{sram_b_per_mm2 / 1e6:.4g} MB/mm2 (shipped-product density)"
            area.append(line("sram_weights", "SRAM: full-precision tensors only" if fixed else "SRAM: weights and full-precision tensors",
                             wb / sram_b_per_mm2, "mm2", "arithmetic", src("w_fp" if fixed else "w_streamed", "sram_shipped"),
                             f"{wb:,} B / {dens}", lower_bound=wb * 8 / sram_bits_per_mm2))
            area.append(line("sram_embed", "SRAM: token embedding table", embed / sram_b_per_mm2, "mm2", "arithmetic",
                             src("w_embed_bytes", "sram_shipped"), f"{embed:,} B / {dens}", lower_bound=embed * 8 / sram_bits_per_mm2))
            area.append(line("sram_kv_state", f"SRAM: KV cache at {ctx:,} tokens and DeltaNet state", (kv_bytes + state_bytes) / sram_b_per_mm2,
                             "mm2", "arithmetic", src("w_kv_tok", "w_state_bytes", "sram_shipped"),
                             f"{kv_bytes + state_bytes:,.0f} B / {dens}", lower_bound=(kv_bytes + state_bytes) * 8 / sram_bits_per_mm2))
        area.append(line("hadamard", "Hadamard unit(s), N = 1024", n_had * v["fwht1024_pairs"] * v["fwht1024_area_per_pair"] * 1e-6, "mm2",
                         "estimated", src("fwht1024_area_per_pair", "fwht1024_pairs"), f"{n_had} x 512 pairs x {v['fwht1024_area_per_pair']:.1f} um2"))
        area.append(line("mult", "scale multipliers", n_mult * v["mult_area"] * 1e-6, "mm2", "arithmetic", src("w_scale", "mult_period", "mult_area"),
                         f"{n_mult} x {v['mult_area']:.1f} um2"))
        area.append(line("mac", "attention and state MAC units", (n_mac_att + n_mac_state) * v["mac_area"] * 1e-6, "mm2", "arithmetic",
                         src("w_att", "w_state", "mac_period", "mac_area"), f"({n_mac_att} + {n_mac_state}) x {v['mac_area']:.1f} um2"))
        e_total = sum(x["value"] for x in energy)
        a_total = sum(x["value"] for x in area)
        a_lower = sum(x.get("lower_bound", x["value"]) for x in area)
        est_e = sum(x["value"] for x in energy if x["evidence"] == "estimated")
        est_a = sum(x["value"] for x in area if x["evidence"] == "estimated")
        on_die_e = e_total - (sum(x["value"] for x in energy if x["key"].startswith("mem_")) if pid == "D1" else 0)
        points[pid] = {"time": time, "geometry": geometry, "energy": energy, "area": area,
                       "energy_total": {"value": e_total, "unit": "mJ/token", "evidence": "estimated" if est_e else "arithmetic"},
                       "area_total": {"value": a_total, "unit": "mm2", "evidence": "estimated" if est_a else "arithmetic"},
                       "area_lower_bound": {"value": a_lower, "unit": "mm2", "evidence": "estimated" if est_a else "arithmetic",
                                            "note": "the same lines with SRAM at the bit-cell area (no periphery, no logic)"},
                       "estimated_share": {"energy": est_e / e_total, "area": est_a / a_total},
                       "power_w": {"total": e_total * 1e-3 * T, "on_logic_dies": on_die_e * 1e-3 * T},
                       "_lanes": lanes, "_period": period}
    points["D1"]["name"] = "weights in HBM"
    points["D1"]["lane_choice"] = ("R1, because HBM holds the PTQ1_0 bytes as the file stores them (28 bytes per 128 weights) and R1 "
                                   "takes those bytes and unpacks them in its measured area and energy. R2 takes two-bit codes, which "
                                   "would need 34 bytes per group (PQ2_0) from HBM, or an unpacker that was not laid out.")
    points["D2"]["name"] = "weights in on-die SRAM"
    points["D2"]["lane_choice"] = ("R1, for the same reason: SRAM holding PTQ1_0 bytes needs 1.75 bits per weight against 2.125 for "
                                   "two-bit codes, and SRAM is almost all of the area. The lanes are spread over the SRAM, each reading "
                                   "its own share of the weights from nearby banks.")
    points["D3"]["name"] = "weights fixed as logic"
    points["D3"]["lane_choice"] = ("F0..F7: eight lanes each hard-wired to one real group of 128 weights; the table uses their mean and gives the spread, "
                                   "with each lane's own input registers removed from its area and leakage.")
    checks = first_order_checks(points, I, cfg, T)
    out = {
        "label": "arithmetic on measured blocks and cited constants; no simulator, no fitted model",
        "framing": {"tokens_per_s": T, "context_tokens": ctx, "batch": 1, "kv_cache": "FP16",
                    "choice": "tokens/s is chosen and the same for all three points; the table gives the lanes and units that rate needs",
                    "memory_placement": ("D1 keeps the KV cache, the DeltaNet state and the embedding table in HBM with the weights; "
                                         "D2 and D3 keep them in on-die SRAM"),
                    "energy_basis": "power x period from gate-level activity of the routed netlist (with the port buffers the flow adds), real activations for the lanes, the real scale operands for the multiplier, Gaussian operands for the MAC and the Hadamard unit"},
        "evidence_notes": {
            "asap7": "Every measured block is laid out in ASAP7, a predictive 7 nm kit (asap7-2016), not a foundry process.",
            "power": "Power is from zero-delay gate-level simulation of the routed netlists: functional transitions only, no glitches.",
            "cell_area": "Logic area is cell area without fill and tap cells, at the utilization each layout reached; a die would be larger.",
            "sram_area": ("SRAM area uses the density of a shipped product, Cerebras WSE-3 at 5 nm (44 GB of SRAM on 46,225 mm2, "
                          "cores and fabric included, cerebras-wse3-hc2024). Bit cells alone (tsmc-n5-sram-isscc2020) give the lower bound shown beside each die count."),
        },
        "inputs": I,
        "points": {k: {kk: vv for kk, vv in p.items() if not kk.startswith("_")} for k, p in points.items()},
        "checks": checks,
        "what_ifs": what_ifs(points, I, cfg, T, sram_b_per_mm2),
        "not_included": NOT_INCLUDED,
    }
    out["batching"] = batching(points, cfg)
    out["predictions"] = predictions(points, I, cfg)
    return out


def first_order_checks(points, I, cfg, T) -> dict:
    v = {k: x["value"] for k, x in I.items()}
    reticle = v["reticle"]
    limit = cfg["power_density_limit_w_per_mm2"]["value"]
    out = {"reticle_mm2": reticle, "reticle_source": I["reticle"]["source"],
           "power_density_limit_w_per_mm2": limit, "power_density_limit_source": "assumption"}
    for pid, p in points.items():
        a = p["area_total"]["value"]
        dies = int(math.ceil(a / reticle))
        a_lo = p["area_lower_bound"]["value"]
        pw = p["power_w"]["on_logic_dies"]
        dens = pw / a
        c = {"area_mm2": a, "dies": dies, "die_rule": "ceil(counted area / one exposure field); full fields, no yield, no spacing",
             "area_lower_bound_mm2": a_lo, "dies_lower_bound": int(math.ceil(a_lo / reticle)),
             "power_on_logic_dies_w": pw, "power_density_w_per_mm2": dens}
        if pid == "D1":
            stacks = next(x["value"] for x in p["time"] if x["key"] == "hbm_stacks")
            hbm_w = p["power_w"]["total"] - pw
            c.update({"hbm_stacks": stacks, "power_in_hbm_w": hbm_w, "power_per_stack_w": hbm_w / stacks,
                      "spread_area_for_limit_mm2": pw / limit})
            if dens > limit:
                c["verdict"] = "flagged"
                c["reason"] = (f"The counted cells are {a:.2f} mm2 at {dens:.1f} W/mm2, above the {limit:g} W/mm2 assumption; "
                               f"spread over {pw / limit:.0f} mm2 or more they are not. The die of a chip with {stacks} HBM stacks "
                               "is set by the HBM interfaces and I/O, which are not counted. Plausible to package as one logic die "
                               f"and {stacks} stacks, if the logic is spread out.")
            else:
                c["verdict"] = "plausible"
                c["reason"] = f"One logic die and {stacks} HBM stacks"
        elif pid == "D2":
            wse = v["wse3_area"]
            c["verdict"] = "plausible" if a <= wse and dens <= limit else "negative"
            c["reason"] = (f"{dies} reticle fields of SRAM and lanes ({a:,.0f} mm2, {a / wse:.2f} of the silicon of the largest chip shipped, "
                           f"Cerebras WSE-3) at {dens:.3f} W/mm2: a multi-die or wafer-scale part. The links between the dies are not counted"
                           if c["verdict"] == "plausible" else f"{dies} dies ({a:,.0f} mm2) at {dens:.3f} W/mm2")
        else:
            ln = next(x for x in p["area"] if x["key"] == "lanes")
            lk = next(x for x in p["energy"] if x["key"] == "lane_leak")
            a_meas = a - ln["value"] + ln["as_measured"]
            c.update({"area_as_measured_mm2": a_meas, "dies_as_measured": int(math.ceil(a_meas / reticle)),
                      "as_measured_note": "the same count with the lanes as laid out, each registering its own inputs and sums",
                      "dies_with_sum_registers": int(math.ceil((a + ln["sum_registers"]) / reticle)),
                      "sum_registers_mm2": ln["sum_registers"],
                      "leak_w": lk["value"] * 1e-3 * T, "leak_as_measured_w": lk["as_measured"] * 1e-3 * T})
            c["verdict"] = "negative"
            c["reason"] = (f"{dies} reticle-sized dies of fixed logic for one model ({a:,.0f} mm2, {a / v['wse3_area']:.1f} times the silicon "
                           f"of Cerebras WSE-3, the largest chip shipped); power density is low ({dens:.4f} W/mm2), and the idle leakage of "
                           f"the hard-wired lanes is {next(x['value'] for x in p['energy'] if x['key'] == 'lane_leak') * 1e-3 * T:.0f} W whatever the rate")
        out[pid] = c
    return out


def what_ifs(points, I, cfg, T, sram_b_per_mm2) -> list:
    """The second source of a constant where two disagree, and layouts the table does not use. Never in the headline."""
    v = {k: x["value"] for k, x in I.items()}
    out = []
    # 1 and 2. HBM energy per bit: the ETH Zurich model instead of the HBM2 figure
    hb = cfg["hbm_energy_pj_per_bit"]
    p = points["D1"]
    mem = sum(x["value"] for x in p["energy"] if x["key"].startswith("mem_"))
    for k in ("what_if", "what_if_2"):
        alt = p["energy_total"]["value"] - mem + mem * hb[k]["value"] / hb["value"]
        out.append({"what": f"D1 with HBM at {hb[k]['value']} pJ/bit instead of {hb['value']}", "source": hb[k]["src"],
                    "note": hb[k]["note"], "line": "D1 energy total", "base": p["energy_total"]["value"], "what_if": alt, "unit": "mJ/token"})
    # 3. SRAM macro density (bit cells and periphery, no logic) instead of the shipped-product density
    sb = cfg["sram_bitcell_um2"]
    p = points["D2"]
    sram = sum(x["value"] for x in p["area"] if x["key"].startswith("sram_"))
    alt = p["area_total"]["value"] - sram + sram * sram_b_per_mm2 / (sb["what_if"]["value_mbit_per_mm2"] * 1e6 / 8)
    out.append({"what": f"D2 with SRAM at the macro density {sb['what_if']['value_mbit_per_mm2']} Mbit/mm2 (no logic) instead of the shipped-product density",
                "source": sb["what_if"]["src"], "note": sb["what_if"]["note"], "line": "D2 area total",
                "base": p["area_total"]["value"], "what_if": alt, "unit": "mm2",
                "dies_base": int(math.ceil(p["area_total"]["value"] / v["reticle"])), "dies_what_if": int(math.ceil(alt / v["reticle"]))})
    # 4. D2 with the lanes in one place instead of tiled
    p = points["D2"]
    wl_b = v["w_streamed"]
    side = math.sqrt(wl_b / sram_b_per_mm2)
    tiled = next(x["value"] for x in p["energy"] if x["key"] == "dist_weights")
    central = wl_b * 8 * v["wire_pj_bit_mm"] * side / 3 * 1e-9
    out.append({"what": f"D2 with all lanes in one place: weights travel a third of the side of the square that holds them ({side / 3:.1f} mm), not half a tile side",
                "source": "dally-cacm2022", "note": "die crossings not counted; shows why D2 has to be tiled", "line": "D2 weight distribution",
                "base": tiled, "what_if": central, "unit": "mJ/token",
                "total_base": p["energy_total"]["value"], "total_what_if": p["energy_total"]["value"] - tiled + central})
    return out


def batching(points, cfg) -> dict:
    """What-if: B requests decoded together share one read of the weights (and its wires); the KV cache, the state,
    the embedding row, the activations and the arithmetic are per token. Plain arithmetic; the headline stays at batch 1."""
    shared = {"D1": ("mem_weights",), "D2": ("mem_weights", "dist_weights")}
    rows = []
    for pid, keys in shared.items():
        p = points[pid]
        w = sum(x["value"] for x in p["energy"] if x["key"] in keys)
        tot = p["energy_total"]["value"]
        for b in cfg["batch_what_if"]:
            rows.append({"point": pid, "batch": b, "shared_lines": list(keys), "weight_energy": w / b,
                         "energy_total": tot - w + w / b, "unit": "mJ/token"})
    return {"note": "the weight read (and in D2 the wires from the banks to the lanes) is shared by the batch; the KV cache, "
                    "state, embedding row, activation broadcast and arithmetic are not. Same total rate, so the same lanes",
            "why_batch_1": "the study is about single-stream decode: one request, one token at a time",
            "rows": rows}


NOT_INCLUDED = [
    {"what": "the DeltaNet block in fixed point", "why": "not designed; its state multiplies are costed with the 16-bit MAC"},
    {"what": "whole-model numerics", "why": "no check that 16-bit integer MACs and the integer Hadamard unit keep the model's output"},
    {"what": "the vision tower", "why": "text only"},
    {"what": "prefill", "why": "decode only, batch 1"},
    {"what": "interconnect between dies", "why": "not designed; D2 and D3 need it, and the distribution and broadcast lines count no die crossings"},
    {"what": "gathering the output vectors from the lanes", "why": "the reduction across a row is not laid out, so the width and place of the outputs are not fixed"},
    {"what": "wires from the HBM interface to the lanes in D1", "why": "the logic die is sized by its HBM interfaces, which are not laid out, so the distance is unknown"},
    {"what": "control", "why": "no sequencer, address generation or scheduling logic was laid out"},
    {"what": "clock tree beyond the lane layouts", "why": "only the clock buffers inside each measured block are counted"},
    {"what": "I/O", "why": "no HBM interface, pads or chip-to-chip links; the HBM energy per bit covers the whole access, its I/O included, so part of it is spent in the PHY on the logic die"},
    {"what": "test", "why": "no scan or built-in self-test"},
    {"what": "the reduction of group sums across a row and the output accumulation", "why": "each lane gives four sums of 32 weights; adding them across the groups of a row was not laid out"},
    {"what": "normalization, softmax, SiLU, RoPE, the sigmoid gates and the 1.1M MLP gate multiplies", "why": "elementwise work, not laid out"},
    {"what": "the DeltaNet convolution state", "why": "small next to the lines shown (1.5M values)"},
    {"what": "the shared column registers that D3 assumes", "why": "the headline D3 lane drops its own input registers on the assumption that registers shared by each column of lanes hold the inputs; those shared registers are neither laid out nor counted in area, energy or leakage"},
    {"what": "the multiplies of the full-precision ssm_alpha and ssm_beta matrices", "why": "48 of each, 5120 x 48, F32: 23.6M weights multiplied every token. Their bytes are read in the memory lines, but their multiplies are not costed"},
    {"what": "SRAM leakage", "why": "we found no primary source for SRAM leakage per bit at 7 nm or 5 nm. Leaving it out favours D2, which holds about six times as many SRAM bytes as D3; D3's lane leakage is counted"},
    {"what": "leakage of idle multipliers and of the Hadamard unit", "why": "units are sized to be busy at the chosen rate; only the idle fixed lanes of D3 are costed"},
    {"what": "the draft head", "why": "plain decoding"},
]


def predictions(points, I, cfg) -> dict:
    """Predicted against obtained for each frozen prediction this step can test. Reads
    data/preregistration.yaml; never writes results/predictions.json."""
    import yaml
    pre = {p["id"]: p for p in yaml.safe_load((ROOT / "data" / "preregistration.yaml").read_text())["predictions"]}
    v = {k: x["value"] for k, x in I.items()}
    F = F_LANES

    def e(pid, key):
        return next(x["value"] for x in points[pid]["energy"] if x["key"] == key)

    def arith(pid):
        return sum(e(pid, k) for k in ARITH)

    rows = []

    def add(pid_, obtained, how, evidence, alt=None):
        p = pre[pid_]
        lo, hi = float(p["low"]), float(p["high"])
        verdict = "inside" if lo <= obtained <= hi else ("above" if obtained > hi else "below")
        r = {"id": pid_, "claim": p["claim"], "unit": p["unit"], "central": float(p["central"]), "low": lo, "high": hi,
             "obtained": obtained, "verdict": verdict, "how": how, "evidence": evidence}
        if alt:
            r["also"] = alt
        rows.append(r)

    def share(pid, key):
        return e(pid, key) / arith(pid)

    def alt_share(key):
        return {"with fixed lanes (D3)": share("D3", key)}

    nonter = lambda pid: 1 - e(pid, "lanes") / arith(pid)                                  # noqa: E731
    add("P22", nonter("D2"), "(scale, 5 per group, + Hadamard + attention + state) / (those + ternary lanes R1), 8,192 tokens; memory and leakage excluded",
        "estimated", {"with fixed lanes (D3)": nonter("D3")})
    cross = lambda pid: e(pid, "lanes") * 1e-3 / (v["w_att_per_ctx"] * v["mac_energy"] * 1e-15)  # noqa: E731
    add("P23", cross("D2"), "ternary lane energy R1 / (attention MACs per context token x MAC energy)", "arithmetic",
        {"with fixed lanes (D3)": cross("D3")})
    add("P24", share("D2", "state"), "state / arithmetic energy, lanes R1, 8,192 tokens", "estimated", alt_share("state"))
    add("P25", share("D2", "hadamard"), "Hadamard / arithmetic energy, lanes R1, 8,192 tokens; N = 1024 estimated", "estimated", alt_share("hadamard"))
    f_area = statistics.mean(v[f"lane_{d}_area"] for d in F)
    add("P28", f_area / v["lane_R2_area"], "mean cell area of F0..F7 / cell area of R2", "measured",
        {"against R1": f_area / v["lane_R1_area"], "F min / R2": min(v[f"lane_{d}_area"] for d in F) / v["lane_R2_area"],
         "F max / R2": max(v[f"lane_{d}_area"] for d in F) / v["lane_R2_area"]})
    add("P29", 128 / f_area, "128 weights / mean cell area of F0..F7 (um2), = million weights per mm2", "measured",
        {"F0..F7 min": 128 / max(v[f"lane_{d}_area"] for d in F), "F0..F7 max": 128 / min(v[f"lane_{d}_area"] for d in F),
         "without input registers": 128 / statistics.mean(v[f"lane_{d}_area"] - v[f"lane_{d}_seq_area"] for d in F)})
    add("P30", points["D2"]["area_total"]["value"] / points["D3"]["area_total"]["value"],
        "D2 area total / D3 area total, SRAM at the shipped-product density", "estimated",
        {"SRAM at bit cells only": points["D2"]["area_lower_bound"]["value"] / points["D3"]["area_lower_bound"]["value"]})
    add("P31", int(math.ceil(points["D2"]["area_total"]["value"] / v["reticle"])),
        "ceil(D2 area total / one exposure field), SRAM at the shipped-product density", "estimated",
        {"SRAM at bit cells only (lower bound)": int(math.ceil(points["D2"]["area_lower_bound"]["value"] / v["reticle"]))})
    add("P32", v["lane_R2_energy"], "R2 energy per weight, real activations", "measured", {"R1": v["lane_R1_energy"]})
    add("P33", statistics.mean(v[f"lane_{d}_energy"] for d in F), "mean of F0..F7 energy per weight, real activations", "measured",
        {"F0..F7 min": min(v[f"lane_{d}_energy"] for d in F), "F0..F7 max": max(v[f"lane_{d}_energy"] for d in F)})
    add("P34", v["lane_R2_period"], "R2 clock period: the smallest that closed among those tried (10 ps grid, at most 5 runs)", "measured", {"R1": v["lane_R1_period"]})
    add("P35", v["mult_energy_uniform"] / v["lane_R2_energy"], "mult_s16x16 energy, uniform operands / R2 energy per weight", "measured",
        {"real scale operands / R2": v["mult_energy_scale"] / v["lane_R2_energy"]})
    # Does a verdict depend on the N = 1024 Hadamard estimate? Recompute with the estimated part removed (x0)
    # and ten times larger (x10); a verdict that holds at both cannot be changed by the estimate.
    def had_area(pid):
        return next(x["value"] for x in points[pid]["area"] if x["key"] == "hadamard")

    def with_h(pid_, h):
        def eh(pid, key):
            return e(pid, key) * (h if key == "hadamard" else 1)

        def ah(pid):
            return sum(eh(pid, k) for k in ARITH)

        def area(pid):
            return points[pid]["area_total"]["value"] + (h - 1) * had_area(pid)
        return {"P22": lambda: 1 - eh("D2", "lanes") / ah("D2"), "P24": lambda: eh("D2", "state") / ah("D2"),
                "P25": lambda: eh("D2", "hadamard") / ah("D2"), "P30": lambda: area("D2") / area("D3"),
                "P31": lambda: int(math.ceil(area("D2") / v["reticle"]))}[pid_]()

    for r in rows:
        if r["evidence"] != "estimated":
            continue
        test = {}
        for h in (0, 10):
            o = with_h(r["id"], h)
            test[f"x{h}"] = "inside" if r["low"] <= o <= r["high"] else ("above" if o > r["high"] else "below")
        r["estimate_test"] = test
        r["depends_on_estimate"] = any(x != r["verdict"] for x in test.values())
    tested = {r["id"] for r in rows}
    why = {
        "P13": "the table fixes tokens/s and sizes the HBM to it; an achieved speed needs an efficiency we do not model",
        "P15": "the table fixes tokens/s; D2's own speed needs a model of the layer chain",
        "P18": "the table fixes tokens/s for all three points",
        "P26": "the table holds context and tokens/s fixed; the ratio would only repeat the traffic arithmetic of the prediction's basis",
        "P39": "E2 is capped at 15 W; D3 here draws more than that in idle leakage alone, so it is not E2",
    }
    not_tested = []
    for pid_, p in pre.items():
        if pid_ in tested:
            continue
        reason = why.get(pid_)
        if reason is None:
            g = p["group"]
            if g in ("workload",):
                reason = "a workload or numerics experiment, not this step"
            elif g == "baseline" or pid_ in ("P14", "P16", "P17", "P27", "P36", "P37", "P38", "P40", "P41"):
                reason = "needs a GPU model or a ratio against a GPU; this step shows GPU figures only as published"
            elif pid_ in ("P20", "P21"):
                reason = "the draft head is not in this step"
            elif pid_ in ("P19",):
                reason = "the edge LPDDR point is not in this step"
            else:
                reason = "not in this step"
        not_tested.append({"id": pid_, "claim": p["claim"], "verdict": "not tested", "why": reason})
    return {"note": "frozen predictions from data/preregistration.yaml; results/predictions.json is not changed by this step",
            "tested": rows, "not_tested": not_tested,
            "inside": sum(r["verdict"] == "inside" for r in rows), "scored": len(rows)}


def main() -> dict:
    out = build()
    save_json(out, RESULTS / "budget.json")
    for pid, p in out["points"].items():
        print(f"{pid} {p['name']}: {p['energy_total']['value']:.3f} mJ/token, {p['area_total']['value']:.1f} mm2, "
              f"{out['checks'][pid]['dies']} dies, verdict {out['checks'][pid]['verdict']}")
    print(f"predictions: {out['predictions']['inside']} of {out['predictions']['scored']} tested are inside their range")
    return out


if __name__ == "__main__":
    main()
