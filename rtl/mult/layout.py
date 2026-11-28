#!/usr/bin/env python3
"""Place and route the multipliers and accumulators on ASAP7 and measure them. Writes results/mult.json.

    python rtl/mult/layout.py

The flow, the constraints, the clock search and the power method are those of the ternary lane
(rtl/lane/layout.py, flow/): flow/pnr_jobs.py places and routes each design at a relaxed clock and
tightens the clock until timing stops closing; the run at the smallest closing period is measured
with flow/power.py: area and timing from the flow's reports, gate-level runs of the routed netlist
compared with rtl/mult/ref.py, and power from OpenSTA, vectorless and from one VCD per stimulus.
The relaxed run is measured the same way ("relaxed_clock" in the JSON). Finished runs and
measurements are reused from $BONSAI_SCRATCH/orfs_work/<design>_p<period>, so a second call only
rewrites the JSON. A first call takes about an hour.

Needs Docker with the image openroad/orfs, Icarus, and, for the "scale" stimulus of mult_s16x16,
the weight file and data/activations/. The other stimuli are SYNTHETIC.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from rtl.mult import designs as D   # noqa: E402
from rtl.mult import ref            # noqa: E402
from rtl.mult import verify as V    # noqa: E402
import orfs                         # noqa: E402
import pnr_jobs                     # noqa: E402
import search_summary                 # noqa: E402
import power                        # noqa: E402
import simlib as S                  # noqa: E402

RESULT = ROOT / "results" / "mult.json"
SEED = 20261127
START_PS = {"mult_s16x16": 1200, "mult_s16x4": 800, "mac_s16x16": 1500, "mac_s16x4": 1000}   # relaxed clocks
MAX_RUNS = 8                        # the 16x16 designs still had 60 to 70 ps between closing and failing after 5
POWER_CLOCKS = 2048                 # clocks of every VCD run, one operation per clock
ROW = 256                           # terms per accumulator row in the VCD runs
SCOPE = "tb/dut/dut"                # the block inside flow/tb/tb_stream.sv and its wrapper
STIMULI = {"mult_s16x16": ("uniform", "scale"), "mult_s16x4": ("uniform",),
           "mac_s16x16": ("uniform", "gaussian"), "mac_s16x4": ("uniform", "gaussian")}
LANE = ROOT / "rtl" / "lane"
ACT_RUN = "adder_prompt"
SCALE_GROUPS_PER_TENSOR = POWER_CLOCKS // 16    # 128 groups of each of the four tensors, four sums each


def search() -> dict:
    """The clock search of every design, two at a time. The work directories are <design>_p<period>."""
    jobs = {n: (n, list(D.dut(n).sources), START_PS[n]) for n in D.NAMES}
    return pnr_jobs.tighten_all(jobs, {n: MAX_RUNS for n in D.NAMES})


def scale_operands() -> dict:
    """Operands of POWER_CLOCKS scale multiplies of the ternary lane, from real weights and real activations.

    a: the integer sum of one sub-block of 32 weights (rtl/lane/ref.py lane_sums), 14-bit signed.
    b: the 11-bit significand, with its leading one, of the FP16 scale of the 32 activations of that
       sub-block: the mantissa that a floating-point multiply of the sum by this scale would use.
    The groups are the first SCALE_GROUPS_PER_TENSOR of each tensor of the walk that rtl/lane/layout.py
    uses for the R lanes (stream and real_activations): group i of a weight row with group i of a
    token. The four sums of a group follow one another, one per clock."""
    sys.path.insert(0, str(LANE))               # the lane's modules are top-level modules of their own directory
    import layout as lane_layout                # noqa: E402
    import ref as lane_ref                      # noqa: E402
    import gen_fixed                            # noqa: E402
    weights = lane_ref.Weights()
    n = lane_layout.POWER_CLOCKS
    blocks = lane_layout.stream(weights, n, lane_layout.STREAM_ROW)
    x = lane_layout.real_activations("R2", weights)
    per = n // len(gen_fixed.TENSORS)
    z = np.load(lane_layout.ACT_DIR / f"{ACT_RUN}.lane.npz")
    assert lane_layout.ACT_RUN == ACT_RUN
    a, b = [], []
    for k, tensor in enumerate(gen_fixed.TENSORS):
        _, per_row, _ = weights.tensors[tensor]
        q, d = z[tensor + ":q"], z[tensor + ":d"]
        i = lane_layout.STREAM_ROW * per_row + np.arange(SCALE_GROUPS_PER_TENSOR)
        token, group = (i // per_row) % len(q), i % per_row
        keep = slice(k * per, k * per + SCALE_GROUPS_PER_TENSOR)
        # the scales are taken at the place the lane's own walk takes the activations from
        assert (q.reshape(len(q), per_row, lane_ref.GROUP)[token, group] == x[keep]).all()
        a.append(lane_ref.lane_sums(lane_ref.unpack(blocks[keep]), x[keep]))
        b.append(ref.fp16_significand(d.reshape(len(d), per_row, lane_ref.NSUB)[token, group]))
    a, b = np.concatenate(a).reshape(-1).astype(np.int64), np.concatenate(b).reshape(-1)
    assert len(a) == POWER_CLOCKS and a.min() >= lane_ref.SUM_MIN and a.max() <= lane_ref.SUM_MAX
    return {"a": a, "b": b, "weight_file": weights.source["file"], "weight_file_revision": weights.source["revision"],
            "tensors": list(gen_fixed.TENSORS), "first_row": lane_layout.STREAM_ROW}


def stimulus(name: str, kind: str, scale: dict | None):
    """(a, b, clear) of one VCD run: POWER_CLOCKS operations; accumulators in rows of ROW terms."""
    rng = np.random.default_rng([SEED, D.NAMES.index(name), ("uniform", "gaussian", "scale").index(kind)])
    clear = V.row_starts([ROW] * (POWER_CLOCKS // ROW)) if D.is_mac(name) else None
    if kind == "scale":
        return scale["a"], scale["b"], clear
    a, b = (V.uniform if kind == "uniform" else V.gaussian)(rng, name, POWER_CLOCKS)
    return a, b, clear


def check_vectors(name: str):
    """(a, b, clear) of the gate-level run without VCD: the corner values of verify.py."""
    ca, cb = V.corner_pairs(name)
    if not D.is_mac(name):
        return ca, cb, None
    return (np.concatenate([ca, np.repeat(ca, ROW)]), np.concatenate([cb, np.repeat(cb, ROW)]),
            np.concatenate([np.ones(len(ca), np.int64), V.row_starts([ROW] * len(ca))]))


def measure(name: str, period: float, scale: dict | None) -> dict:
    """Gate-level checks and OpenSTA power of one routed design; cached next to the run."""
    tag = pnr_jobs.tag_of(name, period)
    dut = D.dut(name)
    runs = {k: stimulus(name, k, scale) for k in STIMULI[name]}
    runs["corners"] = check_vectors(name)
    din = {k: D.words(name, *v) for k, v in runs.items()}
    netlist = orfs.stage_dir(tag, "results") / "6_final.v"
    key = hashlib.sha256(b"".join(d.tobytes() for d in din.values()) + netlist.read_bytes()).hexdigest()
    cache = orfs.WORK / tag / "power" / "measure.json"
    if cache.exists() and json.loads(cache.read_text())["key"] == key:
        return json.loads(cache.read_text())
    t0 = time.time()
    gate = {}
    for k, (a, b, clear) in runs.items():
        vcd = None if k == "corners" else orfs.WORK / tag / "power" / f"{k}.vcd"
        out, known = power.gate_sim(tag, dut, din[k], period, vcd)
        gate[k] = {"vectors": len(a), "mismatches": int(((D.value(name, out) != V.expected(name, a, b, clear)) | ~known).sum())}
    sta = power.sta(tag, {k: SCOPE for k in STIMULI[name]})
    for k in STIMULI[name]:
        (orfs.WORK / tag / "power" / f"{k}.vcd").unlink()
        gate[k]["vcd_pins"] = sta["vcd"][k]["pins_annotated"]
    res = {"key": key, "sta": sta, "gate_level": gate, "measure_seconds": round(time.time() - t0, 1)}
    cache.write_text(json.dumps(res, indent=1) + "\n")
    return res


FAMILIES = (("full_adder", r"^FA"), ("half_adder", r"^HA"), ("majority", r"^MAJ"), ("xor_xnor", r"^XN?OR"),
            ("flip_flop", r"^DFF|^SDF"), ("buffer", r"^BUF|^HB|^CKBUF"), ("inverter", r"^INV|^CKINV"),
            ("and_or_nand_nor", r"^(AND|OR|NAND|NOR)\d"), ("and_or_compound", r"^(AO|OA|AOI|OAI|A2O|O2A)\d"),
            ("tie", r"^TIE"), ("tap_and_fill", r"^TAPCELL|^FILLER|^DECAP"))


def families(cells_by_type: dict) -> dict:
    """The instances of the routed netlist by kind of cell; every cell type is in exactly one kind."""
    out = {k: 0 for k, _ in FAMILIES} | {"other": 0}
    for cell, n in cells_by_type.items():
        out[next((k for k, pat in FAMILIES if re.match(pat, cell)), "other")] += n
    return out


def synthesis(tag: str) -> dict:
    """What the synthesis log says was done to the `*` and `+`: the passes that ran, by name."""
    log = (orfs.stage_dir(tag, "logs") / "1_2_yosys.log").read_text()
    return {"alumacc_pass_ran": "Executing ALUMACC pass" in log, "booth_pass_ran": "Executing BOOTH pass" in log,
            "extract_fa_pass_ran": "Executing EXTRACT_FA pass" in log,
            "carry_lookahead_map": "lcu_kogge_stone.v" if "lcu_kogge_stone.v" in log else "the default of Yosys",
            "adder_cell_map": "cells_adders_R.v" if "cells_adders_R.v" in log else "none"}


def measured(name: str, run: dict, scale: dict | None) -> dict:
    """Every figure of one routed run: the flow's reports, OpenSTA, power, energy, the gate-level checks."""
    period = run["clock_period_ps"]
    tag = pnr_jobs.tag_of(name, period)
    m = measure(name, period, scale)
    sta = m["sta"]
    table = lambda p: {g: p[g]["total_w"] for g in ("sequential", "combinational", "clock", "total")} | {  # noqa: E731
        "internal": p["total"]["internal_w"], "switching": p["total"]["switching_w"], "leakage": p["total"]["leakage_w"]}
    energy = lambda watts: {"per_operation_fj": watts * period * 1e3}  # noqa: E731  one operation per clock; 1 W x 1 ps is 1 pJ
    out = {k: run[k] for k in (
        "clock_period_ps", "setup_slack_ps", "hold_slack_ps", "timing_closed", "cell_area_um2", "sequential_area_um2",
        "combinational_area_um2", "repair_buffer_area_um2", "area_by_class_um2", "cells", "sequential_cells", "cells_by_class",
        "cells_by_type", "core_area_um2", "die_area_um2", "utilization", "pins", "route_drc_violations",
        "flow_equivalence_check_passed", "route_wirelength_um", "synth_cell_area_um2", "synth_cells", "flow_seconds")}
    out["cells_by_kind"] = families(run["cells_by_type"])
    out["synthesis"] = synthesis(tag)
    out["opensta"] = {k: sta[k] for k in ("setup_slack_ps", "hold_slack_ps", "min_period_ps", "fmax_mhz", "critical_path")}
    out["power_vectorless_w"] = table(sta["vectorless"])
    out["energy_vectorless"] = energy(sta["vectorless"]["total"]["total_w"])
    out["stimuli"] = {}
    for k in STIMULI[name]:
        vcd = sta["vcd"][k]
        watts = vcd["power"]["total"]["total_w"]
        out["stimuli"][k] = {"power_vcd_w": table(vcd["power"]), "port_buffer_power_w": vcd["port_buffers_w"],
                             "energy_vcd": energy(watts),
                             "energy_vcd_without_port_buffers": energy(watts - vcd["port_buffers_w"]),
                             "gate_level": m["gate_level"][k]}
    out["gate_level_corners"] = m["gate_level"]["corners"]
    out["gate_level"] = {"vectors": sum(g["vectors"] for g in m["gate_level"].values()),
                         "mismatches": sum(g["mismatches"] for g in m["gate_level"].values())}
    out["measure_seconds"] = m["measure_seconds"]
    return out


def entry(name: str, found: dict, scale: dict | None) -> dict:
    """What results/mult.json holds for one design: the search, the run at the smallest closing period,
    and the first (relaxed) run of the search for comparison."""
    keep = ("clock_period_ps", "setup_slack_ps", "hold_slack_ps", "route_drc_violations", "closed", "min_period_ps",
            "cell_area_um2", "flow_seconds", "failed")
    kind, aw, bw, rw = D.SHAPE[name]
    out = {"module": name, "operation": f"a[{aw - 1}:0] * b[{bw - 1}:0] -> p[{rw - 1}:0]" if kind == "mult" else
           f"acc[{rw - 1}:0] <= (clear ? 0 : acc) + a[{aw - 1}:0] * b[{bw - 1}:0]",
           "search": [{k: r[k] for k in keep if k in r} for r in found["runs"]],
           "place_and_route_seconds": sum(r.get("flow_seconds", 0) for r in found["runs"])}
    if found["best_period_ps"] is None:
        return {**out, "failed": "no run closed timing; see the search"}
    best = next(r for r in found["runs"] if r["clock_period_ps"] == found["best_period_ps"] and "failed" not in r)
    out.update(measured(name, best, scale))
    out["relaxed_clock"] = measured(name, found["runs"][0], scale)
    return out


def libraries(tag: str) -> list:
    """Name and nominal conditions of the liberty files a run was timed with, read from the files."""
    cmd = (f"for b in /work/out/objects/binary_libs/{orfs.PLATFORM}/*.blib; do n=$(basename $b | sed 's/@.*//'); "
           f"zcat -f {orfs.PLATFORM_DIR}/lib/NLDM/$n.lib* | grep -m3 -E '^library|nom_voltage|nom_temperature' | tr -d ' \\n'; echo; done")
    return sorted(orfs.in_container(orfs.WORK / tag, cmd).stdout.split())


def main() -> None:
    t0 = time.time()
    found = search()
    scale = scale_operands()
    designs = {}
    for n in D.NAMES:
        d = designs[n] = entry(n, found[n], scale)
        if "failed" not in d:
            print(f"{n:12s} {d['clock_period_ps']:5.0f} ps  slack {d['setup_slack_ps']:+6.1f}  area {d['cell_area_um2']:7.1f} um2  " +
                  "  ".join(f"{k} {s['power_vcd_w']['total'] * 1e3:.4f} mW {s['energy_vcd']['per_operation_fj']:.1f} fJ/op"
                            for k, s in d["stimuli"].items()) +
                  f"  gate level {d['gate_level']['mismatches']} of {d['gate_level']['vectors']} wrong", flush=True)
    done = [n for n in D.NAMES if "failed" not in designs[n]]
    sa, sb = scale["a"], scale["b"]
    out = {
        "block": "signed multipliers and multiply-accumulate units with registered operands and result, one operation per clock",
        "designs_note": "mult_s16x16 and mult_s16x4 are products; mac_s16x16 (40-bit accumulator) and mac_s16x4 (28-bit) add "
                        "each product to a running sum that `clear` restarts. The multiplier is the `*` of SystemVerilog: "
                        "its structure is the synthesis tool's (cells_by_kind, cells_by_type and synthesis of each design)",
        "evidence": "post-route, open predictive kit; no silicon. Placed and routed cells with extracted parasitics",
        "compare_with": "results/lane.json: same flow, config.mk, SDC, corner, clock search and power method",
        "flow": {
            "what": "OpenROAD-flow-scripts in Docker: Yosys synthesis (flattened), floorplan, placement, clock tree, "
                    "global and detailed routing, parasitic extraction, OpenSTA",
            "config_mk": orfs.CONFIG, "constraint_sdc": orfs.SDC,
            "search": {"start_period_ps": START_PS, "max_runs": MAX_RUNS, "step_ps": pnr_jobs.STEP, "shrink": pnr_jobs.SHRINK,
                       "stop_gap": pnr_jobs.GAP, "closed_means": "setup and hold slack not negative and no routing violation",
                       "rule": pnr_jobs.__doc__.split("\n\n")[2].replace("\n", " ")},
            "libraries": libraries(pnr_jobs.tag_of(done[0], designs[done[0]]["clock_period_ps"])) if done else []},
        "tools": {**orfs.versions(), "verilator": S.tool_version(["verilator", "--version"]),
                  "icarus": S.tool_version(["iverilog", "-V"])},
        "stimulus": {
            "seed": SEED,
            "vcd_runs": f"{POWER_CLOCKS} clocks each, one operation per clock, new operands on every clock",
            "uniform": "SYNTHETIC, not from the model: both operands uniform random over their full range. Accumulators: "
                       f"rows of {ROW} terms",
            "gaussian": "SYNTHETIC, not from the model (accumulators only): a and b standard normal numbers, quantized to the "
                        "operand width with the largest magnitude of each 32 values mapped to full scale "
                        f"(ref.quantize_full_scale); rows of {ROW} terms",
            "scale": {
                "label": "real data (mult_s16x16 only): operands of the scale multiplies of the ternary lane",
                "a": "the integer sum of a sub-block of 32 ternary weights against 32 int8 activations (rtl/lane/ref.py "
                     "lane_sums), 14-bit signed, sign-extended to the 16-bit port",
                "b": "the 11-bit significand (1024 + the 10 fraction bits) of the FP16 scale of those 32 activations, a "
                     "positive integer on the 16-bit port",
                "walk": f"{SCALE_GROUPS_PER_TENSOR} consecutive groups from output row {scale['first_row']} of each of "
                        f"{', '.join(scale['tensors'])}, each weight group with the activation group at the same position "
                        "of a token, as the R lanes are driven in rtl/lane/layout.py; the four sums of a group on four "
                        "consecutive clocks",
                "weight_file": scale["weight_file"], "weight_file_revision": scale["weight_file_revision"],
                "activations": json.loads((ROOT / "data" / "activations" / f"{ACT_RUN}.source.json").read_text()),
                "a_range": [int(sa.min()), int(sa.max())], "a_mean_abs": float(np.abs(sa).mean()),
                "b_range": [int(sb.min()), int(sb.max())], "b_mean": float(sb.mean()),
                "limits": "one prompt. The product of the sum and the significand is one part of a floating-point scale "
                          "multiply; exponents, the weight scale, rounding and the float accumulation are not in this block"},
            "accumulator_rows": f"rows of {ROW} terms, clear = 1 with the first term of a row; a row of up to {ref.MAX_ROW} "
                                "terms cannot wrap the accumulator, so none of these runs wraps",
            "gate_level_corners": "no VCD: every corner value of a against every corner value of b (rtl/mult/verify.py); "
                                  f"accumulators also get each pair as a row of {ROW} equal terms",
            "gate_level_simulation": "Icarus, routed netlist, ASAP7 cell models without delays: functional transitions only, no glitches",
            "energy": "power x clock period, one operation per clock, in fJ per operation. An accumulator operation is one "
                      "multiply and one add into the running sum"},
        "designs": designs,
        "place_and_route_seconds_total": sum(d["place_and_route_seconds"] for d in designs.values()),
        "measure_seconds_total": sum(d.get("measure_seconds", 0) + d.get("relaxed_clock", {}).get("measure_seconds", 0)
                                     for d in designs.values()),
        "this_call_seconds": round(time.time() - t0, 1),
    }
    out["gate_level_note"] = search_summary.GATE_LEVEL_NOTES["mult"]
    RESULT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {RESULT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
