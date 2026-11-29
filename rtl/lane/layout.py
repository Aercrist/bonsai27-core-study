#!/usr/bin/env python3
"""Place and route the lane designs on ASAP7 and measure them. Writes results/lane.json.

    python rtl/lane/layout.py

For each design (R2, R1, F0 .. F7), flow/pnr_jobs.py places and routes it at a relaxed clock and then
tightens the clock until timing stops closing. The run at the smallest closing period is measured
with flow/power.py: area and timing from the flow's reports, two gate-level runs of the routed
netlist that are compared with rtl/lane/ref.py, and power from OpenSTA, vectorless and from the VCD
of the first gate-level run. The relaxed run is measured the same way, for comparison ("relaxed_clock"
in the JSON). Finished runs and measurements are reused from
$BONSAI_SCRATCH/orfs_work, so a second call only rewrites the JSON. A first call takes hours.

Needs Docker with the image openroad/orfs, Icarus, and the weight file: the R lanes are driven with a
stream of real groups. Power is measured twice: with SYNTHETIC activations (verify.synthetic_activations)
and, for the run at the smallest closing period, with activations dumped from a run of the model
(data/activations/, written by tools/activation_stats.py).
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import time

import numpy as np

if __package__ in (None, ""):   # run as a file (python3 path/to/script.py): put the repository root on the path
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from flow import orfs, pnr_jobs, power, search_summary  # noqa: E402
from flow import simlib as S                            # noqa: E402
from rtl.lane import designs as D, gen_fixed, ref        # noqa: E402
from rtl.lane import verify as V                        # noqa: E402

RESULT = D.ROOT / "results" / "lane.json"
SEED = 20261125
START_PS = {"R2": 1500, "R1": 2400}     # relaxed clock; the fixed lanes start at FIXED_START_PS
FIXED_START_PS = 1200
MAX_RUNS = {"R": 5, "F": 4}
POWER_CLOCKS = 2048                     # clocks of the VCD run
STREAM_ROW = 1000                       # the weight stream of an R lane starts at this output row of each tensor
SCOPE = "tb/dut/dut"                    # the block inside flow/tb/tb_stream.sv and its wrapper
ACT_RUN = "adder_prompt"                # the activation dump the "real" power run uses
ACT_DIR = D.ROOT / "data" / "activations"


def stream(weights: ref.Weights, n: int, first_row: int) -> np.ndarray:
    """n real groups in file order, a quarter from each tensor of the fixed lanes -> uint8 [n, 28]."""
    out = []
    for tensor in gen_fixed.TENSORS:
        _, per_row, _ = weights.tensors[tensor]
        i = first_row * per_row + np.arange(n // len(gen_fixed.TENSORS))
        out.append(weights.blocks(tensor, i // per_row, i % per_row))
    return np.concatenate(out)


def vectors(name: str, weights: ref.Weights | None):
    """(x, blocks) of the VCD run and of the second gate-level run of a design."""
    rng = np.random.default_rng(SEED)
    x_power = V.synthetic_activations(rng, POWER_CLOCKS)[0]     # the same activations for every design
    x_more = np.concatenate([V.synthetic_activations(rng, POWER_CLOCKS)[0],
                             rng.integers(-128, 128, (POWER_CLOCKS, ref.GROUP)).astype(np.int8)])
    edge = V.edge_activations()
    if name in D.FIXED:
        own = lambda x: np.broadcast_to(D.fixed_block(name), (len(x), ref.BLOCK))  # noqa: E731
        x_check = np.concatenate([edge, x_more])
        return (x_power, own(x_power)), (x_check, own(x_check))
    b_power = stream(weights, POWER_CLOCKS, STREAM_ROW)
    b_more = stream(weights, 2 * POWER_CLOCKS, 2 * STREAM_ROW)
    made_up = np.zeros((3, ref.BLOCK), np.uint8)
    made_up[:, :ref.PACKED] = ref.pack(np.repeat(np.array([[-1], [0], [1]], np.int8), ref.GROUP, axis=1))
    x_check = np.concatenate([np.tile(edge, (256, 1)), x_more, np.tile(edge, (3, 1))])
    b_check = np.concatenate([np.repeat(b_power[::8], len(edge), axis=0), b_more, np.repeat(made_up, len(edge), axis=0)])
    return (x_power, b_power), (x_check, b_check)


def measure(name: str, period: float, weights: ref.Weights | None) -> dict:
    """Gate-level check and OpenSTA power of one routed design; cached next to the run."""
    tag = pnr_jobs.tag_of(f"lane_{name}", period)
    dut = D.dut(name)
    (x_p, b_p), (x_c, b_c) = vectors(name, weights)
    din_p, din_c = D.words(name, x_p, b_p), D.words(name, x_c, b_c)
    netlist = orfs.stage_dir(tag, "results") / "6_final.v"
    key = hashlib.sha256(din_p.tobytes() + din_c.tobytes() + netlist.read_bytes()).hexdigest()
    cache = orfs.WORK / tag / "power" / "measure.json"
    if cache.exists() and json.loads(cache.read_text())["key"] == key:
        return json.loads(cache.read_text())
    t0 = time.time()
    vcd = orfs.WORK / tag / "power" / "synthetic.vcd"
    out_p, known_p = power.gate_sim(tag, dut, din_p, period, vcd)
    out_c, known_c = power.gate_sim(tag, dut, din_c, period)
    bad = (V.count(D.sums(out_p), known_p, ref.lane_sums(ref.unpack(b_p), x_p))
           + V.count(D.sums(out_c), known_c, ref.lane_sums(ref.unpack(b_c), x_c)))
    sta = power.sta(tag, {"synthetic": SCOPE})
    vcd.unlink()
    res = {"key": key, "sta": sta, "measure_seconds": round(time.time() - t0, 1),
           "gate_level": {"vectors": len(din_p) + len(din_c), "mismatches": bad, "vcd_clocks": len(din_p),
                          "vcd_pins": sta["vcd"]["synthetic"]["pins_annotated"]}}
    cache.write_text(json.dumps(res, indent=1) + "\n")
    return res


def real_activations(name: str, weights: ref.Weights | None) -> np.ndarray:
    """POWER_CLOCKS activation groups from a run of the model -> int8 [POWER_CLOCKS, 128].

    A fixed lane always sits on the same 128 inputs of its matmul, so it gets those 128 values of one
    token after another. An R lane walks along weight rows, so it gets group i of a token together
    with group i of the weight row, and the next token with the next weight row. Both cycle through
    the tokens of the dump."""
    z = np.load(ACT_DIR / f"{ACT_RUN}.lane.npz")
    if name in D.FIXED:
        f = D.FIXED[name]
        q = z[f["tensor"] + ":q"]
        token = np.arange(POWER_CLOCKS) % len(q)
        return np.ascontiguousarray(q[token, f["group"] * ref.GROUP:(f["group"] + 1) * ref.GROUP])
    out = []
    for tensor in gen_fixed.TENSORS:                    # the same walk as stream()
        _, per_row, _ = weights.tensors[tensor]
        q = z[tensor + ":q"]
        i = STREAM_ROW * per_row + np.arange(POWER_CLOCKS // len(gen_fixed.TENSORS))
        out.append(q.reshape(len(q), per_row, ref.GROUP)[(i // per_row) % len(q), i % per_row])
    return np.concatenate(out)


def measure_real(name: str, period: float, weights: ref.Weights | None) -> dict:
    """Gate-level check and OpenSTA power of one routed design on real activations; cached next to the run."""
    tag = pnr_jobs.tag_of(f"lane_{name}", period)
    dut = D.dut(name)
    x = real_activations(name, weights)
    b = (np.broadcast_to(D.fixed_block(name), (len(x), ref.BLOCK)) if name in D.FIXED
         else stream(weights, POWER_CLOCKS, STREAM_ROW))
    din = D.words(name, x, b)
    netlist = orfs.stage_dir(tag, "results") / "6_final.v"
    key = hashlib.sha256(din.tobytes() + netlist.read_bytes()).hexdigest()
    cache = orfs.WORK / tag / "power" / "measure_real.json"
    if cache.exists() and json.loads(cache.read_text())["key"] == key:
        return json.loads(cache.read_text())
    t0 = time.time()
    vcd = orfs.WORK / tag / "power" / "real.vcd"
    out, known = power.gate_sim(tag, dut, din, period, vcd)
    bad = V.count(D.sums(out), known, ref.lane_sums(ref.unpack(b), x))
    sta = power.sta(tag, {"real": SCOPE})
    vcd.unlink()
    mag = np.abs(x.astype(np.int16))
    res = {"key": key, "vcd": sta["vcd"]["real"], "measure_seconds": round(time.time() - t0, 1),
           "gate_level": {"vectors": len(din), "mismatches": bad, "vcd_clocks": len(din),
                          "vcd_pins": sta["vcd"]["real"]["pins_annotated"]},
           "activations": {"mean_abs": float(mag.mean()), "zero_share": float((x == 0).mean()),
                           "mean_abs_step_between_clocks": float(np.abs(np.diff(x.astype(np.int16), axis=0)).mean())}}
    cache.write_text(json.dumps(res, indent=1) + "\n")
    return res


def measured(name: str, run: dict, weights: ref.Weights | None, real: bool = False) -> dict:
    """Every figure of one routed run: the flow's reports, OpenSTA, power, energy, the gate-level check."""
    period = run["clock_period_ps"]
    m = measure(name, period, weights)
    sta, vcd = m["sta"], m["sta"]["vcd"]["synthetic"]
    nonzero = ref.GROUP - D.FIXED[name]["zero"] if name in D.FIXED else None
    table = lambda p: {g: p[g]["total_w"] for g in ("sequential", "combinational", "clock", "total")} | {  # noqa: E731
        "internal": p["total"]["internal_w"], "switching": p["total"]["switching_w"], "leakage": p["total"]["leakage_w"]}

    def energy(watts: float) -> dict:       # one group per clock; 1 W x 1 ps is 1 pJ
        e = {"per_group_pj": watts * period, "per_weight_fj": watts * period * 1e3 / ref.GROUP}
        return e | ({"per_nonzero_weight_fj": watts * period * 1e3 / nonzero} if nonzero else {})

    out = {k: run[k] for k in (
        "clock_period_ps", "setup_slack_ps", "hold_slack_ps", "timing_closed", "cell_area_um2", "sequential_area_um2",
        "combinational_area_um2", "repair_buffer_area_um2", "area_by_class_um2", "cells", "sequential_cells", "cells_by_class",
        "cells_by_type", "core_area_um2", "die_area_um2", "utilization", "pins", "route_drc_violations",
        "flow_equivalence_check_passed", "route_wirelength_um",
        "synth_cell_area_um2", "synth_cells", "flow_seconds")}
    out.update({
        "opensta": {k: sta[k] for k in ("setup_slack_ps", "hold_slack_ps", "min_period_ps", "fmax_mhz", "critical_path")},
        "power_vectorless_w": table(sta["vectorless"]), "power_vcd_w": table(vcd["power"]),
        "port_buffer_power_w": {"vectorless": sta["vectorless_port_buffers_w"], "vcd": vcd["port_buffers_w"]},
        "energy_vectorless": energy(sta["vectorless"]["total"]["total_w"]),
        "energy_vcd": energy(vcd["power"]["total"]["total_w"]),
        "energy_vcd_without_port_buffers": energy(vcd["power"]["total"]["total_w"] - vcd["port_buffers_w"]),
        "gate_level": m["gate_level"], "measure_seconds": m["measure_seconds"]})
    if real:
        r = measure_real(name, period, weights)
        watts = r["vcd"]["power"]["total"]["total_w"]
        out.update({
            "power_vcd_real_w": table(r["vcd"]["power"]),
            "port_buffer_power_real_w": r["vcd"]["port_buffers_w"],
            "energy_vcd_real": energy(watts),
            "energy_vcd_real_without_port_buffers": energy(watts - r["vcd"]["port_buffers_w"]),
            "real_over_synthetic_power": watts / vcd["power"]["total"]["total_w"],
            "gate_level_real": r["gate_level"], "real_activations": r["activations"],
            "measure_real_seconds": r["measure_seconds"]})
    return out


def entry(name: str, search: dict, weights: ref.Weights | None) -> dict:
    """What results/lane.json holds for one design: the search, the run at the smallest closing period,
    and the first (relaxed) run of the search for comparison."""
    keep = ("clock_period_ps", "setup_slack_ps", "hold_slack_ps", "route_drc_violations", "closed", "min_period_ps",
            "cell_area_um2", "flow_seconds", "failed")
    out = {"module": D.dut(name).top, "search": [{k: r[k] for k in keep if k in r} for r in search["runs"]],
           "place_and_route_seconds": sum(r.get("flow_seconds", 0) for r in search["runs"])}
    if name in D.FIXED:
        out["weights"] = {k: D.FIXED[name][k] for k in ("tensor", "row", "group", "plus", "minus", "zero")}
    if search["best_period_ps"] is None:
        return {**out, "failed": "no run closed timing; see the search"}
    best = next(r for r in search["runs"] if r["clock_period_ps"] == search["best_period_ps"] and "failed" not in r)
    out.update(measured(name, best, weights, real=True))
    out["relaxed_clock"] = measured(name, search["runs"][0], weights)
    return out


def libraries(tag: str) -> list:
    """Name and nominal conditions of the liberty files a run was timed with, read from the files."""
    cmd = (f"for b in /work/out/objects/binary_libs/{orfs.PLATFORM}/*.blib; do n=$(basename $b | sed 's/@.*//'); "
           f"zcat -f {orfs.PLATFORM_DIR}/lib/NLDM/$n.lib* | grep -m3 -E '^library|nom_voltage|nom_temperature' | tr -d ' \\n'; echo; done")
    return sorted(orfs.in_container(orfs.WORK / tag, cmd).stdout.split())


def main() -> None:
    t0 = time.time()
    starts = {n: START_PS.get(n, FIXED_START_PS) for n in D.NAMES}
    jobs = {f"lane_{n}": (D.dut(n).top, list(D.dut(n).sources), starts[n]) for n in D.NAMES}
    search = pnr_jobs.tighten_all(jobs, {f"lane_{n}": MAX_RUNS[n[0]] for n in D.NAMES})
    weights = ref.Weights()
    designs = {}
    for n in D.NAMES:
        designs[n] = entry(n, search[f"lane_{n}"], None if n in D.FIXED else weights)
        d = designs[n]
        if "failed" not in d:
            print(f"{n:3s} {d['clock_period_ps']:6.0f} ps  slack {d['setup_slack_ps']:+7.1f}  area {d['cell_area_um2']:8.1f} um2  "
                  f"vcd {d['power_vcd_w']['total'] * 1e3:.3f} mW  {d['energy_vcd']['per_weight_fj']:.1f} fJ/weight  "
                  f"gate level {d['gate_level']['mismatches']} of {d['gate_level']['vectors']} wrong  |  real activations "
                  f"{d['power_vcd_real_w']['total'] * 1e3:.3f} mW  {d['energy_vcd_real']['per_weight_fj']:.1f} fJ/weight  "
                  f"gate level {d['gate_level_real']['mismatches']} of {d['gate_level_real']['vectors']} wrong", flush=True)
    done = [n for n in D.NAMES if "failed" not in designs[n]]
    out = {
        "block": "ternary lane: one group of 128 ternary weights against 128 int8 activations per clock, four sums out",
        "designs_note": "R2 takes two-bit weight codes, R1 takes the 26 PTQ1_0 bytes and unpacks them, F0..F7 are hard-wired "
                        "to one real group each (rtl/lane/generated/manifest.json)",
        "evidence": "post-route, open predictive kit: placed and routed cells with extracted parasitics; no silicon",
        "flow": {
            "what": "OpenROAD-flow-scripts in Docker: Yosys synthesis (flattened), floorplan, placement, clock tree, "
                    "global and detailed routing, parasitic extraction, OpenSTA",
            "config_mk": orfs.CONFIG, "constraint_sdc": orfs.SDC,
            "search": {"start_period_ps": starts, "max_runs": MAX_RUNS, "step_ps": pnr_jobs.STEP, "shrink": pnr_jobs.SHRINK,
                       "stop_gap": pnr_jobs.GAP, "closed_means": "setup and hold slack not negative and no routing violation",
                       "rule": pnr_jobs.__doc__.split("\n\n")[2].replace("\n", " ")},
            "libraries": libraries(pnr_jobs.tag_of(f"lane_{done[0]}", designs[done[0]]["clock_period_ps"])) if done else []},
        "tools": {**orfs.versions(), "verilator": S.tool_version(["verilator", "--version"]),
                  "icarus": S.tool_version(["iverilog", "-V"])},
        "stimulus": {
            "seed": SEED, "weight_file": weights.source["file"], "weight_file_revision": weights.source["revision"],
            "activations": "SYNTHETIC, not from a run of the model: " + V.SYNTHETIC + " (verify.synthetic_activations)",
            "real_activations": {
                "what": "the int8 blocks that the ternary matmuls of the runtime consumed during one prompt, dumped by the hook "
                        "in tools/dump_activations.patch",
                "source": json.loads((ACT_DIR / f"{ACT_RUN}.source.json").read_text()),
                "vcd_run": f"{POWER_CLOCKS} clocks at the smallest closing period only. Fixed lanes: the 128 inputs their group "
                           "sits on, one token after another. R lanes: the same weight stream as the synthetic run, each weight "
                           "group with the activation group at the same position of a token, a new token with every weight row. "
                           "Both cycle through the tokens of the dump.",
                "limits": "one prompt; decode on a CPU build of the runtime; the lane sees the values the x86 kernel quantized"},
            "vcd_run": f"{POWER_CLOCKS} clocks, a new synthetic activation vector on every clock, the same vectors for every design. "
                       f"R lanes: a new real group on every clock, {POWER_CLOCKS // len(gen_fixed.TENSORS)} consecutive groups from "
                       f"output row {STREAM_ROW} of each of {', '.join(gen_fixed.TENSORS)}. Fixed lanes: their own group.",
            "second_gate_level_run": "no VCD. R lanes: the int8 edge cases on 256 groups of the stream, synthetic and uniform random "
                                     "activations on other real groups, and the edge cases on made-up weights (all -1, all 0, all +1). "
                                     "Fixed lanes: the edge cases, synthetic and uniform random activations.",
            "gate_level_simulation": "Icarus, routed netlist, ASAP7 cell models without delays: functional transitions only, no glitches",
            "energy": "power x clock period, one group per clock; per weight is per group / 128, zeros included"},
        "designs": designs,
        "place_and_route_seconds_total": sum(d["place_and_route_seconds"] for d in designs.values()),
        "measure_seconds_total": sum(d.get("measure_seconds", 0) + d.get("relaxed_clock", {}).get("measure_seconds", 0)
                                     for d in designs.values()),
        "this_call_seconds": round(time.time() - t0, 1),
    }
    out["gate_level_note"] = search_summary.GATE_LEVEL_NOTES["lane"]
    for n, d in out["designs"].items():   # the same summary tools/annotate_layout_results.py adds
        if "failed" not in d:
            d["clock_search"] = search_summary.clock_search(d["search"], d["clock_period_ps"], MAX_RUNS[n[0]])
    RESULT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {RESULT.relative_to(D.ROOT)}")


if __name__ == "__main__":
    main()
