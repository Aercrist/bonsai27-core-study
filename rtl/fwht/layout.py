#!/usr/bin/env python3
"""Place and route the Walsh-Hadamard unit on ASAP7 and measure it. Writes results/fwht.json.

    python rtl/fwht/layout.py

The flow, the constraints, the clock search and the power method are those of the ternary lane
(rtl/lane/layout.py, flow/), with one change where the lane's floorplan cannot hold the pins: the
unit has N*16 inputs and N*(16 + log2 N) outputs, and ORFS places pins around the die edge on M4
and M5 (place_pins with its default spacing). A die sized by the lane's CORE_UTILIZATION of 50 % has
too short an edge for that at N = 256 and N = 1024 (the flow stops at pin placement, PPL-0024, and
names the perimeter it needs). A die large enough for pins on M4 and M5 alone (N = 256 at
CORE_UTILIZATION 12) ran out of memory in detailed routing (MEMORY_NOTE), so those sizes put pins on
M6 and M7 as well (two extra config.mk lines) and use a CORE_UTILIZATION just low enough for that.
FLOOR says what each size uses, TRIED what was tried before; results/fwht.json has the exact
config.mk of every run and why each earlier floorplan failed.

For each size, flow/pnr_jobs.py places and routes at a relaxed clock and tightens the clock until
timing stops closing (N = 1024: one run with a time limit, no search). The run at the smallest
closing period is measured with flow/power.py: area and timing from the flow's reports, gate-level
runs of the routed netlist compared with rtl/fwht/ref.py, and power from OpenSTA, vectorless and from
one VCD per stimulus. Finished runs and measurements are reused from $BONSAI_SCRATCH/orfs_work.

Every stimulus is MADE UP: uniform random 16-bit inputs and SYNTHETIC Gaussian inputs.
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
if __package__ in (None, ""):   # run as a file (python3 path/to/script.py): put the repository root on the path
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from rtl.fwht import designs as D   # noqa: E402
from rtl.fwht import ref            # noqa: E402
from rtl.fwht import verify as V    # noqa: E402
from flow import orfs, pnr_jobs, power, search_summary  # noqa: E402
from flow import simlib as S        # noqa: E402

RESULT = ROOT / "results" / "fwht.json"
SEED = 20261128
PIN4 = "export IO_PLACER_H = M4 M6\nexport IO_PLACER_V = M5 M7\n"   # pins on two layers each way, not only M4 and M5
# size: (name of the runs, CORE_UTILIZATION in %, extra config.mk lines). The lane's is (50, none); the work
# directories are <name>_p<period>.
FLOOR = {64: ("fwht_n64_lanecfg", 50, ""), 256: ("fwht_n256_u30_pin4", 30, PIN4), 1024: ("fwht_n1024_u8_pin4", 8, PIN4)}
# floorplans tried before the one in FLOOR, each at one period: (name, CORE_UTILIZATION, extra lines, period, cores)
# what the flow log of a failed run cannot say
RUN_NOTES = {"fwht_n256_u12_p1000": "killed by the kernel's out-of-memory killer in detailed routing, twice (dmesg): first with "
                                    "NUM_CORES = 2 beside an N = 64 run (anon-rss 13,744,432 kB), then alone with NUM_CORES = 1 "
                                    "(anon-rss 15,742,900 kB); the result line is from the second run. See MEMORY_NOTE."}
TRIED = {64: [], 256: [("fwht_n256_lanecfg", 50, "", 1000, 2), ("fwht_n256_u12", 12, "", 1000, 1)],
         1024: [("fwht_n1024_lanecfg", 50, "", 1200, 2)]}
START_PS = {64: 800, 256: 1000, 1024: 1200}         # relaxed clock of each search
MAX_RUNS = {64: 5, 256: 3, 1024: 1}                   # an N = 256 run takes about two hours
TIMEOUT_S = {64: 7200, 256: 10800, 1024: 3600}      # a run that takes longer is stopped
CORES = {64: 2, 256: 2, 1024: 4}                    # N = 256 and N = 1024 ran alone; see MEMORY_NOTE
MEMORY_NOTE = ("N = 256 at CORE_UTILIZATION 12 (a die of 256 um a side, enough edge for the pins on M4 and M5) was stopped in "
               "detailed routing by the kernel's out-of-memory killer twice: at 1000 ps with NUM_CORES = 2 beside an N = 64 run "
               "(openroad anon-rss 13,744,432 kB) and again alone with NUM_CORES = 1 (anon-rss 15,742,900 kB). The machine has "
               "15 GB and no swap. One thread used as much memory as two, and a larger die only adds routing area, so the die "
               "was made smaller instead: pins on M6 and M7 as well as M4 and M5 (IO_PLACER_H/V), CORE_UTILIZATION 30.")
TRANSFORMS = {64: 256, 256: 256, 1024: 64}          # transforms back to back in each VCD run
STIMULI = ("uniform", "gaussian")
SCOPE = "tb/dut/dut"                                # the block inside flow/tb/tb_stream.sv and its wrapper
LANE_UTIL = 50


def search(n: int) -> dict:
    name, util, extra = FLOOR[n]
    return pnr_jobs.tighten(name, D.name(n), list(D.dut(n).sources), START_PS[n], MAX_RUNS[n],
                            util=util, extra=extra, timeout=TIMEOUT_S[n], cores=CORES[n])


def stimulus(n: int, kind: str) -> np.ndarray:
    """x int [TRANSFORMS[n], N] of one VCD run."""
    rng = np.random.default_rng([SEED, n, STIMULI.index(kind)])
    return (V.uniform if kind == "uniform" else V.gaussian)(rng, n, TRANSFORMS[n])


def check_inputs(n: int) -> list:
    """[(what, x, clocks per transform or None, noise)] of the gate-level run without VCD: the directed inputs
    of verify.py (impulses thinned to 8 inputs) and the cut-off protocol section, 8 transforms."""
    rng = np.random.default_rng([SEED, n, 9])
    out = []
    for what, x in V.directed(n):
        out.append((what, x[:: n // 8] if "impulse" in what else x, None, False))
    lg = ref.log2(n)
    cut = np.array([1, D.clocks(n), lg, D.clocks(n), 2, D.clocks(n) + 2, lg, D.clocks(n)])
    out.append((f"uniform random, transforms cut off after 1, 2 and {lg} clocks, idle clocks, x pins changing",
                V.uniform(rng, n, len(cut)), cut, True))
    return out


def measure(n: int, period: float) -> dict:
    """Gate-level checks and OpenSTA power of one routed design; cached next to the run."""
    tag = pnr_jobs.tag_of(FLOOR[n][0], period)
    dut = D.dut(n)
    runs = {k: (stimulus(n, k), None, None) for k in STIMULI}
    checks = check_inputs(n)
    words = {k: D.stream(x, lengths, None)[0] for k, (x, lengths, _) in runs.items()}
    netlist = orfs.stage_dir(tag, "results") / "6_final.v"
    key = hashlib.sha256(b"".join(w.tobytes() for w in words.values()) +
                         b"".join(c[1].tobytes() for c in checks) + netlist.read_bytes()).hexdigest()
    cache = orfs.WORK / tag / "power" / "measure.json"
    if cache.exists() and json.loads(cache.read_text())["key"] == key:
        return json.loads(cache.read_text())
    t0 = time.time()
    gate = {}
    for k, (x, lengths, _) in runs.items():
        din, tid, since = D.stream(x, lengths, None)
        vcd = orfs.WORK / tag / "power" / f"{k}.vcd"
        dout, known = power.gate_sim(tag, dut, din, period, vcd)
        bad = V.check(n, dout, known, x, tid, since)
        gate[k] = {"transforms": len(x), "clocks": len(din), "mismatches": int(bad.sum())}
    sections = []
    for what, x, lengths, noisy in checks:
        din, tid, since = D.stream(x, lengths, np.random.default_rng([SEED, n, 10]) if noisy else None)
        dout, known = power.gate_sim(tag, dut, din, period)
        sections.append({"name": what, "transforms": len(x), "clocks": len(din),
                         "mismatches": int(V.check(n, dout, known, x, tid, since).sum())})
    gate["checks"] = {"transforms": sum(s["transforms"] for s in sections),
                      "mismatches": sum(s["mismatches"] for s in sections), "sections": sections}
    sta = power.sta(tag, {k: SCOPE for k in STIMULI})
    for k in STIMULI:
        (orfs.WORK / tag / "power" / f"{k}.vcd").unlink()
        gate[k]["vcd_pins"] = sta["vcd"][k]["pins_annotated"]
    res = {"key": key, "sta": sta, "gate_level": gate, "measure_seconds": round(time.time() - t0, 1)}
    cache.write_text(json.dumps(res, indent=1) + "\n")
    return res


def energy(n: int, watts: float, period: float) -> dict:
    """Back to back, a transform holds the unit for log2(N) + 1 clocks (the load and the passes)."""
    per = watts * period * D.clocks(n)                 # W x ps = pJ
    return {"per_transform_pj": per, "per_input_value_fj": per * 1e3 / n,
            "per_add_subtract_pair_fj": per * 1e3 / D.pairs(n),
            "per_add_or_subtract_fj": per * 1e3 / (2 * D.pairs(n))}


def measured(n: int, run: dict) -> dict:
    period = run["clock_period_ps"]
    m = measure(n, period)
    sta = m["sta"]
    table = lambda p: {g: p[g]["total_w"] for g in ("sequential", "combinational", "clock", "total")} | {  # noqa: E731
        "internal": p["total"]["internal_w"], "switching": p["total"]["switching_w"], "leakage": p["total"]["leakage_w"]}
    out = {k: run[k] for k in (
        "clock_period_ps", "setup_slack_ps", "hold_slack_ps", "timing_closed", "cell_area_um2", "sequential_area_um2",
        "combinational_area_um2", "repair_buffer_area_um2", "area_by_class_um2", "cells", "sequential_cells", "cells_by_class",
        "cells_by_type", "core_area_um2", "die_area_um2", "utilization", "pins", "route_drc_violations",
        "flow_equivalence_check_passed", "route_wirelength_um", "synth_cell_area_um2", "synth_cells", "flow_seconds")}
    out["opensta"] = {k: sta[k] for k in ("setup_slack_ps", "hold_slack_ps", "min_period_ps", "fmax_mhz", "critical_path")}
    out["power_vectorless_w"] = table(sta["vectorless"])
    out["energy_vectorless"] = energy(n, sta["vectorless"]["total"]["total_w"], period)
    out["stimuli"] = {}
    for k in STIMULI:
        vcd = sta["vcd"][k]
        watts = vcd["power"]["total"]["total_w"]
        out["stimuli"][k] = {"power_vcd_w": table(vcd["power"]), "port_buffer_power_w": vcd["port_buffers_w"],
                             "energy_vcd": energy(n, watts, period),
                             "energy_vcd_without_port_buffers": energy(n, watts - vcd["port_buffers_w"], period),
                             "gate_level": m["gate_level"][k]}
    out["gate_level_checks"] = m["gate_level"]["checks"]
    out["gate_level"] = {"transforms": sum(m["gate_level"][k]["transforms"] for k in (*STIMULI, "checks")),
                         "mismatches": sum(m["gate_level"][k]["mismatches"] for k in (*STIMULI, "checks"))}
    out["measure_seconds"] = m["measure_seconds"]
    return out


def flow_error(tag: str) -> str:
    """Why a run did not finish, from its flow log: the first ERROR line; or, for a process that was killed
    (no ERROR line), the stage, the make error and the last time and memory line the flow printed."""
    work = orfs.WORK / tag
    log = (work / "flow.log").read_text(errors="replace") if (work / "flow.log").exists() else ""
    if (work / "flow_stopped.txt").exists():
        last = [ln for ln in log.splitlines() if ln.strip()][-1:]
        return "stopped by the time limit: " + (work / "flow_stopped.txt").read_text().strip() + \
               "; last stage log: " + last_stage(tag) + "; last log line: " + (last[0].strip() if last else "")
    err = re.search(r"^.*\[ERROR [^\]]+\].*$", log, re.M)
    if err:
        return err.group(0).strip()
    make = re.findall(r"^make\[1\]: \*\*\* .*$", log, re.M)
    mem = re.findall(r"^Elapsed time: .*Peak memory: .*$", log, re.M)
    return ("no ERROR line, the process ended: " + (make[-1].strip() if make else "") +
            ("; " + mem[-1].strip() if mem else "") + "; last stage log: " + last_stage(tag))


def last_stage(tag: str) -> str:
    logs = sorted(orfs.stage_dir(tag, "logs").glob("*.log"), key=lambda p: p.stat().st_mtime)
    return logs[-1].stem if logs else "none"


def config_of(tag: str) -> str:
    return (orfs.WORK / tag / "config.mk").read_text()


def entry(n: int, found: dict) -> dict:
    name, util, extra = FLOOR[n]
    keep = ("clock_period_ps", "setup_slack_ps", "hold_slack_ps", "route_drc_violations", "closed", "min_period_ps",
            "cell_area_um2", "utilization", "flow_seconds", "failed")
    out = {"module": D.name(n), "inputs": n, "input_bits": ref.XW, "output_bits": ref.width(n), "passes": ref.log2(n),
           "signal_pins": n * ref.XW + n * ref.width(n) + 3, "add_subtract_pairs_in_hardware": n // 2,
           "add_subtract_pairs_per_transform": D.pairs(n), "clocks_per_transform_back_to_back": D.clocks(n)}
    change = []
    if util != LANE_UTIL:
        change.append(f"CORE_UTILIZATION = {util} instead of {LANE_UTIL}")
    if extra:
        change.append("added lines: " + extra.strip().replace("\n", "; "))
    out["floorplan"] = {
        "core_utilization_percent": util, "extra_config_lines": extra,
        "change_from_lane_config": ("; ".join(change) + "; every other line of config.mk and the SDC are the lane's")
                                   if change else "none",
        "tried_before": [{"tag": pnr_jobs.tag_of(t, p), "core_utilization_percent": u, "extra_config_lines": x,
                          "clock_period_ps": float(p), "cores": c, "result": flow_error(pnr_jobs.tag_of(t, p)),
                          **({"note": RUN_NOTES[pnr_jobs.tag_of(t, p)]} if pnr_jobs.tag_of(t, p) in RUN_NOTES else {}),
                          "config_mk": config_of(pnr_jobs.tag_of(t, p))} for t, u, x, p, c in TRIED[n]]}
    out["search"] = [{k: r[k] for k in keep if k in r} for r in found["runs"]]
    for s, r in zip(out["search"], found["runs"]):
        if "failed" in r:
            s["failed"] = flow_error(r["tag"])
            s["last_stage_log"] = last_stage(r["tag"])
    out["config_mk"] = config_of(pnr_jobs.tag_of(name, found["runs"][0]["clock_period_ps"]))
    out["place_and_route_seconds"] = sum(r.get("flow_seconds", 0) for r in found["runs"])
    if found["best_period_ps"] is None:
        if all("failed" in r for r in found["runs"]):
            return {**out, "failed": "not routed: " + "; ".join(s["failed"] for s in out["search"])}
        return {**out, "failed": "no run closed timing; see the search"}
    best = next(r for r in found["runs"] if r["clock_period_ps"] == found["best_period_ps"] and "failed" not in r)
    out.update(measured(n, best))
    if len(found["runs"]) > 1 and found["runs"][0]["clock_period_ps"] != best["clock_period_ps"] and "failed" not in found["runs"][0]:
        out["relaxed_clock"] = measured(n, found["runs"][0])
    return out


def libraries(tag: str) -> list:
    cmd = (f"for b in /work/out/objects/binary_libs/{orfs.PLATFORM}/*.blib; do n=$(basename $b | sed 's/@.*//'); "
           f"zcat -f {orfs.PLATFORM_DIR}/lib/NLDM/$n.lib* | grep -m3 -E '^library|nom_voltage|nom_temperature' | tr -d ' \\n'; echo; done")
    return sorted(orfs.in_container(orfs.WORK / tag, cmd).stdout.split())


def main(sizes=D.SIZES) -> None:
    t0 = time.time()
    designs = {}
    for n in sizes:
        designs[D.name(n)] = d = entry(n, search(n))
        if "failed" in d:
            print(f"N={n:5d} failed: {d['search'][-1].get('failed', d['failed'])}", flush=True)
            continue
        print(f"N={n:5d} {d['clock_period_ps']:5.0f} ps  slack {d['setup_slack_ps']:+6.1f}  area {d['cell_area_um2']:9.1f} um2  " +
              "  ".join(f"{k} {s['power_vcd_w']['total'] * 1e3:.3f} mW {s['energy_vcd']['per_transform_pj']:.2f} pJ/transform "
                        f"{s['energy_vcd']['per_add_subtract_pair_fj']:.1f} fJ/pair" for k, s in d["stimuli"].items()) +
              f"  gate level {d['gate_level']['mismatches']} of {d['gate_level']['transforms']} wrong", flush=True)
    done = [n for n in sizes if "failed" not in designs[D.name(n)]]
    out = {
        "block": "folded constant-geometry integer Walsh-Hadamard unit (rtl/fwht/fwht.sv): N registers of 16 + log2(N) bits, "
                 "N/2 add/subtract pairs, one pass per clock, log2(N) passes; 16-bit inputs; natural output order; "
                 "not normalized",
        "not_in_this_unit": "The model's runtime does this transform in floating point, with a sign flip of the input, a "
                            "permutation of the input for some tensors and a 1/sqrt(N) factor (a normalized rotation; "
                            "struct llama_hadamard_transform in src/llama-model.h of PrismML's llama.cpp, commit 03ec600). "
                            "None of these is in this unit: it takes 16-bit integers and computes H_N x exactly, unscaled. "
                            "The model's block is N = 1024.",
        "evidence": "post-route, open predictive kit; no silicon. Placed and routed cells with extracted parasitics",
        "compare_with": "results/lane.json and results/mult.json: same flow, SDC, corner, clock search and power method",
        "flow": {
            "what": "OpenROAD-flow-scripts in Docker: Yosys synthesis (flattened), floorplan, placement, clock tree, "
                    "global and detailed routing, parasitic extraction, OpenSTA",
            "config_mk_template": orfs.CONFIG, "constraint_sdc": orfs.SDC,
            "floorplan_change": "per size in designs.<name>.floorplan: CORE_UTILIZATION and, where the pins need it, pins on "
                                "M6 and M7 as well as M4 and M5; the floorplans tried before and why each failed are in tried_before",
            "memory": MEMORY_NOTE,
            "search": {"start_period_ps": START_PS, "max_runs": MAX_RUNS, "time_limit_per_run_s": TIMEOUT_S, "cores": CORES,
                       "step_ps": pnr_jobs.STEP, "shrink": pnr_jobs.SHRINK, "stop_gap": pnr_jobs.GAP,
                       "closed_means": "setup and hold slack not negative and no routing violation",
                       "rule": pnr_jobs.__doc__.split("\n\n")[2].replace("\n", " ")},
            "libraries": libraries(pnr_jobs.tag_of(FLOOR[done[0]][0], designs[D.name(done[0])]["clock_period_ps"])) if done else []},
        "tools": {**orfs.versions(), "verilator": S.tool_version(["verilator", "--version"]),
                  "icarus": S.tool_version(["iverilog", "-V"])},
        "stimulus": {
            "seed": SEED,
            "vcd_runs": {D.name(n): f"{TRANSFORMS[n]} transforms back to back, {TRANSFORMS[n] * D.clocks(n)} clocks; the x "
                                    "pins hold the inputs of a transform for all its clocks" for n in sizes},
            "uniform": "MADE UP: inputs uniform random over the 16-bit range",
            "gaussian": f"SYNTHETIC, not from the model: Gaussian inputs with standard deviation {V.SIGMA}, rounded to "
                        "integers (verify.gaussian)",
            "gate_level_checks": "no VCD: the directed inputs of rtl/fwht/verify.py (impulses on 8 inputs, constants, "
                                 "alternating signs, extreme values) and 8 random transforms with cut-off transforms, idle "
                                 "clocks and x pins that change after the load",
            "gate_level_simulation": "Icarus, routed netlist, ASAP7 cell models without delays: functional transitions only, "
                                     "no glitches",
            "energy": "power x clock period x (log2(N) + 1) clocks per transform back to back (the load clock and the passes). "
                      "Per input value: / N. Per add/subtract pair: / (N/2 x log2 N). Per add or subtract: / (N x log2 N), "
                      "the count results/workload.json uses (addsub)"},
        "designs": designs,
        "place_and_route_seconds_total": sum(d["place_and_route_seconds"] for d in designs.values()),
        "this_call_seconds": round(time.time() - t0, 1),
    }
    out["gate_level_note"] = search_summary.GATE_LEVEL_NOTES["fwht"]
    RESULT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {RESULT.relative_to(ROOT)}")


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or D.SIZES)
