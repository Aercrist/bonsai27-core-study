"""Measure a placed-and-routed design: area and timing from the flow's reports, a gate-level run of
the routed netlist, and power from OpenSTA.

    python flow/power.py <tag>          # metrics of a finished run in $BONSAI_SCRATCH/orfs_work/<tag>

The gate-level run is Icarus on the routed netlist with the ASAP7 cell models (copied from the ORFS
image into $BONSAI_SCRATCH/asap7_verilog), driven through the same wrapper and testbench as the RTL.
OpenSTA (inside OpenROAD, in the ORFS image) reads the routed design, the extracted parasitics and
the SDC, and reports timing and power: once vectorless, with its default input activity, and once per
VCD of a gate-level run. The cell models have no delays, so a VCD holds functional transitions only:
glitches are not in it.
"""
from __future__ import annotations

import collections
import json
import pathlib
import re
import sys

import numpy as np

if __package__ in (None, ""):   # run as a file (python3 path/to/script.py): put the repository root on the path
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from flow import orfs, simlib  # noqa: E402

MODELS = orfs.SCRATCH / "asap7_verilog"
# dff.v and empty.v are ORFS's own: plain flip-flops (the PDK's use UDP tables) and bodiless tap and fill cells
CELL_MODELS = ["asap7sc7p5t_AO_RVT_TT_201020.v", "asap7sc7p5t_INVBUF_RVT_TT_201020.v", "asap7sc7p5t_OA_RVT_TT_201020.v",
               "asap7sc7p5t_SIMPLE_RVT_TT_201020.v", "dff.v", "empty.v"]
NOT_LOGIC = ("fill_cell", "tap_cell")
# One cell instance of a netlist: the cell type, then the instance name (plain or an escaped identifier,
# which starts with a backslash and ends at white space), then the opening parenthesis of its pins.
INSTANCE = re.compile(r"^\s*([A-Za-z_]\w*)\s+(?:\\\S+\s+|[A-Za-z_][\w$]*\s*)\(", re.M)
NOT_CELLS = {"module", "macromodule", "primitive"}


def cell_types(netlist_text: str) -> collections.Counter:
    """Instances per cell type in a structural Verilog netlist."""
    return collections.Counter(m for m in INSTANCE.findall(netlist_text) if m not in NOT_CELLS)

STA_TCL = """
foreach lib [lsort [glob /work/out/objects/binary_libs/{platform}/*.blib]] {{ read_liberty $lib }}
read_db {results}/6_final.odb
read_sdc {results}/6_final.sdc
read_spef {results}/6_final.spef
puts "@@setup_slack [sta::worst_slack -max]"
puts "@@hold_slack [sta::worst_slack -min]"
puts "@@min_period"
report_clock_min_period
puts "@@critical_path"
report_checks -path_delay max -group_path_count 1 -format full
puts "@@vectorless"
report_power -digits 6
puts "@@vectorless_ports"
report_power -digits 6 -instances [get_cells -quiet {{input* output*}}]
puts "@@vectorless_end"
{vcd_cmds}
"""
VCD_CMDS = """read_vcd -scope {scope} /work/power/{name}.vcd
puts "@@activity {name}"
report_activity_annotation
puts "@@power {name}"
report_power -digits 6
puts "@@ports {name}"
report_power -digits 6 -instances [get_cells -quiet {{input* output*}}]
puts "@@end {name}"
"""


def cell_models() -> list:
    """The ASAP7 Verilog cell models, copied out of the ORFS image on first use."""
    if not all((MODELS / f).exists() for f in CELL_MODELS):
        MODELS.mkdir(parents=True, exist_ok=True)
        orfs.in_container(MODELS, f"cp {orfs.PLATFORM_DIR}/verilog/stdcell/* /work/ && chmod -R a+rwX /work")
    return [MODELS / f for f in CELL_MODELS]


def collect(tag: str) -> dict:
    """Area, cell counts, timing and routing violations of a finished run, from the flow's own reports."""
    logs = orfs.stage_dir(tag, "logs")
    rep = json.loads((logs / "6_report.json").read_text())
    synth = json.loads((logs / "1_synth.json").read_text())
    route = json.loads((logs / "5_2_route.json").read_text())
    g = lambda k: rep["finish__" + k]  # noqa: E731
    area = {k.split("class:")[1]: v for k, v in rep.items() if k.startswith("finish__design__instance__area__class:")}
    cells = {k.split("class:")[1]: v for k, v in rep.items() if k.startswith("finish__design__instance__count__class:")}
    logic_area = sum(v for k, v in area.items() if k not in NOT_LOGIC)
    period = float(re.search(r"set clk_period ([\d.]+)", (orfs.WORK / tag / "constraint.sdc").read_text()).group(1))
    types = cell_types((orfs.stage_dir(tag, "results") / "6_final.v").read_text())
    return {
        "tag": tag, "clock_period_ps": period,
        "setup_slack_ps": g("timing__setup__ws"), "hold_slack_ps": g("timing__hold__ws"),
        "timing_closed": bool(g("timing__setup__ws") >= 0 and g("timing__hold__ws") >= 0),
        "min_period_ps": period - g("timing__setup__ws"), "fmax_mhz": g("timing__fmax") / 1e6,
        "cell_area_um2": logic_area,                                   # placed cells without fill and tap cells
        "sequential_area_um2": area["sequential_cell"],
        "combinational_area_um2": logic_area - area["sequential_cell"],  # logic, port buffers and the clock tree
        "repair_buffer_area_um2": area.get("timing_repair_buffer", 0.0),  # port buffers and buffers timing repair added
        "area_by_class_um2": area, "cells_by_class": cells,
        "cells_by_type": dict(sorted(types.items())),                  # instances in the routed netlist
        "cells": sum(v for k, v in cells.items() if k not in NOT_LOGIC), "sequential_cells": cells["sequential_cell"],
        "core_area_um2": g("design__core__area"), "die_area_um2": g("design__die__area"),
        "utilization": g("design__instance__utilization"), "pins": g("design__io"),
        "route_drc_violations": route["detailedroute__route__drc_errors"],
        # the flow's formal check that timing repair and routing kept the logic of the synthesized netlist
        "flow_equivalence_check_passed": all("Circuits are IDENTICAL" in (logs / f).read_text()
                                             for f in ("4_rsz_lec_check.log", "6_final_lec_check.log")),
        "route_wirelength_um": route["detailedroute__route__wirelength"],
        "synth_cell_area_um2": synth["synth__design__instance__area"], "synth_cells": synth["synth__design__instance__count"],
        "flow_vectorless_power_w": g("power__total"),
        "flow_seconds": float((orfs.WORK / tag / "flow_seconds.txt").read_text()),
    }


def gate_sim(tag: str, dut: simlib.Dut, din: np.ndarray, period_ps: float, vcd: pathlib.Path | None = None):
    """Run input words through the routed netlist. Returns output words and the mask of known rows."""
    power = orfs.WORK / tag / "power"
    power.mkdir(exist_ok=True)
    netlist = orfs.stage_dir(tag, "results") / "6_final.v"
    vvp = simlib.build_icarus(dut, power / "gate.vvp", sources=[netlist, *cell_models()], half_ps=round(period_ps / 2))
    return simlib.run_icarus(vvp, dut, din, vcd)


def _power_table(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        m = re.match(r"^(Sequential|Combinational|Clock|Macro|Pad|Total)\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)", line.strip())
        if m:
            out[m.group(1).lower()] = {"internal_w": float(m.group(2)), "switching_w": float(m.group(3)),
                                       "leakage_w": float(m.group(4)), "total_w": float(m.group(5))}
    return out


def _instance_power(text: str) -> float:
    """Sum of the total column of `report_power -instances`."""
    rows = re.findall(r"^\s*[-\d.eE+]+\s+[-\d.eE+]+\s+[-\d.eE+]+\s+([-\d.eE+]+)\s+\S+\s*$", text, re.M)
    return float(sum(float(r) for r in rows))


def sta(tag: str, vcds: dict) -> dict:
    """Timing with extracted parasitics, vectorless power, and one power figure per VCD.
    vcds: {name: VCD scope of the design}; the files are <work>/power/<name>.vcd."""
    work = orfs.WORK / tag
    (work / "power").mkdir(exist_ok=True)
    results = f"/work/out/results/{orfs.PLATFORM}/{tag}/base"
    (work / "power" / "sta.tcl").write_text(STA_TCL.format(
        platform=orfs.PLATFORM, results=results,
        vcd_cmds="".join(VCD_CMDS.format(name=n, scope=s) for n, s in vcds.items())))
    r = orfs.in_container(work, "openroad -no_init -exit /work/power/sta.tcl > /work/power/sta.log 2>&1; chmod -R a+rwX /work/power")
    log = (work / "power" / "sta.log").read_text()
    if "@@vectorless_end" not in log or any(f"@@end {n}" not in log for n in vcds):
        raise RuntimeError(f"OpenSTA failed for {tag}: see {work}/power/sta.log\n{log[-1500:]}\n{r.stderr[-500:]}")
    return parse_sta_log(log, vcds)


def parse_sta_log(log: str, vcds: dict) -> dict:
    """The figures of an OpenSTA log written by STA_TCL; works with no VCD at all."""
    part = lambda a, b: log.split(a)[1].split(b)[0]  # noqa: E731
    m = re.search(r"period_min = ([\d.]+) fmax = ([\d.]+)", part("@@min_period", "@@critical_path"))
    path = re.search(r"Startpoint: (\S+).*?Endpoint: (\S+)", part("@@critical_path", "@@vectorless"), re.S)
    out = {"setup_slack_ps": float(re.search(r"@@setup_slack (\S+)", log).group(1)),
           "hold_slack_ps": float(re.search(r"@@hold_slack (\S+)", log).group(1)),
           "min_period_ps": float(m.group(1)), "fmax_mhz": float(m.group(2)),
           "critical_path": {"from": path.group(1), "to": path.group(2)},
           "vectorless": _power_table(part("@@vectorless", "@@vectorless_ports")),
           "vectorless_port_buffers_w": _instance_power(part("@@vectorless_ports", "@@vectorless_end")),
           "vcd": {}}
    for n in vcds:
        ann = dict(re.findall(r"^(\w+)\s+(\d+)\s*$", part(f"@@activity {n}", f"@@power {n}"), re.M))
        out["vcd"][n] = {"power": _power_table(part(f"@@power {n}", f"@@ports {n}")),
                         "port_buffers_w": _instance_power(part(f"@@ports {n}", f"@@end {n}")),
                         "pins_annotated": {k: int(v) for k, v in ann.items()}}
    return out


if __name__ == "__main__":
    print(json.dumps(collect(sys.argv[1]), indent=1))
