"""Plain-reading summaries of the layout results, computed from the results themselves.

No place and route here: `clock_search` reads the runs a clock search already made, and the notes say
what the gate-level counts include. rtl/lane/layout.py uses these when it writes results/lane.json;
tools/annotate_layout_results.py applies them to the committed results without running the flow.
"""
from __future__ import annotations

GRID_PS = 10  # flow/pnr_jobs.py STEP: every period tried is a multiple of this

GATE_LEVEL_NOTES = {
    "lane": ("gate_level.vectors counts every vector the routed netlist was simulated on and compared with the reference: "
             "the clocks of the synthetic power run (vcd_clocks) plus the second run without a VCD. gate_level_real.vectors "
             "is the power run on real activations alone. So the counts include the power runs."),
    "mult": ("gate_level.vectors sums every stimulus the routed netlist was simulated on and compared with the reference: "
             "the power run of each stimulus plus the corner check (gate_level_corners alone). So the count includes the power runs."),
    "fwht": ("gate_level.transforms sums every transform the routed netlist was simulated on and compared with the reference: "
             "the power run of each stimulus plus the directed checks (gate_level_checks alone). So the count includes the power runs."),
}


def clock_search(runs: list, closed_period_ps: float, max_runs: int) -> dict:
    """The period used, the nearest period tried below it that failed, and how many runs the search made."""
    failing = [r["clock_period_ps"] for r in runs if not r.get("closed") and r["clock_period_ps"] < closed_period_ps]
    near = max(failing) if failing else None
    return {
        "closed_period_ps": closed_period_ps,
        "nearest_failing_period_ps": near,
        "gap_ps": None if near is None else closed_period_ps - near,
        "runs_tried": len(runs), "max_runs": max_runs, "grid_ps": GRID_PS,
        "reads_as": f"the smallest period that closed among those tried, on a {GRID_PS} ps grid, in at most {max_runs} runs; "
                    "a period between it and the nearest failing one was not tried",
    }
