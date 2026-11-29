"""Place and route designs two at a time, and tighten a design's clock until timing stops closing.

    python flow/pnr_jobs.py <name> <top> <start_ps> <source.sv> [<source.sv> ...]

A run is one design at one clock period, in the work directory <name>_p<period> (flow/orfs.py).
`tighten` starts at a relaxed period and walks down. After a run that closes (setup and hold slack
not negative, no routing violation) the next period is SHRINK times the minimum period that run
reached (its period minus its slack). After a run that does not close, the next period is just above
the minimum period that run reached. The search stops when the next period is already known, when the
gap between the best closing period and the nearest failing one is under GAP, or after `max_runs`.
Finished runs are reused, so a search can be repeated or extended.
"""
from __future__ import annotations

import concurrent.futures as cf
import math
import pathlib
import sys

if __package__ in (None, ""):   # run as a file (python3 path/to/script.py): put the repository root on the path
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from flow import orfs, power  # noqa: E402

STEP = 10       # ps: periods are multiples of this
SHRINK = 0.92   # aim this far under the minimum period of a run that closed
GAP = 0.03      # stop when closing and failing periods are this close


def tag_of(name: str, period: float) -> str:
    return f"{name}_p{int(period)}"


def run_one(name: str, top: str, sources: list, period: float, cores: int = 2, **flow) -> dict:
    """One place-and-route run and its metrics; {'failed': reason} if the flow did not finish.
    `flow` goes to orfs.run_flow (util, density, extra, timeout); by default nothing is passed."""
    try:
        orfs.run_flow(tag_of(name, period), top, sources, period, cores, **flow)
        m = power.collect(tag_of(name, period))
    except Exception as e:  # noqa: BLE001
        return {"tag": tag_of(name, period), "clock_period_ps": float(period), "failed": str(e)[:400]}
    m["closed"] = m["timing_closed"] and m["route_drc_violations"] == 0
    return m


def tighten(name: str, top: str, sources: list, start_ps: float, max_runs: int = 5, **flow) -> dict:
    """Search for the smallest clock period that closes. Returns {'best': period or None, 'runs': [...]}."""
    runs, period, best, fail = [], float(start_ps), None, 0.0
    while len(runs) < max_runs:
        m = run_one(name, top, sources, period, **flow)
        runs.append(m)
        if "failed" in m:
            break
        if m["closed"]:
            best = period if best is None else min(best, period)
            nxt = math.floor(m["min_period_ps"] * SHRINK / STEP) * STEP
        else:
            fail = max(fail, period)
            nxt = math.ceil(m["min_period_ps"] * 1.01 / STEP) * STEP
        if best is not None:
            nxt = min(nxt, best - STEP)
        nxt = max(nxt, fail + STEP)
        if best is not None and (nxt >= best or (best - fail) / best < GAP):
            break
        if any(r["clock_period_ps"] == nxt for r in runs):
            break
        period = float(nxt)
    return {"best_period_ps": best, "runs": runs}


def tighten_all(designs: dict, max_runs: dict, parallel: int = 2) -> dict:
    """designs: {name: (top, sources, start_ps)}; two searches run side by side, two cores each."""
    with cf.ThreadPoolExecutor(parallel) as ex:
        futures = {n: ex.submit(tighten, n, top, src, start, max_runs[n]) for n, (top, src, start) in designs.items()}
        out = {}
        for n, f in futures.items():
            out[n] = f.result()
            steps = ", ".join(f"{r['clock_period_ps']:.0f}:" + ("failed" if "failed" in r else f"{r['setup_slack_ps']:+.0f}") for r in out[n]["runs"])
            print(f"{n:24s} best {out[n]['best_period_ps']} ps  (period:slack {steps})", flush=True)
    return out


if __name__ == "__main__":
    res = tighten(sys.argv[1], sys.argv[2], sys.argv[4:], float(sys.argv[3]))
    for r in res["runs"]:
        print(r["clock_period_ps"], r.get("failed") or (r["setup_slack_ps"], r["hold_slack_ps"], r["route_drc_violations"], r["cell_area_um2"]))
    print("smallest closing period:", res["best_period_ps"])
