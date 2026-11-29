"""Render README.md and docs/*.md from docs/templates/*.j2, results/*.json and data/*.yaml, so every
number in the prose is the number a script produced. Same approach as the two earlier studies.

Predictions (data/preregistration.yaml) and published figures (data/published.yaml) are inputs typed
once, with a source or a stated basis; everything else comes from results/*.json.
"""
from __future__ import annotations

import json
import math
import pathlib

import jinja2
import yaml

from experiments.common import read_yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TEMPLATES = ROOT / "docs" / "templates"
OUTPUTS = {
    "README.md.j2": ROOT / "README.md",
    "00_hypotheses.md.j2": ROOT / "docs" / "00_hypotheses.md",
    "01_workload.md.j2": ROOT / "docs" / "01_workload.md",
    "02_budget.md.j2": ROOT / "docs" / "02_budget.md",
}


def n(x, d=0):
    """Number with thousands separators and d decimals; d < 0 rounds to 10^-d."""
    if x is None:
        return "n/a"
    if d < 0:
        return f"{round(x, d):,.0f}"
    return f"{x:,.{d}f}"


def pct(x, d=0):
    return f"{100 * x:.{d}f}%"


def gb(x, d=1):
    """Bytes as decimal gigabytes."""
    return f"{x / 1e9:,.{d}f} GB"


def mb(x, d=0):
    return f"{x / 1e6:,.{d}f} MB"


def gib(x, d=1):
    return f"{x / 2**30:,.{d}f} GiB"


def bn(x, d=1):
    """A count as billions."""
    return f"{x / 1e9:,.{d}f}B"


def mn(x, d=1):
    """A count as millions."""
    return f"{x / 1e6:,.{d}f}M"


def x(v, d=1):
    return f"{v:.{d}f}x"


def sig(v, k=3):
    """k significant digits, with thousands separators above 1,000."""
    if v is None:
        return "pending"
    if v == 0:
        return "0"
    d = max(0, k - 1 - int(math.floor(math.log10(abs(v)))))
    out = f"{v:,.{d}f}"
    return out.rstrip("0").rstrip(".") if "." in out else out


def auto(v):
    """A cross-check value as it is: a whole number with separators, or six significant digits."""
    if isinstance(v, bool) or v is None:
        return str(v)
    if float(v).is_integer():
        return f"{int(v):,}"
    return sig(v, 6)


def rng(p):
    """Render a prediction's central value and range in its own unit."""
    def f(v):
        v = float(v)
        if abs(v) >= 1000:
            return f"{v:,.0f}"
        return f"{v:.0f}" if v.is_integer() else f"{v:g}"
    suffix = "x" if p["unit"] == "ratio" else ""
    return f"**{f(p['central'])}{suffix}** ({f(p['low'])}{suffix} to {f(p['high'])}{suffix})"


# One line on why each prediction that missed did so (docs/00_hypotheses.md). Text only; the numbers are rendered.
WHY = {
    "P03": "We guessed from the spread over a whole tensor. Inside one output row the scales are much closer.",
    "P25": "The rest of the arithmetic costs more than we assumed (lane R1 at 66 fJ per weight, the MACs at 0.9 pJ), so the 22M Hadamard adds are a smaller share. The N = 1024 energy is estimated.",
    "P29": "Each hard-wired weight costs about 4.4 um2 of cells (2.7 without the lane's registers), not the 0.03 um2 the guess implied: the lane is an adder tree, not a ROM.",
    "P30": "It rests on P29's density; at the measured density D3 takes about ten times D2's area, not a third of it.",
}


# Row labels of the budget table (docs/02_budget.md): one label per line key, the same for the three points.
BUDGET_LABEL = {
    "clock": "clock", "lanes": "ternary lanes", "duty": "share of clocks a fixed lane is busy",
    "hbm_bytes": "HBM traffic per token", "hbm_bw_need": "HBM bandwidth needed", "hbm_stacks": "HBM3E stacks",
    "hbm_ceiling": "tok/s ceiling of those stacks", "n_mult": "scale multipliers", "n_mac_att": "attention MAC units",
    "n_mac_state": "DeltaNet state MAC units", "n_had": "Hadamard units, N = 1024",
    "lane_leak": "fixed lanes leaking while idle (no input registers)", "scale_block": "scale multiplies, activation-block scales (4 per group)", "scale_group": "scale multiplies, weight scale (1 per group)", "hadamard": "Hadamard, N = 1024",
    "attention": "attention MACs", "state": "DeltaNet state multiplies", "mem_weights": "memory: weights and full-precision tensors (D3: full-precision tensors only)",
    "mem_embed": "memory: embedding row", "sram_embed": "SRAM: token embedding table",
    "mem_kv": "memory: KV cache", "mem_state": "memory: DeltaNet state", "sram_weights": "SRAM: weights and full-precision tensors (D3: full-precision tensors only)",
    "sram_kv_state": "SRAM: KV cache and DeltaNet state", "dist_weights": "on-chip wires: weights to the lanes", "dist_act": "on-chip wires: activations to the lanes",
    "dist_kv_state": "on-chip wires: KV cache and state to the MAC units",
    "tile_bytes": "SRAM tile per lane", "tile_area": "tile area", "tile_side": "tile side", "weight_distance": "average distance, weights",
    "bcast_len": "one broadcast tree over all tiles", "lane_pitch": "fixed lane pitch",
    "dist_kv": "average distance, KV cache", "dist_state": "average distance, DeltaNet state", "mult": "scale multipliers", "mac": "MAC units",
}


def budget_rows(bu: dict, section: str) -> list:
    """The lines of one section of the budget, merged across the three points, in first-seen order."""
    rows = {}
    for pid, p in bu["points"].items():
        for ln in p[section]:
            r = rows.setdefault(ln["key"], {"key": ln["key"], "label": BUDGET_LABEL[ln["key"]], "unit": ln["unit"], "ev": [], "vals": {}})
            r["vals"][pid] = ln
            ev = ln.get("evidence_detail", ln["evidence"])
            if ev not in r["ev"]:
                r["ev"].append(ev)
    return list(rows.values())


def bval(ln) -> str:
    """A budget value: whole numbers with separators, else three significant digits; a spread in brackets."""
    v = ln["value"]
    s = n(v) if float(v).is_integer() and abs(v) >= 1 else sig(v, 3)
    if "spread" in ln:
        s += f" ({sig(ln['spread']['min'], 3)} to {sig(ln['spread']['max'], 3)})"
    return s


def load(name: str):
    f = RESULTS / name
    return json.loads(f.read_text()) if f.exists() else None


def context() -> dict:
    pre = yaml.safe_load((ROOT / "data" / "preregistration.yaml").read_text())
    groups = {}
    for p in pre["predictions"]:
        groups.setdefault(p["group"], []).append(p)
    pr = load("scorecard.json")
    return {"W": load("workload.json"), "WT": load("weights.json"), "PC": load("published_check.json"), "PRE": pre, "PG": groups,
            "PR": pr, "PRD": {r["id"]: r for r in pr["rows"]}, "PUB": read_yaml("data/published.yaml"), "WHY": WHY,
            "BU": load("budget.json"), "LANE": load("lane.json"), "MULT": load("mult.json"), "FWHT": load("fwht.json")}


def main() -> None:
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(TEMPLATES), undefined=jinja2.StrictUndefined,
                             keep_trailing_newline=True, trim_blocks=True, lstrip_blocks=True)
    helpers = {"budget_rows": budget_rows, "bval": bval, "n": n, "pct": pct, "gb": gb, "mb": mb, "gib": gib, "bn": bn, "mn": mn, "x": x, "rng": rng, "sig": sig, "auto": auto}
    env.filters.update(helpers)
    env.globals.update(helpers)
    ctx = context()
    for name, out in OUTPUTS.items():
        if not (TEMPLATES / name).exists():
            continue
        text = env.get_template(name).render(**ctx)
        header = f"<!-- generated from docs/templates/{name} by experiments/render_docs.py; edit the template -->\n"
        out.write_text(header + text)
        print(f"rendered {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
