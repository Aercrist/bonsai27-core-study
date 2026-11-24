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
}


def load(name: str):
    f = RESULTS / name
    return json.loads(f.read_text()) if f.exists() else None


def context() -> dict:
    pre = yaml.safe_load((ROOT / "data" / "preregistration.yaml").read_text())
    groups = {}
    for p in pre["predictions"]:
        groups.setdefault(p["group"], []).append(p)
    pr = load("predictions.json")
    return {"W": load("workload.json"), "WT": load("weights.json"), "PC": load("published_check.json"), "PRE": pre, "PG": groups,
            "PR": pr, "PRD": {r["id"]: r for r in pr["rows"]}, "PUB": read_yaml("data/published.yaml"), "WHY": WHY}


def main() -> None:
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(TEMPLATES), undefined=jinja2.StrictUndefined,
                             keep_trailing_newline=True, trim_blocks=True, lstrip_blocks=True)
    helpers = {"n": n, "pct": pct, "gb": gb, "mb": mb, "gib": gib, "bn": bn, "mn": mn, "x": x, "rng": rng, "sig": sig, "auto": auto}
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
