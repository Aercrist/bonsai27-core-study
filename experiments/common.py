"""Shared helpers for this study's experiments: paths, plot style, JSON output."""
from __future__ import annotations

import json
import pathlib

import yaml

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIG = RESULTS
RESULTS.mkdir(exist_ok=True)

# One colour per platform family, used in every figure.
PALETTE = {"G0": "#7f8c8d", "G1": "#34495e", "E": "#d68910", "D1": "#2471a3", "D2": "#c0392b", "D3": "#8e44ad", "D5": "#16a085"}


def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "font.size": 9, "axes.titlesize": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.alpha": 0.25, "legend.frameon": False, "savefig.bbox": "tight",
    })


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if hasattr(x, "item") and not isinstance(x, (str, bytes)):
        try:
            x = x.item()
        except Exception:
            pass
    if isinstance(x, float):
        return float(f"{x:.6g}")  # six significant digits, so microsecond-scale constants survive
    return x


def save_json(obj, path: pathlib.Path) -> None:
    path.write_text(json.dumps(_clean(obj), indent=1, default=float) + "\n")


def _numeric(x):
    """PyYAML (YAML 1.1) reads `8.0e12` as a string; coerce such scalars to float."""
    if isinstance(x, dict):
        return {k: _numeric(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_numeric(v) for v in x]
    if isinstance(x, str):
        try:
            return float(x)
        except ValueError:
            return x
    return x


def read_yaml(path: pathlib.Path | str) -> dict:
    p = pathlib.Path(path)
    return _numeric(yaml.safe_load((p if p.is_absolute() else ROOT / p).read_text()))
