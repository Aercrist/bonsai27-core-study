"""Score the pre-registered predictions (data/preregistration.yaml, frozen before any simulation)
against what the experiments produced. Writes results/predictions.json.

Nothing here changes a prediction. A prediction whose experiment has not run is reported as pending.
"""
from __future__ import annotations

import json
import pathlib

import yaml

from experiments.common import RESULTS, save_json

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name: str) -> dict:
    p = RESULTS / name
    return json.loads(p.read_text()) if p.exists() else {}


def observed() -> dict:
    """Prediction id -> (observed value or None, note). Each experiment publishes its own
    `predictions` block; this only collects them."""
    out = {}
    for name, note in (("weights.json", "counted over all 26.87B ternary weights"),):
        for pid, v in _load(name).get("predictions", {}).items():
            out[pid] = (v, note)
    return out


def main() -> dict:
    pre = yaml.safe_load((ROOT / "data" / "preregistration.yaml").read_text())
    obs = observed()
    rows, hit, scored = [], 0, 0
    for p in pre["predictions"]:
        v, note = obs.get(p["id"], (None, ""))
        low, high = float(p["low"]), float(p["high"])
        if v is None:
            verdict = "untestable" if note.startswith("untestable") else "pending"
        else:
            inside = low <= v <= high
            verdict = "inside" if inside else ("above" if v > high else "below")
            scored += 1
            hit += inside
        rows.append({"id": p["id"], "group": p["group"], "claim": p["claim"], "unit": p["unit"], "central": float(p["central"]),
                     "low": low, "high": high, "observed": v, "verdict": verdict, "note": note})
    by_group = {}
    for r in rows:
        g = by_group.setdefault(r["group"], {"inside": 0, "scored": 0, "total": 0})
        g["total"] += 1
        if r["verdict"] not in ("pending", "untestable"):
            g["scored"] += 1
            g["inside"] += r["verdict"] == "inside"
    out = {"label": "predictions frozen before simulation; an observed value is modeled unless its note says it is measured",
           "frozen_on": str(pre["frozen_on"]), "rows": rows, "inside": hit, "scored": scored, "total": len(rows), "by_group": by_group}
    save_json(out, RESULTS / "predictions.json")
    for r in rows:
        if r["observed"] is not None:
            print(f"{r['id']} {r['verdict']:8s} predicted {r['central']:>7g} ({r['low']:g}-{r['high']:g}) observed {r['observed']:.3g}  {r['claim'][:70]}")
    print(f"predictions: {hit} of {scored} scored are inside their range; {len(rows) - scored} pending")
    return out


if __name__ == "__main__":
    main()
