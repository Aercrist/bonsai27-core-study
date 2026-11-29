"""The pre-registration is well formed and has not changed since the commit that froze it."""
import hashlib
import pathlib

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
PRE = yaml.safe_load((ROOT / "data" / "preregistration.yaml").read_text())


def test_predictions_are_well_formed():
    ids = [p["id"] for p in PRE["predictions"]]
    assert ids == [f"P{i:02d}" for i in range(1, len(ids) + 1)]
    for p in PRE["predictions"]:
        assert float(p["low"]) <= float(p["central"]) <= float(p["high"]), p["id"]
        assert p["basis"].strip() and p["claim"].strip() and p["unit"].strip()
    assert {p["group"] for p in PRE["predictions"]} == {"workload", "baseline", "H1", "H2", "H3", "H4", "H5", "method"}


def test_predictions_are_frozen():
    """The pre-registration must not change after the commit that froze it."""
    lock = ROOT / "data" / "preregistration.sha256"
    digest = hashlib.sha256((ROOT / "data" / "preregistration.yaml").read_bytes()).hexdigest()
    assert lock.read_text().split()[0] == digest, "data/preregistration.yaml was edited after it was frozen"


def test_scorecard_takes_the_budget_verdicts():
    """The master scorecard scores what the weights and the budget test; results/predictions.json keeps the weight counts only."""
    import json
    sc = json.loads((ROOT / "results" / "scorecard.json").read_text())
    bu = json.loads((ROOT / "results" / "budget.json").read_text())["predictions"]
    rows = {r["id"]: r for r in sc["rows"]}
    for r in bu["tested"]:
        assert rows[r["id"]]["verdict"] == r["verdict"] and rows[r["id"]]["observed"] == r["obtained"]
    old = json.loads((ROOT / "results" / "predictions.json").read_text())
    assert sc["scored"] == old["scored"] + bu["scored"] and sc["inside"] == old["inside"] + bu["inside"]
    assert sc["total"] - sc["scored"] == sum(r["verdict"] == "pending" for r in sc["rows"])
