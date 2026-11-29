"""Docs are rendered from results, and their wording follows the house rules."""
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
GENERATED = ["README.md", "docs/00_hypotheses.md", "docs/01_workload.md", "docs/02_budget.md"]
PUBLIC = GENERATED + ["docs/sources.md"]


def test_docs_are_in_sync_with_results():
    """Re-rendering must not change any committed doc."""
    before = {t: (ROOT / t).read_text() for t in GENERATED}
    subprocess.run([sys.executable, "-m", "experiments.render_docs"], cwd=ROOT, check=True, capture_output=True)
    assert before == {t: (ROOT / t).read_text() for t in GENERATED}


def test_wording_rules():
    """No 'orders of magnitude' claims, no dashes used as punctuation, and the README states the study's independence."""
    for name in PUBLIC:
        text = (ROOT / name).read_text()
        assert "orders of magnitude" not in text.lower(), name
        assert "—" not in text, f"{name}: em dash"
    readme = (ROOT / "README.md").read_text()
    assert "not affiliated with" in readme
    assert "Nothing was taped out or measured on silicon" in readme
