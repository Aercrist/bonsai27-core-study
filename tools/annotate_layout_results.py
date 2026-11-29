"""Add the plain-reading summaries of flow/search_summary.py to the committed layout results.

    python tools/annotate_layout_results.py

No place and route: it reads results/lane.json, mult.json and fwht.json and writes them back with
`clock_search` per lane design and a `gate_level_note`. Running it twice changes nothing.
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flow import search_summary as S  # noqa: E402


def main() -> None:
    for kind in ("lane", "mult", "fwht"):
        path = ROOT / "results" / f"{kind}.json"
        out = json.loads(path.read_text())
        out["gate_level_note"] = S.GATE_LEVEL_NOTES[kind]
        if kind == "lane":
            max_runs = out["flow"]["search"]["max_runs"]
            for name, d in out["designs"].items():
                if "failed" not in d:
                    d["clock_search"] = S.clock_search(d["search"], d["clock_period_ps"], max_runs[name[0]])
        path.write_text(json.dumps(out, indent=1) + "\n")
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
