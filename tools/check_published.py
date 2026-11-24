"""Check data/published.yaml against the text of PrismML's two whitepapers.

    python tools/check_published.py --demo /path/to/clone/of/PrismML-Eng/Bonsai-demo

The speed tables in data/published.yaml were copied by hand. This script extracts the text of the
PDFs (needs `pdftotext`) and confirms that every table row appears there with the same numbers, and
that the scalar figures appear as printed. It writes results/published_check.json. The PDFs are
not committed; the result is.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
PAPERS = {"bonsai25": "bonsai-2-5-27b-whitepaper.pdf", "bonsai2": "bonsai-2-27b-whitepaper.pdf"}
TABLES = [("speed_plain_2026_11", "rows", "bonsai25"), ("speed_draft_2026_11", "rows", "bonsai25"),
          ("speed_energy_2026_09", "rows", "bonsai2"), ("speed_energy_2026_09", "apple_pq2_0_metal", "bonsai2")]
# Figures as printed, and the paper that prints them.
STRINGS = {
    "bonsai2": ["26,238,464", "0.0976%", "52 MB", "53.80", "5.80", "5.93", "7.25", "1.72", "1.76", "2.16", "8.49",
                "36 rather than 34", "201 GB/s", "27.0 W", "32.8 W", "0.17 W", "1.47 W", "76–91%", "2026-09-16"],
    "bonsai25": ["24.35B", "0.47B", "2.54B", "27.36B", "262K", "26.9B", "99.3%", "109 tokens/s", "1,020", "September 17, 2026"],
}


def printed(v: float) -> set[str]:
    """The ways a table may print a number."""
    v = float(v)
    out = {f"{v:g}", f"{v:.1f}", f"{v:.2f}", f"{v:.3f}"}
    if v.is_integer():
        out.add(str(int(v)))
    return out


def row_found(lines: list[str], row: dict) -> bool:
    words = row["device"].replace("NVIDIA ", "").replace("Apple ", "").split()[:2]
    numbers = [v for k, v in row.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and k != "drafts"]
    for line in lines:
        if all(w in line for w in words):
            tokens = set(re.findall(r"\d+(?:\.\d+)?", line))
            if all(printed(v) & tokens for v in numbers):
                return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--demo", required=True, type=pathlib.Path)
    args = ap.parse_args()
    pub = yaml.safe_load((ROOT / "data" / "published.yaml").read_text())
    text = {k: subprocess.run(["pdftotext", "-layout", str(args.demo / f), "-"], capture_output=True, text=True, check=True).stdout
            for k, f in PAPERS.items()}
    commit = subprocess.run(["git", "-C", str(args.demo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    tables = []
    for block, key, paper in TABLES:
        rows = pub[block][key]
        missing = [r["device"] for r in rows if not row_found(text[paper].splitlines(), r)]
        tables.append({"block": block, "key": key, "paper": PAPERS[paper], "rows": len(rows), "confirmed": len(rows) - len(missing), "missing": missing})
    strings = [{"paper": PAPERS[p], "text": s, "found": s in text[p]} for p, items in STRINGS.items() for s in items]
    out = {"demo_commit": commit, "tables": tables, "strings": strings,
           "rows": sum(t["rows"] for t in tables), "rows_confirmed": sum(t["confirmed"] for t in tables),
           "strings_found": sum(s["found"] for s in strings), "strings_total": len(strings)}
    (ROOT / "results" / "published_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(f"published figures: {out['rows_confirmed']}/{out['rows']} table rows and {out['strings_found']}/{out['strings_total']} scalars found in the PDFs")


if __name__ == "__main__":
    main()
