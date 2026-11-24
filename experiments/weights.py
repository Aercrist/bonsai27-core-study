"""What the ternary weights look like, counted from the 27B file and from its 2B sibling.

Inputs (committed): data/<model>/<stem>.weights.csv and .weights.json, written by
tools/weight_stats.py from the weight files. The weight files are not committed.

Output: results/weights.json. Every figure here is "measured": a count over the published weights.
"""
from __future__ import annotations

import csv
import json
import math
import pathlib
import re

import numpy as np

from experiments.common import RESULTS, save_json

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODELS = {"bonsai25_27b": "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp", "bonsai2_2b": "Ternary-Bonsai-2-2B-PTQ1_0"}
GROUP = 128


def quantile(hist: np.ndarray, edges: np.ndarray, q: float) -> float:
    """Upper edge of the histogram bin that holds quantile q."""
    c = np.cumsum(hist)
    return float(edges[1:][np.searchsorted(c, q * c[-1])])


def one(key: str, stem: str) -> dict:
    base = ROOT / "data" / key / stem
    with open(f"{base}.weights.csv") as f:
        rows = list(csv.DictReader(f))
    h = json.loads(pathlib.Path(f"{base}.weights.json").read_text())
    n = sum(int(r["n"]) for r in rows)
    zero, plus, minus = (sum(int(r[k]) for r in rows) for k in ("zero", "plus", "minus"))
    zg = np.array(h["zeros_per_group"])
    groups = int(zg.sum())
    mode = int(zg.argmax())
    im, k = np.array(h["plus_minus_minus_per_group"]), np.arange(-GROUP, GROUP + 1)
    mean = float((im * k).sum() / groups)
    sd = float(math.sqrt(((k - mean) ** 2 * im).sum() / groups))
    sp = np.array(h["row_scale_spread_sixteenths_of_a_bit"])
    edges = np.arange(len(sp) + 1) / 16
    by_kind = {}
    for r in rows:
        kind = re.sub(r"blk\.\d+\.", "", r["name"]).removesuffix(".weight")
        e = by_kind.setdefault(kind, {"tensors": 0, "weights": 0, "zero": 0, "in_dim": int(r["dims"].split("x")[0]),
                                      "row_nonzeros": [], "scale_p50": []})
        e["tensors"] += 1
        e["weights"] += int(r["n"])
        e["zero"] += int(r["zero"])
        e["row_nonzeros"].append(float(r["row_nnz_mean"]))
        e["scale_p50"].append(float(r["scale_p50"]))
    for e in by_kind.values():
        e["zero_share"] = e.pop("zero") / e["weights"]
        e["row_nonzeros_mean"] = float(np.mean(e.pop("row_nonzeros")))
        p50 = e.pop("scale_p50")
        e["scale_p50_min"], e["scale_p50_max"] = min(p50), max(p50)
    nonzero = GROUP - mode
    # bits to write one group if it always had `mode` zeros: where the zeros are, then one sign per non-zero weight
    fixed_count_bits = (math.log2(math.comb(GROUP, mode)) + nonzero) / GROUP
    return {
        "label": "measured", "file": h["file"], "revision": h["revision"], "tensors": len(rows), "weights": n, "groups": groups,
        "share": {"zero": zero / n, "plus": plus / n, "minus": minus / n},
        "zeros_per_group": {
            "mode": mode, "max": int(np.nonzero(zg)[0].max()), "min": int(np.nonzero(zg)[0].min()),
            "share_at_mode": float(zg[mode] / groups), "share_40_to_44": float(zg[40:45].sum() / groups),
            "share_below_40": float(zg[:40].sum() / groups), "share_above_mode": float(zg[mode + 1:].sum() / groups),
            "nonzero_at_mode": nonzero,
        },
        "sign_balance": {"mean": mean, "sd": sd, "sd_of_fair_coins": math.sqrt(nonzero),
                         "largest": int(np.abs(k[im > 0]).max())},
        "entropy": {
            "bits_per_weight_min": min(float(r["byte_entropy_bits_per_weight"]) for r in rows),
            "bits_per_weight_max": max(float(r["byte_entropy_bits_per_weight"]) for r in rows),
            "log2_3": math.log2(3), "packed_bits_per_weight": 8 * 26 / GROUP,
            "fixed_zero_count_bits_per_weight": fixed_count_bits,
        },
        "scale": {
            "min": min(float(r["scale_min"]) for r in rows if float(r["scale_min"]) > 0),
            "max": max(float(r["scale_max"]) for r in rows),
            "zero_groups": sum(int(r["scale_zero"]) for r in rows), "negative_groups": sum(int(r["scale_negative"]) for r in rows),
        },
        "row_scale_spread_bits": {"p50": quantile(sp, edges, 0.5), "p95": quantile(sp, edges, 0.95), "p99": quantile(sp, edges, 0.99),
                                  "max": max(float(r["row_scale_spread_bits_max"]) for r in rows), "rows": int(sp.sum())},
        "by_kind": by_kind,
    }


def main() -> None:
    out = {key: one(key, stem) for key, stem in MODELS.items()}
    big = out["bonsai25_27b"]
    out["predictions"] = {"P01": big["share"]["zero"], "P02": big["zeros_per_group"]["share_40_to_44"],
                          "P03": big["row_scale_spread_bits"]["p95"]}
    save_json(out, RESULTS / "weights.json")
    z = big["zeros_per_group"]
    print(f"weights: {big['weights'] / 1e9:.2f}B counted; {100 * big['share']['zero']:.2f}% zeros; "
          f"{100 * z['share_at_mode']:.1f}% of groups hold exactly {z['mode']} zeros (max {z['max']}); "
          f"row scale spread p95 {big['row_scale_spread_bits']['p95']:.2f} bits")


if __name__ == "__main__":
    main()
