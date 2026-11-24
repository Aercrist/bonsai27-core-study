"""Count the ternary weights of a local GGUF file: zeros, signs, scales, per tensor.

    python tools/weight_stats.py --gguf /path/to/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
        --manifest data/bonsai25_27b/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp

Reads the weights through the offsets in the manifest (tools/fetch_gguf_manifest.py), one tensor at
a time, and writes <manifest>.weights.csv (one row per tensor) and <manifest>.weights.json (three
histograms: zeros per group, plus minus minus per group, and the spread of the scales inside one
output row). The weight file itself is never committed; these two tables are.

PTQ1_0 block (28 bytes per 128 weights), as in `dequantize_row_ptq1_0` of the PrismML llama.cpp fork:
bytes 0-23 hold five base-3 digits each, bytes 24-25 hold four each, bytes 26-27 are the FP16 scale.
Digit n of byte b is ((b * 3**n mod 256) * 3) >> 8, and the weight is (digit - 1) * scale.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib

import numpy as np

BLOCK, GROUP = 28, 128
SPREAD_BINS = np.arange(0, 16 * 16 + 1) / 16  # row scale spread, sixteenths of a bit, up to 16 bits


def digit_tables():
    """For every byte value: how many of its digits are 0 (-1), 1 (zero weight) and 2 (+1)."""
    b = np.arange(256, dtype=np.int64)
    digits = np.stack([(((b * 3 ** n) & 0xFF) * 3) >> 8 for n in range(5)], axis=1)  # [256, 5]
    count5 = np.stack([(digits == v).sum(axis=1) for v in range(3)], axis=1).astype(np.uint8)
    count4 = np.stack([(digits[:, :4] == v).sum(axis=1) for v in range(3)], axis=1).astype(np.uint8)
    return digits, count5, count4


def entropy_bits(counts: np.ndarray) -> float:
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())


def tensor_stats(raw: np.ndarray, in_dim: int, tables, hists: dict) -> dict:
    _, count5, count4 = tables
    blocks = raw.reshape(-1, BLOCK)
    per_block = count5[blocks[:, :24]].sum(axis=1, dtype=np.int32) + count4[blocks[:, 24:26]].sum(axis=1, dtype=np.int32)  # [blocks, 3]
    minus, zero, plus = (int(x) for x in per_block.sum(axis=0))
    groups_per_row = in_dim // GROUP
    zeros = per_block[:, 1]
    row_nnz = (GROUP - zeros).reshape(-1, groups_per_row).sum(axis=1)
    hists["zeros_per_group"] += np.bincount(zeros, minlength=GROUP + 1)
    hists["plus_minus_minus_per_group"] += np.bincount(per_block[:, 2] - per_block[:, 0] + GROUP, minlength=2 * GROUP + 1)
    scale = np.ascontiguousarray(blocks[:, 26:28]).view("<f2").astype(np.float64).ravel()
    nz = np.abs(scale[scale != 0])
    # spread of the scales inside one output row, in bits; rows whose scales are all zero are left out
    rows = np.where(scale != 0, np.abs(scale), np.nan).reshape(-1, groups_per_row)
    live = ~np.isnan(rows).all(axis=1)
    spread = np.log2(np.nanmax(rows[live], axis=1) / np.nanmin(rows[live], axis=1)) if live.any() else np.zeros(0)
    hists["row_scale_spread_sixteenths_of_a_bit"] += np.histogram(spread, bins=SPREAD_BINS)[0]
    q = lambda a, p: float(np.quantile(a, p)) if len(a) else 0.0  # noqa: E731
    byte_hist = np.bincount(blocks[:, :24].ravel(), minlength=256)
    return {
        "n": int(blocks.shape[0]) * GROUP, "minus": minus, "zero": zero, "plus": plus,
        "row_nnz_min": int(row_nnz.min()), "row_nnz_mean": float(row_nnz.mean()), "row_nnz_max": int(row_nnz.max()),
        "group_zero_min": int(zeros.min()), "group_zero_p50": int(np.median(zeros)), "group_zero_max": int(zeros.max()),
        "groups_40_to_44_zeros": int(((zeros >= 40) & (zeros <= 44)).sum()),
        "scale_negative": int((scale < 0).sum()), "scale_zero": int((scale == 0).sum()),
        "scale_min": float(nz.min()) if len(nz) else 0.0, "scale_p05": q(nz, 0.05), "scale_p50": q(nz, 0.5),
        "scale_p95": q(nz, 0.95), "scale_max": float(nz.max()) if len(nz) else 0.0,
        "row_scale_spread_bits_p50": q(spread, 0.5), "row_scale_spread_bits_p95": q(spread, 0.95),
        "row_scale_spread_bits_max": float(spread.max()) if len(spread) else 0.0,
        "byte_entropy_bits_per_weight": entropy_bits(byte_hist) / 5,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gguf", required=True, type=pathlib.Path)
    ap.add_argument("--manifest", required=True, type=pathlib.Path, help="path of the manifest without its suffix")
    args = ap.parse_args()
    src = json.loads(args.manifest.with_name(args.manifest.name + ".source.json").read_text())
    assert args.gguf.stat().st_size == src["file_bytes"], "the local file is not the file the manifest describes"
    data = np.memmap(args.gguf, dtype=np.uint8, mode="r", offset=src["data_start"])
    tables = digit_tables()
    hists = {"zeros_per_group": np.zeros(GROUP + 1, np.int64), "plus_minus_minus_per_group": np.zeros(2 * GROUP + 1, np.int64),
             "row_scale_spread_sixteenths_of_a_bit": np.zeros(len(SPREAD_BINS) - 1, np.int64)}
    out = args.manifest.with_name(args.manifest.name + ".weights.csv")
    with open(args.manifest.with_name(args.manifest.name + ".tensors.csv")) as f, open(out, "w", newline="") as g:
        w = None
        for r in csv.DictReader(f):
            if r["type_name"] != "PTQ1_0":
                continue
            in_dim = int(r["dims"].split("x")[0])
            off, nbytes = int(r["offset"]), int(r["type_bytes"])
            row = {"name": r["name"], "dims": r["dims"], **tensor_stats(np.asarray(data[off:off + nbytes]), in_dim, tables, hists)}
            assert row["n"] == int(r["n_elements"]) and row["minus"] + row["zero"] + row["plus"] == row["n"], r["name"]
            row = {k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()}
            if w is None:
                w = csv.DictWriter(g, fieldnames=list(row), lineterminator="\n")
                w.writeheader()
            w.writerow(row)
    # plus_minus_minus_per_group[i] counts the groups whose (plus - minus) is i - 128
    summary = {"file": src["file"], "revision": src["revision"], "group": GROUP, **{k: v.tolist() for k, v in hists.items()}}
    args.manifest.with_name(args.manifest.name + ".weights.json").write_text(json.dumps(summary) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
