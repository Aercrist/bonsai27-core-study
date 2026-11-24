"""Count the ternary weights of a local GGUF file: zeros, signs, scales, per tensor.

    python tools/weight_stats.py --gguf /path/to/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
        --manifest data/bonsai25_27b/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp

Reads the weights through the offsets in the manifest (tools/fetch_gguf_manifest.py), one tensor at
a time, and writes <manifest>.weights.csv. The weight file itself is never committed; this table is.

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


def tensor_stats(raw: np.ndarray, in_dim: int, tables) -> dict:
    _, count5, count4 = tables
    blocks = raw.reshape(-1, BLOCK)
    per_block = count5[blocks[:, :24]].sum(axis=1, dtype=np.int32) + count4[blocks[:, 24:26]].sum(axis=1, dtype=np.int32)  # [blocks, 3]
    minus, zero, plus = (int(x) for x in per_block.sum(axis=0))
    groups_per_row = in_dim // GROUP
    row_nnz = (GROUP - per_block[:, 1]).reshape(-1, groups_per_row).sum(axis=1)
    scale = np.ascontiguousarray(blocks[:, 26:28]).view("<f2").astype(np.float64).ravel()
    nz = np.abs(scale[scale != 0])
    gz = per_block[:, 1] / GROUP
    q = lambda a, p: float(np.quantile(a, p)) if len(a) else 0.0  # noqa: E731
    byte_hist = np.bincount(blocks[:, :24].ravel(), minlength=256)
    return {
        "n": int(blocks.shape[0]) * GROUP, "minus": minus, "zero": zero, "plus": plus,
        "row_nnz_min": int(row_nnz.min()), "row_nnz_mean": float(row_nnz.mean()), "row_nnz_max": int(row_nnz.max()),
        "group_zero_p05": q(gz, 0.05), "group_zero_p50": q(gz, 0.5), "group_zero_p95": q(gz, 0.95),
        "scale_negative": int((scale < 0).sum()), "scale_zero": int((scale == 0).sum()),
        "scale_min": float(nz.min()) if len(nz) else 0.0, "scale_p05": q(nz, 0.05), "scale_p50": q(nz, 0.5),
        "scale_p95": q(nz, 0.95), "scale_max": float(nz.max()) if len(nz) else 0.0,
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
    out = args.manifest.with_name(args.manifest.name + ".weights.csv")
    with open(args.manifest.with_name(args.manifest.name + ".tensors.csv")) as f, open(out, "w", newline="") as g:
        w = None
        for r in csv.DictReader(f):
            if r["type_name"] != "PTQ1_0":
                continue
            in_dim = int(r["dims"].split("x")[0])
            off, nbytes = int(r["offset"]), int(r["type_bytes"])
            row = {"name": r["name"], "dims": r["dims"], **tensor_stats(np.asarray(data[off:off + nbytes]), in_dim, tables)}
            assert row["n"] == int(r["n_elements"]) and row["minus"] + row["zero"] + row["plus"] == row["n"], r["name"]
            row = {k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()}
            if w is None:
                w = csv.DictWriter(g, fieldnames=list(row), lineterminator="\n")
                w.writeheader()
            w.writerow(row)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
