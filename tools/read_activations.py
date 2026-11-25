#!/usr/bin/env python3
"""Read the activation dumps written by the hook in tools/dump_activations.patch.

The hook sits in the CPU matmul of PrismML's llama.cpp fork. For every matmul with a ternary
weight tensor it appends the activations, already quantized to the kernel's input type, to
`<dir>/<weight tensor name>.act`. With PTQ1_0 weights that type is Q8_0: blocks of 32 int8 values
with one FP16 scale.

  python tools/read_activations.py DIR            summary of every file in DIR
  python tools/read_activations.py DIR --npz OUT  also write int8 values and scales to OUT.npz

Record layout: int32 magic 'BACT', ne10 (values per row), ne11 (rows), activation type, bytes per
row; then ne11 rows. One record per matmul call, in call order.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

MAGIC = 0x54434142
Q8_0 = 8            # GGML_TYPE_Q8_0
QK8_0 = 32
BLOCK = np.dtype([("d", "<f2"), ("qs", "i1", (QK8_0,))])


def read(path: Path) -> dict:
    """All rows of one dump: `q` int8 [rows, ne10], `d` float32 [rows, ne10 / 32], `calls` rows per call."""
    raw = path.read_bytes()
    q, d, calls, at = [], [], [], 0
    while at < len(raw):
        magic, ne10, ne11, act_type, row = np.frombuffer(raw, "<i4", 5, at)
        if magic != MAGIC:
            raise ValueError(f"{path}: bad record at byte {at}")
        if act_type != Q8_0 or row != BLOCK.itemsize * ne10 // QK8_0:
            raise ValueError(f"{path}: activation type {act_type} with {row} bytes per row is not Q8_0")
        at += 20
        blocks = np.frombuffer(raw, BLOCK, ne11 * ne10 // QK8_0, at).reshape(ne11, ne10 // QK8_0)
        at += ne11 * row
        q.append(blocks["qs"].reshape(ne11, ne10))
        d.append(blocks["d"].astype(np.float32))
        calls.append(int(ne11))
    return {"q": np.concatenate(q), "d": np.concatenate(d), "calls": calls}


def summary(a: dict) -> dict:
    q = a["q"].astype(np.int64)
    return {
        "rows": int(q.shape[0]),
        "values_per_row": int(q.shape[1]),
        "calls": len(a["calls"]),
        "zero_share": round(float((q == 0).mean()), 4),
        "mean_abs": round(float(np.abs(q).mean()), 2),
        "share_at_127": round(float((np.abs(q) == 127).mean()), 5),
        "share_abs_le_8": round(float((np.abs(q) <= 8).mean()), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    ap.add_argument("--npz", type=Path)
    a = ap.parse_args()
    out = {}
    for path in sorted(a.dir.glob("*.act")):
        data = read(path)
        name = path.name[: -len(".act")]
        print(name, summary(data))
        out[name + ":q"] = data["q"]
        out[name + ":d"] = data["d"]
    if a.npz:
        np.savez_compressed(a.npz, **out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
