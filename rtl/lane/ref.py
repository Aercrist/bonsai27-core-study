"""NumPy reference of the ternary lane: the PTQ1_0 weight decode and the four integer sums of a group.

    python rtl/lane/ref.py        # checks the decode against the weight counts in data/

The arithmetic is that of PrismML llama.cpp `prism-b12178-03ec600`: the decode is
`dequantize_row_ptq1_0` (ggml/src/ggml-quants.c) and the sums are the integer part of
`ggml_vec_dot_ptq1_0_q8_0_generic` (ggml/src/ggml-cpu/quants.c). One group is 128 weights against
128 int8 activations that were quantized in four sub-blocks of 32; the kernel forms one integer sum
per sub-block and only then applies the floating-point scales. The scales are not part of the lane.
"""
from __future__ import annotations

import csv
import json
import os
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRATCH = pathlib.Path(os.environ.get("BONSAI_SCRATCH", pathlib.Path.home() / "scratch" / "bonsai"))
MANIFEST = ROOT / "data" / "bonsai25_27b" / "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp"
GGUF = pathlib.Path(os.environ.get("BONSAI_GGUF", SCRATCH / "models" / (MANIFEST.name + ".gguf")))

GROUP, SUB, NSUB = 128, 32, 4       # weights per group, weights per sub-block, sub-blocks
BLOCK, PACKED = 28, 26              # bytes of a PTQ1_0 block, and of its weights without the scale
SUM_MIN, SUM_MAX = -SUB * 128, SUB * 128    # a sum of 32 terms, each in -128 .. +128

_B = np.arange(256)
DIGITS = np.stack([(((_B * 3 ** n) & 0xFF) * 3) >> 8 for n in range(5)], axis=1).astype(np.uint8)  # [byte, n]

# Element k of a group is digit DIGIT_OF[k] of byte BYTE_OF[k] (the traversal of dequantize_row_ptq1_0).
BYTE_OF, DIGIT_OF = np.zeros(GROUP, np.intp), np.zeros(GROUP, np.intp)
for _n in range(5):
    BYTE_OF[16 * _n + np.arange(16)], DIGIT_OF[16 * _n + np.arange(16)] = np.arange(16), _n
    BYTE_OF[80 + 8 * _n + np.arange(8)], DIGIT_OF[80 + 8 * _n + np.arange(8)] = 16 + np.arange(8), _n
for _n in range(4):
    BYTE_OF[120 + 2 * _n + np.arange(2)], DIGIT_OF[120 + 2 * _n + np.arange(2)] = 24 + np.arange(2), _n


def unpack(blocks: np.ndarray) -> np.ndarray:
    """PTQ1_0 bytes [..., 26 or 28] -> weights [..., 128] int8 in {-1, 0, +1}, in element order."""
    return DIGITS[blocks[..., BYTE_OF], DIGIT_OF].astype(np.int8) - 1


def pack(trits: np.ndarray) -> np.ndarray:
    """Weights [..., 128] in {-1, 0, +1} -> the 26 weight bytes, as `quantize_row_ptq1_0_ref` writes them."""
    d = np.asarray(trits, np.int64) + 1
    out = np.zeros(d.shape[:-1] + (PACKED,), np.uint8)
    for byte in range(PACKED):
        v = np.zeros(d.shape[:-1], np.int64)
        for k in np.nonzero(BYTE_OF == byte)[0]:      # ascending k is ascending digit number
            v = v * 3 + d[..., k]
        if byte >= 24:                                # four digits: the first one moves to the top place
            v = v * 3
        out[..., byte] = (v * 256 + 242) // 243
    return out


def codes(trits: np.ndarray) -> np.ndarray:
    """The two-bit code of each weight, as in PQ2_0: 0 = -1, 1 = 0, 2 = +1."""
    return (np.asarray(trits, np.int8) + 1).astype(np.uint8)


CODE_VALUE = np.array([-1, 0, 1, 0], np.int8)   # code 3 is not ternary; the lane adds nothing for it


def lane_sums(trits: np.ndarray, x: np.ndarray) -> np.ndarray:
    """S_b = sum of t_k * x_k over sub-block b. trits, x [..., 128] -> int32 [..., 4]."""
    prod = np.asarray(trits, np.int32) * np.asarray(x, np.int32)
    return prod.reshape(prod.shape[:-1] + (NSUB, SUB)).sum(-1)


def quantize_q8_0(x: np.ndarray) -> np.ndarray:
    """float32 [..., 32 k] -> int8, as `quantize_row_q8_0_ref`: per 32 values the largest magnitude
    maps to 127 and every value is rounded to nearest, halves away from zero (`roundf`)."""
    x = np.asarray(x, np.float32)
    b = x.reshape(x.shape[:-1] + (-1, SUB))
    d = np.abs(b).max(-1, keepdims=True) / np.float32(127)
    with np.errstate(divide="ignore"):
        inv = np.where(d != 0, np.float32(1) / d, np.float32(0)).astype(np.float32)
    v = (b * inv).astype(np.float64)                  # the float32 product, held exactly
    return (np.sign(v) * np.floor(np.abs(v) + 0.5)).astype(np.int8).reshape(x.shape)


class Weights:
    """The ternary tensors of the GGUF file, read through the committed tensor table."""

    def __init__(self, gguf: pathlib.Path = GGUF, manifest: pathlib.Path = MANIFEST):
        self.source = json.loads(manifest.with_name(manifest.name + ".source.json").read_text())
        if gguf.stat().st_size != self.source["file_bytes"]:
            raise ValueError(f"{gguf} is not the file the manifest describes")
        self.data = np.memmap(gguf, dtype=np.uint8, mode="r", offset=self.source["data_start"])
        self.tensors = {}                             # name -> (offset, groups per row, rows)
        with open(manifest.with_name(manifest.name + ".tensors.csv")) as f:
            for r in csv.DictReader(f):
                if r["type_name"] == "PTQ1_0":
                    n_in, n_out = (int(v) for v in r["dims"].split("x"))
                    self.tensors[r["name"]] = (int(r["offset"]), n_in // GROUP, n_out)

    def blocks(self, name: str, rows, groups) -> np.ndarray:
        """The 28-byte blocks of (row, group) pairs of one tensor -> uint8 [n, 28]."""
        offset, per_row, n_rows = self.tensors[name]
        rows, groups = np.asarray(rows, np.int64), np.asarray(groups, np.int64)
        assert (rows < n_rows).all() and (groups < per_row).all()
        start = offset + (rows * per_row + groups) * BLOCK
        return self.data[start[:, None] + np.arange(BLOCK)]


def main() -> None:
    assert DIGITS.max() == 2
    every = np.stack(np.meshgrid(*[np.arange(-1, 2)] * 5, indexing="ij"), -1).reshape(-1, 5)    # all 243 groups of 5
    t = np.zeros((243, GROUP), np.int8)
    for n in range(5):
        t[:, 16 * n:16 * n + 16] = t[:, 80 + 8 * n:80 + 8 * n + 8] = every[:, n:n + 1]
    for n in range(4):
        t[:, 120 + 2 * n:120 + 2 * n + 2] = every[:, n:n + 1]
    assert (unpack(pack(t)) == t).all()
    w = Weights()
    with open(MANIFEST.with_name(MANIFEST.name + ".weights.csv")) as f:
        counted = {r["name"]: r for r in csv.DictReader(f)}
    for name in ("blk.3.attn_k.weight", "blk.40.ssm_out.weight"):
        offset, per_row, n_rows = w.tensors[name]
        raw = np.asarray(w.data[offset:offset + per_row * n_rows * BLOCK]).reshape(-1, BLOCK)
        t = unpack(raw)
        got = [int((t == v).sum()) for v in (-1, 0, 1)]
        want = [int(counted[name][k]) for k in ("minus", "zero", "plus")]
        assert got == want, (name, got, want)
        assert (pack(t) == raw[:, :PACKED]).all(), name
        print(f"{name}: {t.shape[0]} groups, minus/zero/plus {got} as in the weight counts; pack(unpack) is the file")


if __name__ == "__main__":
    main()
