"""The four multiplier designs and how operands map to their pins.

Each design is a flow/simlib.py `Dut`: one input word and one output word per clock. Used by
verify.py, layout.py and tests/test_rtl_mult.py. Importing this module puts flow/ on the import path.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "flow"))

from simlib import Dut      # noqa: E402

BUILD = HERE / "build"
# name: (kind, bits of a, bits of b, bits of the result)
SHAPE = {"mult_s16x16": ("mult", 16, 16, 32), "mult_s16x4": ("mult", 16, 4, 20),
         "mac_s16x16": ("mac", 16, 16, 40), "mac_s16x4": ("mac", 16, 4, 28)}
NAMES = list(SHAPE)


def is_mac(name: str) -> bool:
    return SHAPE[name][0] == "mac"


def dut(name: str) -> Dut:
    kind, aw, bw, rw = SHAPE[name]
    core = HERE / ("mac_s.sv" if kind == "mac" else "mult_s.sv")
    ins = (("a", aw), ("b", bw)) + ((("clear", 1),) if kind == "mac" else ())
    return Dut(name, (HERE / f"{name}.sv", core), ins, (("acc" if kind == "mac" else "p", rw),))


def words(name: str, a, b, clear=None) -> np.ndarray:
    """Input words, one per clock: a in the low bits, then b, then clear (accumulators only)."""
    kind, aw, bw, _ = SHAPE[name]
    a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
    assert a.min() >= -(1 << (aw - 1)) and a.max() < 1 << (aw - 1) and b.min() >= -(1 << (bw - 1)) and b.max() < 1 << (bw - 1)
    v = (a & ((1 << aw) - 1)) | (b & ((1 << bw) - 1)) << aw
    if kind == "mac":
        v = v | np.asarray(clear, np.int64) << (aw + bw)
    return np.ascontiguousarray(v.astype("<u8")[:, None]).view(np.uint8)[:, :dut(name).in_bytes]


def value(name: str, dout: np.ndarray) -> np.ndarray:
    """Output words -> the signed result, int64 [n]."""
    rw = SHAPE[name][3]
    v = np.zeros((len(dout), 8), np.uint8)
    v[:, :dout.shape[1]] = dout
    u = v.view("<u8")[:, 0].astype(np.int64) & ((1 << rw) - 1)
    return (u ^ (1 << (rw - 1))) - (1 << (rw - 1))
