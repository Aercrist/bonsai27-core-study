"""The designs of the ternary lane and how weights and activations map to their pins.

R2 is ternary_lane.sv (two-bit weight codes), R1 is ternary_lane_packed.sv (PTQ1_0 bytes), and
F0 .. F7 are the fixed lanes of generated/manifest.json. Each design is a flow/simlib.py `Dut`: one
input word and one output word per clock. Used by verify.py, layout.py and tests/test_rtl_lane.py.
Importing this module puts flow/ on the import path.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "flow"))
sys.path.insert(0, str(HERE))

import gen_fixed            # noqa: E402
import ref                  # noqa: E402
from simlib import Dut      # noqa: E402

BUILD = HERE / "build"
XW, SW = gen_fixed.XW, gen_fixed.SW     # bits of an activation and of a sum
MANIFEST = json.loads((HERE / "generated" / "manifest.json").read_text())
FIXED = {lane["design"]: lane for lane in MANIFEST["lanes"]}
NAMES = ["R2", "R1", *FIXED]
SUM = (("sum", ref.NSUB * SW),)


def dut(name: str) -> Dut:
    if name == "R2":
        return Dut("ternary_lane", (HERE / "ternary_lane.sv", HERE / "ternary_sum.sv"),
                   (("x", ref.GROUP * XW), ("w", ref.GROUP * 2)), SUM)
    if name == "R1":
        return Dut("ternary_lane_packed", (HERE / "ternary_lane_packed.sv", HERE / "ptq1_0_unpack.sv", HERE / "ternary_sum.sv"),
                   (("x", ref.GROUP * XW), ("q", ref.PACKED * 8)), SUM)
    lane = FIXED[name]
    return Dut(lane["module"], (HERE / "generated" / f"{lane['module']}.sv",), (("x", XW * len(lane["kept_activations"])),), SUM)


def fixed_block(name: str) -> np.ndarray:
    """The 28 bytes of the group a fixed lane is wired to."""
    return np.frombuffer(bytes.fromhex(FIXED[name]["block_hex"]), np.uint8)


def pack_codes(code: np.ndarray) -> np.ndarray:
    """Two-bit codes [n, 128] -> bytes [n, 32], code k in bits 2k and 2k + 1 of the word."""
    c = np.asarray(code, np.uint8).reshape(len(code), -1, 4)
    return c[..., 0] | c[..., 1] << 2 | c[..., 2] << 4 | c[..., 3] << 6


def words(name: str, x: np.ndarray, blocks: np.ndarray | None = None, code: np.ndarray | None = None) -> np.ndarray:
    """Input words of a design, one per clock. x int8 [n, 128]; blocks uint8 [n, >= 26] for R1 and R2
    (R2 takes `code` [n, 128] instead when given); a fixed lane takes x only."""
    xb = np.ascontiguousarray(x, np.int8).view(np.uint8)
    if name == "R2":
        return np.concatenate([xb, pack_codes(ref.codes(ref.unpack(blocks)) if code is None else code)], axis=1)
    if name == "R1":
        return np.concatenate([xb, blocks[:, :ref.PACKED]], axis=1)
    return xb[:, FIXED[name]["kept_activations"]]


def sums(dout: np.ndarray) -> np.ndarray:
    """Output words [n, 7] -> the four sums, int32 [n, 4]."""
    v = np.zeros((len(dout), 8), np.uint8)
    v[:, :dout.shape[1]] = dout
    v = v.view("<u8")[:, 0]
    f = np.stack([(v >> np.uint64(SW * b)) & np.uint64((1 << SW) - 1) for b in range(ref.NSUB)], axis=1).astype(np.int32)
    return (f ^ (1 << (SW - 1))) - (1 << (SW - 1))
