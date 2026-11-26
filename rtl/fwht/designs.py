"""The Walsh-Hadamard unit at its three sizes and how transforms map to its pins, clock by clock.

Each size is a flow/simlib.py `Dut`. The unit is not a pipeline, but it is driven the same way: one
input word (x and start) and one output word (y and done) per clock, the output taken right after
the edge that took the input. Used by verify.py, layout.py and tests/test_rtl_fwht.py. Importing
this module puts flow/ on the import path.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "flow"))
sys.path.insert(0, str(ROOT))

from rtl.fwht import ref    # noqa: E402
from simlib import Dut      # noqa: E402

BUILD = HERE / "build"
SIZES = ref.SIZES


def name(n: int) -> str:
    return f"fwht_n{n}"


def dut(n: int) -> Dut:
    return Dut(name(n), (HERE / f"{name(n)}.sv", HERE / "fwht.sv"), (("x", n * ref.XW), ("start", 1)),
               (("y", n * ref.width(n)), ("done", 1)), stages=1)


def clocks(n: int) -> int:
    """Clocks of one transform when transforms follow back to back: the load and log2(N) passes."""
    return ref.log2(n) + 1


def pairs(n: int) -> int:
    """Add/subtract pairs evaluated per transform."""
    return n // 2 * ref.log2(n)


def stream(x: np.ndarray, lengths=None, noise=None):
    """Transforms -> input words. x int [t, N]; transform i is loaded by a `start` and then has the
    unit for lengths[i] clocks in all (default log2(N) + 1: back to back). Fewer clocks than that and
    the next `start` cuts it off; more and the unit idles with its result. The x pins keep the values
    of the transform for its clocks, or, with `noise` (a random generator), take new random values
    on every clock after the load. Returns (words uint8 [clocks, bytes], transform of each clock,
    clocks since its load)."""
    x = np.asarray(x, np.int64)
    t, n = x.shape
    assert x.min() >= -(1 << (ref.XW - 1)) and x.max() < 1 << (ref.XW - 1)
    lengths = np.full(t, clocks(n)) if lengths is None else np.asarray(lengths)
    first = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    tid = np.repeat(np.arange(t), lengths)
    since = np.arange(len(tid)) - first[tid]
    pins = x[tid].astype("<i2")
    if noise is not None:
        other = noise.integers(-(1 << (ref.XW - 1)), 1 << (ref.XW - 1), pins.shape).astype("<i2")
        pins = np.where((since == 0)[:, None], pins, other)
    words = np.zeros((len(tid), dut(n).in_bytes), np.uint8)
    words[:, :2 * n] = np.ascontiguousarray(pins).view(np.uint8)
    words[:, 2 * n] = since == 0
    return words, tid, since


def outputs(n: int, dout: np.ndarray, rows=None):
    """Output words -> (done bit of every clock, y int64 [len(rows), N] of the clocks `rows`)."""
    w = ref.width(n)
    done = (dout[:, n * w // 8] >> (n * w % 8)) & 1
    sel = dout if rows is None else dout[rows]
    bits = np.unpackbits(sel[:, :(n * w + 7) // 8], axis=1, bitorder="little")[:, :n * w].reshape(len(sel), n, w)
    wide = np.zeros((len(sel), n, 32), np.uint8)
    wide[..., :w] = bits
    wide[..., w:] = bits[..., w - 1:w]           # sign extension
    y = np.packbits(wide, axis=-1, bitorder="little").view("<i4")[..., 0].astype(np.int64)
    return done.astype(bool), y
