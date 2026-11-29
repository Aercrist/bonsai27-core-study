#!/usr/bin/env python3
"""Bit-exact check of the multipliers and accumulators against rtl/mult/ref.py, in Verilator and Icarus.

    python rtl/mult/verify.py               # everything; writes results/mult_verify.json (a minute)
    python rtl/mult/verify.py --random 2000 # fewer random vectors; prints counts, writes nothing

A vector is one clock: one pair of operands in, one product or one accumulator value out. A mismatch
is a vector with a wrong or unknown output. The simulators only drive pins and record outputs
(flow/simlib.py); every comparison is made here. Every operand in this file is MADE UP (corner
values and random numbers); none is from the model.

An accumulator is checked row by row. A row starts with clear = 1. No row in these tests is longer
than 256 terms; a row of up to 511 terms cannot wrap the accumulator (ref.MAX_ROW), so no wrap
occurs and the behaviour on a wrap is not tested.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
if __package__ in (None, ""):   # run as a file (python3 path/to/script.py): put the repository root on the path
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from rtl.mult import designs as D   # noqa: E402
from rtl.mult import ref            # noqa: E402
from flow import simlib as S       # noqa: E402

RESULT = ROOT / "results" / "mult_verify.json"
SEED = 20261126
RANDOM = 200_000            # random vectors per design, at least
ROW = 256                   # terms of the longest row in any test
ICARUS_CHUNK = 8192         # vectors per Icarus process, about


def corners(bits: int) -> list:
    """Most negative, most positive, 0, +1, -1 and the two alternating bit patterns."""
    alt = int("01" * (bits // 2), 2)                # 0101...01, positive
    return [ref.lo(bits), ref.lo(bits) + 1, -1, 0, 1, ref.hi(bits), alt, 2 * alt - (1 << bits)]


def corner_pairs(name: str):
    """Every corner of a against every corner of b -> (a, b), int64."""
    _, aw, bw, _ = D.SHAPE[name]
    a, b = np.meshgrid(corners(aw), corners(bw), indexing="ij")
    return a.reshape(-1).astype(np.int64), b.reshape(-1).astype(np.int64)


def uniform(rng, name: str, n: int):
    _, aw, bw, _ = D.SHAPE[name]
    return rng.integers(ref.lo(aw), ref.hi(aw) + 1, n), rng.integers(ref.lo(bw), ref.hi(bw) + 1, n)


def gaussian(rng, name: str, n: int):
    """SYNTHETIC operands: standard normal numbers, per 32 values the largest mapped to full scale."""
    _, aw, bw, _ = D.SHAPE[name]
    return ref.quantize_full_scale(rng.standard_normal(n), aw), ref.quantize_full_scale(rng.standard_normal(n), bw)


def row_starts(lengths) -> np.ndarray:
    """clear for rows of the given lengths, one after another."""
    clear = np.zeros(int(np.sum(lengths)), np.int64)
    clear[np.concatenate([[0], np.cumsum(lengths)[:-1]])] = 1
    return clear


def sections(name: str, rng, n_random: int) -> list:
    """[(section name, a, b, clear or None)] of one design."""
    ca, cb = corner_pairs(name)
    if not D.is_mac(name):
        a, b = uniform(rng, name, n_random)
        return [("corner values of a against corner values of b", ca, cb, None), ("uniform random operands", a, b, None)]
    out = [("corner pairs, each a row of one term", ca, cb, np.ones(len(ca), np.int64)),
           (f"corner pairs, each repeated as a row of {ROW} equal terms", np.repeat(ca, ROW), np.repeat(cb, ROW),
            row_starts([ROW] * len(ca)))]
    lengths = list(range(1, ROW + 1)) if n_random >= RANDOM else []     # the full run has every length once, then random ones
    while sum(lengths) < n_random:
        lengths.append(int(rng.integers(1, ROW + 1)))
    a, b = uniform(rng, name, sum(lengths))
    out.append((f"uniform random operands in rows of 1 to {ROW} terms", a, b, row_starts(lengths)))
    n = 64 * ROW
    a, b = gaussian(rng, name, n)
    out.append((f"SYNTHETIC Gaussian operands in rows of {ROW} terms", a, b, row_starts([ROW] * 64)))
    return out


def expected(name: str, a, b, clear) -> np.ndarray:
    return ref.mac(a, b, clear) if D.is_mac(name) else ref.product(a, b)


def chunks(n: int, clear) -> list:
    """Slices of about ICARUS_CHUNK vectors; for an accumulator every slice starts with a row."""
    cuts = [0]
    while cuts[-1] + ICARUS_CHUNK < n:
        c = cuts[-1] + ICARUS_CHUNK
        cuts.append(c if clear is None else c + int(np.argmax(clear[c:])) if clear[c:].any() else n)
        if cuts[-1] >= n:
            cuts.pop()
            break
    return [slice(x, y) for x, y in zip(cuts, cuts[1:] + [n])]


def simulate(name: str, a, b, clear, simulator: str):
    """Operands -> results int64 [n], and bool [n] that is False where an output bit was unknown."""
    dut = D.dut(name)
    din = D.words(name, a, b, clear)
    if simulator == "verilator":
        return D.value(name, S.run_verilator(S.build_verilator(dut, D.BUILD), dut, din)), np.ones(len(din), bool)
    vvp = S.build_icarus(dut, D.BUILD / "icarus" / f"{dut.top}.vvp")
    with cf.ThreadPoolExecutor(os.cpu_count()) as ex:
        parts = list(ex.map(lambda s: S.run_icarus(vvp, dut, din[s]), chunks(len(din), clear)))
    return D.value(name, np.concatenate([p[0] for p in parts])), np.concatenate([p[1] for p in parts])


def verify(name: str, rng, simulators, n_random: int) -> dict:
    secs = sections(name, rng, n_random)
    a = np.concatenate([s[1] for s in secs])
    b = np.concatenate([s[2] for s in secs])
    clear = np.concatenate([s[3] for s in secs]) if D.is_mac(name) else None
    exp = expected(name, a, b, clear)
    rw = D.SHAPE[name][3]
    assert ref.lo(rw) <= exp.min() and exp.max() <= ref.hi(rw)          # no wrap in the reference
    res = {"module": name, "sections": [{"name": s[0], "vectors": len(s[1])} for s in secs],
           "result_range_reached": [int(exp.min()), int(exp.max())], "result_range_of_the_port": [ref.lo(rw), ref.hi(rw)]}
    if D.is_mac(name):
        res["rows"] = int(clear.sum())
        res["longest_row_terms"] = int(np.diff(np.append(np.nonzero(clear)[0], len(clear))).max())
    for sim in simulators:
        got, known = simulate(name, a, b, clear, sim)
        bad = (got != exp) | ~known
        lo = 0
        for sec, s in zip(res["sections"], secs):
            sec[f"{sim}_mismatches"] = int(bad[lo:lo + len(s[1])].sum())
            lo += len(s[1])
        res[f"{sim}_mismatches"] = int(bad.sum())
    res["vectors"] = len(a)
    res["random_vectors"] = sum(s["vectors"] for s in res["sections"] if "random" in s["name"])
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--random", type=int, default=RANDOM, help="random vectors per design")
    args = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    simulators = [s for s, tool in (("verilator", "verilator"), ("icarus", "iverilog")) if S.have(tool)]
    variants = {}
    for name in D.NAMES:
        v = variants[name] = verify(name, rng, simulators, args.random)
        print(f"{name:12s} {v['vectors']:8,d} vectors ({v['random_vectors']:,d} random)  " +
              "  ".join(f"{sim} {v[f'{sim}_mismatches']} mismatches" for sim in simulators), flush=True)
    lint = {str(f.relative_to(ROOT)): S.lint(f) for f in sorted(D.HERE.glob("*.sv"))}
    out = {
        "block": "signed multipliers (16x16, 16x4) and multiply-accumulate units (16x16 into 40 bits, 16x4 into 28 bits), "
                 "registered operands and result, one operation per clock",
        "reference": "rtl/mult/ref.py: NumPy int64, exact",
        "vector": "one clock: one pair of operands (and clear); a mismatch is a vector with a wrong or unknown result",
        "simulators": {"verilator": S.tool_version(["verilator", "--version"]), "icarus": S.tool_version(["iverilog", "-V"])},
        "simulators_run": simulators,
        "stimulus": {
            "seed": SEED,
            "label": "MADE UP: corner values and random numbers; nothing here is from the model",
            "corners_16_bit": corners(16), "corners_4_bit": corners(4),
            "corner_note": "most negative, most negative + 1, -1, 0, +1, most positive, 0101..01, 1010..10; every corner "
                           "of a against every corner of b",
            "gaussian": "SYNTHETIC: standard normal numbers; per 32 values the largest magnitude maps to full scale "
                        "(ref.quantize_full_scale)",
            "accumulator_rows": f"a row starts with clear = 1; rows have 1 to {ROW} terms. A row of up to {ref.MAX_ROW} terms "
                                "cannot wrap the accumulator, so no wrap occurs in these tests; what a wrap does is not tested",
            "largest_accumulator_value": f"{ROW} terms of (most negative x most negative): 2**38 of the 2**39 - 1 the 40-bit "
                                         "port holds, 2**26 of the 2**27 - 1 of the 28-bit port"},
        "variants": variants,
        "lint_verilator_wall": {"clean": all(v == "" for v in lint.values()), "files": lint},
        "pass": all(v[f"{sim}_mismatches"] == 0 for v in variants.values() for sim in simulators),
        "seconds": round(time.time() - t0, 1),
    }
    print(f"pass {out['pass']}, lint clean {out['lint_verilator_wall']['clean']}, {out['seconds']} s")
    if args.random >= RANDOM:
        RESULT.write_text(json.dumps(out, indent=1) + "\n")
        print(f"wrote {RESULT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
