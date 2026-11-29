#!/usr/bin/env python3
"""Bit-exact check of the Walsh-Hadamard unit against rtl/fwht/ref.py, in Verilator and in Icarus.

    python rtl/fwht/verify.py               # everything; writes results/fwht_verify.json (minutes)
    python rtl/fwht/verify.py --random 200  # 200 random transforms per size; prints counts, writes nothing

A vector is one transform: N inputs loaded with `start`, N outputs read when `done` is 1. The
expected outputs are the product with the explicit Sylvester matrix (ref.transform), in natural
order. A mismatch is a transform with a wrong output on any clock where `done` should be 1, or with
`done` wrong or unknown on any of its clocks. The simulators only drive pins and record outputs
(flow/simlib.py); every comparison is made here. Every input in this file is MADE UP (impulses,
constants, random numbers); none is from the model.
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

from rtl.fwht import designs as D   # noqa: E402
from rtl.fwht import ref            # noqa: E402
from flow import simlib as S       # noqa: E402

RESULT = ROOT / "results" / "fwht_verify.json"
SEED = 20261126
RANDOM = {64: 20_000, 256: 20_000, 1024: 2_000}     # random transforms per size, back to back
PROTOCOL = {64: 2_000, 256: 1_000, 1024: 100}       # random transforms in each protocol section
CHUNK_BYTES = 24e6                                  # output bytes per simulator process, about
LO, HI = -(1 << (ref.XW - 1)), (1 << (ref.XW - 1)) - 1
SIGMA = 2000                                        # standard deviation of the synthetic Gaussian inputs


def uniform(rng, n: int, t: int) -> np.ndarray:
    return rng.integers(LO, HI + 1, (t, n))


def gaussian(rng, n: int, t: int) -> np.ndarray:
    """SYNTHETIC inputs: Gaussian with standard deviation SIGMA, rounded to integers (clipped to 16 bits)."""
    return np.clip(np.rint(rng.standard_normal((t, n)) * SIGMA), LO, HI).astype(np.int64)


def directed(n: int) -> list:
    """[(what, x [t, N])]: impulses, constants, alternating signs, extreme values."""
    eye = np.eye(n, dtype=np.int64)
    alt = np.where(np.arange(n) % 2 == 0, 1, -1)
    const = {"all 0": np.zeros(n), "all +1": np.ones(n), "all -1": -np.ones(n), "+1 and -1 alternating": alt,
             "-1 and +1 alternating": -alt, "all most negative (-32768)": np.full(n, LO),
             "all most positive (+32767)": np.full(n, HI), "-32768 and +32767 alternating": np.where(alt > 0, LO, HI),
             "+32767 and -32768 alternating": np.where(alt > 0, HI, LO),
             "-32768 where row N-1 of H is +1, +32767 elsewhere": np.where(ref.hadamard(n)[n - 1] > 0, LO, HI)}
    return [("an impulse of +1 at each input", eye), ("an impulse of -32768 at each input", LO * eye),
            ("an impulse of +32767 at each input", HI * eye),
            ("constants, alternating signs and extreme values: " + "; ".join(const), np.array(list(const.values()), np.int64))]


def sections(n: int, rng, n_random: int, n_protocol: int) -> list:
    """[(section name, x, clocks per transform or None, noise on the x pins)]."""
    lg = ref.log2(n)
    out = [(what, x, None, False) for what, x in directed(n)]
    out.append(("uniform random 16-bit inputs, back to back", uniform(rng, n, n_random), None, False))
    out.append((f"SYNTHETIC Gaussian inputs (standard deviation {SIGMA}), back to back", gaussian(rng, n, n_protocol), None, False))
    out.append(("uniform random inputs, 0 to 3 idle clocks after `done`, x pins changing on every clock",
                uniform(rng, n, n_protocol), D.clocks(n) + rng.integers(0, 4, n_protocol), True))
    cut = np.where(rng.random(n_protocol) < 0.5, rng.integers(1, lg + 1, n_protocol), D.clocks(n))
    cut[-1] = D.clocks(n)
    out.append((f"uniform random inputs, half of the transforms cut off by the next `start` after 1 to {lg} clocks",
                uniform(rng, n, n_protocol), cut, True))
    return out


def check(n: int, dout: np.ndarray, known: np.ndarray, x: np.ndarray, tid: np.ndarray, since: np.ndarray) -> np.ndarray:
    """bool [transforms]: True where a transform has a wrong output or a wrong `done` on any clock."""
    want_done = since >= ref.log2(n)
    rows = np.nonzero(want_done)[0]
    done, y = D.outputs(n, dout, rows)
    bad_row = (done != want_done) | ~known
    bad_row[rows] |= (y != ref.transform(x)[tid[rows]]).any(axis=1)
    bad = np.zeros(len(x), bool)
    np.logical_or.at(bad, tid, bad_row)
    return bad


def simulate(n: int, x: np.ndarray, lengths, noise, simulator: str, build: pathlib.Path = D.BUILD) -> np.ndarray:
    """Run transforms and compare. Returns bool [transforms], True for a mismatch. The transforms are
    cut into pieces that each start with a load, one simulator process per piece."""
    dut = D.dut(n)
    lengths = np.full(len(x), D.clocks(n)) if lengths is None else np.asarray(lengths)
    per = max(1, int(CHUNK_BYTES / (dut.out_bytes * lengths.mean())))
    pieces = [slice(i, i + per) for i in range(0, len(x), per)]
    if simulator == "verilator":
        exe = S.build_verilator(dut, build)
        run = lambda din: (S.run_verilator(exe, dut, din), np.ones(len(din), bool))  # noqa: E731
    else:
        vvp = S.build_icarus(dut, build / "icarus" / f"{dut.top}.vvp")
        run = lambda din: S.run_icarus(vvp, dut, din)  # noqa: E731

    def one(piece: slice) -> np.ndarray:
        din, tid, since = D.stream(x[piece], lengths[piece], noise)
        dout, known = run(din)
        return check(n, dout, known, x[piece], tid, since)

    with cf.ThreadPoolExecutor(1 if noise is not None else os.cpu_count()) as ex:   # a generator is not shared between threads
        return np.concatenate(list(ex.map(one, pieces)))


def verify(n: int, rng, simulators, n_random: int, n_protocol: int) -> dict:
    secs = sections(n, rng, n_random, n_protocol)
    res = {"module": D.name(n), "inputs": n, "input_bits": ref.XW, "output_bits": ref.width(n), "passes": ref.log2(n),
           "clocks_per_transform_back_to_back": D.clocks(n),
           "sections": [{"name": s[0], "vectors": len(s[1])} for s in secs]}
    y = ref.transform(np.concatenate([s[1] for s in secs]))
    res["output_range_reached"] = [int(y.min()), int(y.max())]
    res["output_range_of_the_port"] = [-(1 << (ref.width(n) - 1)), (1 << (ref.width(n) - 1)) - 1]
    for sim in simulators:
        for sec, (_, x, lengths, noisy) in zip(res["sections"], secs):
            noise = np.random.default_rng(SEED + n) if noisy else None      # the same pin noise in both simulators
            sec[f"{sim}_mismatches"] = int(simulate(n, x, lengths, noise, sim).sum())
        res[f"{sim}_mismatches"] = sum(s[f"{sim}_mismatches"] for s in res["sections"])
    res["vectors"] = sum(s["vectors"] for s in res["sections"])
    res["random_vectors"] = sum(s["vectors"] for s in res["sections"] if "random" in s["name"])
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--random", type=int, default=0, help="random transforms per size (default: the full run)")
    ap.add_argument("--sizes", type=int, nargs="*", default=list(D.SIZES))
    args = ap.parse_args()
    full = args.random == 0 and args.sizes == list(D.SIZES)
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    simulators = [s for s, tool in (("verilator", "verilator"), ("icarus", "iverilog")) if S.have(tool)]
    order = {str(n): ref.output_order(n).tolist() for n in D.SIZES}
    natural = all(v == list(range(int(n))) for n, v in order.items())
    variants = {}
    for n in args.sizes:
        v = variants[D.name(n)] = verify(n, rng, simulators, args.random or RANDOM[n], min(args.random or PROTOCOL[n], PROTOCOL[n]))
        print(f"{D.name(n):11s} {v['vectors']:7,d} transforms ({v['random_vectors']:,d} random)  " +
              "  ".join(f"{sim} {v[f'{sim}_mismatches']} mismatches" for sim in simulators) + f"  {time.time() - t0:.0f} s", flush=True)
    lint = {str(f.relative_to(ROOT)): S.lint(f) for f in sorted(D.HERE.glob("*.sv"))}
    out = {
        "block": "folded constant-geometry Walsh-Hadamard unit: N registers, N/2 add/subtract pairs, log2(N) passes; "
                 "16-bit inputs, outputs of 16 + log2(N) bits, not normalized",
        "reference": "rtl/fwht/ref.py: the product with the explicit Sylvester matrix H_N, NumPy int64, exact",
        "vector": "one transform; a mismatch is a transform with a wrong output where `done` should be 1, or with `done` "
                  "wrong or unknown on any of its clocks",
        "output_order": {
            "is": "natural (Hadamard) order: output k is row k of the Sylvester matrix, no permutation" if natural
                  else "a fixed permutation of natural order; see permutation",
            "how_found": "ref.output_order runs the constant-geometry iteration on the N unit vectors and looks each "
                         "output up among the rows of the Sylvester matrix",
            "natural_at": {n: v == list(range(int(n))) for n, v in order.items()},
            **({} if natural else {"permutation": order})},
        "simulators": {"verilator": S.tool_version(["verilator", "--version"]), "icarus": S.tool_version(["iverilog", "-V"])},
        "simulators_run": simulators,
        "stimulus": {
            "seed": SEED,
            "label": "MADE UP: impulses, constants and random numbers; nothing here is from the model",
            "gaussian": f"SYNTHETIC: Gaussian with standard deviation {SIGMA}, rounded to integers",
            "protocol_sections": "idle clocks after `done` (the result must stay), a `start` during the passes (the new "
                                 "transform must be right and `done` must not rise for the one cut off), and x pins that "
                                 "change on every clock after the load (they must be ignored)",
            "extreme_values": "all inputs -32768 give y[0] = -N * 32768, the most negative value of the output width"},
        "variants": variants,
        "lint_verilator_wall": {"clean": all(v == "" for v in lint.values()), "files": lint},
        "pass": all(v[f"{sim}_mismatches"] == 0 for v in variants.values() for sim in simulators),
        "seconds": round(time.time() - t0, 1),
    }
    print(f"output order natural: {natural}; pass {out['pass']}, lint clean {out['lint_verilator_wall']['clean']}, {out['seconds']} s")
    if full:
        RESULT.write_text(json.dumps(out, indent=1) + "\n")
        print(f"wrote {RESULT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
