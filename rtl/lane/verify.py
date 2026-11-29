#!/usr/bin/env python3
"""Bit-exact check of the ternary lane against rtl/lane/ref.py, in Verilator and in Icarus.

    python rtl/lane/verify.py               # everything; writes results/lane_verify.json (minutes)
    python rtl/lane/verify.py --groups 16   # 16 real groups per tensor; prints counts, writes nothing

A vector is one group of weights with one activation vector: one clock of the lane, four sums out.
A mismatch is a vector with at least one wrong sum. The simulators only drive pins and record
outputs (flow/simlib.py); every comparison is made here.

The weights are real: groups sampled from 32 tensors of the GGUF file. The activations are int8
edge cases and SYNTHETIC values: Gaussian numbers quantized the way the reference quantizes to
Q8_0 (per 32 values the largest magnitude maps to 127, round to nearest). Real activations need a
run of the model and come later. A few directed vectors use made-up weights; they are labelled.

If the reference runtime is built ($BONSAI_LLAMA_BUILD, default $BONSAI_SCRATCH/llama-build), ref.py
is also compared with the compiled C kernel it mirrors.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import ctypes
import json
import os
import pathlib
import sys
import time

import numpy as np

if __package__ in (None, ""):   # run as a file (python3 path/to/script.py): put the repository root on the path
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from flow import simlib as S                     # noqa: E402
from rtl.lane import designs as D, gen_fixed, ref  # noqa: E402

RESULT = D.ROOT / "results" / "lane_verify.json"
LLAMA_BUILD = pathlib.Path(os.environ.get("BONSAI_LLAMA_BUILD", ref.SCRATCH / "llama-build"))
SEED = 20261124
N_TENSORS, GROUPS_PER_TENSOR = 32, 640      # 20,480 real groups
SYNTHETIC_PER_GROUP = 5
FIXED_SYNTHETIC, FIXED_UNIFORM = 20000, 4000
ICARUS_CHUNK = 4096                         # vectors per Icarus process
EDGE = {"all +127": [127] * ref.GROUP, "all -128": [-128] * ref.GROUP, "all 0": [0] * ref.GROUP,
        "+127 and -128 alternating": [127, -128] * (ref.GROUP // 2), "-128 and +127 alternating": [-128, 127] * (ref.GROUP // 2)}
SYNTHETIC = "SYNTHETIC activations: Gaussian values quantized to Q8_0 as the reference does"


def edge_activations() -> np.ndarray:
    return np.array(list(EDGE.values()), np.int8)


def synthetic_activations(rng, n: int):
    """n synthetic activation vectors: int8 [n, 128] and the float32 values they were quantized from."""
    f = rng.standard_normal((n, ref.GROUP), dtype=np.float32)
    return ref.quantize_q8_0(f), f


def sampled_tensors(weights: ref.Weights) -> list:
    """The four tensors of the fixed lanes, the embedding, and the rest spread over the sorted names."""
    must = [*gen_fixed.TENSORS, "token_embd.weight"]
    rest = [n for n in sorted(weights.tensors) if n not in must]
    step = len(rest) / (N_TENSORS - len(must))
    return must + [rest[int(i * step)] for i in range(N_TENSORS - len(must))]


def sample_groups(weights: ref.Weights, rng, per_tensor: int):
    """Random (row, group) pairs of every sampled tensor -> blocks uint8 [n, 28], {tensor: groups}."""
    blocks, table = [], {}
    for name in sampled_tensors(weights):
        _, per_row, n_rows = weights.tensors[name]
        blocks.append(weights.blocks(name, rng.integers(0, n_rows, per_tensor), rng.integers(0, per_row, per_tensor)))
        table[name] = per_tensor
    return np.concatenate(blocks), table


def simulate(name: str, din: np.ndarray, simulator: str):
    """Input words -> sums int32 [n, 4], and bool [n] that is False where an output bit was unknown."""
    dut = D.dut(name)
    if simulator == "verilator":
        return D.sums(S.run_verilator(S.build_verilator(dut, D.BUILD), dut, din)), np.ones(len(din), bool)
    vvp = S.build_icarus(dut, D.BUILD / "icarus" / f"{dut.top}.vvp")
    chunks = [din[i:i + ICARUS_CHUNK] for i in range(0, len(din), ICARUS_CHUNK)]
    with cf.ThreadPoolExecutor(os.cpu_count()) as ex:
        parts = list(ex.map(lambda c: S.run_icarus(vvp, dut, c), chunks))
    return D.sums(np.concatenate([p[0] for p in parts])), np.concatenate([p[1] for p in parts])


def count(got: np.ndarray, known: np.ndarray, exp: np.ndarray) -> int:
    return int(((got != exp).any(axis=1) | ~known).sum())


def lane_vectors(blocks: np.ndarray, rng):
    """The vectors R1 and R2 both get: [(section, x, blocks)], and the synthetic floats for the C check."""
    n = len(blocks)
    edge = edge_activations()
    syn, syn_f = synthetic_activations(rng, n * SYNTHETIC_PER_GROUP)
    out = [("real groups x int8 edge cases", np.tile(edge, (n, 1)), np.repeat(blocks, len(edge), axis=0)),
           (f"real groups x {SYNTHETIC}", syn, np.repeat(blocks, SYNTHETIC_PER_GROUP, axis=0))]
    # made-up weights: every weight -1, 0, +1; every byte value in every byte; random bytes
    const = ref.pack(np.repeat(np.array([[-1], [0], [1]], np.int8), ref.GROUP, axis=1))
    xs = np.concatenate([edge, synthetic_activations(rng, 27)[0]])
    out.append(("MADE-UP weights (all -1, all 0, all +1) x edge cases and synthetic activations",
                np.tile(xs, (3, 1)), np.repeat(const, len(xs), axis=0)))
    every = np.repeat(np.arange(256, dtype=np.uint8)[:, None], ref.PACKED, axis=1)
    out.append(("MADE-UP weights (each of the 256 byte values in all 26 bytes) x uniform random int8",
                rng.integers(-128, 128, (512, ref.GROUP)).astype(np.int8), np.repeat(every, 2, axis=0)))
    out.append(("MADE-UP weights (uniform random bytes) x uniform random int8",
                rng.integers(-128, 128, (4096, ref.GROUP)).astype(np.int8),
                rng.integers(0, 256, (4096, ref.PACKED), dtype=np.uint8)))
    return out, syn_f


def verify_lanes(blocks: np.ndarray, rng, simulators) -> tuple:
    """R2 and R1 on the same vectors, plus the fourth weight code on R2."""
    sections, syn_f = lane_vectors(blocks, rng)
    x = np.concatenate([s[1] for s in sections])
    b = np.concatenate([s[2][:, :ref.PACKED] for s in sections])
    exp = ref.lane_sums(ref.unpack(b), x)
    assert exp.min() == ref.SUM_MIN and exp.max() == ref.SUM_MAX      # both ends of the 14-bit range are reached
    code3 = rng.integers(0, 4, (4096, ref.GROUP), dtype=np.uint8)
    x3 = rng.integers(-128, 128, (4096, ref.GROUP)).astype(np.int8)
    exp3 = ref.lane_sums(ref.CODE_VALUE[code3], x3)
    res = {}
    for name in ("R2", "R1"):
        res[name] = {"module": D.dut(name).top, "sections": [{"name": s[0], "vectors": len(s[1])} for s in sections]}
        for sim in simulators:
            got, known = simulate(name, D.words(name, x, b), sim)
            lo = 0
            for sec, s in zip(res[name]["sections"], sections):
                sec[f"{sim}_mismatches"] = count(got[lo:lo + len(s[1])], known[lo:lo + len(s[1])], exp[lo:lo + len(s[1])])
                lo += len(s[1])
    res["R2"]["sections"].append({"name": "MADE-UP weight codes 0..3 (uniform; code 3 counts as 0) x uniform random int8", "vectors": len(x3)})
    for sim in simulators:
        got, known = simulate("R2", D.words("R2", x3, code=code3), sim)
        res["R2"]["sections"][-1][f"{sim}_mismatches"] = count(got, known, exp3)
    return res, sections, syn_f


def verify_fixed(rng, simulators, n_synthetic: int, n_uniform: int) -> dict:
    """Every fixed lane on vectors of its own group."""
    edge = edge_activations()
    res = {}
    for name in D.FIXED:
        trits = ref.unpack(D.fixed_block(name))
        parts = [("own real group x int8 edge cases", edge),
                 (f"own real group x {SYNTHETIC}", synthetic_activations(rng, n_synthetic)[0]),
                 ("own real group x uniform random int8", rng.integers(-128, 128, (n_uniform, ref.GROUP)).astype(np.int8))]
        x = np.concatenate([p[1] for p in parts])
        exp = ref.lane_sums(np.broadcast_to(trits, x.shape), x)
        res[name] = {"module": D.dut(name).top, "sections": [{"name": p[0], "vectors": len(p[1])} for p in parts]}
        for sim in simulators:
            got, known = simulate(name, D.words(name, x), sim)
            lo = 0
            for sec, p in zip(res[name]["sections"], parts):
                sec[f"{sim}_mismatches"] = count(got[lo:lo + len(p[1])], known[lo:lo + len(p[1])], exp[lo:lo + len(p[1])])
                lo += len(p[1])
    return res


def check_against_c_kernel(blocks: np.ndarray, sections, syn_f: np.ndarray, n_sums: int) -> dict:
    """ref.py against the compiled reference: decode, Q8_0 quantizer, and the four sums of n_sums vectors."""
    base, cpu = LLAMA_BUILD / "bin" / "libggml-base.so", LLAMA_BUILD / "bin" / "libggml-cpu.so"
    if not (base.exists() and cpu.exists()):
        return {"ran": False, "why": f"reference runtime not built under {LLAMA_BUILD}"}
    lb, lc = ctypes.CDLL(str(base)), ctypes.CDLL(str(cpu))
    lc.ggml_cpu_init()      # fills the FP16 table the kernel reads its scales through
    ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)  # noqa: E731
    # decode: dequantize_row_ptq1_0 gives weight * scale
    raw = np.ascontiguousarray(blocks)
    y = np.zeros(len(raw) * ref.GROUP, np.float32)
    lb.dequantize_row_ptq1_0(ptr(raw), ptr(y), ctypes.c_int64(y.size))
    scale = raw[:, 26:28].copy().view("<f2").astype(np.float32)
    decode_bad = int((y.reshape(-1, ref.GROUP) != ref.unpack(raw) * scale).sum())
    # activation quantizer: block_q8_0 is an FP16 scale and 32 int8
    f = np.ascontiguousarray(syn_f.reshape(-1))
    q = np.zeros((f.size // ref.SUB, 2 + ref.SUB), np.uint8)
    lb.quantize_row_q8_0_ref(ptr(f), ptr(q), ctypes.c_int64(f.size))
    quant_bad = int((q[:, 2:].view(np.int8).reshape(syn_f.shape) != ref.quantize_q8_0(syn_f)).sum())
    # sums: with the weight scale at 1 and one activation scale at 1, the others at 0, the kernel returns one S_b
    x = np.concatenate([s[1] for s in sections[:2]])[:n_sums]
    b = np.concatenate([s[2] for s in sections[:2]])[:n_sums]
    exp = ref.lane_sums(ref.unpack(b), x)
    one = np.array([1.0], "<f2").view(np.uint8)
    wblk, yblk, s = np.zeros(ref.BLOCK, np.uint8), np.zeros((ref.NSUB, 2 + ref.SUB), np.uint8), ctypes.c_float()
    wblk[26:28] = one
    dot = lc.ggml_vec_dot_ptq1_0_q8_0_generic
    sum_bad = 0
    for i in range(len(x)):
        wblk[:ref.PACKED] = b[i, :ref.PACKED]
        yblk[:, 2:] = x[i].view(np.uint8).reshape(ref.NSUB, ref.SUB)
        for k in range(ref.NSUB):
            yblk[:, :2] = 0
            yblk[k, :2] = one
            dot(ctypes.c_int(ref.GROUP), ctypes.byref(s), ctypes.c_size_t(0), ptr(wblk), ctypes.c_size_t(0),
                ptr(yblk), ctypes.c_size_t(0), ctypes.c_int(1))
            sum_bad += int(s.value != exp[i, k])
    return {"ran": True, "library": "libggml-base.so and libggml-cpu.so of PrismML llama.cpp, built for this CPU",
            "functions": ["dequantize_row_ptq1_0", "quantize_row_q8_0_ref", "ggml_vec_dot_ptq1_0_q8_0_generic"],
            "weights_decoded": int(y.size), "weight_mismatches": decode_bad,
            "activations_quantized": int(f.size), "activation_mismatches": quant_bad,
            "sums_compared": int(exp.size), "sum_mismatches": sum_bad}


def totals(variant: dict, simulators) -> None:
    variant["vectors"] = sum(s["vectors"] for s in variant["sections"])
    for sim in simulators:
        variant[f"{sim}_mismatches"] = sum(s[f"{sim}_mismatches"] for s in variant["sections"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--groups", type=int, default=GROUPS_PER_TENSOR, help="real groups per sampled tensor")
    args = ap.parse_args()
    full = args.groups == GROUPS_PER_TENSOR
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    simulators = [s for s, tool in (("verilator", "verilator"), ("icarus", "iverilog")) if S.have(tool)]
    weights = ref.Weights()
    blocks, table = sample_groups(weights, rng, args.groups)
    variants, sections, syn_f = verify_lanes(blocks, rng, simulators)
    variants.update(verify_fixed(rng, simulators, FIXED_SYNTHETIC if full else 500, FIXED_UNIFORM if full else 100))
    for name, v in variants.items():
        totals(v, simulators)
        print(f"{name:3s} {v['module']:44s} {v['vectors']:8,d} vectors  " +
              "  ".join(f"{sim} {v[f'{sim}_mismatches']} mismatches" for sim in simulators), flush=True)
    c_check = check_against_c_kernel(blocks, sections, syn_f, 20480 if full else 512)
    print("ref.py against the C kernel:", {k: v for k, v in c_check.items() if k not in ("library", "functions")})
    lint = {str(f.relative_to(D.ROOT)): S.lint(f) for f in sorted({*D.HERE.glob("*.sv"), *(D.HERE / "generated").glob("*.sv")})}
    syn = sections[1][1]
    zeros = (ref.unpack(blocks) == 0).sum(axis=1)
    out = {
        "block": "ternary lane: R2 (two-bit weight codes), R1 (PTQ1_0 bytes), F0..F7 (hard-wired to one real group)",
        "reference": "rtl/lane/ref.py, the integer arithmetic of dequantize_row_ptq1_0 and ggml_vec_dot_ptq1_0_q8_0_generic",
        "vector": "one group of 128 weights with one activation vector (one clock); a mismatch is a vector with a wrong sum",
        "simulators": {"verilator": S.tool_version(["verilator", "--version"]), "icarus": S.tool_version(["iverilog", "-V"])},
        "simulators_run": simulators,
        "stimulus": {
            "seed": SEED, "weight_file": weights.source["file"], "weight_file_revision": weights.source["revision"],
            "real_groups": len(blocks), "tensors_sampled": len(table), "groups_per_tensor": table,
            "zeros_per_sampled_group": {"min": int(zeros.min()), "max": int(zeros.max()), "share_with_42": float((zeros == 42).mean())},
            "edge_cases": list(EDGE),
            "synthetic_activations": {
                "label": "SYNTHETIC, not from a run of the model",
                "how": "float32 standard normal values, quantized per 32 values by ref.quantize_q8_0 "
                       "(quantize_row_q8_0_ref: d = max|x| / 127, round half away from zero)",
                "vectors_per_real_group": SYNTHETIC_PER_GROUP, "min": int(syn.min()), "max": int(syn.max()),
                "mean_abs": float(np.abs(syn.astype(np.float64)).mean()), "share_zero": float((syn == 0).mean())},
            "fixed_lanes": "each on its own group: the edge cases, synthetic activations and uniform random int8",
            "made_up_weights": "the sections whose name starts with MADE-UP use weights that are not from the file",
            "sum_range_reached": [ref.SUM_MIN, ref.SUM_MAX]},
        "variants": variants,
        "ref_py_against_c_kernel": c_check,
        "lint_verilator_wall": {"clean": all(v == "" for v in lint.values()), "files": lint},
        "pass": all(v[f"{sim}_mismatches"] == 0 for v in variants.values() for sim in simulators)
                and not any(c_check.get(k) for k in ("weight_mismatches", "activation_mismatches", "sum_mismatches")),
        "seconds": round(time.time() - t0, 1),
    }
    print(f"pass {out['pass']}, lint clean {out['lint_verilator_wall']['clean']}, {out['seconds']} s")
    if full:
        RESULT.write_text(json.dumps(out, indent=1) + "\n")
        print(f"wrote {RESULT.relative_to(D.ROOT)}")


if __name__ == "__main__":
    main()
