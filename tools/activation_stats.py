#!/usr/bin/env python3
"""Turn an activation dump into the small files this repo commits.

The dump (hundreds of megabytes) is written by the hook in tools/dump_activations.patch during a
run of PrismML's llama.cpp fork on the CPU. It holds, for every matmul with a ternary weight
tensor, the activations after quantization to the kernel's input type (Q8_0: int8 values in
blocks of 32, one FP16 scale per block).

  python tools/activation_stats.py DUMP_DIR --run adder_prompt --log RUN.log --prompt "..."

Outputs under data/activations/:
  <run>.activations.csv   one line per weight tensor: counts and a histogram of |value|
  <run>.lane.npz          the int8 rows of the tensors the lane designs take their weights from
  <run>.source.json       what was run: weight file and revision, runtime commit, hook hash, prompt

Nothing here is modelled: every figure is a count over the dumped bytes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import read_activations as RA  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "activations"
LANE_TENSORS = ["blk.0.ffn_up.weight", "blk.31.attn_q.weight", "blk.40.ssm_out.weight", "output.weight"]
BINS = np.arange(0, 129, 16)          # |value| in 8 bins of 16


def kind(name: str) -> str:
    """blk.31.attn_q.weight -> attn_q; output.weight -> output."""
    m = re.match(r"blk\.\d+\.(.+)\.weight$", name)
    return m.group(1) if m else name.removesuffix(".weight")


def stats(name: str, a: dict) -> dict:
    q = a["q"].astype(np.int16)
    mag = np.abs(q)
    hist = np.histogram(mag, BINS)[0]
    hist[-1] += int((mag == 128).sum())          # -128 does not occur in Q8_0; counted if it ever does
    block_max = mag.reshape(q.shape[0], -1, RA.QK8_0).max(axis=2)
    # how much a value changes from one row (token) to the next at the same position
    step = np.abs(np.diff(q, axis=0)) if q.shape[0] > 1 else np.zeros((1, 1))
    return {
        "tensor": name, "kind": kind(name), "rows": q.shape[0], "values_per_row": q.shape[1], "calls": len(a["calls"]),
        "first_call_rows": a["calls"][0],
        "zero": int((q == 0).sum()), "n": int(q.size),
        "sum_abs": int(mag.sum()), "sum_sq": int((q.astype(np.int64) ** 2).sum()),
        "at_127": int((mag == 127).sum()),
        "blocks_without_127": int((block_max < 127).sum()), "blocks": int(block_max.size),
        "sum_abs_step_between_rows": int(step.sum()), "steps": int(step.size) if q.shape[0] > 1 else 0,
        **{f"abs_{lo}_{lo + 15}": int(h) for lo, h in zip(BINS[:-1], hist)},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump", type=Path)
    ap.add_argument("--run", required=True, help="short name of this run")
    ap.add_argument("--log", type=Path, help="log of the runtime, for the token counts")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--command", default="")
    ap.add_argument("--weights", type=Path, required=True, help="the GGUF file the run used (for its name and size)")
    ap.add_argument("--revision", required=True, help="revision of the weight repository")
    ap.add_argument("--runtime", type=Path, required=True, help="checkout of the runtime the hook was applied to")
    a = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    rows, lane = [], {}
    for path in sorted(a.dump.glob("*.act")):
        name = path.name[: -len(".act")]
        data = RA.read(path)
        rows.append(stats(name, data))
        if name in LANE_TENSORS:
            lane[name + ":q"] = data["q"]
            lane[name + ":d"] = data["d"].astype(np.float16)
            lane[name + ":calls"] = np.array(data["calls"], dtype=np.int32)
    missing = [t for t in LANE_TENSORS if t + ":q" not in lane]
    if missing:
        raise SystemExit(f"the dump has no {missing}")
    with open(OUT / f"{a.run}.activations.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(OUT / f"{a.run}.lane.npz", **lane)

    log = a.log.read_text(errors="replace") if a.log else ""
    m_prompt = re.search(r"prompt eval time =.*?/\s+(\d+) tokens", log)
    m_eval = re.search(r"\beval time =.*?/\s+(\d+) runs", log)
    git = lambda *args: subprocess.run(["git", "-C", str(a.runtime), *args], capture_output=True, text=True).stdout.strip()
    patch = ROOT / "tools" / "dump_activations.patch"
    source = {
        "run": a.run,
        "what": "activations entering every matmul with a ternary weight tensor, after quantization to Q8_0, "
                "dumped by a hook in the CPU matmul of the runtime; one prompt, greedy decoding",
        "weight_file": a.weights.name,
        "weight_file_bytes": a.weights.stat().st_size,
        "weight_repository_revision": a.revision,
        "runtime": {"repository": git("remote", "get-url", "origin"), "commit": git("rev-parse", "HEAD"),
                    "describe": git("describe", "--tags", "--always")},
        "hook": {"patch": "tools/dump_activations.patch", "sha256": hashlib.sha256(patch.read_bytes()).hexdigest()},
        "prompt": a.prompt,
        "command": a.command,
        "prompt_tokens": int(m_prompt.group(1)) if m_prompt else None,
        "decode_steps": int(m_eval.group(1)) if m_eval else None,
        "tensors": len(rows),
        "rows_per_tensor": sorted({r["rows"] for r in rows}),
        "dump_bytes": sum(p.stat().st_size for p in a.dump.glob("*.act")),
        "lane_tensors": LANE_TENSORS,
        "kept": {"csv": f"data/activations/{a.run}.activations.csv", "lane_rows": f"data/activations/{a.run}.lane.npz"},
        "not_kept": "the dump itself; rerun the command with the hook to get it again",
    }
    (OUT / f"{a.run}.source.json").write_text(json.dumps(source, indent=1) + "\n")
    print(f"{len(rows)} tensors -> {OUT / (a.run + '.activations.csv')}")
    print(f"lane rows: {[(k, v.shape) for k, v in lane.items() if k.endswith(':q')]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
