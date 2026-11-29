<!-- generated from docs/templates/README.md.j2 by experiments/render_docs.py; edit the template -->
# Ternary Bonsai 2.5 27B on purpose-built silicon

This is a hardware-architecture study by Aercrist. The study is about a chip built around
[Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF), a
26.9B-parameter language model whose weights are -1, 0 or +1. It is
the sequel to our studies of [DeepSeek-V4.1-Flash](https://github.com/Aercrist/dsv41-accel-study)
and Inkling 2 Small, and it follows their rules:

- We render every number from `results/*.json`.
- Every constant has a source or a sweep.
- We wrote the predictions before we simulated anything.

This study is independent. It is not affiliated with or endorsed by PrismML or the Qwen team.

**Status.** Complete: the ASAP7 block layouts (lanes, multipliers, the Hadamard unit at N = 64 and 256)
and the per-token decode budget. Not done: full-model numerics, the layout of the Hadamard unit at
N = 1024, and the GPU baselines. We fabricated nothing, and we measured nothing on hardware. What we did
measure, we measured on layouts: blocks of the chip through synthesis, placement and routing in
ASAP7, a predictive 7 nm kit, with power from gate-level simulation of the routed netlists without
delays.

What was laid out and measured:

- **Ten ternary lanes.** Each takes one group of 128 weights against 128 int8 activations per clock.
  R2 takes two-bit codes, R1 takes the PTQ1_0 bytes as stored and unpacks them, and F0 to F7 are each
  hard-wired to one real group of the model. R2 closes at 920 ps in
  1,209 um2 of cells; the fixed lanes need 553 to 580 um2.
- **Four multiplier designs**: 16x16 and 16x4 multipliers, and multiply-accumulate units of the same
  widths. The 16x16 multiplier closes at 780 ps.
- **The Walsh-Hadamard unit at N = 64 and N = 256**, routed and measured
  (530 ps and 740 ps).
- **Power on real activations**: the lanes and the scale multiplier were driven with the int8
  activations the runtime fed the ternary matmuls during one prompt, and with real weight groups.
  For R2 that gives 55.2 fJ per weight.
- **A budget per token** for three ways to hold the weights, by arithmetic on those blocks and on
  cited constants: weights in HBM, in on-die SRAM, and fixed as logic. At 1,000 tok/s
  and 8,192 tokens of context it comes to 212,
  19 and 53.7 mJ per token.
  Weights in SRAM need 9 reticle-sized dies at a shipped product's SRAM density
  (2 at bit cells only). Weights fixed as logic need 81
  with each lane's input registers removed (132 as laid out): a negative result.

What was not:

- **The Hadamard unit at N = 1024**, the size the model uses. Its place-and-route run stopped at its
  time limit in placement on this machine. Every number that depends on it is marked estimated.
- **The DeltaNet block** in fixed point, and the rest of the non-ternary datapath beyond the
  multipliers.
- **Numerics**: no check that the integer units keep the model's output.
- No fabrication, and nothing measured on hardware.

The repository also holds the workload, read from the file headers and counted from the weights, and
43 frozen predictions.

## What is here now

| page or file | what it is |
|---|---|
| [docs/02_budget.md](docs/02_budget.md) | the budget table: time, energy and area per token for three design points, the first-order checks, and verdicts on 12 predictions |
| [docs/01_workload.md](docs/01_workload.md) | the model from its file headers and its weights: 26 of 27 published figures reproduced |
| [docs/00_hypotheses.md](docs/00_hypotheses.md) | the hypotheses and the predictions, frozen on 2026-11-24: 11 of 15 scored are inside their range, 28 pending |
| [docs/sources.md](docs/sources.md) | every source by key |
| `results/lane.json` | the ten lanes: clock, area, power, energy per weight |
| `results/mult.json` | the four multiplier designs |
| `results/fwht.json` | the Hadamard unit at N = 64 and 256, and the N = 1024 attempt |
| `results/budget.json` | every line of the budget, with its evidence class and source |
| `results/scorecard.json` | every prediction against what the experiments obtained (`results/predictions.json` keeps the weight counts only) |
| `results/*_verify.json` | each block checked against its reference in two simulators |

Three facts from the workload page set the direction of the study:

1. One decoded token needs at most 25.6B additions or subtractions
   and reads 5.70 GB of weights. No weight needs a multiplier.
2. 97.2% of the groups of 128 weights hold exactly
   42 zeros. No group holds more. Compression gains almost nothing:
   the entropy of the packed bytes is 1.585 bits per weight,
   and log2(3) is 1.585.
3. What is not ternary grows with the context. The KV cache of one request passes the weights in
   bytes per token at about 82,000
   tokens of context.

## Reproduce

```bash
pip install -r requirements.txt
```

```bash
make reproduce
```

```bash
make test
```

`make reproduce` regenerates every number and document from the committed inputs and does not need
a network. The tensor manifests (headers only), the weight counts and the layout results are in the
repo. `make reproduce` does not lay anything out again: `rtl/lane/layout.py`, `rtl/mult/layout.py`
and `rtl/fwht/layout.py` do, in the place-and-route image, and a first call takes hours.
`make manifest` rebuilds the manifests from the Hub. `tools/weight_stats.py` rebuilds the counts
from a downloaded weight file. `tools/bootstrap.sh` installs the simulators and the
place-and-route image.

Edit `docs/templates/`, not the generated files.

## Layout

```
data/         pinned files, tensor manifests, weight counts, published figures, frozen predictions
sim/          the model description
rtl/          the lanes, the multipliers and the Hadamard unit: RTL, references, verification, layout scripts
flow/         place and route, gate-level simulation and power
experiments/  workload, weight counts, prediction scoring, the budget table, doc rendering
tools/        header reader, weight counter, check of the published figures, activation dump, tool install
results/      generated JSON
docs/         generated pages; templates/ holds what to edit
tests/        invariants
```

## Acknowledgments

This study uses the public work of PrismML (the Ternary Bonsai models, their whitepapers and their
llama.cpp fork) and of the Qwen team (Qwen3.8-27B, the base model the Bonsai 2.5 whitepaper names; the GGUF
files carry `qwen35`, llama.cpp's name for the architecture). The errors are ours. We welcome corrections.

Ben Blaine, Aercrist.
