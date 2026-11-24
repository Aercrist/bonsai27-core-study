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

**Status: in work.** The repository holds the workload, read from the file headers and counted
from the weights, and 43 frozen predictions. There is no simulation and
no circuit yet. We fabricated nothing, and we measured nothing on hardware.

## What is here now

| page | what it is |
|---|---|
| [docs/01_workload.md](docs/01_workload.md) | the model from its file headers and its weights: 26 of 27 published figures reproduced |
| [docs/00_hypotheses.md](docs/00_hypotheses.md) | the hypotheses and the predictions, frozen on 2026-11-24 |
| [docs/sources.md](docs/sources.md) | every source by key |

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
a network. The tensor manifests (headers only) and the weight counts are in the repo.
`make manifest` rebuilds the manifests from the Hub. `tools/weight_stats.py` rebuilds the counts
from a downloaded weight file. `tools/bootstrap.sh` installs the simulators and the
place-and-route image.

Edit `docs/templates/`, not the generated files.

## Layout

```
data/         pinned files, tensor manifests, weight counts, published figures, frozen predictions
sim/          the model description (the simulator comes next)
experiments/  workload, weight counts, prediction scoring, doc rendering
tools/        header reader, weight counter, check of the published figures, tool install
results/      generated JSON
docs/         generated pages; templates/ holds what to edit
tests/        invariants
```

## Acknowledgments

This study uses the public work of PrismML (the Ternary Bonsai models, their whitepapers and their
llama.cpp fork) and of the Qwen team (Qwen3.8-27B). The errors are ours. We welcome corrections.

Ben Blaine, Aercrist.
