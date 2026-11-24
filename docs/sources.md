# Sources

Every figure from outside this repo has a key that resolves to a row here. We read the pages on
2026-11-24 unless noted. Confidence: **V** vendor or project page, **P** paper or preprint,
**C** code or file read at a pinned commit. Quotes are verbatim.

Constants with no public source have the mark **assumption** where we use them, and we sweep them.

## The model (primary sources)

| key | what we take from it | source | quote | conf. |
|---|---|---|---|---|
| bonsai25-hf | headers of six GGUF files (type, shape and bytes of every tensor, the metadata), and the weights of one file | huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF at `28a7093c` | header of `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf`: 851 tensors, 5,993,834,848 bytes | C |
| bonsai2-hf | headers of the Bonsai 2 family: 27B at `839bd570`, 9B at `82265ccc`, 4B at `50ebba61`, 2B at `a6032a50`; the weights of the 2B file | huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf and the 9B, 4B and 2B repositories | pinned in `data/models.yaml` | C |
| bonsai25-whitepaper | parameter totals, context, the plain and draft speed tables, how the speeds were measured, kernel validation figures | `bonsai-2-5-27b-whitepaper.pdf` in github.com/PrismML-Eng/Bonsai-demo at `71cbcc8` | "24.35B language (64 blocks) + 0.47B vision tower (27 blocks) + 2.54B embedding/lm-head = 27.36B total"; "Decode is llama-bench tg128 and prefill is pp2048, batch 1, one GPU, flash attention on, five repetitions in two order-swapped runs (run-to-run spread under 1%)."; "bits per weight is file size over the 26.9B language-model parameters." | V |
| bonsai2-whitepaper | the ternary format, the full-precision tensors, the storage table, the rotation, the speed and energy table of September 2026 and how energy was measured | `bonsai-2-27b-whitepaper.pdf` in the same repository at `71cbcc8` | "which constitutes only 0.0976% of the language model, or 52 MB at bf16. It moves the ternary model from 1.71 to 1.72 bits per weight."; "On the M5 Pro, the ternary model sustains 27.7 tok/s, corresponding to ≈201 GB/s of weight traffic and indicating a decode path dominated by memory bandwidth."; "On NVIDIA, nvidia-smi reports board power including HBM/GDDR; the mWh/token column of Table 5 is that figure, total, with no idle subtraction." | V |
| bonsai-demo-docs | KV-cache sizes, the three packings, the draft-head settings | `README.md`, `KV-CACHE.md`, `MODEL-FORMATS.md`, `SPECULATIVE.md` in github.com/PrismML-Eng/Bonsai-demo at `71cbcc8` | "The FP16 KV cache costs 64 KiB per token (~6.3 GiB at 100K)"; "from 64 KiB per token to about 18 KiB per token on the 27B" | V |
| prism-llama-cpp | the block layouts of PTQ1_0 and PQ2_0 and their reference decoders | github.com/PrismML-Eng/llama.cpp at tag `prism-b12178-03ec600`, `ggml/src/ggml-common.h` and `ggml/src/ggml-quants.c` | "uint8_t qs[(QK_PTQ1_0 - 4*QK_PTQ1_0/64)/5]; // 24 B, 5 trits per byte -> 120 values" | C |

## Our earlier studies

| key | what we take from it | source | conf. |
|---|---|---|---|
| dsv41-study | the method: workload from code, one simulator for every platform, calibration, adversarial review | github.com/Aercrist/dsv41-accel-study | C |
| inkling-study | the simulator's shared parts, the pre-registration, the place-and-route flow | Aercrist, Inkling 2 Small study | C |

## How we checked the copied figures

`tools/check_published.py` extracts the text of the two whitepapers with `pdftotext` and confirms
that each table row in `data/published.yaml` is in the PDF with the same numbers. The result is in
`results/published_check.json`.
