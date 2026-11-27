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

## Constants of the budget table (docs/02_budget.md)

Read on 2026-11-27. The values the table uses are in `data/budget_inputs.yaml`, each with its key.

| key | what we take from it | source | quote | conf. |
|---|---|---|---|---|
| fgdram-micro2017 | HBM energy per bit, 3.97 pJ/bit: the value the table uses. It is HBM2; we found no primary per-bit figure for HBM3E | M. O'Connor et al. (NVIDIA), "Fine-Grained DRAM: Energy-Efficient DRAM for Extreme Bandwidth Systems", MICRO 2017, research.nvidia.com/sites/default/files/pubs/2017-10_Fine-Grained-DRAM%3A-Energy-Efficient/oconnor_and_chatterjee.micro2017.pdf | "The energy to access a bit in HBM2 is approximately 3.97 pJ/bit," | P |
| ayna-hbm-2026 | what-if 1: 6.24 pJ/bit, the lowest modeled HBM4 read energy in the paper, which puts HBM4 below HBM3E at 6.4 Gb/s per pin; so modeled HBM3E is above it. A model validated against H200 HBM3E power, with standby power included | A. Olgun et al. (ETH Zurich), "Understanding the Power Consumption of Modern High Bandwidth Memory", arXiv:2610.14244v1, arxiv.org/html/2610.14244v1 | "at 6.4 Gbps/pin data rate, HBM4’s lower supply voltages reduce read energy per bit by 3.7%, 5.3%, and 9.5% compared to HBM3E"; "read energy per bit increases with data rate for both HBM3E and HBM4 (e.g., from 6.24 to 6.73 pJ/bit between 4.8 and 8.0 Gbps/pin for HBM4 at VDDC=1.05 V/VDDQ=0.9 V)" | P |
| micron-hbm3e | HBM3E bandwidth per stack: 1.2 TB/s | micron.com/products/memory/hbm/hbm3e | "Micron’s HBM3E 8-high and 12-high solutions deliver an industry-leading bandwidth of more than 1.2 TB/s per placement. HBM3E has 1024 IO pins and the HBM3E pin speed of greater than 9.2Gbps achieves a rate higher than 1.2TB/s" | V |
| tsmc-n5-sram-isscc2020 | SRAM bit cell at N5: 0.021 um2 | J. Chang et al. (TSMC), "A 5nm 135Mb SRAM in EUV and High-Mobility-Channel FinFET Technology ...", ISSCC 2020, paper 15.1, ieeexplore.ieee.org/document/9062967 | "This work reports a 0.021 μm2 high-density SRAM bit cell for a leading edge 5nm technology" | P |
| tsmc-n2-sram-isscc2025 | what-if 2: macro density of the same 0.021 um2 bit cell with its periphery, 38.1 Mbit/mm2 (N2) | ISSCC 2025 press kit, Session 29 highlights, on T.-Y. J. Chang et al. (TSMC), paper 29.1; brass-cello-lj3p.squarespace.com/s/ISSCC2025PressKit.pdf | "The high-density SRAM macro, featuring a 0.021μm2 high-density (HD) SRAM bitcell in a 2nm nanosheet CMOS, achieves a bit density of 38.1Mb/mm2: a ~10% improvement over the prior 3nm FinFET CMOS technology." | P |
| tpuv4i-isca2021 | SRAM read energy at 7 nm: 14 pJ per 64-bit access for 1 MB (the table's value), 7.5 pJ for 8 KB (what-if 3) | N. P. Jouppi et al. (Google), "Ten Lessons From Three Generations Shaped Google's TPUv4i", ISCA 2021, Table 2; copy at cs.cmu.edu/~18742/papers/Jouppi2021.pdf | "Table 2. Energy per Operation: 45 nm [16] vs 7 nm. Memory is pJ per 64-bit access."; rows "8 KB SRAM 10.000 7.500 1.3" and "1 MB SRAM1 100.000 14.000 7.1"; footnote: "Horowitz’s 1 MB SRAM power is a single bank SRAM. Most would use multiple banks, which explains the 7.1 reduction in 1MB SRAM going from 45 to 7." | P |
| asml-nxe3600d | the largest die: one exposure field, 26 mm x 33 mm | asml.com/en/products/euv-lithography-systems/twinscan-nxe-3600d | "The NXE platform uses 13.5 nm EUV light, generated by a tin-based plasma source, to expose 300 mm wafers with a max exposure field size of 26 mm x 33 mm." | V |
| asap7-2016 | the kit every measured block is laid out in is predictive | L. T. Clark et al., "ASAP7: A 7-nm finFET predictive process design kit", Microelectronics Journal 53 (2016) 105-115, doi 10.1016/j.mejo.2016.04.006 | "We describe a 7-nm predictive process design kit (PDK) called the ASAP7 PDK, developed in collaboration with ARM Ltd. for academic use." | P |

## Our earlier studies

| key | what we take from it | source | conf. |
|---|---|---|---|
| dsv41-study | the method: workload from code, one simulator for every platform, calibration, adversarial review | github.com/Aercrist/dsv41-accel-study | C |
| inkling-study | the simulator's shared parts, the pre-registration, the place-and-route flow | Aercrist, Inkling 2 Small study | C |

## How we checked the copied figures

`tools/check_published.py` extracts the text of the two whitepapers with `pdftotext` and confirms
that each table row in `data/published.yaml` is in the PDF with the same numbers. The result is in
`results/published_check.json`.
