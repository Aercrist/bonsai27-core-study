<!-- generated from docs/templates/01_workload.md.j2 by experiments/render_docs.py; edit the template -->
# 01 · Workload

This page describes the inference workload of Ternary Bonsai 2.5 27B. We read it from the headers of
the published files and counted it from the weights, **before any simulation**. We render each
number from `results/workload.json` and `results/weights.json`.

This page uses four labels:

- **derived**: exact arithmetic on the file headers.
- **measured**: a count over the published weights.
- **published (source)**: a figure from a public source. We did not measure it.
- **napkin**: a first-order estimate. Later, the simulator must reproduce it or correct it.

## 1. What was read

| what | where | key in [sources](sources.md) |
|---|---|---|
| Headers of six GGUF files of the model (851 tensors each without the draft head) | `prism-ml/Ternary-Bonsai-2.5-27B-GGUF` at `28a7093c` | `bonsai25-hf` |
| Headers of nine GGUF files of the Bonsai 2 family (2B, 4B, 9B, 27B) | `prism-ml/Ternary-Bonsai-2-*-gguf` | `bonsai2-hf` |
| The weights of one file, 6.23 GB, and of the 2B sibling | the same repositories | `bonsai25-hf`, `bonsai2-hf` |
| Two whitepapers | PrismML-Eng/Bonsai-demo at `71cbcc8` | `bonsai25-whitepaper`, `bonsai2-whitepaper` |
| The format of the ternary blocks and of the rotation | PrismML's llama.cpp fork at `prism-b12178-03ec600` | `prism-llama-cpp` |

For the headers we downloaded about 11 MB per file. `tools/fetch_gguf_manifest.py` reads them with
HTTP range requests, and `data/models.yaml` pins each file by its commit on the Hub.

We copied the published figures by hand into `data/published.yaml`. A script then compared them with
the text of the two PDFs: 34 of 34 table rows and
29 of 29 single figures are in the PDFs as we typed them
(`tools/check_published.py`).

## 2. The model in numbers (derived)

| | |
|---|---|
| blocks | 64: 48 linear-attention blocks (Gated DeltaNet) and 16 full-attention blocks, one in every 4 |
| width | 5,120; feed-forward 17,408 |
| full attention | 24 heads of 256, 4 key-value heads |
| linear attention | 16 key heads and 48 value heads of 128, convolution kernel 4 |
| vocabulary | 248,320; the embedding and the output matrix are separate |
| context | 262,144 tokens |
| ternary weights in the blocks | 24,326,963,200 |
| ternary weights in the embedding and in the output matrix | 1,271,398,400 each |
| parameters kept in full precision | 26,238,464 |
| language model, total | 26,895,998,464 |

Every matrix is ternary: each weight is -1, 0 or +1, and each group of 128 weights along
the input dimension has one FP16 scale. The parameters in full precision are these:

| tensor | shape | tensors | parameters | stored as |
|---|---|---|---|---|
| `output_norm.weight` | 5120 | 1 | 5,120 | F32 |
| `attn_norm.weight` | 5120 | 64 | 327,680 | F32 |
| `post_attention_norm.weight` | 5120 | 64 | 327,680 | F32 |
| `ssm_a` | 48 | 48 | 2,304 | F32 |
| `ssm_alpha.weight` | 5120x48 | 48 | 11,796,480 | F32 |
| `ssm_beta.weight` | 5120x48 | 48 | 11,796,480 | F32 |
| `ssm_conv1d.weight` | 4x10240 | 48 | 1,966,080 | F32 |
| `ssm_dt.bias` | 48 | 48 | 2,304 | F32 |
| `ssm_norm.weight` | 128 | 48 | 6,144 | F32 |
| `attn_k_norm.weight` | 256 | 16 | 4,096 | F32 |
| `attn_q_norm.weight` | 256 | 16 | 4,096 | F32 |

### Published figures against the headers

26 of 27 published figures reproduce from the
headers. A figure reproduces when our value rounds to the published value.

| figure | ours | published | |
|---|---|---|---|
| parameters in the 64 blocks, billions | 24.3532 | 24.35 | ok |
| embedding plus head, billions | 2.5428 | 2.54 | ok |
| parameters kept in full precision | 26,238,464 | 26,238,464 | ok |
| share kept in full precision | 0.000975553 | 0.000976 | ok |
| language model plus vision projector, billions | 27.3567 | 27.36 | ok |
| vision projector, billions | 0.46073 | 0.47 | **no** |
| language-model parameters used for bits per weight, billions | 26.896 | 26.9 | ok |
| blocks | 64 | 64 | ok |
| context length | 262,144 | 262,144 | ok |
| share of linear-attention blocks | 0.75 | 0.75 | ok |
| Hadamard block | 1,024 | 1,024 | ok |
| weights per scale | 128 | 128 | ok |
| PTQ1_0 size, GB: packed ternary plus full-precision tensors at BF16 | 5.93024 | 5.93 | ok |
| PTQ1_0 bits per weight, same accounting | 1.7639 | 1.76 | ok |
| PQ2_0 size, GB: the whole file | 7.25335 | 7.25 | ok |
| PQ2_0 bits per weight: the whole file | 2.15745 | 2.16 | ok |
| true ternary size, GB | 5.79576 | 5.8 | ok |
| true ternary bits per weight | 1.7239 | 1.72 | ok |
| ternary tensors only, bits per weight | 1.70996 | 1.71 | ok |
| FP16 size, GB | 53.792 | 53.8 | ok |
| full-precision tensors at BF16, MB | 52.4769 | 52 | ok |
| KV cache, FP16, KiB per token | 64 | 64 | ok |
| KV cache, 4-bit, KiB per token | 18 | 18 | ok |
| KV cache, FP16, GiB at 102,400 tokens | 6.25 | 6.3 | ok |
| KV cache, 4-bit, GiB at 102,400 tokens | 1.75781 | 1.8 | ok |
| file growth equals the draft tensors plus header growth | 238,984,096 | 238,984,096 | ok |
| draft head, GiB on disk | 0.222571 | 0.2 | ok |

The figure that does not reproduce is the vision tower. Its file holds 460,730,096
parameters, and PrismML gives 0.47B. Vision is outside this study.

## 3. Storage (derived)

The same weights ship in three packings.

| packing | bytes per 128 weights | bits per ternary weight | ternary bytes | file |
|---|---|---|---|---|
| PTQ1_0 | 28: five weights per byte, then the scale | 1.75 | 5,877,760,000 | 5,993,834,848 |
| PQ2_0 | 34: two bits per weight, and the scale | 2.125 | 7,137,280,000 | 7,253,354,848 |
| Q2_0 | 36: two bits per weight, one scale per 64 | 2.25 | 7,557,120,000 | 7,673,194,848 |

Two published sizes need a note, because they use two different accountings.

- **PTQ1_0, 5.93 GB and 1.76 bits per weight.** This is the packed ternary data plus the
  full-precision tensors at BF16: 5.930 GB and
  1.764 bits. The file stores those
  tensors as F32 and has an 11.1 MB header. Thus the file is
  5.99 GB, or 1.783 bits per weight.
- **PQ2_0, 7.25 GB and 2.16 bits per weight.** This is the whole file:
  7.253 GB and 2.157 bits.
  With the accounting of the PTQ1_0 row, it is 7.19 GB
  and 2.14 bits.

In this study, "the weights" of a packing are the bytes that a chip must hold: the ternary bytes plus
the full-precision tensors as stored.

## 4. One decoded token (derived)

For one request without the draft head, one token reads every ternary matrix of the blocks and the
output matrix once. It reads one row of the embedding.

| | per token |
|---|---|
| weight terms (weight times activation) | 25,598,361,600 |
| scale multiplies, total | 999,936,000 |
| of which by an activation-block scale (4 per group of 128) | 799,948,800 |
| of which by a weight (group) scale (1 per group) | 199,987,200 |
| ternary bytes read (PTQ1_0) | 5,599,641,600 |
| full-precision bytes read | 104,953,856 |
| **bytes read, total** | **5,704,595,456** (5.70 GB) |

The scale multiplies follow the runtime's dot product, `ggml_vec_dot_ptq1_0_q8_0_generic` in
`ggml/src/ggml-cpu/quants.c` at `prism-b12178-03ec600` (prism-llama-cpp): for each group of 128
weights it multiplies the integer sum of each Q8_0 block of 32 activations by that block's scale
(`d1 * sumi_block`, four times) and the group's sum by the weight scale (`d0`, once).

The count of weight terms is an upper bound on additions and subtractions. A zero weight needs none,
and section 7 shows that 32.8% of the weights are zero.

| where the weight terms are | weight terms | share |
|---|---|---|
| linear:ffn_down | 4,278,190,080 | 16.7% |
| linear:ffn_gate | 4,278,190,080 | 16.7% |
| linear:ffn_up | 4,278,190,080 | 16.7% |
| linear:attn_qkv | 2,516,582,400 | 9.8% |
| linear:attn_gate | 1,509,949,440 | 5.9% |
| linear:ssm_out | 1,509,949,440 | 5.9% |
| full:ffn_down | 1,426,063,360 | 5.6% |
| full:ffn_gate | 1,426,063,360 | 5.6% |
| full:ffn_up | 1,426,063,360 | 5.6% |
| head | 1,271,398,400 | 5.0% |
| full:attn_q | 1,006,632,960 | 3.9% |
| full:attn_output | 503,316,480 | 2.0% |
| full:attn_k | 83,886,080 | 0.3% |
| full:attn_v | 83,886,080 | 0.3% |

**The rotation.** The weights are stored in a rotated basis. Before each of the
401 rotated matrices, the runtime multiplies the activation by a vector
of signs and applies a Walsh-Hadamard transform in blocks of 1,024. The transform
has no multiplier: one block is 1,024 x 10 additions or subtractions. Matrices
that read the same activation can share one transform. With sharing, a token needs
2,122 blocks, or 21.7M additions and
subtractions: 0.08% of the weight terms.
Without sharing, a token needs 2,842 blocks.

**The memory ceiling (napkin).** If nothing but the delivery of weights limited a decode step, one
terabyte per second of memory bandwidth would give 175
tokens a second for one request. The published 186
tok/s on an H100 uses 1.06 TB/s. A speed of 10,000 tok/s
needs 57 TB/s.

PrismML states that the M5 Pro moves about 201 GB/s of
weights at 27.7 tok/s (published, `bonsai2-whitepaper`). That figure is the speed times the size of
the whole PQ2_0 file (201 GB/s). The bytes that a token
reads give 191 GB/s, because the embedding is a
lookup of one row.

## 5. What each request carries (derived)

Two things belong to a request and not to the model. No chip can fix them in its masks.

**The KV cache of the 16 full-attention blocks.** It holds
32,768 values per token of context.

| cache type | bytes per token | at 8,192 tokens | at 102,400 | at 262,144 |
|---|---|---|---|---|
| f16 | 65,536 | 0.5 GiB | 6.25 GiB | 16 GiB |
| q8_0 | 34,816 | 0.266 GiB | 3.32 GiB | 8.5 GiB |
| q4_0 | 18,432 | 0.141 GiB | 1.76 GiB | 4.5 GiB |

For each decoded token, attention reads the whole cache and does
196,608 multiply-adds per token of context. These are true
multiplies of one activation by another.

**The state of the 48 linear-attention blocks.** Each block keeps one
128 x 128 matrix per value head:
786,432 values per block and 37,748,736 in total. In the
runtime the state is F32, 151 MB per request. Its size does not change with
the context. Each token reads and writes all of it, with 4 multiplies per value:
151.0M multiplies per token.

**Where the request passes the model (napkin).**

| | context |
|---|---|
| KV cache bytes per token equal the weight bytes per token, FP16 cache | 87,000 tokens |
| the same with the state traffic counted | 82,400 tokens |
| the same with a 4-bit cache | 309,500 tokens, above the limit of 262,144 |
| attention multiply-adds equal the scale multiplies | 5,086 tokens |
| attention multiply-adds equal the weight terms | 130,200 tokens |

A multiply costs many additions. Thus attention passes the weights in energy at a much shorter
context than in count. Prediction P23 puts a number on it.

## 6. The draft head (derived)

Each `-mtp` file has one more block, the draft head. It is a full-attention block with
424,699,392 parameters. Its matrices are not ternary and not rotated: they are 4-bit (Q4_0,
4.5 bits per weight with the block scales). One draft pass does
424.7M multiplies by 4-bit weights.

The `-mtp` file is 238,984,096 bytes larger. The draft tensors are
238,983,168 bytes and the header grows by 928 bytes, which is the whole
difference.

## 7. What the weights look like (measured)

We counted all 26,869,760,000 ternary weights of the 27B file (209,920,000 groups of
128) and all 1,880,096,768 of the 2B sibling.

| | 27B | 2B |
|---|---|---|
| zero | 32.76% | 32.64% |
| +1 | 33.59% | 33.66% |
| -1 | 33.65% | 33.71% |
| groups with exactly 42 zeros | 97.22% | 88.74% |
| groups with more than 42 zeros | 0.0000% | 0.0015% |
| groups with 40 to 44 zeros | 99.15% | 97.45% |
| +1 minus -1 in a group: mean, standard deviation | -0.085, 9.28 | -0.064, 9.38 |
| entropy of the packed bytes, bits per weight | 1.5846 to 1.5848 | 1.5841 to 1.5847 |
| spread of the scales in one output row, bits: median, 95th percentile, largest | 0.44, 0.62, 3.34 | 0.38, 0.56, 2.67 |
| smallest and largest scale | 0.00000364, 0.445 | 0.00128, 0.108 |

Four things follow for a chip.

1. **A group is 86 additions, not 128.** In the 27B
   file, 97.2% of the groups hold exactly
   42 zeros, and no group holds more. The few other groups hold fewer.
2. **The signs look like fair coins.** The standard deviation of +1 minus -1 in a group is
   9.28. For 86 fair coins it is
   9.27.
3. **Compression gains almost nothing.** The entropy of the packed bytes is
   1.585 bits per weight, and log2(3) is
   1.585. PTQ1_0 spends 1.625 bits
   on a weight before the scale. A code that used the fixed count of zeros would need
   1.556 bits, which is
   4.3% less.
4. **The scales in one output row are close together.** In half of the rows, the largest scale is
   less than 2^0.44 times the smallest. In 95% of the rows it
   is less than 2^0.62 times. This suggests one scale per row
   with a small correction per group. The numerics page (02) tests it.

The shares are the same in every kind of matrix:

| matrix | input width | zero | non-zero weights per output row |
|---|---|---|---|
| `output` | 5,120 | 32.79% | 3,441 |
| `token_embd` | 5,120 | 32.80% | 3,441 |
| `attn_gate` | 5,120 | 32.75% | 3,443 |
| `attn_qkv` | 5,120 | 32.76% | 3,442 |
| `ffn_down` | 17,408 | 32.77% | 11,704 |
| `ffn_gate` | 5,120 | 32.74% | 3,444 |
| `ffn_up` | 5,120 | 32.77% | 3,442 |
| `ssm_out` | 6,144 | 32.75% | 4,132 |
| `attn_k` | 5,120 | 32.73% | 3,444 |
| `attn_output` | 6,144 | 32.74% | 4,132 |
| `attn_q` | 5,120 | 32.72% | 3,445 |
| `attn_v` | 5,120 | 32.74% | 3,444 |

## 8. From Bonsai 2 to Bonsai 2.5 (derived)

PrismML released Bonsai 2 27B on 2026-09-17 and Bonsai 2.5 27B on
2026-11-24. The two PTQ1_0 files have the same tensor names and the same
shapes. Only two kinds of tensor changed their storage type:

| tensor | from | to | tensors | bytes added |
|---|---|---|---|---|
| `ssm_alpha.weight` | BF16 | F32 | 48 | 23,592,960 |
| `ssm_beta.weight` | BF16 | F32 | 48 | 23,592,960 |

That is the whole difference of 47,185,920 bytes between the files.
A chip that can load weights runs the new release. A chip with the weights in its masks needs new
masks.

## 9. The family (derived)

| model | width | blocks (full) | feed-forward | output matrix | parameters | bytes read per token | KV bytes per token | state values |
|---|---|---|---|---|---|---|---|---|
| Ternary Bonsai 2 2B | 2,048 | 24 (6) | 6,144 | shared with the embedding | 1.88B | 0.418 GB | 12,288 | 4.7M |
| Ternary Bonsai 2 4B | 2,560 | 32 (8) | 9,216 | shared with the embedding | 4.21B | 0.939 GB | 32,768 | 12.6M |
| Ternary Bonsai 2 9B | 4,096 | 32 (8) | 12,288 | separate | 8.95B | 1.764 GB | 32,768 | 12.6M |
| Ternary Bonsai 2 27B | 5,120 | 64 (16) | 17,408 | separate | 26.90B | 5.657 GB | 65,536 | 37.7M |
| Ternary Bonsai 2.5 27B | 5,120 | 64 (16) | 17,408 | separate | 26.90B | 5.705 GB | 65,536 | 37.7M |

All five files use the same format. One chip design scales over the family by its width and its
number of blocks.

## 10. Open points

- The vision tower: 0.46B in the file against 0.47B published (section 2).
- The file sets the sampling default `min_p` to 0.05. The table in the whitepaper prints 0. The
  demo repository names 0.05 as the newer default.
- We read the arithmetic of a decode step from the runtime's source. It is not on this page yet. We
  publish it on the numerics page (02), when our own model reproduces the runtime's output.
