<!-- generated from docs/templates/00_hypotheses.md.j2 by experiments/render_docs.py; edit the template -->
# 00 · Hypotheses and pre-registered predictions

**Frozen on 2026-11-24, before any simulation of Ternary Bonsai 2.5 27B, before any circuit,
and before we counted the 27B weights.** We wrote the predictions below from the file headers, the
figures that PrismML published and first-order arithmetic ([01 · Workload](01_workload.md)). They
are in [`data/preregistration.yaml`](../data/preregistration.yaml). We did not edit them after the
commit that added them (`make test` checks a hash). `experiments/predictions.py` fills the
"observed" column into `results/scorecard.json`, from the weight counts and the budget
([02 · Budget](02_budget.md)).

Three things were known when we wrote them, and the file says so: the header arithmetic, a first
count of the 2B sibling's weights, and a reading of the runtime's source.

## Scorecard

**11 of 15 scored predictions are inside their range**; 28 are pending.

| group | inside / scored | predictions |
|---|---|---|
| workload | 2 / 3 | 7 |
| baseline | 0 / 0 | 5 |
| H1 | 0 / 0 | 9 |
| H2 | 3 / 4 | 6 |
| H3 | 2 / 4 | 4 |
| H4 | 4 / 4 | 4 |
| H5 | 0 / 0 | 6 |
| method | 0 / 0 | 2 |

### Why the misses missed

- **P03** Spread of the group scales inside one output row: 95th percentile over rows of log2(largest / smallest non-zero scale): predicted 2 (1 to 4), observed 0.625. We guessed from the spread over a whole tensor. Inside one output row the scales are much closer.
- **P25** Hadamard transforms as a share of arithmetic energy per token, one request at 8K context: predicted 0.01 (0.003 to 0.05), observed 0.00153. The rest of the arithmetic costs more than we assumed (lane R1 at 66 fJ per weight, the MACs at 0.9 pJ), so the 22M Hadamard adds are a smaller share. The N = 1024 energy is estimated.
- **P29** Fixed-weight store as logic on ASAP7: weights per mm2 of placed and routed cells: predicted 35 (15 to 70), observed 0.229. Each hard-wired weight costs about 4.4 um2 of cells (2.7 without the lane's registers), not the 0.03 um2 the guess implied: the lane is an adder tree, not a ROM.
- **P30** Silicon area of D2 relative to D3 (cost of reloadable weights): predicted 3 (1.5 to 6), observed 0.101. It rests on P29's density; at the measured density D3 takes about ten times D2's area, not a third of it.

## The hypotheses

| hypothesis | what it says |
|---|---|
| H1 · where the weights live | With the weights in HBM, a ternary chip has about the speed of the best software on the same GPU. The speed gain comes from weights that do not move. |
| H2 · what ternary leaves behind | When the weights are cheap, the arithmetic that is not ternary and the memory of each request set the cost: attention over the KV cache, the DeltaNet state and the scale multiplies. |
| H3 · the price of reloadable weights | Reloadable weights on the die cost a small multiple of the silicon of fixed weights. They need a few dies, not hundreds. |
| H4 · the circuit blocks | A ternary lane uses far less energy per weight than a multiplier lane. A lane with fixed weights is about half of a reloadable lane. |
| H5 · energy, cost and the edge | One request gains more than 10x in tokens per joule. A busy system gains a small multiple. An edge chip with the weights on the die gains more than 10x on a laptop GPU. |

Our prior, written before the study: Before this study, our prior was that ternary weights make it cheap to keep every weight on the die, that one request gains more than 10x in speed from that, and that the gain at a busy operating point is a small multiple, about 2-5x. That is a prior, not a target.

## The designs

| name | what it is |
|---|---|
| **G0** | one NVIDIA B200 running PrismML's current runtime, calibrated to the published speeds |
| **G1** | the same GPU with the best software we can project: one persistent program, weights prefetched |
| **D1** | reloadable weights in HBM at the bandwidth of B200, a ternary datapath |
| **D2** | reloadable weights in SRAM on the die, next to the adders that use them |
| **D3** | fixed weights built as logic, the datapath shared in time |
| **D5** | reloadable weights in DRAM bonded on the logic die |
| **E1** | edge chip, weights in LPDDR at 68 GB/s |
| **E2** | edge chip, fixed weights on the die, at most 15 W |

## Operating points

| name | meaning |
|---|---|
| `one` | one request, 8,192 tokens of context, text only, plain decoding (draft head off), PTQ1_0 weights, FP16 KV cache |
| `draft` | the same with the draft head on: 3 drafted tokens per pass, minimum probability 0.1 |
| `long` | one request at 102,400 tokens of context |
| `busy` | each platform at its own best batch subject to at least 100 tok/s per user, 32,768 tokens of context |
| `node` | datacenter chips at an N4P-class process, the node of B200; edge chips at a 7 nm-class process; circuit blocks on ASAP7 as built |

## What the predictions rest on

Four facts from the workload page are the most important. We render all of them from
`results/workload.json`.

1. One token needs at most 25.6B additions or subtractions
   (derived). A zero weight needs none.
2. One token reads 5.70 GB of weights for one request (derived). Thus one
   terabyte per second of memory bandwidth gives at most 175
   tokens a second. The published 186 tok/s on an H100
   needs 1.06 TB/s.
3. The KV cache is 65,536 bytes per token of context (derived). Its bytes
   per decoded token pass the weights at about 87,000 tokens
   of context (napkin).
4. Attention does 196,608 multiply-adds per token of context
   (derived). That count equals the count of scale multiplies at 5,086
   tokens and the count of weight terms at 130,000 tokens (napkin).

## Predictions

### The weights and the numerics (measured)

| id | prediction | predicted (range) | why | observed | verdict |
|---|---|---|---|---|---|
| P01 | Zero weights as a share of all ternary weights of the 27B model [share] | **0.33** (0.31 to 0.36) | The 2B sibling has 32.6% zeros and was counted before this was written. We expect the same recipe at 27B. | **0.328** (counted over all 26.87B ternary weights) | inside |
| P02 | Share of 128-weight groups in the 27B model that hold 40 to 44 zeros [share] | **0.95** (0.8 to 1) | In the 2B sibling the 5th, 50th and 95th percentile of zeros per group are 40, 42 and 42. A fixed zero count per group looks like part of the method. | **0.992** (counted over all 26.87B ternary weights) | inside |
| P03 | Spread of the group scales inside one output row: 95th percentile over rows of log2(largest / smallest non-zero scale) [bits] | **2** (1 to 4) | In one 2B tensor the scales span about 3 bits over the whole tensor. One row should span less. | **0.625** (counted over all 26.87B ternary weights) | below |
| P04 | Tokens accepted per verify pass with the draft head at PrismML's CUDA setting, on our prompt set [tokens per pass] | **2.2** (1.8 to 2.8) | PrismML measures a 1.5-1.8x decode gain on NVIDIA GPUs. A pass that costs more than a plain step must emit about 2 tokens for that. | pending | pending |
| P05 | Activation bits needed with one scale per whole vector (not per 32 values) to stay inside the KL bar of 3.6e-4 against the runtime [bits] | **10** (8 to 12) | The runtime's own CPU path uses 8 bits with a scale per 32 values. One scale per vector loses the small blocks, so it needs a few more bits. | pending | pending |
| P06 | Fixed-point width of the DeltaNet state that stays inside the KL bar over a 50,000-token trace [bits] | **18** (14 to 24) | The state is float32 in the runtime. It decays each step, which bounds the error, but 48 layers feed each other. | pending | pending |
| P07 | Mean KL divergence of a 4-bit KV cache against an FP16 KV cache, 8K context, no mean-centering file [nats] | **0.003** (0.0005 to 0.02) | PrismML calls the quality 'slightly lower' without the file. A 4-bit value with a block scale is coarse. | pending | pending |

### The GPU baseline

| id | prediction | predicted (range) | why | observed | verdict |
|---|---|---|---|---|---|
| P08 | Share of an H100 plain decode step that the calibrated model gives to weight streaming [share] | **0.38** (0.28 to 0.5) | 5.7 GB per token at the measured share of 3.35 TB/s is about 2.0 ms. The published step is 5.4 ms. | pending | pending |
| P09 | G1 / G0 speed for one request on B200 (same GPU, best software) | **3.5x** (1.8x to 5.5x) | H100, H200 and B200 all decode at 186-192 tok/s though their bandwidth differs by 2.4x. So the step is mostly fixed latency, which software can remove. B200 runs at about 16% of its bandwidth ceiling. | pending | pending |
| P10 | G1 / G0 speed for one request on H100 | **2x** (1.4x to 2.6x) | H100 runs at about 38% of its ceiling. G1 reaches about 90% if the unpack arithmetic keeps up. | pending | pending |
| P11 | Median leave-one-device-out error of the GPU fit on PrismML's plain-decode speeds [percent] | **12** (6 to 25) | The Inkling 2 Small study had 12.9% with four constants on nine points. Here there are more points and more kinds of GPU. | pending | pending |
| P12 | Rank correlation, across the eight NVIDIA GPUs, between the modeled and the published ratio of PTQ1_0 to PQ2_0 decode speed [correlation] | **0.5** (0 to 0.9) | The ratio runs from 1.03 on H200 to 1.29 on B200. Bytes and unpack work explain a part. Per-architecture kernels explain the rest, and the model cannot see them. | pending | pending |

### H1 · Where the weights live

| id | prediction | predicted (range) | why | observed | verdict |
|---|---|---|---|---|---|
| P13 | D1 speed for one request, plain decoding [tok/s per user] | **1,100** (800 to 1,300) | The ceiling at 8 TB/s is 1,400 tok/s. The HBM gives about 84% of its peak and a dataflow chip uses about 94% of that. | pending | pending |
| P14 | D1 / G1 speed for one request at equal HBM bandwidth | **1.1x** (0.9x to 1.6x) | Same memory, same physics. The two earlier studies found 1.02x and 0.85x. A GPU has no ternary arithmetic, so the chip can be a little ahead. | pending | pending |
| P15 | D2 speed for one request, plain decoding [tok/s per user] | **3,000** (1,000 to 10,000) | No weight moves. A layer takes as long as one SRAM bank takes to read out, a few microseconds, and there are 65 layers in sequence. | pending | pending |
| P16 | D2 / G0 speed for one request | **15x** (5x to 50x) | 3,000 against the published 192 tok/s. | pending | pending |
| P17 | D2 / G1 speed for one request | **4x** (1.5x to 10x) | G1 takes back most of what today's runtime leaves unused. | pending | pending |
| P18 | D3 / D2 speed for one request | **1x** (0.5x to 2x) | Fixed weights change the silicon, not the time a layer takes. The Inkling study found the two speeds not separable. | pending | pending |
| P19 | E1 speed for one request, plain decoding [tok/s per user] | **10.5** (8 to 12) | 68 GB/s divided by 5.7 GB per token is 11.9 tok/s at best. A phone NPU runs the model at 6.3 tok/s today and an M5 Pro at 30. | pending | pending |
| P20 | Speed gain from the draft head on D1 (draft on / draft off) | **1.7x** (1.3x to 2.2x) | One stream of weights serves a 4-row verify pass. The three draft passes add about 1.5 GB of reads to the 5.7 GB. | pending | pending |
| P21 | Speed gain from the draft head on D2 (draft on / draft off) | **0.6x** (0.4x to 1x) | With the weights on the die, a 4-row pass costs about four single-row passes, and it emits about 2 tokens. The draft head should be off. | pending | pending |

### H2 · What ternary leaves behind

| id | prediction | predicted (range) | why | observed | verdict |
|---|---|---|---|---|---|
| P22 | Share of arithmetic energy per token that is not ternary add/subtract, one request at 8K context, FP16 KV cache [share] | **0.6** (0.35 to 0.85) | About 17B cheap adds per token against 1.6B attention multiply-adds, 0.2B scale multiplies and 0.15B state multiplies. One multiply costs about 25 adds. | **0.569** (budget, docs/02_budget.md: (scale, 5 per group, + Hadamard + attention + state) / (those + ternary lanes R1), 8,192 tokens; memory and leakage excluded (includes the N = 1024 estimate, which cannot change the verdict)) | inside |
| P23 | Context length at which attention arithmetic uses as much energy as ternary arithmetic, FP16 KV cache [tokens] | **5,000** (2,000 to 13,000) | Operation counts are equal at 130,000 tokens. A multiply costs many adds, so energy crosses far sooner. | **9,368** (budget, docs/02_budget.md: ternary lane energy R1 / (attention MACs per context token x MAC energy) (arithmetic)) | inside |
| P24 | DeltaNet state arithmetic as a share of arithmetic energy per token, one request at 8K context [share] | **0.08** (0.03 to 0.2) | 151M multiplies per token on a wide state, the same at every context length. | **0.0353** (budget, docs/02_budget.md: state / arithmetic energy, lanes R1, 8,192 tokens (includes the N = 1024 estimate, which cannot change the verdict)) | inside |
| P25 | Hadamard transforms as a share of arithmetic energy per token, one request at 8K context [share] | **0.01** (0.003 to 0.05) | 21.7M add/subtract per token when shared, against 17B for the weights. The adds are wider. | **0.00153** (budget, docs/02_budget.md: Hadamard / arithmetic energy, lanes R1, 8,192 tokens; N = 1024 estimated (estimated)) | below |
| P26 | D1 speed at 102,400 tokens of context relative to 8K, one request, FP16 KV cache in the same HBM | **0.5x** (0.35x to 0.65x) | Traffic per token grows from 6.5 GB to 12.7 GB when the KV cache is read from the same memory. | pending | pending |
| P27 | G0 speed at 102,400 tokens of context relative to 8K, one request | **0.7x** (0.5x to 0.85x) | The GPU step is mostly fixed latency at 8K, so 6 GB more traffic slows it less than it slows D1. | pending | pending |

### H3 · The price of reloadable weights

| id | prediction | predicted (range) | why | observed | verdict |
|---|---|---|---|---|---|
| P28 | Area of a lane hard-wired to one real group of 128 weights, relative to a reloadable lane (both placed and routed on ASAP7, one group per clock) | **0.5x** (0.3x to 0.8x) | A fixed group drops the 42 zero inputs and the select logic. The adder tree stays. For 4-bit multipliers the Inkling study measured 0.88. | **0.462x** (budget, docs/02_budget.md: mean cell area of F0..F7 / cell area of R2 (measured)) | inside |
| P29 | Fixed-weight store as logic on ASAP7: weights per mm2 of placed and routed cells [million weights per mm2] | **35** (15 to 70) | TOM reports 15 MB/mm2 at 7 nm, about 60 million weights per mm2, for weights with more zeros than these. Fewer zeros means more logic. | **0.229** (budget, docs/02_budget.md: 128 weights / mean cell area of F0..F7 (um2), = million weights per mm2 (measured)) | below |
| P30 | Silicon area of D2 relative to D3 (cost of reloadable weights) | **3x** (1.5x to 6x) | SRAM at about 1.75 bits per weight against logic at about 35 million weights per mm2. The Inkling study found 5.6x for 4-bit weights. | **0.101x** (budget, docs/02_budget.md: D2 area total / D3 area total, SRAM at the shipped-product density (includes the N = 1024 estimate, which cannot change the verdict)) | below |
| P31 | Dies in D2 (all 26.9B weights reloadable on the die) [dies] | **6** (3 to 10) | 47 Gbit of SRAM. The Inkling design held about 6 Gbit per die and needed 521 dies for 393 GB. | **9** (budget, docs/02_budget.md: ceil(D2 area total / one exposure field), SRAM at the shipped-product density (includes the N = 1024 estimate, which cannot change the verdict)) | inside |

### H4 · The circuit blocks

| id | prediction | predicted (range) | why | observed | verdict |
|---|---|---|---|---|---|
| P32 | Energy of the reloadable ternary lane per weight, placed and routed on ASAP7, activity from real activations [fJ per weight] | **20** (8 to 60) | A 128-input tree of narrow adders plus input registers. The 4-bit multiplier lane of the Inkling study used 123 fJ per weight. | **55.2** (budget, docs/02_budget.md: R2 energy per weight, real activations (measured)) | inside |
| P33 | Energy of the fixed ternary lane per weight, same conditions [fJ per weight] | **10** (4 to 30) | A third of the inputs are gone and nothing selects. | **25.2** (budget, docs/02_budget.md: mean of F0..F7 energy per weight, real activations (measured)) | inside |
| P34 | Minimum clock period of the reloadable lane on ASAP7 (typical corner) [ps] | **1,100** (700 to 1,800) | Seven levels of adders after the select stage. The Inkling lane closed at 1,800 ps with a multiplier in the path. | **920** (budget, docs/02_budget.md: R2 clock period: the smallest that closed among those tried (10 ps grid, at most 5 runs) (measured)) | inside |
| P35 | Energy of one 16x16-bit multiply relative to one ternary weight in the reloadable lane | **25x** (10x to 60x) | A 16x16 array multiplier is about 250 full adders. A ternary weight is about one narrow adder plus a share of a register. | **13x** (budget, docs/02_budget.md: mult_s16x16 energy, uniform operands / R2 energy per weight (measured)) | inside |

### H5 · Energy, cost and the edge

| id | prediction | predicted (range) | why | observed | verdict |
|---|---|---|---|---|---|
| P36 | D2 / G0 tokens per joule for one request | **150x** (30x to 600x) | A GPU spends about 1.1 J per token on one request. Adders, SRAM leakage and a small KV cache on the die come to a few millijoules. | pending | pending |
| P37 | D2 / G0 tokens per joule at the busy point | **4x** (1.5x to 12x) | A busy GPU shares one weight stream among many users. At 32K context the KV cache is most of the traffic on both platforms. | pending | pending |
| P38 | G0 / D2 decode cost per token at the busy point (above 1: the chip is cheaper) | **2.5x** (0.7x to 8x) | A few dies against a GPU, and a design cost divided across an assumed volume. The Inkling study found 1.0x in the median. | pending | pending |
| P39 | E2 energy per token, one request at 8K context [mJ per token] | **15** (5 to 40) | TOM reports 5.33 W at 3,306 tok/s for a 2B model, 1.6 mJ per token. This model has about 13 times the weights. | pending | pending |
| P40 | E2 / Apple M5 Pro tokens per joule, one request (M5 Pro: published GPU-rail power, without DRAM) | **60x** (15x to 250x) | The M5 Pro draws 27 W on its GPU rail at 27 tok/s, about 1 J per token. | pending | pending |
| P41 | Speed gain of D2 over G0 at the 2B rung, relative to the same gain at 27B | **0.7x** (0.3x to 1.5x) | A small model has fewer layers, which helps the chip. A GPU gets faster too, but its fixed latency per layer stays. In the Inkling study we predicted this direction wrong. | pending | pending |

### Method

| id | prediction | predicted (range) | why | observed | verdict |
|---|---|---|---|---|---|
| P42 | Published chips (of two: TOM and one edge design) whose speed our model predicts within 30% from public inputs [chips] | **1** (0 to 2) | The Inkling study reproduced 0 of 4 machines within 30% and reported that as a failure. | pending | pending |
| P43 | Largest change of a headline ratio after both adversarial reviews (larger of new/old and old/new) | **1.8x** (1.2x to 4x) | Reviews moved the Inkling cost headline from 9.5x to 1.8x and the DeepSeek speed headline from a lead to parity. | pending | pending |

