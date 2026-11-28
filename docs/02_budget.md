<!-- generated from docs/templates/02_budget.md.j2 by experiments/render_docs.py; edit the template -->
# 02 · Budget

One table for the whole chip, per decoded token, for three ways to hold the weights. Each line is
**measured** by us (`results/lane.json`, `results/mult.json`, `results/fwht.json`), **cited** (a key in
[sources](sources.md)), **arithmetic** on those two that a calculator can redo, or **estimated**: it
depends on the Hadamard unit at N = 1024, which was not laid out. We render every number from
`results/budget.json`, which `experiments/budget.py` writes from committed files only.

The framing is the same for all three points: one request (batch 1), decode,
**1,000 tok/s**, 8,192 tokens of context, FP16 KV cache. The
table gives the lanes and units that this rate needs. D1 keeps the KV cache, the DeltaNet state and the embedding table in HBM with the weights; D2 and D3 keep them in on-die SRAM.

## 1. The three points

| point | weights | lanes | why these lanes |
|---|---|---|---|
| D1 | weights in HBM, read every token | R1, 318 | R1, because HBM holds the PTQ1_0 bytes as the file stores them (28 bytes per 128 weights) and R1 takes those bytes and unpacks them in its measured area and energy. R2 takes two-bit codes, which would need 34 bytes per group (PQ2_0) from HBM, or an unpacker that was not laid out. |
| D2 | weights in on-die SRAM, tiled: each lane at the centre of the SRAM that holds its share | R1, 318 | R1, for the same reason: SRAM holding PTQ1_0 bytes needs 1.75 bits per weight against 2.125 for two-bit codes, and SRAM is almost all of the area. The lanes are spread over the SRAM, each reading its own share of the weights from nearby banks. |
| D3 | weights fixed as logic | F0..F7 without input registers, 199,987,200 | F0..F7: eight lanes each hard-wired to one real group of 128 weights; the table uses their mean and gives the spread, with each lane's own input registers removed from its area and leakage. |

## 2. The table

**Read this first.** Every measured block is laid out in ASAP7, a predictive 7 nm kit (asap7-2016), not a foundry process. Power is from zero-delay gate-level simulation of the routed netlists: functional transitions only, no glitches.
Logic area is cell area without fill and tap cells, at the utilization each layout reached; a die would be larger. SRAM area uses the density of a shipped product, Cerebras WSE-3 at 5 nm (44 GB of SRAM on 46,225 mm2, cores and fabric included, cerebras-wse3-hc2024). Bit cells alone (tsmc-n5-sram-isscc2020) give the lower bound shown beside each die count.

**Time** (at 1,000 tok/s)

| line | D1 | D2 | D3 | unit | evidence |
|---|---:|---:|---:|---|---|
| clock | 629 | 629 | 1,250 | MHz | arithmetic |
| ternary lanes | 318 | 318 | 199,987,200 | lanes | arithmetic |
| HBM traffic per token | 6,543,521,792 |  |  | B | arithmetic |
| HBM bandwidth needed | 6.54 |  |  | TB/s | arithmetic |
| HBM3E stacks | 6 |  |  | stacks | arithmetic |
| tok/s ceiling of those stacks | 1,100 |  |  | tok/s | arithmetic |
| scale multipliers | 780 | 780 | 780 | units | arithmetic |
| attention MAC units | 1,724 | 1,724 | 1,724 | units | arithmetic |
| DeltaNet state MAC units | 162 | 162 | 162 | units | arithmetic |
| Hadamard units, N = 1024 | 1 | 1 | 1 | units | estimated |
| share of clocks a fixed lane is busy |  |  | 0.0000008 | share | arithmetic |

**Geometry** of the on-chip wires (D2 tiled: each lane sits at the centre of the SRAM tile that holds its share of
the weights; D3: each column of fixed lanes takes its 128 inputs on a bundle that runs its length). Wire energy is
29.7 fJ per bit per mm (dally-cacm2022, dally-vlsi2018).

| line | D1 | D2 | D3 | unit | evidence |
|---|---:|---:|---:|---|---|
| SRAM tile per lane |  | 17,608,900 |  | B | arithmetic |
| tile area |  | 18.5 |  | mm2 | arithmetic |
| tile side |  | 4.3 |  | mm | arithmetic |
| average distance, weights |  | 2.15 |  | mm | arithmetic |
| one broadcast tree over all tiles |  | 1,368 |  | mm | arithmetic |
| average distance, KV cache |  | 0.286 | 0.286 | mm | arithmetic |
| average distance, DeltaNet state |  | 0.495 | 0.495 | mm | arithmetic |
| fixed lane pitch |  |  | 0.0185 | mm | arithmetic |

**Energy per token** (at 8,192 tokens of context)

| line | D1 | D2 | D3 | unit | evidence |
|---|---:|---:|---:|---|---|
| ternary lanes | 1.68 | 1.68 | 0.645 (0.614 to 0.665) | mJ/token | arithmetic |
| scale multiplies, activation-block scales (4 per group) | 0.486 | 0.486 | 0.486 | mJ/token | arithmetic |
| scale multiplies, weight scale (1 per group) | 0.121 | 0.121 | 0.121 | mJ/token | arithmetic |
| Hadamard, N = 1024 | 0.00596 | 0.00596 | 0.00596 | mJ/token | estimated |
| attention MACs | 1.47 | 1.47 | 1.47 | mJ/token | arithmetic |
| DeltaNet state multiplies | 0.138 | 0.138 | 0.138 | mJ/token | arithmetic |
| memory: weights and full-precision tensors (D3: full-precision tensors only) | 181 | 9.98 | 0.184 | mJ/token | arithmetic |
| memory: embedding row | 0.0000356 | 0.00000196 | 0.00000196 | mJ/token | arithmetic |
| memory: KV cache | 17.1 | 0.94 | 0.94 | mJ/token | arithmetic |
| memory: DeltaNet state | 9.59 | 0.528 | 0.528 | mJ/token | arithmetic |
| on-chip wires: weights to the lanes |  | 2.91 |  | mJ/token | arithmetic |
| on-chip wires: activations to the lanes |  | 0.706 | 0.112 | mJ/token | arithmetic |
| on-chip wires: KV cache and state to the MAC units |  | 0.072 | 0.072 | mJ/token | arithmetic |
| fixed lanes leaking while idle (no input registers) |  |  | 48.9 (47.7 to 50.6) | mJ/token | measured, adjusted (scaled by area share) |
| **total** | **212** | **19** | **53.7** | mJ/token | sum of the lines |
| of which on the logic dies | 3.9 | 19 | 53.7 | mJ/token | D1: the HBM energy is counted in the stacks, though part of it (the I/O) is spent in the PHY on the logic die; we have no source for the split |

**Area** (on the logic dies; D1's weights are in HBM stacks beside it)

| line | D1 | D2 | D3 | unit | evidence |
|---|---:|---:|---:|---|---|
| ternary lanes | 0.481 | 0.481 | 68,108 (67,224 to 70,761) | mm2 | arithmetic, D3: measured, adjusted (registers removed) |
| Hadamard, N = 1024 | 0.0415 | 0.0415 | 0.0415 | mm2 | estimated |
| scale multipliers | 0.137 | 0.137 | 0.137 | mm2 | arithmetic |
| MAC units | 0.423 | 0.423 | 0.423 | mm2 | arithmetic |
| SRAM: weights and full-precision tensors (D3: full-precision tensors only) |  | 5,993 | 110 | mm2 | arithmetic |
| SRAM: token embedding table |  | 292 | 292 | mm2 | arithmetic |
| SRAM: KV cache and DeltaNet state |  | 723 | 723 | mm2 | arithmetic |
| **total** | **1.08** | **7,009** | **69,234** | mm2 | sum of the lines |

D3's lane lines give the mean of F0..F7 and, in brackets, the lowest and highest of the eight lanes.
D3's lane area and leakage are for the lanes without their input registers (section 7); its lane energy
is as measured. D3's memory and SRAM lines hold the full-precision tensors only, plus the embedding
table on its own line. The HBM energy per bit is an HBM2 figure and probably low for HBM3E (section 6).
Each line's formula and sources are in `results/budget.json`.

## 3. What rests on the estimate

The Hadamard unit at N = 1024 was not laid out (the run stopped in placement, `results/fwht.json`).
Its energy per add or subtract, area per add/subtract pair and clock period are a
straight line in log2 N through the N = 64 and N = 256 points, read at N = 1024: 274.3 fJ per add or subtract
(N = 64: 216.4, N = 256: 245.3),
81 um2 per pair (N = 64: 70.1,
N = 256: 75.5) and 950 ps.

| | D1 | D2 | D3 |
|---|---:|---:|---:|
| estimated share of the energy total | 0.003% | 0.031% | 0.011% |
| estimated share of the area total | 3.83% | 0.0006% | 0.000060% |

## 4. Inputs

| input | value | unit | evidence | source |
|---|---:|---|---|---|
| lane R1: clock period, the smallest that closed among those tried (10 ps grid, at most 5 runs) | 1,590 | ps | measured | results/lane.json:designs.R1.clock_period_ps |
| lane R1: nearest period tried below it that failed | 1,550 | ps | measured | results/lane.json:designs.R1.clock_search.nearest_failing_period_ps |
| lane R1: cell area (no fill, no tap cells) | 1,512 | um2 | measured | results/lane.json:designs.R1.cell_area_um2 |
| lane R1: energy per weight, real activations | 65.69 | fJ/weight | measured | results/lane.json:designs.R1.energy_vcd_real.per_weight_fj |
| mult_s16x16: clock period, the smallest that closed among those tried | 780 | ps | measured | results/mult.json:designs.mult_s16x16.clock_period_ps |
| mult_s16x16: cell area | 175.3 | um2 | measured | results/mult.json:designs.mult_s16x16.cell_area_um2 |
| mult_s16x16: energy per multiply, operands of the real scale multiplies | 607.4 | fJ/op | measured | results/mult.json:designs.mult_s16x16.stimuli.scale.energy_vcd.per_operation_fj |
| mac_s16x16: clock period, the smallest that closed among those tried | 1,070 | ps | measured | results/mult.json:designs.mac_s16x16.clock_period_ps |
| mac_s16x16: cell area | 224.4 | um2 | measured | results/mult.json:designs.mac_s16x16.cell_area_um2 |
| mac_s16x16: energy per multiply-accumulate, Gaussian operands | 913 | fJ/op | measured | results/mult.json:designs.mac_s16x16.stimuli.gaussian.energy_vcd.per_operation_fj |
| Hadamard N = 64: energy per add or subtract, Gaussian inputs | 216.4 | fJ/op | measured | results/fwht.json:designs.fwht_n64.stimuli.gaussian.energy_vcd.per_add_or_subtract_fj |
| Hadamard N = 256: energy per add or subtract, Gaussian inputs | 245.3 | fJ/op | measured | results/fwht.json:designs.fwht_n256.stimuli.gaussian.energy_vcd.per_add_or_subtract_fj |
| Hadamard N = 1024: energy per add or subtract | 274.3 | fJ/op | estimated | results/fwht.json:designs.fwht_n64, results/fwht.json:designs.fwht_n256 |
| Hadamard N = 1024: cell area per add/subtract pair | 81 | um2/pair | estimated | results/fwht.json:designs.fwht_n64, results/fwht.json:designs.fwht_n256 |
| Hadamard N = 1024: clock period | 950 | ps | estimated | results/fwht.json:designs.fwht_n64, results/fwht.json:designs.fwht_n256 |
| HBM energy per bit (HBM2: probably low for HBM3E) | 3.97 | pJ/bit | cited | fgdram-micro2017 |
| HBM3E bandwidth per stack | 1,200,000,000,000 | B/s | cited | micron-hbm3e |
| SRAM density of a shipped product (Cerebras WSE-3, TSMC 5 nm): on-die SRAM bytes / die area | 951,866 | B/mm2 | cited | cerebras-wse3-hc2024 |
| SRAM bit cell, N5 high density | 0.021 | um2/bit | cited | tsmc-n5-sram-isscc2020 |
| SRAM read energy, 7 nm, 1 MB array | 14 | pJ/64 bit | cited | tpuv4i-isca2021 |
| on-chip wire energy per bit per mm | 0.02969 | pJ/bit/mm | cited | dally-cacm2022, dally-vlsi2018 |
| largest die: one exposure field | 858 | mm2 | cited | asml-nxe3600d |
| silicon area of the largest chip shipped (Cerebras WSE-3) | 46,225 | mm2 | cited | cerebras-wse3-hc2024 |
| weight terms per token (upper bound on add/subtract) | 25,598,361,600 | ops | arithmetic (file headers) | results/workload.json:per_token.weight_ops_upper_bound |
| scale multiplies per token: 5 per group of 128 weights, as the runtime's dot product does them | 999,936,000 | ops | arithmetic (file headers) | results/workload.json:per_token.scale_multiplies, prism-llama-cpp |
| Hadamard add/subtracts per token, transforms shared by tensors with one input | 21,729,280 | ops | arithmetic (file headers) | results/workload.json:per_token.hadamard.addsub_shared |
| attention multiply-accumulates per token at 8,192 tokens of context | 1,610,612,736 | ops | arithmetic (file headers) | results/workload.json:per_token.attention.macs_at.8192 |
| DeltaNet state multiplies per token | 150,994,944 | ops | arithmetic (file headers) | results/workload.json:per_token.state.multiplies_per_token |
| bytes of weights and full-precision tensors read per token | 5,704,595,456 | B | arithmetic (file headers) | results/workload.json:per_token.streamed_bytes |
| bytes of ternary weights read per token (PTQ1_0) | 5,599,641,600 | B | arithmetic (file headers) | results/workload.json:per_token.weight_bytes |
| bytes of the token embedding table (PTQ1_0), looked up, not multiplied | 278,118,400 | B | arithmetic (file headers) | results/workload.json:storage.packings.PTQ1_0.ternary_bytes, results/workload.json:per_token.weight_bytes |
| bytes of the embedding row read per token | 1,120 | B | arithmetic (file headers) | results/workload.json:per_token.embedding_row_bytes |
| activation values a token feeds to the ternary matrices (one per input of each distinct input vector) | 2,172,928 | values | arithmetic (file headers) | results/workload.json:per_token.hadamard.blocks_shared, results/workload.json:per_token.hadamard.block |
| bytes of DeltaNet state read and written per token (FP32) | 301,989,888 | B | arithmetic (file headers) | results/workload.json:per_token.state.read_write_bytes_f32 |
| KV cache bytes per token of context, FP16 | 65,536 | B | arithmetic (file headers) | results/workload.json:kv.bytes_per_token.f16 |

The fixed lanes, all measured (`results/lane.json`, real activations):

| lane | clock period (ps) | nearest failing (ps) | cell area (um2) | of which sequential (um2) | flip-flops | energy (fJ/weight) | leakage (nW) |
|---|---:|---:|---:|---:|---:|---:|---:|
| F0 | 740 | 670 | 553.6 | 216.9 | 744 | 25.27 | 393 |
| F1 | 750 | 740 | 553.1 | 216.9 | 744 | 25.38 | 392 |
| F2 | 760 | 740 | 580.1 | 226.3 | 776 | 25.97 | 414 |
| F3 | 720 | 660 | 554.5 | 216.9 | 744 | 24 | 410 |
| F4 | 720 | 660 | 557.9 | 216.9 | 744 | 25.27 | 398 |
| F5 | 730 | 680 | 559.3 | 216.9 | 744 | 25.23 | 400 |
| F6 | 800 | 730 | 555.4 | 216.9 | 744 | 25.23 | 400 |
| F7 | 730 | 670 | 555.5 | 216.9 | 744 | 25.08 | 404 |

## 5. Method in plain words

- **Clock and lanes.** A lane takes one group of 128 weights per clock. Its clock period is the smallest
  period that closed among those tried, on a 10 ps grid, at most 4 or 5 runs; the nearest period tried
  below it that failed is in the input tables, and a period between the two was not tried.
  D1 and D2 need weight terms x tok/s / (128 x clock) lanes R1, rounded up. D3 has one hard-wired lane
  per group, so its lane count does not depend on the rate, and each lane is busy once per token.
- **Multipliers, MAC units, Hadamard unit.** Enough units, each doing one operation per clock at its
  measured period, to keep up with the rate; the same for all three points.
- **Energy.** Each count from `results/workload.json` times the measured energy per operation: lanes
  per weight term (zero weights included), the 16x16 multiplier per scale multiply (with the operands
  of the real scale multiplies), five per group of 128 weights as the runtime's
  `ggml_vec_dot_ptq1_0_q8_0_generic` does them (`ggml/src/ggml-cpu/quants.c` at `prism-b12178-03ec600`):
  four by the activation scale of each Q8_0 block of 32 and one by the weight scale. The 16-bit MAC per attention and per DeltaNet state multiply, the
  Hadamard unit per add or subtract. Memory is bytes x 8 x the cited energy per bit, with a write
  costed as a read; the embedding table is looked up, so a token reads one row of it.
- **Wires.** Bits per token x the cited wire energy per bit per mm x an average distance from the
  layout. D2 is tiled: each of its lanes sits at the centre of the SRAM tile that holds its share of
  the weights, so a weight bit travels half a tile side, and each activation vector is broadcast over a
  tree with one tile side of wire per lane. In D3 each column of fixed lanes takes its 128 inputs on a
  bundle that runs the column, one lane pitch per lane. The KV cache and the state travel half the side
  of the tile each MAC unit reads. No die crossings are counted.
- **Leakage.** D3 adds the leakage of its idle fixed lanes: lanes x measured leakage x the share of the
  lane's area left without registers. That is about 49 W whatever the rate; per token it
  is 49 mJ at 1,000 tok/s. Power gating is not designed.
  SRAM leakage is not counted (section 8), which favours D2.
- **Area.** Lanes x cell area (D3: without the input registers), units x measured cell area, and SRAM
  bytes / the shipped-product density. HBM stacks are off the logic die.
- **The integer units stand in for the runtime's floating point.** The model runs its scale
  multiplies, attention, DeltaNet state and Hadamard transform in floating point; we cost them with
  16-bit integer units. Whether that keeps the output is the numerics question, not tested here.

## 6. What-ifs

Where two sources disagree, the table uses one and this section shows the other; the last row shows
a layout the table does not use. These are not in any total above.

| what-if | line | table | what-if | unit | source |
|---|---|---:|---:|---|---|
| D1 with HBM at 6.24 pJ/bit instead of 3.97 | D1 energy total | 212 | 331 | mJ/token | `ayna-hbm-2026` |
| D1 with HBM at 6.73 pJ/bit instead of 3.97 | D1 energy total | 212 | 356 | mJ/token | `ayna-hbm-2026` |
| D2 with SRAM at the macro density 38.1 Mbit/mm2 (no logic) instead of the shipped-product density | D2 area total | 7,009 | 1,402 | mm2 | `tsmc-n2-sram-isscc2025` |
| D2 with all lanes in one place: weights travel a third of the side of the square that holds them (25.8 mm), not half a tile side | D2 weight distribution | 2.91 | 35 | mJ/token | `dally-cacm2022` |

The HBM figure in the table is HBM2 and probably low for HBM3E. The ETH Zurich model gives 6.24 pJ/bit
for HBM4 at 4.8 Gb/s per pin. Its comparison of HBM4 against HBM3E is stated at 6.4 Gb/s per pin, where
it puts HBM3E higher; it prints no HBM3E figure, but it puts HBM4 at 8.0 Gb/s (6.73 pJ/bit) within 0.1%
of HBM3E at 6.4 Gb/s. These energies are at 8.0 Gb/s per pin or below, while the table's 1.2 TB/s per
stack assumes more than 9.2 Gb/s per pin. With the SRAM macro
density D2 needs 2 dies instead of 9. With all lanes in one place D2's
energy total would be 51.1 mJ instead of 19, so D2 has to be tiled.
The SRAM read energy is that of a 1 MB array; a tile of 17.6 MB is built from about
17 such arrays, so no smaller bank is shown.

**Batching.** The headline is batch 1 because the study is about single-stream decode: one request,
one token at a time. If B requests are decoded together at the same total rate, they share one read of
the weights (in D2, also the wires from the banks to the lanes); the KV cache, the state, the embedding
row, the activations and the arithmetic stay per token. Plain arithmetic, not in any total above:

| point | batch | shared weight energy per token (mJ) | energy total per token (mJ) |
|---|---:|---:|---:|
| D1 | 1 | 181 | 212 |
| D1 | 8 | 22.6 | 53.2 |
| D1 | 32 | 5.66 | 36.2 |
| D2 | 1 | 12.9 | 19 |
| D2 | 8 | 1.61 | 7.76 |
| D2 | 32 | 0.403 | 6.55 |

## 7. First-order checks

Die count: counted area / 858 mm2, one exposure field (asml-nxe3600d),
rounded up; whole fields, no yield, no spacing. The headline count takes SRAM at the density of a shipped
product, Cerebras WSE-3 (0.952 MB/mm2 at 5 nm, logic included); the lower bound takes
bit cells only. Power density: power on the logic dies at
1,000 tok/s / counted area. We flag above 1 W/mm2,
an **unsourced assumption**, used only as a flag.

| | D1 | D2 | D3 |
|---|---:|---:|---:|
| counted area on the logic dies (mm2) | 1.08 | 7,009 | 69,234 |
| dies, SRAM at the shipped-product density (headline) | **1** | **9** | **81** |
| dies, SRAM at bit cells only (lower bound) | 1 | 2 | 80 |
| power on the logic dies (W) | 3.9 | 19 | 53.7 |
| power density (W/mm2) | 3.61 | 0.00272 | 0.000775 |
| power in the HBM stacks (W) | 208 (34.6 per stack) | | |
| verdict | **flagged** | **plausible** | **negative** |

- **D1, flagged.** The counted cells are 1.08 mm2 at 3.6 W/mm2, above the 1 W/mm2 assumption; spread over 4 mm2 or more they are not. The die of a chip with 6 HBM stacks is set by the HBM interfaces and I/O, which are not counted. Plausible to package as one logic die and 6 stacks, if the logic is spread out.
- **D2, plausible.** 9 reticle fields of SRAM and lanes (7,009 mm2, 0.15 of the silicon of the largest chip shipped, Cerebras WSE-3) at 0.003 W/mm2: a multi-die or wafer-scale part. The links between the dies are not counted.
- **D3, negative result.** 81 reticle-sized dies of fixed logic for one model (69,234 mm2, 1.5 times the silicon of Cerebras WSE-3, the largest chip shipped); power density is low (0.0008 W/mm2), and the idle leakage of the hard-wired lanes is 49 W whatever the rate. The headline lane is the measured fixed lane with its
  registers removed: cell area minus sequential area. Each measured lane registers its own inputs and
  its sums, and an array of 200 million would not; its inputs would come from registers shared across
  the lanes, which the broadcast line covers. No sum registers are added, since a lane computes once
  per token and nothing in the data needs them; they would add 3,266 mm2
  (85 dies). The lanes **as measured**, registers and all, need
  **132 dies** and leak 80 W. The energy per weight
  is kept as measured, registers included, because the power report charges an input net's switching to
  the register that drives it. Leakage is the measured idle leakage of a lane times its area share
  without registers, so the 49 W rests on that scaling (measured, adjusted, not measured), from a predictive kit at its typical corner and 25 C. Power gating is not
  designed, and we give no gated figure.

## 8. Not included

- the DeltaNet block in fixed point: not designed; its state multiplies are costed with the 16-bit MAC.
- whole-model numerics: no check that 16-bit integer MACs and the integer Hadamard unit keep the model's output.
- the vision tower: text only.
- prefill: decode only, batch 1.
- interconnect between dies: not designed; D2 and D3 need it, and the distribution and broadcast lines count no die crossings.
- gathering the output vectors from the lanes: the reduction across a row is not laid out, so the width and place of the outputs are not fixed.
- wires from the HBM interface to the lanes in D1: the logic die is sized by its HBM interfaces, which are not laid out, so the distance is unknown.
- control: no sequencer, address generation or scheduling logic was laid out.
- clock tree beyond the lane layouts: only the clock buffers inside each measured block are counted.
- I/O: no HBM interface, pads or chip-to-chip links; the HBM energy per bit covers the whole access, its I/O included, so part of it is spent in the PHY on the logic die.
- test: no scan or built-in self-test.
- the reduction of group sums across a row and the output accumulation: each lane gives four sums of 32 weights; adding them across the groups of a row was not laid out.
- normalization, softmax, SiLU, RoPE, the sigmoid gates and the 1.1M MLP gate multiplies: elementwise work, not laid out.
- the DeltaNet convolution state: small next to the lines shown (1.5M values).
- the shared column registers that D3 assumes: the headline D3 lane drops its own input registers on the assumption that registers shared by each column of lanes hold the inputs; those shared registers are neither laid out nor counted in area, energy or leakage.
- the multiplies of the full-precision ssm_alpha and ssm_beta matrices: 48 of each, 5120 x 48, F32: 23.6M weights multiplied every token. Their bytes are read in the memory lines, but their multiplies are not costed.
- SRAM leakage: we found no primary source for SRAM leakage per bit at 7 nm or 5 nm. Leaving it out favours D2, which holds about six times as many SRAM bytes as D3; D3's lane leakage is counted.
- leakage of idle multipliers and of the Hadamard unit: units are sized to be busy at the chosen rate; only the idle fixed lanes of D3 are costed.
- the draft head: plain decoding.

## 9. Predictions

9 of the 12 predictions this step can test are inside their range. 5 verdicts
include the Hadamard unit at N = 1024, which was not laid out. We recompute each with the estimated part
removed and with it ten times larger: a verdict that changes is marked **estimated**; the others include
the estimate but cannot change. The
predictions were frozen on 2026-11-24 and are not changed; `results/predictions.json` is not
changed by this step either.

| id | claim | predicted | obtained | verdict | how |
|---|---|---|---|---|---|
| P22 | Share of arithmetic energy per token that is not ternary add/subtract, one request at 8K context, FP16 KV cache | 0.6 (0.35 to 0.85) share | 0.569 (with fixed lanes (D3): 0.775) | **inside** (includes the estimate; cannot change) | (scale, 5 per group, + Hadamard + attention + state) / (those + ternary lanes R1), 8,192 tokens; memory and leakage excluded (estimated) |
| P23 | Context length at which attention arithmetic uses as much energy as ternary arithmetic, FP16 KV cache | 5,000 (2,000 to 13,000) tokens | 9,368 (with fixed lanes (D3): 3,591) | **inside** | ternary lane energy R1 / (attention MACs per context token x MAC energy) (arithmetic) |
| P24 | DeltaNet state arithmetic as a share of arithmetic energy per token, one request at 8K context | 0.08 (0.03 to 0.2) share | 0.0353 (with fixed lanes (D3): 0.0481) | **inside** (includes the estimate; cannot change) | state / arithmetic energy, lanes R1, 8,192 tokens (estimated) |
| P25 | Hadamard transforms as a share of arithmetic energy per token, one request at 8K context | 0.01 (0.003 to 0.05) share | 0.00153 (with fixed lanes (D3): 0.00208) | **below** (estimated) | Hadamard / arithmetic energy, lanes R1, 8,192 tokens; N = 1024 estimated (estimated) |
| P28 | Area of a lane hard-wired to one real group of 128 weights, relative to a reloadable lane (both placed and routed on ASAP7, one group per clock) | 0.5 (0.3 to 0.8) ratio | 0.462 (against R1: 0.37; F min / R2: 0.457; F max / R2: 0.48) | **inside** | mean cell area of F0..F7 / cell area of R2 (measured) |
| P29 | Fixed-weight store as logic on ASAP7: weights per mm2 of placed and routed cells | 35 (15 to 70) million weights per mm2 | 0.229 (F0..F7 min: 0.221; F0..F7 max: 0.231; without input registers: 0.376) | **below** | 128 weights / mean cell area of F0..F7 (um2), = million weights per mm2 (measured) |
| P30 | Silicon area of D2 relative to D3 (cost of reloadable weights) | 3 (1.5 to 6) ratio | 0.101 (SRAM at bit cells only: 0.0164) | **below** (includes the estimate; cannot change) | D2 area total / D3 area total, SRAM at the shipped-product density (estimated) |
| P31 | Dies in D2 (all 26.9B weights reloadable on the die) | 6 (3 to 10) dies | 9 (SRAM at bit cells only (lower bound): 2) | **inside** (includes the estimate; cannot change) | ceil(D2 area total / one exposure field), SRAM at the shipped-product density (estimated) |
| P32 | Energy of the reloadable ternary lane per weight, placed and routed on ASAP7, activity from real activations | 20 (8 to 60) fJ per weight | 55.2 (R1: 65.7) | **inside** | R2 energy per weight, real activations (measured) |
| P33 | Energy of the fixed ternary lane per weight, same conditions | 10 (4 to 30) fJ per weight | 25.2 (F0..F7 min: 24; F0..F7 max: 26) | **inside** | mean of F0..F7 energy per weight, real activations (measured) |
| P34 | Minimum clock period of the reloadable lane on ASAP7 (typical corner) | 1,100 (700 to 1,800) ps | 920 (R1: 1,590) | **inside** | R2 clock period: the smallest that closed among those tried (10 ps grid, at most 5 runs) (measured) |
| P35 | Energy of one 16x16-bit multiply relative to one ternary weight in the reloadable lane | 25 (10 to 60) ratio | 13 (real scale operands / R2: 11) | **inside** | mult_s16x16 energy, uniform operands / R2 energy per weight (measured) |

Not tested here:

| id | why |
|---|---|
| P01 | a workload or numerics experiment, not this step |
| P02 | a workload or numerics experiment, not this step |
| P03 | a workload or numerics experiment, not this step |
| P04 | a workload or numerics experiment, not this step |
| P05 | a workload or numerics experiment, not this step |
| P06 | a workload or numerics experiment, not this step |
| P07 | a workload or numerics experiment, not this step |
| P08 | needs a GPU model or a ratio against a GPU; this step shows GPU figures only as published |
| P09 | needs a GPU model or a ratio against a GPU; this step shows GPU figures only as published |
| P10 | needs a GPU model or a ratio against a GPU; this step shows GPU figures only as published |
| P11 | needs a GPU model or a ratio against a GPU; this step shows GPU figures only as published |
| P12 | needs a GPU model or a ratio against a GPU; this step shows GPU figures only as published |
| P13 | the table fixes tokens/s and sizes the HBM to it; an achieved speed needs an efficiency we do not model |
| P14 | needs a GPU model or a ratio against a GPU; this step shows GPU figures only as published |
| P15 | the table fixes tokens/s; D2's own speed needs a model of the layer chain |
| P16 | needs a GPU model or a ratio against a GPU; this step shows GPU figures only as published |
| P17 | needs a GPU model or a ratio against a GPU; this step shows GPU figures only as published |
| P18 | the table fixes tokens/s for all three points |
| P19 | the edge LPDDR point is not in this step |
| P20 | the draft head is not in this step |
| P21 | the draft head is not in this step |
| P26 | the table holds context and tokens/s fixed; the ratio would only repeat the traffic arithmetic of the prediction's basis |
| P27 | needs a GPU model or a ratio against a GPU; this step shows GPU figures only as published |
| P36 | needs a GPU model or a ratio against a GPU; this step shows GPU figures only as published |
| P37 | needs a GPU model or a ratio against a GPU; this step shows GPU figures only as published |
| P38 | needs a GPU model or a ratio against a GPU; this step shows GPU figures only as published |
| P39 | E2 is capped at 15 W; D3 here draws more than that in idle leakage alone, so it is not E2 |
| P40 | needs a GPU model or a ratio against a GPU; this step shows GPU figures only as published |
| P41 | needs a GPU model or a ratio against a GPU; this step shows GPU figures only as published |
| P42 | not in this step |
| P43 | not in this step |
