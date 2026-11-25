// Reloadable ternary lane, variant R2: one group of weights against its activations, every clock.
//
// A group is NSUB sub-blocks of SUB weights. PrismML's CPU kernel (ggml_vec_dot_ptq1_0_q8_0_generic)
// quantizes the activations to int8 in blocks of 32 and forms one integer sum per block before any
// scale is applied. This block produces those sums:
//
//   sum[b] = sum over the weights k of sub-block b of t[k] * x[k],   t in {-1, 0, +1}, x int8
//
// The floating-point scales are applied outside. Weights arrive as two-bit codes, as in PQ2_0:
// 00 = -1, 01 = 0, 10 = +1 (11 counts as 0). Inputs and sums are registered: a group that is on the
// pins at one rising edge is on `sum` after the next one. There is no reset and no enable.
//
// Lint: verilator --lint-only -Wall -Irtl/lane rtl/lane/ternary_lane.sv
module ternary_lane #(
  parameter int NSUB = 4,   // sub-blocks per group
  parameter int SUB  = 32,  // weights per sub-block
  parameter int XW   = 8,   // activation width
  localparam int SW  = XW + $clog2(SUB) + 1   // width of one sum
) (
  input  logic                   clk,
  input  logic [NSUB*SUB*XW-1:0] x,    // activation k at x[k*XW +: XW], two's complement
  input  logic [NSUB*SUB*2-1:0]  w,    // weight code k at w[2*k +: 2]
  output logic [NSUB*SW-1:0]     sum   // sub-block b at sum[b*SW +: SW], two's complement
);
  logic [NSUB*SUB*XW-1:0] x_q;
  logic [NSUB*SUB*2-1:0]  w_q;
  logic [NSUB*SW-1:0]     sum_d;

  for (genvar b = 0; b < NSUB; b++) begin : g_sub
    ternary_sum #(
      .N (SUB),
      .XW(XW)
    ) u_sum (
      .x  (x_q[b*SUB*XW +: SUB*XW]),
      .w  (w_q[b*SUB*2 +: SUB*2]),
      .sum(sum_d[b*SW +: SW])
    );
  end

  always_ff @(posedge clk) begin
    x_q <= x;
    w_q <= w;
    sum <= sum_d;
  end
endmodule
