// Reloadable ternary lane, variant R1: as ternary_lane (R2), but the weights of the group arrive as
// the 26 packed bytes of a PTQ1_0 block and are unpacked to codes inside, after the input register.
//
// A PTQ1_0 block is 28 bytes for 128 weights: 24 bytes qs, 2 bytes qh, and an FP16 scale that stays
// outside. The group size is fixed by that format: four sub-blocks of 32 weights.
//
//   sum[b] = sum over the 32 weights k of sub-block b of t[k] * x[k],   t in {-1, 0, +1}, x int8
//
// Inputs and sums are registered: a group that is on the pins at one rising edge is on `sum` after the
// next one. There is no reset and no enable.
//
// Lint: verilator --lint-only -Wall -Irtl/lane rtl/lane/ternary_lane_packed.sv
module ternary_lane_packed #(
  parameter int XW   = 8,   // activation width
  localparam int SUB = 32,  // weights per sub-block
  localparam int SW  = XW + $clog2(SUB) + 1   // width of one sum
) (
  input  logic              clk,
  input  logic [128*XW-1:0] x,    // activation k at x[k*XW +: XW], two's complement
  input  logic [26*8-1:0]   q,    // weight bytes qs[0..23] then qh[0..1]: byte i at q[8*i +: 8]
  output logic [4*SW-1:0]   sum   // sub-block b at sum[b*SW +: SW], two's complement
);
  logic [128*XW-1:0] x_q;
  logic [26*8-1:0]   q_q;
  logic [128*2-1:0]  w;
  logic [4*SW-1:0]   sum_d;

  ptq1_0_unpack u_unpack (
    .q(q_q),
    .w(w)
  );

  for (genvar b = 0; b < 4; b++) begin : g_sub
    ternary_sum #(
      .N (SUB),
      .XW(XW)
    ) u_sum (
      .x  (x_q[b*SUB*XW +: SUB*XW]),
      .w  (w[b*SUB*2 +: SUB*2]),
      .sum(sum_d[b*SW +: SW])
    );
  end

  always_ff @(posedge clk) begin
    x_q <= x;
    q_q <= q;
    sum <= sum_d;
  end
endmodule
