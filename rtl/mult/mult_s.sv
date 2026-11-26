// Signed multiplier with registered inputs and a registered output: one product per clock.
//
//   p = a * b,   a of AW bits, b of BW bits, p of AW + BW bits, all two's complement
//
// The product is exact for every input: the largest magnitude is (-2**(AW-1)) * (-2**(BW-1)) =
// +2**(AW+BW-2), which fits in AW + BW bits. Operands that are on the pins at one rising edge give
// their product on `p` after the next one. There is no reset and no enable.
//
// The multiplier is the `*` of the language: the synthesis tool chooses its structure.
//
// Lint: verilator --lint-only -Wall rtl/mult/mult_s.sv
module mult_s #(
  parameter int AW = 16,
  parameter int BW = 16
) (
  input  logic                    clk,
  input  logic signed [AW-1:0]    a,
  input  logic signed [BW-1:0]    b,
  output logic signed [AW+BW-1:0] p
);
  logic signed [AW-1:0] a_q;
  logic signed [BW-1:0] b_q;

  always_ff @(posedge clk) begin
    a_q <= a;
    b_q <= b;
    p   <= a_q * b_q;
  end
endmodule
