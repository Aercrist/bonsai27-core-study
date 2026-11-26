// Signed multiply-accumulate with registered operands: one term per clock.
//
//   acc <= (clear ? 0 : acc) + a * b,   a of AW bits, b of BW bits, acc of CW bits, two's complement
//
// `clear` travels with its term: a term with clear = 1 starts a new row, and `acc` then holds that
// term alone. A term that is on the pins at one rising edge is in `acc` after the next one. There is
// no reset and no enable; the first term after power-up must come with clear = 1.
//
// The accumulator wraps modulo 2**CW and has no overflow flag. The largest product is
// +2**(AW+BW-2), so a row of up to 2**(CW-AW-BW+1) - 1 terms cannot wrap: 511 terms for the two
// widths built here (16x16 into 40 bits, 16x4 into 28 bits).
//
// The multiplier and the adder are the `*` and `+` of the language: the synthesis tool chooses
// their structure.
//
// Lint: verilator --lint-only -Wall rtl/mult/mac_s.sv
module mac_s #(
  parameter int AW = 16,
  parameter int BW = 16,
  parameter int CW = 40
) (
  input  logic                 clk,
  input  logic                 clear,
  input  logic signed [AW-1:0] a,
  input  logic signed [BW-1:0] b,
  output logic signed [CW-1:0] acc
);
  logic signed [AW-1:0]    a_q;
  logic signed [BW-1:0]    b_q;
  logic                    clear_q;
  logic signed [AW+BW-1:0] prod;

  assign prod = a_q * b_q;

  always_ff @(posedge clk) begin
    a_q     <= a;
    b_q     <= b;
    clear_q <= clear;
    acc     <= (clear_q ? '0 : acc) + CW'(prod);
  end
endmodule
