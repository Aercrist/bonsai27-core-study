// mult_s16x16: a[15:0] * b[15:0] -> p[31:0], signed, one product per clock. See mult_s.sv.
//
// Lint: verilator --lint-only -Wall -Irtl/mult rtl/mult/mult_s16x16.sv
module mult_s16x16 (
  input  logic               clk,
  input  logic signed [15:0] a,
  input  logic signed [15:0] b,
  output logic signed [31:0] p
);
  mult_s #(
    .AW(16),
    .BW(16)
  ) u_mult (
    .clk(clk),
    .a  (a),
    .b  (b),
    .p  (p)
  );
endmodule
