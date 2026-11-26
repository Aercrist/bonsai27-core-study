// mult_s16x4: a[15:0] * b[3:0] -> p[19:0], signed, one product per clock. See mult_s.sv.
//
// Lint: verilator --lint-only -Wall -Irtl/mult rtl/mult/mult_s16x4.sv
module mult_s16x4 (
  input  logic               clk,
  input  logic signed [15:0] a,
  input  logic signed [3:0] b,
  output logic signed [19:0] p
);
  mult_s #(
    .AW(16),
    .BW(4)
  ) u_mult (
    .clk(clk),
    .a  (a),
    .b  (b),
    .p  (p)
  );
endmodule
