// mac_s16x16: acc[39:0] <= (clear ? 0 : acc) + a[15:0] * b[15:0], signed, one term per clock.
// A row of up to 511 terms cannot wrap. See mac_s.sv.
//
// Lint: verilator --lint-only -Wall -Irtl/mult rtl/mult/mac_s16x16.sv
module mac_s16x16 (
  input  logic               clk,
  input  logic               clear,
  input  logic signed [15:0] a,
  input  logic signed [15:0] b,
  output logic signed [39:0] acc
);
  mac_s #(
    .AW(16),
    .BW(16),
    .CW(40)
  ) u_mac (
    .clk  (clk),
    .clear(clear),
    .a    (a),
    .b    (b),
    .acc  (acc)
  );
endmodule
