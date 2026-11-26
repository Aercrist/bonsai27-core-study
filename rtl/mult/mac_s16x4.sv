// mac_s16x4: acc[27:0] <= (clear ? 0 : acc) + a[15:0] * b[3:0], signed, one term per clock.
// A row of up to 511 terms cannot wrap. See mac_s.sv.
//
// Lint: verilator --lint-only -Wall -Irtl/mult rtl/mult/mac_s16x4.sv
module mac_s16x4 (
  input  logic               clk,
  input  logic               clear,
  input  logic signed [15:0] a,
  input  logic signed [3:0] b,
  output logic signed [27:0] acc
);
  mac_s #(
    .AW(16),
    .BW(4),
    .CW(28)
  ) u_mac (
    .clk  (clk),
    .clear(clear),
    .a    (a),
    .b    (b),
    .acc  (acc)
  );
endmodule
