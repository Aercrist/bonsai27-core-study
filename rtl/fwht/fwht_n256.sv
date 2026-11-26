// fwht_n256: the folded Walsh-Hadamard unit of fwht.sv at N = 256. 256 inputs of 16 bits, 256 outputs of
// 24 bits, 128 add/subtract pairs, 8 passes and 9 clocks per transform.
//
// Lint: verilator --lint-only -Wall -Irtl/fwht rtl/fwht/fwht_n256.sv
module fwht_n256 (
  input  logic              clk,
  input  logic              start,
  input  logic [4095:0] x,
  output logic [6143:0] y,
  output logic              done
);
  fwht #(
    .N (256),
    .XW(16)
  ) u_fwht (
    .clk  (clk),
    .start(start),
    .x    (x),
    .y    (y),
    .done (done)
  );
endmodule
