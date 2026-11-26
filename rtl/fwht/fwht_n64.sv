// fwht_n64: the folded Walsh-Hadamard unit of fwht.sv at N = 64. 64 inputs of 16 bits, 64 outputs of
// 22 bits, 32 add/subtract pairs, 6 passes and 7 clocks per transform.
//
// Lint: verilator --lint-only -Wall -Irtl/fwht rtl/fwht/fwht_n64.sv
module fwht_n64 (
  input  logic              clk,
  input  logic              start,
  input  logic [1023:0] x,
  output logic [1407:0] y,
  output logic              done
);
  fwht #(
    .N (64),
    .XW(16)
  ) u_fwht (
    .clk  (clk),
    .start(start),
    .x    (x),
    .y    (y),
    .done (done)
  );
endmodule
