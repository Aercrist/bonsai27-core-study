// fwht_n1024: the folded Walsh-Hadamard unit of fwht.sv at N = 1024. 1024 inputs of 16 bits, 1024 outputs of
// 26 bits, 512 add/subtract pairs, 10 passes and 11 clocks per transform.
//
// Lint: verilator --lint-only -Wall -Irtl/fwht rtl/fwht/fwht_n1024.sv
module fwht_n1024 (
  input  logic              clk,
  input  logic              start,
  input  logic [16383:0] x,
  output logic [26623:0] y,
  output logic              done
);
  fwht #(
    .N (1024),
    .XW(16)
  ) u_fwht (
    .clk  (clk),
    .start(start),
    .x    (x),
    .y    (y),
    .done (done)
  );
endmodule
