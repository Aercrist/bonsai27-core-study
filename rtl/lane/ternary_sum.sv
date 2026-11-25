// Sum of N activations, each multiplied by a ternary weight:  sum = t[0]*x[0] + ... + t[N-1]*x[N-1].
//
// Weight code, as in PQ2_0: 2'b00 is -1, 2'b01 is 0, 2'b10 is +1. 2'b11 is not a ternary code and
// counts as 0. Activations and the sum are two's complement. The sum is exact for every input, so it
// is one bit wider than XW + log2(N): N weights of -1 on N activations of -2**(XW-1) give
// +N * 2**(XW-1).
//
// A term is x, 0 or -x = ~x + 1. The adders see unsigned numbers only: a term is held with its sign
// bit inverted (the term plus 2**(XW-1)), the "+1" of a negated term is a bit of its own, and the N
// offsets come off as one constant. The sum is written as a loop. Yosys builds it as one carry-save
// tree of full adders with a single carry-propagate adder at the end.
//
// Lint: verilator --lint-only -Wall rtl/lane/ternary_sum.sv
module ternary_sum #(
  parameter int N  = 32,  // terms
  parameter int XW = 8,   // activation width
  localparam int SW = XW + $clog2(N) + 1   // width of the sum
) (
  input  logic [N*XW-1:0] x,   // activation k at x[k*XW +: XW]
  input  logic [N*2-1:0]  w,   // weight code k at w[2*k +: 2]
  output logic [SW-1:0]   sum
);
  localparam logic [XW-1:0] SIGN = {1'b1, {(XW - 1) {1'b0}}};

  logic [N*XW-1:0] term;   // t*x + 2**(XW-1), less the "+1" of a negated term
  logic [N-1:0]    plus1;

  for (genvar k = 0; k < N; k++) begin : g_term
    logic zero, neg;
    assign zero             = w[2*k];
    assign neg              = ~w[2*k+1];
    assign term[k*XW +: XW] = (zero ? '0 : x[k*XW +: XW] ^ {XW{neg}}) ^ SIGN;
    assign plus1[k]         = neg & ~zero;
  end

  always_comb begin
    sum = SW'((1 << SW) - (N << (XW - 1)));   // minus the N offsets, modulo 2**SW
    for (int k = 0; k < N; k++) sum = sum + SW'(term[k*XW +: XW]) + SW'(plus1[k]);
  end
endmodule
