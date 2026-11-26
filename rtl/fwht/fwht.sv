// Integer fast Walsh-Hadamard transform of N values, folded: one pass of N/2 add/subtract pairs per
// clock, log2(N) passes per transform.
//
//   y = H_N * x,   H_1 = [1],   H_2n = [[H_n, H_n], [H_n, -H_n]]   (Sylvester's construction)
//
// Not normalized: nothing is divided by sqrt(N) or by N. Inputs are XW-bit two's complement and the
// N registers are W = XW + log2(N) bits wide, so no input can overflow: N inputs of -2**(XW-1) give
// y[0] = -N * 2**(XW-1) = -2**(W-1), the most negative value of W bits.
//
// Every pass uses the same wiring (constant geometry):
//
//   r[i]       <= r[2i] + r[2i+1]
//   r[i + N/2] <= r[2i] - r[2i+1]          for i = 0 .. N/2 - 1
//
// Output order: natural (Hadamard) order, no permutation. A pass takes the lowest bit of the index
// out of the data and puts the bit of its sum/difference choice in at the top, the other bits move
// down one place. After log2(N) passes bit t of the output index stands where bit t of the input
// index stood, so y[k] = sum over j of (-1)**popcount(k & j) * x[j]: row k of the Sylvester matrix.
// rtl/fwht/ref.py checks this against the explicit matrix.
//
// Protocol. `start` = 1 with the N inputs on `x` at a rising edge loads them. The next log2(N)
// edges are the passes; after the last one `done` = 1 and `y` holds the transform. Both stay until
// the next `start`, which may come at the edge right after the last pass: transforms back to back
// take log2(N) + 1 clocks each. A `start` during the passes drops the transform in progress and
// loads the new inputs. Between the load and `done`, `y` holds intermediate values.
// There is no reset: `done` and `y` are unknown until the first `start`.
//
// Lint: verilator --lint-only -Wall rtl/fwht/fwht.sv
module fwht #(
  parameter int N  = 64,   // values per transform, a power of two
  parameter int XW = 16,   // input width
  localparam int LG = $clog2(N),
  localparam int W  = XW + LG,          // register and output width
  localparam int CW = $clog2(LG + 1)    // width of the pass counter
) (
  input  logic            clk,
  input  logic            start,
  input  logic [N*XW-1:0] x,     // input j at x[j*XW +: XW], two's complement
  output logic [N*W-1:0]  y,     // output k at y[k*W +: W], two's complement: the working registers
  output logic            done
);
  logic [CW-1:0]  left;   // passes still to do
  logic           run;
  logic [N*W-1:0] y_d;    // what the registers take at the next edge of a load or a pass

  assign run = (left != '0);

  // The next value of all registers is formed as one vector and stored with one assignment: a
  // simulator then sees one change of `y` per clock, not N.
  always_comb begin
    for (int i = 0; i < N / 2; i++) begin
      if (start) begin
        y_d[i*W +: W]       = {{LG{x[i*XW+XW-1]}}, x[i*XW +: XW]};
        y_d[(i+N/2)*W +: W] = {{LG{x[(i+N/2)*XW+XW-1]}}, x[(i+N/2)*XW +: XW]};
      end else begin
        y_d[i*W +: W]       = y[2*i*W +: W] + y[(2*i+1)*W +: W];
        y_d[(i+N/2)*W +: W] = y[2*i*W +: W] - y[(2*i+1)*W +: W];
      end
    end
  end

  always_ff @(posedge clk) begin
    if (start || run) y <= y_d;
    if (start) begin
      left <= CW'(LG);
      done <= 1'b0;
    end else if (run) begin
      left <= left - CW'(1);
      done <= (left == CW'(1));
    end
  end
endmodule
