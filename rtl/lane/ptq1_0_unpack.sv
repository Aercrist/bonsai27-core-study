// PTQ1_0 weight unpack: the 26 packed bytes of a group of 128 ternary weights -> 128 two-bit codes.
//
// As dequantize_row_ptq1_0 (ggml/src/ggml-quants.c, PrismML llama.cpp). Bytes 0-23 (qs) hold five
// base-3 digits each, bytes 24-25 (qh) hold four. Digit n of byte b is ((b * 3**n mod 256) * 3) >> 8
// and the weight is digit - 1, so a digit is the weight code of ternary_lane: 0 = -1, 1 = 0, 2 = +1.
//
//   element 16*n + m       is digit n of byte m,        m < 16
//   element 80 + 8*n + m   is digit n of byte 16 + m,   m < 8
//   element 120 + 2*n + h  is digit n of byte 24 + h,   n < 4
//
// Lint: verilator --lint-only -Wall rtl/lane/ptq1_0_unpack.sv
module ptq1_0_unpack (
  input  logic [26*8-1:0]  q,   // byte i at q[8*i +: 8]
  output logic [128*2-1:0] w    // code of element k at w[2*k +: 2]
);
  // The five digits of one byte, digit n in bits [2*n +: 2]. Three times the byte is the byte plus
  // twice the byte: the two bits that leave the top are one digit, and the low eight bits go on to
  // the next digit. The adders are written bit by bit to keep them ripple-carry: the low bits of a
  // step are ready first, so a chain of five ripples suits. Written with "+", the flow builds five
  // lookahead adders, and the unpack came out of synthesis larger and slower.
  function automatic logic [9:0] digits(input logic [7:0] b);
    logic [7:0] r;   // b * 3**n mod 256
    logic [7:0] s;   // low byte of r + 2r
    logic       c;   // carry of r + 2r
    r = b;
    for (int n = 0; n < 5; n++) begin
      c = 1'b0;
      for (int j = 0; j < 8; j++) begin
        if (j == 0) begin
          s[j] = r[j];
        end else begin
          s[j] = r[j] ^ r[j-1] ^ c;
          c    = (r[j] & r[j-1]) | (c & (r[j] ^ r[j-1]));
        end
      end
      digits[2*n +: 2] = {r[7] & c, r[7] ^ c};   // the bit that 2r shifts out, plus the carry
      r = s;
    end
  endfunction

  for (genvar m = 0; m < 16; m++) begin : g_qs16
    logic [9:0] d;
    assign d = digits(q[8*m +: 8]);
    for (genvar n = 0; n < 5; n++) begin : g_digit
      assign w[2*(16*n + m) +: 2] = d[2*n +: 2];
    end
  end

  for (genvar m = 0; m < 8; m++) begin : g_qs8
    logic [9:0] d;
    assign d = digits(q[8*(16 + m) +: 8]);
    for (genvar n = 0; n < 5; n++) begin : g_digit
      assign w[2*(80 + 8*n + m) +: 2] = d[2*n +: 2];
    end
  end

  for (genvar h = 0; h < 2; h++) begin : g_qh
    logic [7:0] d;   // four digits; these bytes hold no fifth
    assign d = 8'(digits(q[8*(24 + h) +: 8]));
    for (genvar n = 0; n < 4; n++) begin : g_digit
      assign w[2*(120 + 2*n + h) +: 2] = d[2*n +: 2];
    end
  end
endmodule
