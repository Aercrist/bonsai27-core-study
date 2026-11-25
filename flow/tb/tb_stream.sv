// File-driven testbench (Icarus) for a block behind the three-port wrapper (clk, din, dout) that
// flow/simlib.py writes. The same file drives RTL and a routed netlist with cell models.
//
//   iverilog -g2012 -s tb -Ptb.IN_W=<bits> -Ptb.OUT_W=<bits> -Ptb.HALF=<ps> tb_stream.sv wrapper.sv ...
//   vvp tb.vvp +stim=<file> +out=<file> +n=<words> +extra=<clocks> [+vcd=<file>]
//
// +stim holds one hex word per line. A word is applied on a falling edge and dout is written, in hex,
// on the next falling edge: line j of +out is dout after the rising edge that took word j. After the
// n words the block gets +extra clocks with din at zero. +vcd dumps every net below the block.
`timescale 1ps / 1ps
module tb;
  parameter integer IN_W = 8;
  parameter integer OUT_W = 8;
  parameter integer HALF = 500;  // half a clock period, ps

  reg               clk = 1'b0;
  reg  [  IN_W-1:0] din = '0;
  wire [ OUT_W-1:0] dout;
  reg  [8*1024-1:0] stim_file, out_file, vcd_file;
  integer n, extra, fi, fo, i, got;

  stream_top dut (
    .clk (clk),
    .din (din),
    .dout(dout)
  );

  always #(HALF) clk = ~clk;

  initial begin
    if (!$value$plusargs("stim=%s", stim_file)) $fatal(1, "no +stim");
    if (!$value$plusargs("out=%s", out_file)) $fatal(1, "no +out");
    if (!$value$plusargs("n=%d", n)) $fatal(1, "no +n");
    if (!$value$plusargs("extra=%d", extra)) extra = 0;
    fi = $fopen(stim_file, "r");
    fo = $fopen(out_file, "w");
    if (fi == 0 || fo == 0) $fatal(1, "cannot open +stim or +out");
    if ($value$plusargs("vcd=%s", vcd_file)) begin
      $dumpfile(vcd_file);
      $dumpvars(0, tb.dut.dut);
    end
    @(negedge clk);
    for (i = 0; i < n + extra; i = i + 1) begin
      if (i < n) begin
        got = $fscanf(fi, "%h", din);
        if (got != 1) $fatal(1, "+stim ends at word %0d", i);
      end else begin
        din = '0;
      end
      @(negedge clk);
      $fdisplay(fo, "%h", dout);
    end
    $fclose(fo);
    $finish;
  end
endmodule
