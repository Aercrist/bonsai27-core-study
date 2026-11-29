// Verilator harness for a block behind the three-port wrapper (clk, din, dout) that flow/simlib.py
// writes. Built once per block with -DIN_W=<bits of din> -DOUT_W=<bits of dout>.
//
//   sim <in.bin> <out.bin> <extra clocks>
//
// in.bin holds one little-endian word of ceil(IN_W / 8) bytes per clock. The word is applied before
// the rising edge and dout is recorded after it, so out.bin holds one word of ceil(OUT_W / 8) bytes
// per clock, for the clocks of in.bin and then for <extra clocks> more with din at zero. The
// comparison with the reference is done in Python; this file only drives pins and records outputs.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "verilated.h"
#include "Vstream_top.h"

static const size_t IN_BYTES = (IN_W + 7) / 8, OUT_BYTES = (OUT_W + 7) / 8;

// A port is an integer up to 64 bits or an array of 32-bit words. The bits of the last input byte
// above IN_W are masked off, so a port is never driven with bits it does not have.
template <typename T> static void put(T& port, const uint8_t* p) {
  uint64_t v = 0;
  for (size_t i = 0; i < IN_BYTES; ++i) v |= (uint64_t)p[i] << (8 * i);
  v &= (IN_W < 64) ? ((1ULL << (IN_W % 64)) - 1) : ~0ULL;
  port = (T)v;
}
template <std::size_t N> static void put(VlWide<N>& port, const uint8_t* p) {
  for (size_t i = 0; i < N; ++i) port[i] = 0;
  for (size_t i = 0; i < IN_BYTES; ++i) port[i / 4] |= (uint32_t)p[i] << (8 * (i % 4));
  port[(IN_W - 1) / 32] &= (IN_W % 32) ? ((1U << (IN_W % 32)) - 1) : ~0U;
}
template <typename T> static void get(const T& port, uint8_t* p) {
  for (size_t i = 0; i < OUT_BYTES; ++i) p[i] = (uint8_t)((uint64_t)port >> (8 * i));
}
template <std::size_t N> static void get(const VlWide<N>& port, uint8_t* p) {
  for (size_t i = 0; i < OUT_BYTES; ++i) p[i] = (uint8_t)(port[i / 4] >> (8 * (i % 4)));
}

int main(int argc, char** argv) {
  if (argc != 4) { std::fprintf(stderr, "usage: %s in.bin out.bin extra_clocks\n", argv[0]); return 2; }
  FILE* fi = std::fopen(argv[1], "rb");
  FILE* fo = std::fopen(argv[2], "wb");
  if (!fi || !fo) { std::perror("open"); return 2; }
  long extra = std::atol(argv[3]);

  VerilatedContext ctx;
  Vstream_top dut{&ctx};
  std::vector<uint8_t> in(IN_BYTES), out(OUT_BYTES);
  const std::vector<uint8_t> zero(IN_BYTES, 0);
  unsigned long long clocks = 0;
  dut.clk = 0;
  for (;;) {
    bool have = std::fread(in.data(), 1, IN_BYTES, fi) == IN_BYTES;
    if (!have && extra-- <= 0) break;
    put(dut.din, have ? in.data() : zero.data());
    dut.eval();
    dut.clk = 1; dut.eval();
    get(dut.dout, out.data());
    std::fwrite(out.data(), 1, OUT_BYTES, fo);
    dut.clk = 0; dut.eval();
    ++clocks;
  }
  dut.final();
  std::fclose(fi);
  if (std::fclose(fo) != 0) { std::perror("out"); return 2; }
  std::printf("clocks=%llu\n", clocks);
  return 0;
}
