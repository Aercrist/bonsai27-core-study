"""Simulate a block as a stream: one input word in and one output word out per clock.

Verilator runs the volume. Icarus is the second simulator and runs routed netlists (flow/power.py).
A block is a `Dut`: its top module, its sources, and its ports in the order they are packed into the
input word and the output word. This file writes a three-port wrapper (clk, din, dout) around it, so
one C++ harness (tb/sim_main.cpp) and one testbench (tb/tb_stream.sv) serve every block. Stimulus
and results are uint8 arrays, one row per clock, least significant byte first.
"""
from __future__ import annotations

import dataclasses
import hashlib
import pathlib
import shutil
import subprocess
import tempfile

import numpy as np

TB = pathlib.Path(__file__).resolve().parent / "tb"


@dataclasses.dataclass(frozen=True)
class Dut:
    top: str
    sources: tuple      # the files that define `top`
    ins: tuple          # ((port, bits), ...) from the least significant bit of din
    outs: tuple         # the same for dout
    stages: int = 2     # register stages between din and dout

    @property
    def in_bits(self) -> int:
        return sum(bits for _, bits in self.ins)

    @property
    def out_bits(self) -> int:
        return sum(bits for _, bits in self.outs)

    @property
    def in_bytes(self) -> int:
        return (self.in_bits + 7) // 8

    @property
    def out_bytes(self) -> int:
        return (self.out_bits + 7) // 8


def have(tool: str) -> bool:
    return shutil.which(tool) is not None


def run(cmd, **kw) -> str:
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(map(str, cmd))}\n{r.stdout[-4000:]}\n{r.stderr[-4000:]}")
    return r.stdout


def tool_version(cmd) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True).stdout.strip().splitlines()[0]
    except (FileNotFoundError, IndexError):
        return "not installed"


def lint(source: pathlib.Path) -> str:
    """Output of `verilator --lint-only -Wall`; empty when the file is clean."""
    r = subprocess.run(["verilator", "--lint-only", "-Wall", f"-I{source.parent}", str(source)], capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()


def wrapper_sv(dut: Dut) -> str:
    conns, lo = [".clk(clk)"], 0
    for port, bits in dut.ins:
        conns.append(f".{port}(din[{lo} +: {bits}])")
        lo += bits
    lo = 0
    for port, bits in dut.outs:
        conns.append(f".{port}(dout[{lo} +: {bits}])")
        lo += bits
    return (f"// Written by flow/simlib.py: {dut.top} behind one input word and one output word.\n"
            f"module stream_top (\n  input  wire clk,\n  input  wire [{dut.in_bits - 1}:0] din,\n"
            f"  output wire [{dut.out_bits - 1}:0] dout\n);\n  {dut.top} dut ({', '.join(conns)});\nendmodule\n")


# ------------------------------------------------------------------------------- Verilator
def build_verilator(dut: Dut, build: pathlib.Path) -> pathlib.Path:
    """Compile the block and the harness; a build is reused while no source changes."""
    wrapper = wrapper_sv(dut)
    srcs = [*map(pathlib.Path, dut.sources), TB / "sim_main.cpp"]
    key = hashlib.sha256(wrapper.encode() + b"".join(s.read_bytes() for s in srcs)).hexdigest()[:16]
    obj = build / "verilator" / f"{dut.top}_{key}"
    exe = obj / "Vstream_top"
    if exe.exists():
        return exe
    obj.mkdir(parents=True, exist_ok=True)
    (obj / "stream_top.sv").write_text(wrapper)
    run(["verilator", "--cc", "--exe", "--build", "-j", "4", "-O3", "--x-assign", "fast", "--x-initial", "fast",
         "--top-module", "stream_top", "--Mdir", obj, "-CFLAGS", f"-O2 -DIN_W={dut.in_bits} -DOUT_W={dut.out_bits}",
         obj / "stream_top.sv", *srcs])
    return exe


def run_verilator(exe: pathlib.Path, dut: Dut, din: np.ndarray) -> np.ndarray:
    """din uint8 [n, in_bytes] -> dout uint8 [n, out_bytes]; row i is the result of input word i."""
    din = np.ascontiguousarray(din, np.uint8)
    assert din.shape[1] == dut.in_bytes
    with tempfile.TemporaryDirectory(dir=exe.parent) as tmp:
        job, out = pathlib.Path(tmp) / "in.bin", pathlib.Path(tmp) / "out.bin"
        din.tofile(job)
        run([exe, job, out, dut.stages - 1])
        res = np.fromfile(out, np.uint8).reshape(-1, dut.out_bytes)
    return res[dut.stages - 1:]


# ------------------------------------------------------------------------------- Icarus
def build_icarus(dut: Dut, vvp: pathlib.Path, sources=None, half_ps: int = 500) -> pathlib.Path:
    """Compile the testbench around `sources` (default: the RTL of the block) into `vvp`."""
    vvp.parent.mkdir(parents=True, exist_ok=True)
    wrapper = vvp.with_suffix(".wrapper.sv")
    wrapper.write_text(wrapper_sv(dut))
    run(["iverilog", "-g2012", "-s", "tb", f"-Ptb.IN_W={dut.in_bits}", f"-Ptb.OUT_W={dut.out_bits}", f"-Ptb.HALF={half_ps}",
         "-o", vvp, TB / "tb_stream.sv", wrapper, *(dut.sources if sources is None else sources)])
    return vvp


def run_icarus(vvp: pathlib.Path, dut: Dut, din: np.ndarray, vcd: pathlib.Path | None = None):
    """As run_verilator. Also returns bool [n]: False where the simulator printed an unknown bit."""
    din = np.ascontiguousarray(din, np.uint8)
    assert din.shape[1] == dut.in_bytes
    digits = np.ascontiguousarray(din[:, ::-1]).tobytes().hex()
    width = 2 * dut.in_bytes
    with tempfile.TemporaryDirectory(dir=vvp.parent) as tmp:
        stim, out = pathlib.Path(tmp) / "stim.hex", pathlib.Path(tmp) / "out.hex"
        stim.write_text("\n".join(digits[i:i + width] for i in range(0, len(digits), width)) + "\n")
        cmd = ["vvp", "-n", vvp, f"+stim={stim}", f"+out={out}", f"+n={len(din)}", f"+extra={dut.stages - 1}"]
        run(cmd + ([f"+vcd={vcd}"] if vcd is not None else []))
        lines = out.read_text().split()[dut.stages - 1:]
    assert len(lines) == len(din)
    known = np.array([ln.isalnum() and not set(ln) & set("xXzZ") for ln in lines])
    res = np.zeros((len(lines), dut.out_bytes), np.uint8)
    for i in np.nonzero(known)[0]:
        res[i] = np.frombuffer(int(lines[i], 16).to_bytes(dut.out_bytes, "little"), np.uint8)
    return res, known
