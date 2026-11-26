"""The Walsh-Hadamard unit agrees with the Sylvester matrix in a short Icarus run, and the committed results are clean."""
import json
import pathlib
import shutil

import numpy as np
import pytest

from rtl.fwht import designs as D
from rtl.fwht import ref
from rtl.fwht import verify as V

ROOT = pathlib.Path(__file__).resolve().parents[1]
needs_icarus = pytest.mark.skipif(shutil.which("iverilog") is None, reason="iverilog is not installed")


def test_constant_geometry_gives_the_sylvester_matrix_in_natural_order():
    for n in (2, 8, *D.SIZES):
        assert (ref.output_order(n) == np.arange(n)).all(), n
    h = ref.hadamard(8)
    assert h[5].tolist() == [1, -1, 1, -1, -1, 1, -1, 1]        # (-1)**popcount(5 & j)
    x = np.random.default_rng(0).integers(-32768, 32768, (5, 256))
    assert (ref.constant_geometry(x) == ref.transform(x)).all()
    assert (ref.transform(ref.transform(x)) == 256 * x).all()   # H H = N I
    worst = ref.transform(np.full(1024, -32768))
    assert worst[0] == -(1 << 25) and ref.width(1024) == 26


def test_pin_packing_round_trip():
    for n in (64, 256):
        y = np.random.default_rng(n).integers(-(1 << (ref.width(n) - 1)), 1 << (ref.width(n) - 1), (3, n))
        bits = ((y[..., None] >> np.arange(ref.width(n))) & 1).astype(np.uint8).reshape(3, -1)
        word = np.packbits(np.concatenate([bits, [[1], [0], [1]]], axis=1), axis=1, bitorder="little")
        assert word.shape[1] == D.dut(n).out_bytes
        done, back = D.outputs(n, word)
        assert done.tolist() == [True, False, True] and (back == y).all()


@needs_icarus
def test_units_match_the_reference_in_icarus(tmp_path):
    """N = 64 and N = 256: directed inputs, random transforms back to back, idle clocks and cut-off transforms."""
    rng = np.random.default_rng(1)
    for n, t in ((64, 40), (256, 12)):
        for what, x, lengths, noisy in V.sections(n, rng, t, t):
            if "impulse" in what:
                x = x[:: n // 8]
            bad = V.simulate(n, x, lengths, np.random.default_rng(2) if noisy else None, "icarus", tmp_path)
            assert not bad.any(), (n, what)


def test_committed_verification_has_no_mismatch():
    v = json.loads((ROOT / "results" / "fwht_verify.json").read_text())
    assert v["pass"] and v["lint_verilator_wall"]["clean"]
    assert v["output_order"]["is"].startswith("natural") and all(v["output_order"]["natural_at"].values())
    assert set(v["variants"]) == {D.name(n) for n in D.SIZES}
    for n, least in ((64, 20_000), (256, 20_000), (1024, 2_000)):
        var = v["variants"][D.name(n)]
        assert var["random_vectors"] >= least and var["verilator_mismatches"] == 0 and var["icarus_mismatches"] == 0, n
        assert var["output_range_reached"][0] == var["output_range_of_the_port"][0] == -n * 32768, n
