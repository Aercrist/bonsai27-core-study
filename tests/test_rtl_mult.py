"""The multipliers and accumulators agree with their reference in a short Icarus run, and the committed results are clean."""
import json
import pathlib
import shutil

import numpy as np
import pytest

from rtl.mult import designs as D
from rtl.mult import ref
from rtl.mult import verify as V
import simlib as S      # flow/ is on the path once rtl.mult.designs is imported

ROOT = pathlib.Path(__file__).resolve().parents[1]
needs_icarus = pytest.mark.skipif(shutil.which("iverilog") is None, reason="iverilog is not installed")


def test_reference_bounds_and_helpers():
    ref.main()
    a, b = np.array([3, -4, 5, 7]), np.array([2, 2, -2, 1])
    assert ref.product(a, b).tolist() == [6, -8, -10, 7]
    assert ref.mac(a, b, [1, 0, 1, 0]).tolist() == [6, -2, -10, -3]
    with pytest.raises(AssertionError):
        ref.mac(np.ones(600), np.ones(600), [1] + [0] * 599)       # a row longer than 511 terms could wrap
    assert V.corners(4) == [-8, -7, -1, 0, 1, 7, 5, -6]
    q = ref.quantize_full_scale(np.random.default_rng(0).standard_normal(64), 4)
    assert np.abs(q).reshape(2, 32).max(axis=1).tolist() == [7, 7]


@needs_icarus
def test_designs_match_the_reference_in_icarus(tmp_path):
    """Corner pairs and a few hundred random vectors per design; accumulator rows of 1 to 256 terms."""
    rng = np.random.default_rng(1)
    for name in D.NAMES:
        ca, cb = V.corner_pairs(name)
        a, b = V.uniform(rng, name, 600)
        if D.is_mac(name):
            lengths = [1, 2, 255, 256, 86]
            a, b = np.concatenate([np.repeat(ca[:1], 256), a]), np.concatenate([np.repeat(cb[:1], 256), b])
            clear = np.concatenate([V.row_starts([256]), V.row_starts(lengths)])
        else:
            a, b, clear = np.concatenate([ca, a]), np.concatenate([cb, b]), None
        dut = D.dut(name)
        got, known = S.run_icarus(S.build_icarus(dut, tmp_path / f"{name}.vvp"), dut, D.words(name, a, b, clear))
        assert known.all() and (D.value(name, got) == V.expected(name, a, b, clear)).all(), name


def test_committed_verification_has_no_mismatch():
    v = json.loads((ROOT / "results" / "mult_verify.json").read_text())
    assert v["pass"] and v["lint_verilator_wall"]["clean"]
    assert set(v["variants"]) == set(D.NAMES)
    for name, var in v["variants"].items():
        assert var["random_vectors"] >= 200_000 and var["verilator_mismatches"] == 0 and var["icarus_mismatches"] == 0, name
        lo, hi = var["result_range_of_the_port"]
        assert lo <= var["result_range_reached"][0] and var["result_range_reached"][1] <= hi, name
        assert var.get("longest_row_terms", 1) <= 256 <= ref.MAX_ROW, name


def test_committed_layout_is_closed_and_bit_exact():
    m = json.loads((ROOT / "results" / "mult.json").read_text())
    assert "post-route, open predictive kit; no silicon" in m["evidence"]
    assert "SYNTHETIC" in m["stimulus"]["uniform"] and "SYNTHETIC" in m["stimulus"]["gaussian"]
    assert set(m["designs"]) == set(D.NAMES)
    assert set(m["designs"]["mult_s16x16"]["stimuli"]) == {"uniform", "scale"}
    assert set(m["designs"]["mult_s16x4"]["stimuli"]) == {"uniform"}
    for name, d in m["designs"].items():
        if D.is_mac(name):
            assert set(d["stimuli"]) == {"uniform", "gaussian"}, name
        assert d["timing_closed"] and d["setup_slack_ps"] >= 0 and d["hold_slack_ps"] >= 0 and d["route_drc_violations"] == 0, name
        assert d["clock_period_ps"] == min(r["clock_period_ps"] for r in d["search"] if r.get("closed")), name
        assert d["gate_level"]["vectors"] > 0 and d["gate_level"]["mismatches"] == 0, name
        assert abs(d["sequential_area_um2"] + d["combinational_area_um2"] - d["cell_area_um2"]) < 1e-6, name
        assert sum(d["cells_by_kind"].values()) == sum(d["cells_by_type"].values()), name
        assert d["cells_by_kind"]["full_adder"] > 0 and d["cells_by_kind"]["flip_flop"] == d["sequential_cells"], name
        for kind, s in d["stimuli"].items():
            assert s["gate_level"]["vectors"] == 2048 and s["gate_level"]["mismatches"] == 0, (name, kind)
            assert abs(s["energy_vcd"]["per_operation_fj"] - s["power_vcd_w"]["total"] * d["clock_period_ps"] * 1e3) < 1e-6, (name, kind)
