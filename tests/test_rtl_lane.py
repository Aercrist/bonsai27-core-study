"""The ternary lane agrees with its reference in a short Icarus run, and the committed results are clean."""
import json
import pathlib
import shutil
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rtl" / "lane"))

import designs as D     # noqa: E402
import ref              # noqa: E402
import simlib as S      # noqa: E402
import verify as V      # noqa: E402

needs_icarus = pytest.mark.skipif(shutil.which("iverilog") is None, reason="iverilog is not installed")


def test_pack_and_unpack_are_inverse_and_follow_the_element_order():
    rng = np.random.default_rng(0)
    t = rng.integers(-1, 2, (500, ref.GROUP)).astype(np.int8)
    assert (ref.unpack(ref.pack(t)) == t).all()
    assert (ref.BYTE_OF[[0, 15, 16, 79, 80, 87, 119, 120, 121, 127]] == [0, 15, 0, 15, 16, 23, 23, 24, 25, 25]).all()
    assert (ref.DIGIT_OF[[0, 15, 16, 79, 80, 87, 119, 120, 121, 127]] == [0, 0, 1, 4, 0, 0, 4, 0, 0, 3]).all()


def test_the_committed_fixed_lanes_hold_what_the_manifest_says():
    for name, lane in D.FIXED.items():
        t = ref.unpack(D.fixed_block(name))
        assert [int((t == v).sum()) for v in (1, -1, 0)] == [lane["plus"], lane["minus"], lane["zero"]], name
        assert np.nonzero(t)[0].tolist() == lane["kept_activations"], name
        assert (ROOT / "rtl" / "lane" / "generated" / f"{lane['module']}.sv").exists(), name


@needs_icarus
def test_lanes_match_the_reference_in_icarus(tmp_path):
    """R2 and R1 on the eight committed real groups and on the three constant groups; two fixed lanes on their own."""
    rng = np.random.default_rng(1)
    real = np.stack([D.fixed_block(n) for n in D.FIXED])
    const = np.zeros((3, ref.BLOCK), np.uint8)
    const[:, :ref.PACKED] = ref.pack(np.repeat(np.array([[-1], [0], [1]], np.int8), ref.GROUP, axis=1))
    xs = np.concatenate([V.edge_activations(), V.synthetic_activations(rng, 19)[0]])
    blocks = np.repeat(np.concatenate([real, const]), len(xs), axis=0)
    x = np.tile(xs, (len(real) + len(const), 1))
    exp = ref.lane_sums(ref.unpack(blocks), x)
    assert (exp.min(), exp.max()) == (ref.SUM_MIN, ref.SUM_MAX)
    for name in ("R2", "R1"):
        dut = D.dut(name)
        got, known = S.run_icarus(S.build_icarus(dut, tmp_path / f"{name}.vvp"), dut, D.words(name, x, blocks))
        assert known.all() and (D.sums(got) == exp).all(), name
    for name in ("F0", "F2"):
        dut = D.dut(name)
        own = ref.lane_sums(np.broadcast_to(ref.unpack(D.fixed_block(name)), xs.shape), xs)
        got, known = S.run_icarus(S.build_icarus(dut, tmp_path / f"{name}.vvp"), dut, D.words(name, xs))
        assert known.all() and (D.sums(got) == own).all(), name


def test_committed_verification_has_no_mismatch():
    v = json.loads((ROOT / "results" / "lane_verify.json").read_text())
    assert v["pass"] and v["lint_verilator_wall"]["clean"]
    assert v["stimulus"]["real_groups"] >= 20000 and v["stimulus"]["tensors_sampled"] >= 20
    assert set(v["variants"]) == set(D.NAMES)
    for name, var in v["variants"].items():
        assert var["vectors"] > 0 and var["verilator_mismatches"] == 0 and var["icarus_mismatches"] == 0, name
    c = v["ref_py_against_c_kernel"]
    assert not c["ran"] or c["weight_mismatches"] == c["activation_mismatches"] == c["sum_mismatches"] == 0


def test_committed_layout_is_closed_and_bit_exact():
    lane = json.loads((ROOT / "results" / "lane.json").read_text())
    assert set(lane["designs"]) == set(D.NAMES)
    for name, d in lane["designs"].items():
        assert d["timing_closed"] and d["setup_slack_ps"] >= 0 and d["route_drc_violations"] == 0, name
        assert d["gate_level"]["vectors"] > 0 and d["gate_level"]["mismatches"] == 0, name
        assert abs(d["sequential_area_um2"] + d["combinational_area_um2"] - d["cell_area_um2"]) < 1e-6, name
        e = d["energy_vcd"]
        assert abs(e["per_group_pj"] - d["power_vcd_w"]["total"] * d["clock_period_ps"]) < 1e-9, name
        assert abs(e["per_weight_fj"] * ref.GROUP - e["per_group_pj"] * 1e3) < 1e-6, name
        assert d["gate_level_real"]["vectors"] > 0 and d["gate_level_real"]["mismatches"] == 0, name
        r = d["energy_vcd_real"]
        assert abs(r["per_group_pj"] - d["power_vcd_real_w"]["total"] * d["clock_period_ps"]) < 1e-9, name
