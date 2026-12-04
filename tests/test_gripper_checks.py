"""Cloth gripper checks that need no cloth (decision 031): C1, C3, C4, C5 (mass), C6, flexures, tilted pinch,
and the committed results of the registered MuJoCo run (C2 press, Tier-1 pick pitches, C5 gravity)."""

from __future__ import annotations

import json
import math

import pytest

from hardware.gripper import checks as C
from hardware.gripper import sim_checks as S
from hardware.gripper.cad import params as P
from tools import arm_model as am

RESULTS = am.REPO_ROOT / "hardware" / "gripper" / "results" / "sim_checks.json"


def test_c1_tip_thickness_and_included_angle_on_the_exported_finger() -> None:
    r = C.c1_tip()
    assert r["pass"]
    assert r["tip_max_mm"] <= 1.5
    assert 10.0 <= r["angle_min_deg"] <= r["angle_max_deg"] <= 15.0


def test_line_hits_measure_a_known_box() -> None:
    import numpy as np

    # a 2 x 4 x 6 mm box as 12 triangles
    v = np.array([[x, y, z] for x in (0, 2) for y in (0, 4) for z in (0, 6)], float)
    f = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4),
         (1, 5, 7), (1, 7, 3)]
    hits = C.line_x_hits(v[np.array(f)], 1.0, 3.0)
    assert hits.tolist() == [0.0, 2.0]


def test_c3_pads_tpu_at_least_2_mm_and_close_to_zero() -> None:
    r = C.c3_pads()
    assert r["pass_geometry"]
    assert r["pad_gap_at_gap0_mm"] == pytest.approx(0.0, abs=0.05)
    assert r["mu_vs_cotton"] is None and "UNVERIFIED" in r["mu_status"]  # stays a bench item until measured


def test_c4_grip_force_in_range_for_the_tier1_bundles() -> None:
    """Up to four layers (the hem fold's side-folded corners) of the training cloth: 5-15 N, far below the cap."""
    r = C.c4_force()
    for row in r["rows"]:
        if row["layers"] <= 4:
            assert row["in_range"], row
            assert row["frac_of_cap"] < 0.2
    assert r["max_bundle_before_stop_mm"] >= 4 * C.CLOTH_LAYER_MM


def test_flexures_stay_below_yield_and_buckling_at_their_stops() -> None:
    for name, row in C.flexure_table().items():
        assert row["strain_at_travel"] < row["yield_strain"], name
        assert row["force_at_travel_N"] < row["buckling_N"] / 2, name


def test_c2_analytic_press_stays_within_the_lower_flexure_travel_down_to_45_deg() -> None:
    for row in C.c2_press_analytic():
        assert row["within_travel"], row


def test_c5_mass_solid_basis_within_20_percent_and_print_basis_reported() -> None:
    r = C.c5_mass(with_print_estimate=False)
    assert r["solid"]["ratio"] <= 1.20
    assert r["new_hardware_g"] > 0


def test_print_volume_model_on_a_cube() -> None:
    """A 20 mm cube at 4 x 0.45 mm walls: shell = 20^3 - 16.4^3 mm^3, the rest at 20 %."""
    import numpy as np

    v = np.array([[x, y, z] for x in (0, 20) for y in (0, 20) for z in (0, 20)], float)
    f = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4),
         (1, 5, 7), (1, 7, 3)]
    r = C.print_volume_equiv_cm3(v[np.array(f)], h=0.2)
    shell = 8.0 - 16.4**3 / 1000
    assert r["solid_cm3"] == pytest.approx(8.0, rel=0.01)
    assert r["equiv_cm3"] == pytest.approx(shell + 0.2 * 16.4**3 / 1000, rel=0.05)


def test_c6_no_overhang_on_functional_faces() -> None:
    r = C.c6_overhangs()
    assert r["pass"], {k: v for k, v in r.items() if isinstance(v, dict) and v["functional_overhang_mm2"] > 0.5}


def test_tilted_pinch_grasp_volume_reaches_a_layer_at_every_from_above_tilt() -> None:
    rows = {r["tilt_deg"]: r for r in S.pinch_by_tilt("new")}
    for th in range(45, 91, 5):
        assert rows[th]["catches_layer"], rows[th]
        assert rows[th]["floor_mm"] <= 0.0 + 1e-6, rows[th]
    # above 50 deg the body also keeps decision 006's 5 mm table margin with the tip on the table
    assert all(rows[th]["body_clear_5mm"] for th in range(50, 91, 5))


def test_tilted_pinch_reproduces_the_stock_jaw_miss() -> None:
    """robot-sim #58: with the stock jaw, at 80 deg the grasp volume's floor is 3.2 mm above the fixed jaw's edge."""
    rows = {r["tilt_deg"]: r for r in S.pinch_by_tilt("stock")}
    assert rows[80]["floor_mm"] == pytest.approx(0.0243 * math.cos(math.radians(80)) * 1000 - math.sin(math.radians(80)), abs=0.05)
    assert rows[80]["floor_mm"] == pytest.approx(3.2, abs=0.05)
    assert not rows[80]["catches_layer"]


@pytest.fixture(scope="module")
def results() -> dict:
    if not RESULTS.exists():
        pytest.skip("hardware/gripper/results/sim_checks.json not written yet (python -m hardware.gripper.sim_checks)")
    return json.loads(RESULTS.read_text())


def test_registered_run_every_tier1_pick_solved_with_the_tip_on_the_table(results: dict) -> None:
    p = results["pitch"]
    assert p["solved"] == p["jobs"]
    lo, hi = p["lowest_gripper_mm"]
    assert -1.0 <= lo <= hi <= 1.0  # the tip on the table, within the IK tolerances


def test_registered_run_every_pick_pose_catches_the_plate(results: dict) -> None:
    p = results["pitch"]
    assert p["plate_caught"] == p["solved"]


def test_registered_run_measured_pitches_are_where_the_body_clears_the_table(results: dict) -> None:
    clear = {r["tilt_deg"]: r for r in results["pinch_by_tilt"]["new"]}
    assert all(clear[int(t)]["body_clear_5mm"] for t, n in results["pitch"]["pitch_hist"].items() if n)


def test_registered_run_c2_press_with_flexures_stalls_no_servo(results: dict) -> None:
    flex = [c for c in results["press"] if c.get("flexures")]
    assert flex and all("hold_frac_stall" in c for c in flex)
    for c in flex:
        assert not c["saturated"], c
        for j in ("wrist_flex", "wrist_yaw_joint", "wrist_roll", "gripper"):
            assert c["hold_frac_stall"][j] < 0.6, (j, c)


def test_registered_run_wrist_gravity_load_below_60_percent_of_stall(results: dict) -> None:
    g = results["gravity"]["cloth_variant"]["gravity_max_frac_stall"]
    for j in ("wrist_flex", "wrist_yaw_joint", "wrist_roll"):
        assert g[j] < 0.6


def test_registered_run_c2_press_reaches_3_mm_below_the_table(results: dict) -> None:
    """C2 asks for the tip 3 mm below the table: every flexure press is driven until the rigid fingertip point
    (where the tip would be without the flexure) sits there, not only commanded there (review of PR #21)."""
    flex = [c for c in results["press"] if c.get("flexures")]
    assert flex
    for c in flex:
        assert "achieved_mm" in c, c
        assert c["achieved_mm"] == pytest.approx(3.0, abs=S.PRESS_TOL_M * 1000 + 1e-9), c
        assert not any(c["flexure_at_stop"]), c
        assert c["gripper_hold_with_preload_frac_stall"] < 0.6, c


def test_registered_run_c2_press_holds_at_stiffer_servo_gains(results: dict) -> None:
    """The C2 result does not rest on the servo-gain prior: at 4x the profile's arm gains the presses reach 3 mm with
    no servo at its cap, and the wrist loads move by less than 0.05 of stall."""
    flex = [c for c in results["press"] if c.get("flexures")]
    assert {c["kp_scale"] for c in flex} == set(S.KP_SCALES)
    assert all(not c["saturated"] for c in flex)
    assert results["press_summary"]["kp_sensitivity_max_wrist_diff_frac_stall"] < 0.05


def test_lower_blades_carry_the_largest_grip_force_below_buckling() -> None:
    """The C4 grip force runs along the lower z-flexure's blades (review of PR #21): at 15 N the upper blade stays
    below its Euler load and the pair below its sway load (which it softens in z), and the stresses below yield."""
    r = C.lower_blades_under_grip(C.C4_RANGE_N[1])
    assert r["max_blade_compression_N"] < r["blade_euler_N"]
    assert r["force_N"] < r["sway_load_N"]
    assert 0.0 < r["z_stiffness_factor"] < 1.0
    assert r["axial_stress_MPa"] + r["offset_edge_stress_MPa"] < r["yield_MPa"]
