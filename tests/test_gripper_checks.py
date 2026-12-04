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


def test_flexures_stay_below_yield_at_their_stops() -> None:
    for name, row in C.flexure_table().items():
        assert row["strain_at_travel"] < row["yield_strain"], name


def test_blade_pair_sway_load_matches_the_hand_numbers() -> None:
    """2 pi^2 E I / L^2 with I = b t^3 / 12 (review of PR #21, round 2): the upper z-flexure as first drawn (two
    6 x 0.8 mm blades, 23 mm long) buckles sideways at 14.33 N; the lower one (8 x 1.0 mm, 26 mm) at 29.2 N."""
    assert P.blade_pair_sway(0.8, 23.0, 6.0) == pytest.approx(14.33, abs=0.01)
    assert P.blade_pair_sway(1.0, 26.0, 8.0) == pytest.approx(29.2, abs=0.05)
    assert P.blade_pair_sway(1.0, 23.0, 6.0) == pytest.approx(28.0, abs=0.05)


@pytest.mark.parametrize("stage", ["lower_z", "upper_z"])
def test_z_flexures_carry_the_grip_force_within_the_sway_bar(stage: str) -> None:
    """The grip force runs along BOTH z-flexures' blades (review of PR #21, rounds 1 and 2): the lower finger's to its
    tower, the upper fingertip block's to the post. At the 15 N top of C4, and at every C4 row in range, the pair's
    axial load stays within SWAY_FRAC_MAX of its sway load; the more compressed blade stays below its Euler load and
    the stresses below yield."""
    r = C.z_blades_under_grip(stage, C.C4_RANGE_N[1])
    assert r["frac_sway"] <= C.SWAY_FRAC_MAX, r
    assert r["within_bar"] and 0.0 < r["stiffness_factor"] < 1.0, r
    assert r["max_blade_compression_N"] < r["blade_euler_N"], r
    assert r["axial_stress_MPa"] + r["offset_edge_stress_MPa"] < r["yield_MPa"], r
    for row in C.c4_force()["rows"]:
        if row["in_range"]:
            assert C.z_blades_under_grip(stage, row["pad_force_N"])["within_bar"], (stage, row)
    # the grip flexure's own stop bounds what the spring alone can push through the blades
    stop_force = P.k("upper_x") * P.BLADE["upper_x"]["travel"]
    assert C.z_blades_under_grip(stage, stop_force)["within_bar"], stop_force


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


def _reached_3mm(c: dict) -> bool:
    """Within PRESS_TOL_M of 3 mm, or, where table friction makes the depth jump across that band (the tip sticks, then
    slips), the deeper side of the jump: at least 3 mm, a harsher press than the bar (review of PR #21, round 2)."""
    tol = S.PRESS_TOL_M * 1000 + 1e-9
    if c["reached"]:
        return c["achieved_mm"] == pytest.approx(3.0, abs=tol)
    jump = c.get("depth_jump_mm")
    return bool(jump) and jump[0] < 3.0 - tol and c["achieved_mm"] == jump[1] >= 3.0 + tol


def test_registered_run_c2_press_reaches_3_mm_below_the_table(results: dict) -> None:
    """C2 asks for the tip 3 mm below the table: every flexure press is driven until the rigid fingertip point
    (where the tip would be without the flexure) sits there, not only commanded there (review of PR #21). Round 2:
    on both arms; where a friction jump skips the +-0.05 mm band, the press kept is the deeper side (>= 3 mm)."""
    flex = [c for c in results["press"] if c.get("flexures")]
    assert flex and {c["arm"] for c in flex} == {"left", "right"}
    for c in flex:
        assert "achieved_mm" in c, c
        assert _reached_3mm(c), c
        assert not any(c["flexure_at_stop"]), c
        assert c["gripper_hold_with_preload_frac_stall"] < 0.6, c


def test_registered_run_c2_press_holds_at_stiffer_servo_gains(results: dict) -> None:
    """At 4x the profile's arm gains the presses reach 3 mm with no servo at its cap. Round 2 (review of PR #21): the
    wrist loads move with the gains only where the table's friction holds the tip (a stuck tip carries a load the servo
    must hold, and where it sticks depends on the approach); where the friction stays below LOW_FRICTION_N in both
    presses they agree within 0.05 of stall."""
    flex = [c for c in results["press"] if c.get("flexures")]
    assert {c["kp_scale"] for c in flex} == set(S.KP_SCALES)
    assert all(not c["saturated"] for c in flex)
    assert results["press_summary"]["kp_sensitivity_low_friction_max_wrist_diff_frac_stall"] < 0.05


def test_registered_run_upper_finger_table_load_within_the_grip_flexure_sway_bar(results: dict) -> None:
    """The upper finger's table load runs down the grip flexure's x-blades (review of PR #21, round 2): in every C2
    press it stays within SWAY_FRAC_MAX of their sway load."""
    flex = [c for c in results["press"] if c.get("flexures") and "hold_frac_stall" in c]
    assert flex and all("table_normal_upper_N" in c for c in flex)
    worst = max(c["table_normal_upper_N"] for c in flex)
    assert C.grip_blades_under_press(worst)["within_bar"], worst


def test_registered_run_c2_press_reports_the_tip_sink_and_a_stiffer_contact(results: dict) -> None:
    """The press's contacts are soft enough that the sprung tips sink into the table (review of PR #21, round 2):
    every press reports how far, and the presses are repeated with stiffer contacts (CONTACT_VARIANTS["stiff"]), which also
    reach 3 mm with no servo at its cap."""
    flex = [c for c in results["press"] if c.get("flexures") and "hold_frac_stall" in c]
    assert all("tip_sink_mm" in c and "contact" in c for c in flex)
    stiff = [c for c in flex if c["contact"] == "stiff"]
    assert stiff and all(_reached_3mm(c) and not c["saturated"] for c in stiff)
    assert {(c["arm"], c["tilt_deg"], c["jaw"]) for c in stiff} == {
        (c["arm"], c["tilt_deg"], c["jaw"]) for c in flex if c["contact"] == "default"}
    assert max(c["tip_sink_mm"] for c in stiff) < min(0.1, max(c["tip_sink_mm"] for c in flex if c["contact"] == "default"))
    ps = results["press_summary"]
    assert ps["contact_sensitivity_max_wrist_diff_frac_stall"] is not None
    assert ps["contact_sensitivity_low_friction_max_wrist_diff_frac_stall"] < 0.05
