"""Cloth gripper checks that need no cloth (decision 031): C1, C3, C4, C5 (mass), C6, flexures, tilted pinch,
and the committed results of the registered MuJoCo run (C2 press, Tier-1 pick pitches, C5 gravity)."""

from __future__ import annotations

import json
import math

import pytest

from hardware.gripper import checks as C
from hardware.gripper import sim_checks as S
from hardware.gripper.cad import params as P
from hardware.gripper.cad import parts as G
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
    # round 3's trial of 1.2 mm lower z-blades (sway 50.5 N, one blade's Euler load 100.9 N, k 2.36 N/mm; not kept)
    assert P.blade_pair_sway(1.2, 26.0, 8.0) == pytest.approx(50.46, abs=0.01)
    assert P.blade_buckling(1.2, 26.0, 8.0) == pytest.approx(100.92, abs=0.01)
    assert P.blade_stiffness(1.2, 26.0, 8.0) == pytest.approx(2.360, abs=0.001)


def test_grip_force_lines_are_measured_on_the_exported_faces() -> None:
    """Review of PR #21, round 3: the grip force acts where the upper pad's face bears on the lower finger's flat grip
    face (z 87.15-100.85 at gap 0, centroid about 94), and a slide-and-pinch can hold cloth between the bare tips, out to
    the fingertip plane (104); not at the middle of the two pads' nominal overlap (90.25)."""
    g = C.grip_force_lines()
    assert g["pad_face_z_mm"] == pytest.approx([87.15, 100.85], abs=0.05)
    assert g["pad_centroid_z_mm"] == pytest.approx(94.0, abs=0.1)
    assert g["tip_z_mm"] == pytest.approx(P.TIP_Z, abs=1e-3)
    assert g["lower_face_behind_pad_frac"] >= 0.95  # the lower grip face is flush behind the pad (seams excepted)
    assert g["pad_top_z_mm"] < g["tip_z_mm"]


@pytest.mark.parametrize("stage", ["lower_z", "upper_z"])
def test_z_flexures_carry_the_grip_force_within_the_sway_bar_on_every_force_line(stage: str) -> None:
    """The grip force runs along BOTH z-flexures' blades (review of PR #21, rounds 1-3): the lower finger's to its
    tower, the upper fingertip block's to the post. At the 15 N top of C4, on every line where the force can act (pad
    centroid, pad top, fingertips), the pair's axial load stays within SWAY_FRAC_MAX of its sway load, the stresses
    below yield and the more compressed blade below its own Euler load. The worst line is the fingertips for both
    pairs. (Round 3 split the per-blade bar out of this test: the upper pair meets it, the lower one does not, below.)"""
    rows = C.z_blades_every_line(stage, C.C4_RANGE_N[1])
    assert set(rows) == {"pad_centroid", "pad_top", "tip"}
    for line, r in rows.items():
        assert r["frac_sway"] <= C.SWAY_FRAC_MAX, (line, r)
        assert r["within_bar"] and 0.0 < r["stiffness_factor"] < 1.0, (line, r)
        assert r["compression_frac_euler"] < 1.0, (line, r)
        assert r["axial_stress_MPa"] + r["offset_edge_stress_MPa"] < r["yield_MPa"], (line, r)
    worst = C.z_blades_under_grip(stage, C.C4_RANGE_N[1])
    assert worst["force_line"] == "tip"
    assert worst["max_blade_compression_N"] == max(r["max_blade_compression_N"] for r in rows.values())
    for row in C.c4_force()["rows"]:
        if row["in_range"]:
            w = C.z_blades_under_grip(stage, row["pad_force_N"])
            assert w["within_bar"] and w["compression_frac_euler"] < 1.0, (stage, row)
    # the grip flexure's own stop bounds what the spring alone can push through the blades
    stop_force = P.k("upper_x") * P.BLADE["upper_x"]["travel"]
    w = C.z_blades_under_grip(stage, stop_force)
    assert w["within_bar"] and w["compression_frac_euler"] < 1.0, stop_force


def test_upper_z_blades_within_the_per_blade_bar_on_every_force_line() -> None:
    """The upper z-flexure's more compressed blade stays within EULER_FRAC_MAX of its own Euler load on every line, at
    C4's 15 N top (0.40 at the tips) and at the grip flexure's stop."""
    for line, r in C.z_blades_every_line("upper_z", C.C4_RANGE_N[1]).items():
        assert r["compression_within_bar"], (line, r)
    assert C.z_blades_under_grip("upper_z", C.C4_RANGE_N[1])["compression_frac_euler"] == pytest.approx(0.396, abs=0.002)
    stop_force = P.k("upper_x") * P.BLADE["upper_x"]["travel"]
    assert C.z_blades_under_grip("upper_z", stop_force)["compression_within_bar"]


def test_lower_z_blades_per_blade_margin_is_the_stated_one() -> None:
    """The lower z-flexure's 1.0 mm blades miss the per-blade bar (made here; review of PR #21, round 3). At 15 N the
    more compressed blade carries 15 (1/2 + (z - 54.5) / 16) N: 44.5 N with the force at the pad's centroid (z 94.0),
    51.0 N at its top edge (100.85) and 53.9 N at the fingertips (104), against its 58.4 N Euler load: 0.76, 0.87 and
    0.92, the margin decision 031 states (question 6). The grip force that would reach that load at the tips is 16.2 N,
    above C4's five-layer 14.4 N and the grip flexure's 14.8 N stop. 1.2 mm blades meet the bar (next test) but cost C2
    at 50-55 deg (run 20261204-163128-C-gripper-sim-checks)."""
    assert P.BLADE["lower_z"]["t"] == 1.0
    rows = C.z_blades_every_line("lower_z", C.C4_RANGE_N[1])
    assert {k: r["compression_frac_euler"] for k, r in rows.items()} == pytest.approx(
        {"pad_centroid": 0.763, "pad_top": 0.872, "tip": 0.923}, abs=0.002)
    assert {k: r["max_blade_compression_N"] for k, r in rows.items()} == pytest.approx(
        {"pad_centroid": 44.53, "pad_top": 50.95, "tip": 53.91}, abs=0.01)
    assert not any(r["compression_within_bar"] for r in rows.values())
    tip = rows["tip"]
    f_euler = tip["blade_euler_N"] / (tip["max_blade_compression_N"] / tip["force_N"])
    top = max(r["pad_force_N"] for r in C.c4_force()["rows"] if r["in_range"])
    stop_force = P.k("upper_x") * P.BLADE["upper_x"]["travel"]
    assert f_euler == pytest.approx(16.25, abs=0.01) and f_euler > max(top, stop_force)


def test_lower_z_blades_at_1_2_mm_would_meet_the_per_blade_bar(monkeypatch) -> None:
    """The alternative tried in review round 3 (commit 76e1c9d, run 20261204-163128-C-gripper-sim-checks): 1.2 mm
    lower z-blades put the more compressed blade at 53.8 N of its 100.9 N Euler load at the tips (0.53), within the
    bar on every line. Not kept: 1.73x stiffer, they make the arm's servos give more in the C2 press, and 6 of the 34
    presses (50-55 deg) then stop short of 3 mm (decision 031)."""
    monkeypatch.setitem(P.BLADE["lower_z"], "t", 1.2)
    rows = C.z_blades_every_line("lower_z", C.C4_RANGE_N[1])
    assert all(r["compression_within_bar"] for r in rows.values())
    assert rows["tip"]["compression_frac_euler"] == pytest.approx(0.533, abs=0.002)
    assert P.k("lower_z") == pytest.approx(2.3596, abs=1e-4)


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


def test_c6_functional_mask_is_not_empty_on_any_checked_part() -> None:
    # a mask that came back empty would pass the overhang check by default (review round 4)
    parts = {k: v for k, v in C.c6_overhangs().items() if isinstance(v, dict)}
    assert set(parts) == {p.name for p in G.PARTS if p.name != "base"}
    for name, v in parts.items():
        assert v["functional_area_mm2"] > 0.0, name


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


def test_zone_corners_bound_every_picks_reach_over_a_fine_grid_of_starts() -> None:
    """Decision 031's pitch row samples the nominal start and the zone's 16 corners. On a 9 x 9 x 61 x 5 grid of offset
    (+-2 cm), yaw (+-7.5 deg) and size scale (0.9-1.1), no pick's distance from its arm's base exceeds its largest over
    those 17 samples by more than 0.01 mm (review of PR #21, round 3: the claim gets a test). Geometry only."""
    import numpy as np

    from training.garment import flat_shirt as fs
    from training.task_package import load_task

    task = load_task()
    cfg = task.tier1_config()
    base = task.target_params()
    arms = {a.side: np.array(a.base_pos[:2]) for a in S.rig_arms()}
    sampled: dict[str, float] = {}
    for j in S.pick_jobs():
        k = f"{j['pick']}@{j['arm']}"
        sampled[k] = max(sampled.get(k, 0.0), float(np.hypot(*(np.array(j["xy"]) - arms[j["arm"]]))))
    off = np.linspace(-cfg.pos_range, cfg.pos_range, 9)
    yaws = cfg.nominal_yaw + np.linspace(-cfg.yaw_range, cfg.yaw_range, 61)
    rot = np.stack([np.stack([np.cos(yaws), -np.sin(yaws)], -1), np.stack([np.sin(yaws), np.cos(yaws)], -1)], -2)
    shift = np.stack(np.meshgrid(cfg.nominal_x + off, cfg.nominal_y + off, indexing="ij"), -1).reshape(-1, 1, 2)
    fine: dict[str, float] = {}
    for sc in np.linspace(0.9, 1.1, 5):
        for step in fs.fold_plan(base.scaled(float(sc))):
            for name, xy in step.picks.items():
                w = (rot @ np.asarray(xy, float))[None, :, :] + shift  # (81 offsets, 61 yaws, 2)
                sides = ["left", "right"] if name == "hem_centre" else (
                    ["left"] if name.endswith("left") or name == "bottom_left_corner" else ["right"])
                for a in sides:
                    k = f"{name}@{a}"
                    fine[k] = max(fine.get(k, 0.0), float(np.hypot(*(w - arms[a]).reshape(-1, 2).T).max()))
    assert set(fine) == set(sampled)
    excess = {k: fine[k] - sampled[k] for k in fine}
    assert max(excess.values()) <= 1e-5, {k: round(v * 1000, 3) for k, v in excess.items() if v > 1e-5}


def test_hem_pair_jobs_give_both_bottom_corners_of_every_start() -> None:
    jobs = S.hem_pair_jobs()
    assert len(jobs) == 17
    assert all(set(j) >= {"left", "right", "sample", "scale"} for j in jobs)
    # the left arm's corner is the shirt's left one (smaller x in the zone frame, yaw within +-8.3 deg)
    assert all(j["left"][0] < j["right"][0] for j in jobs)


def test_best_pair_takes_the_steepest_pair_that_clears() -> None:
    left = [(90, 0, "L90"), (80, 15, "L80"), (60, 30, "L60")]
    right = [(90, 0, "R90"), (75, 15, "R75")]
    blocked = {("L90", "R90"), ("L90", "R75"), ("L80", "R90")}
    clear = lambda a, b: ((a[2], b[2]) not in blocked, -1.0 if (a[2], b[2]) in blocked else 0.02)
    pair, n, best = S.best_pair(left, right, clear)
    # min tilts: (L80, R75) 75 beats (L60, R90) 60; the blocked (L90, R90), (L80, R90), (L90, R75) come first
    assert (pair[0][2], pair[1][2]) == ("L80", "R75")
    assert n == 4 and best == 0.02
    pair, n, best = S.best_pair(left[:1], right, clear)
    assert pair is None and n == 2 and best == -1.0
    assert S.best_pair([], right, clear) == (None, 0, -math.inf)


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


def test_registered_run_c2_press_only_the_sprung_tips_touch_the_table(results: dict) -> None:
    """In every flexure press only the sprung fingertips touch the table through the hold (review of PR #21, round 3):
    no rigid part of the gripper grounds. With 1.2 mm lower z-blades (run 20261204-163128-C-gripper-sim-checks) the
    50-55 deg presses stopped short of 3 mm, and a probe of deeper commands showed the lower finger's tower meeting the
    table. Each press records the table's mean normal force per touching geom (side prefix dropped)."""
    flex = [c for c in results["press"] if c.get("flexures") and "hold_frac_stall" in c]
    assert flex
    for c in flex:
        g = c["table_contact_geoms_N"]
        assert g and all(n.endswith("_sprung") for n in g), (c["arm"], c["tilt_deg"], c["jaw"], c["kp_scale"], c["contact"], g)
        assert sum(g.values()) == pytest.approx(c["table_normal_N"], abs=1e-2), c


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


HEM_PAIR = am.REPO_ROOT / "hardware" / "gripper" / "results" / "hem_pair.json"


@pytest.fixture(scope="module")
def hem_pair() -> dict:
    if not HEM_PAIR.exists():
        pytest.skip("hardware/gripper/results/hem_pair.json not written yet (python -m hardware.gripper.sim_checks --hem-pair)")
    return json.loads(HEM_PAIR.read_text())


def test_registered_hem_pair_both_arms_reach_their_corners_at_once_on_every_start(hem_pair: dict) -> None:
    """Decision 020's hem fold with both arms at once, with the cloth gripper's jaws fully open (review round 4): on every
    start a pair of corner poses clears decision 006's arm-arm margin, each at its arm's own steepest pitch."""
    rows = [r for r in hem_pair["rows"] if r["gap_mm"] == 48.0]
    assert len(rows) == 17 and hem_pair["summary"]["every_start_has_a_pair"]
    for r in rows:
        assert r["ok"] and r["arm_arm_mm"] >= 10.0, r["sample"]
        for side in ("left", "right"):
            assert r[side]["pitch_deg"] == r["solo_pitch_deg"][side], (r["sample"], side)
            assert r[side]["caught"] and r[side]["floor_above_lowest_mm"] <= 0.0, (r["sample"], side)


def test_registered_hem_pair_pitches_are_pitches_each_arm_presses_in_c2(hem_pair: dict, results: dict) -> None:
    pressed = {(c["arm"], c["tilt_deg"]) for c in results["press"] if c.get("flexures") and "hold_frac_stall" in c}
    pair = {(s, r[s]["pitch_deg"]) for r in hem_pair["rows"] if r["ok"] for s in ("left", "right")}
    assert pair <= pressed, pair - pressed


def test_registered_hem_pair_solo_pitches_match_the_pitch_study(hem_pair: dict, results: dict) -> None:
    """The pair study's own steepest solution per arm and start reproduces the pitch study's hem-corner pitches, start
    by start (the pitch study's own solver, run again in the pair run) and over the starts (the committed summary)."""
    by_pick = results["pitch"]["by_pick"]
    solo = {r["sample"]: r for r in hem_pair["solo_pairs"]}
    rows = {r["sample"]: r for r in hem_pair["rows"] if r["gap_mm"] == 48.0}
    assert set(solo) == set(rows) and len(rows) == 17
    for side, pick in S.HEM_PAIR_PICKS.items():
        for k, r in rows.items():
            assert r["solo_pitch_deg"][side] == solo[k]["pitch_deg"][side] == r[side]["pitch_deg"], (k, side)
        e = by_pick[f"{pick}@{side}"]
        pitches = [solo[k]["pitch_deg"][side] for k in solo]
        assert (min(pitches), max(pitches)) == (e["pitch_min_deg"], e["pitch_max_deg"]), side


def test_registered_hem_pair_records_where_the_solo_poses_collide(hem_pair: dict) -> None:
    """Why the pair study exists: the pitch study's solo corner poses, solved with the other arm parked, need not clear
    each other. The summary counts them; every start the solo poses fail has a pair that clears."""
    sp = hem_pair["summary"]["solo_pairs"]
    assert sp["ok"] + len(sp["failed"]) == 17
    assert all(f["arm_arm_mm"] < 10.0 for f in sp["failed"])
    ok = {r["sample"] for r in hem_pair["rows"] if r["gap_mm"] == 48.0 and r["ok"]}
    assert {f["sample"] for f in sp["failed"]} <= ok
