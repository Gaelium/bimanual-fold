"""The scripted first two-arm motion (decision 021): path pieces, the motion check, timing and the simulation."""

from __future__ import annotations

import math
import os

os.environ.setdefault("MUJOCO_GL", "cgl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from tools import rig_model as rm  # noqa: E402
from training import task_package as tp  # noqa: E402
from training.kinematics.ik import ArmIK  # noqa: E402
from training.studies.two_arm_motion import plan as P  # noqa: E402
from training.studies.two_arm_motion import simulate as S  # noqa: E402


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return rm.load_rig()


@pytest.fixture(scope="module")
def checker(model) -> P.MotionChecker:
    return P.MotionChecker(P.planning_rig(model))


def _g(q, g=0.0):
    return np.r_[np.asarray(q, float), g]


def test_hem_targets_are_the_task_packages_hem_up_corners():
    tg = P.hem_targets()
    hem = next(s for s in tp.load_task().data["fold_sequence"]["steps"] if s["name"] == "hem_up")["nominal"]
    for pre, corner in P.CORNERS.items():
        assert tg[pre]["pick"] == pytest.approx(hem[corner]["pick_zone_m"], abs=1e-6)
        assert tg[pre]["place"] == pytest.approx(hem[corner]["place_zone_m"], abs=1e-6)
    assert tg["left_"]["pick"][0] < 0 < tg["right_"]["pick"][0]  # each arm takes the corner on its own side
    assert tg["left_"]["place"][1] > 0.25 and tg["right_"]["place"][1] > 0.25  # on the collar line


def test_line_steps_are_bounded_and_end_at_the_target():
    R0 = np.eye(3)
    Rz = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    poses = P.line([0, 0, 0], [0.1, 0.02, 0.0], R0, Rz, step=0.005)
    pts = np.array([p for p, _ in poses])
    assert len(poses) == math.ceil(math.hypot(0.1, 0.02) / 0.005)
    assert np.linalg.norm(np.diff(np.vstack([[0, 0, 0], pts]), axis=0), axis=1).max() <= 0.005 + 1e-12
    assert pts[-1] == pytest.approx([0.1, 0.02, 0.0])
    assert poses[-1][1] == pytest.approx(Rz)


def test_joint_paths_take_both_arms_knots_on_one_parameter():
    a = [np.zeros(7), np.r_[1.0, np.zeros(6)], np.r_[1.0, 1.0, np.zeros(5)]]
    b = [np.zeros(7), np.r_[0.0, 0.0, 3.0, np.zeros(4)]]
    wps = P.joint_paths({"left_": a, "right_": b})
    assert len(wps) == 3  # left's knots at s = 0, 0.5, 1; right's at 0 and 1
    assert wps[1]["left_"] == pytest.approx(a[1])
    assert wps[1]["right_"] == pytest.approx(np.r_[0.0, 0.0, 1.5, np.zeros(4)])
    assert wps[-1]["left_"] == pytest.approx(a[-1]) and wps[-1]["right_"] == pytest.approx(b[-1])


def test_motion_check_passes_a_park_hold_and_rejects_an_arm_arm_collision(model, checker):
    parks = P.park_poses()
    hold = P.Segment("hold", {p: [_g(parks[p]), _g(parks[p])] for p in P.PREFIXES}, "dwell")
    ok = checker.check([hold])
    assert ok["ok"] and ok["min_arm_arm_m"] > 0.03 and ok["min_platform_m"] >= P.PLATFORM_CLEARANCE_M
    # Both arms sent to the same point above the shirt (a tilt-60 pinch, the first yaw each arm reaches): the
    # planned path must be rejected.
    from training.studies.placement import reach_map as rmap

    qs = {}
    for p in P.PREFIXES:
        for psi in rmap.PSI_GRID_DEG:
            R = rmap.family_rotation(rmap.FAMILIES["tilt60"], math.radians(psi))
            res = ArmIK(model, p).solve(np.array([0.0, -0.10, 0.10]), R)
            if res.success:
                qs[p] = res.q
                break
    assert set(qs) == set(P.PREFIXES)
    crash = P.Segment("crash", {p: [_g(parks[p]), _g(qs[p])] for p in P.PREFIXES}, "joint")
    bad = checker.check([crash])
    assert not bad["ok"]
    assert bad["min_arm_arm_m"] < 0.01


def test_min_jerk_timing_keeps_the_speed_cap_and_starts_at_park():
    parks = P.park_poses()
    far = {p: parks[p] + np.r_[0.6, -0.3, 0.2, 0.0, 0.0, 0.4] for p in P.PREFIXES}
    segs = [P.Segment("out", {p: [_g(parks[p]), _g(far[p])] for p in P.PREFIXES}, "joint"),
            P.Segment("close", {p: [_g(far[p]), _g(far[p], 0.5)] for p in P.PREFIXES}, "gripper"),
            P.Segment("back", {p: [_g(far[p], 0.5), _g(parks[p])] for p in P.PREFIXES}, "joint")]
    sch = S.schedule(segs)
    assert S.min_jerk(0.0) == 0.0 and S.min_jerk(1.0) == 1.0 and S.min_jerk(0.5) == pytest.approx(0.5)
    assert S.peak_command_speed(sch) <= S.V_PEAK_RAD_S * (1 + 1e-3)
    assert S.peak_command_speed(sch) >= 0.95 * S.V_PEAK_RAD_S  # the longest move runs at the cap
    q0, q1 = sch.q(0.0), sch.q(sch.duration)
    for p in P.PREFIXES:
        assert q0[p] == pytest.approx(_g(parks[p])) and q1[p] == pytest.approx(_g(parks[p]))
    assert sch.stage_at(sch.stages[1].t0 + 0.1) == "close"


def test_each_dwell_is_labelled_by_the_segment_it_follows():
    # Review round 2 (PR #14): stage_at named both 0.3 s dwells "hold", so the run's per-stage contact counts put the
    # hold after the close and the hold after the open together.
    parks = P.park_poses()
    far = {p: parks[p] + np.r_[0.4, -0.2, 0.1, 0.0, 0.0, 0.0] for p in P.PREFIXES}
    segs = [P.Segment("out", {p: [_g(parks[p]), _g(far[p])] for p in P.PREFIXES}, "joint"),
            P.Segment("close", {p: [_g(far[p]), _g(far[p], 0.5)] for p in P.PREFIXES}, "gripper"),
            P.Segment("open", {p: [_g(far[p], 0.5), _g(far[p])] for p in P.PREFIXES}, "gripper"),
            P.Segment("back", {p: [_g(far[p]), _g(parks[p])] for p in P.PREFIXES}, "joint")]
    sch = S.schedule(segs)
    close, open_ = sch.stages[1], sch.stages[2]
    assert open_.t0 - close.t1 == pytest.approx(S.DWELL_S["close"])
    assert sch.stage_at(close.t1 + 0.5 * S.DWELL_S["close"]) == "hold after close"
    assert sch.stage_at(open_.t1 + 0.5 * S.DWELL_S["open"]) == "hold after open"
    assert sch.stage_at(close.t0 + 0.1) == "close" and sch.stage_at(open_.t0 + 0.1) == "open"
    assert sch.stage_at(0.1) == "park" and sch.stage_at(sch.duration) == "park"


def test_the_clip_verdict_names_the_arm_table_contacts():
    # Review round 2 (PR #14): the verdict in the clip captions gave arm-arm and arm-platform contacts but not the
    # arm-table contacts that would fail S3.
    from training.studies.two_arm_motion import run as R

    check = {"ok": True, "min_arm_arm_m": 0.04002}
    metrics = {"tracking_max_abs_error_rad": {"left_": 0.072, "right_": 0.071}, "tcp_max_error_mm": {"left_": 25.1, "right_": 26.3},
               "arm_arm_contacts": 0, "arm_table_contacts": 2709, "arm_platform_contacts": 0}
    v = R.verdict_text(check, metrics)
    assert "2709 arm-table" in v and "0 arm-arm" in v and "0 arm-platform" in v
    assert v.startswith("plan check PASS (arm-arm >= 40 mm)")


def test_simulated_round_trip_tracks_and_touches_nothing(model):
    parks = P.park_poses()
    mid = {p: parks[p] + np.r_[0.3, 0.1, -0.1, 0.0, 0.0, 0.0] for p in P.PREFIXES}
    segs = [P.Segment("out", {p: [_g(parks[p]), _g(mid[p])] for p in P.PREFIXES}, "joint"),
            P.Segment("back", {p: [_g(mid[p]), _g(parks[p])] for p in P.PREFIXES}, "joint")]
    sch = S.schedule(segs)
    res = S.simulate(sch, model)
    m = res.metrics
    assert m["frames"] == math.floor(sch.duration * S.FPS) + 1 == len(res.frames)
    assert m["arm_arm_contacts"] == 0 and m["arm_table_contacts"] == 0 and m["arm_platform_contacts"] == 0
    for p in P.PREFIXES:
        assert m["tracking_max_abs_error_rad"][p] < 0.1
        assert m["final_max_abs_error_rad"][p] < 0.01
        assert 0 < m["max_actuator_force_over_range"][p] <= 1.0
    assert res.frames[0].time == 0.0 and res.frames[-1].time == pytest.approx(sch.duration, abs=1 / S.FPS)


def test_simulation_refuses_a_schedule_that_does_not_start_at_park(model):
    parks = P.park_poses()
    off = {p: parks[p] + 0.2 for p in P.PREFIXES}
    sch = S.schedule([P.Segment("x", {p: [_g(off[p]), _g(parks[p])] for p in P.PREFIXES}, "joint")])
    with pytest.raises(ValueError):
        S.simulate(sch, model)
