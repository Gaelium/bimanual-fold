"""The full-arm executor's motion: grasp frames, timing by the servo caps, IK paths and the collision check
(training/executor/motion.py; decision 045). No cloth."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from hardware.gripper.cad import params as P
from tools import arm_model as am
from training.cloth import scripted_fold as sf
from training.cloth import sweep
from training.executor import motion as MO
from training.executor.scene import park_q
from training.expert.primitive import Action, ArmAction


@pytest.fixture(scope="module")
def ex():
    cfg, script = sweep.candidate(sweep.TRAINING_CLOTH)
    return MO.Executor(script, park_q(), sf.max_carry_distance(cfg, script))


def test_frame_puts_the_lower_tip_at_the_height_and_the_grasp_point_over_the_pick():
    for yaw in (-2.0, 0.0, 0.7):
        for tilt in (90, 70, 50):
            g, r = MO.frame_for(np.array([0.1, -0.2]), 0.004, yaw, tilt)
            assert g[:2] == pytest.approx([0.1, -0.2])
            assert MO.tip_of(g, r)[2] == pytest.approx(0.004)
            # the lower tip edge is the jaw's lowest point of the two grip faces' corners
            corners = [np.array([x, y, z]) for x in (P.GRIP_X / 1000, P.GRIP_X / 1000 + 0.048) for y in (-0.012, 0.012)
                       for z in (0.0845, 0.104)]
            o = g - r @ np.asarray(MO.GRASP_POINT_F)
            assert min((o + r @ c)[2] for c in corners) >= 0.004 - 1e-9


def test_jaw_ramp_speed_is_the_gripper_servos_no_load_speed_on_the_pinion():
    s = json.loads((am.MODELS_DIR / "servos.json").read_text())
    t60 = s["servos"]["STS3215"]["no_load_speed_s_per_60deg"]["value"]
    assert s["joint_servo_models"]["gripper"] == "STS3215" and t60 == 0.222
    assert MO.grip_speed_m_s() == pytest.approx((math.pi / 3) / 0.222 * 0.0125)
    q = {"left": np.array([[0, 0, 0, 0, 0, 0, 0.0], [0, 0, 0, 0, 0, 0, MO.JAW_CLOSED_Q]])}
    assert MO.ramp_time(q, MO.speed_caps()) == pytest.approx(0.048 / MO.grip_speed_m_s())  # 0.81 s (decision 031)


def test_minimum_jerk_timing_keeps_every_joint_under_its_cap():
    rng = np.random.default_rng(3)
    w = np.cumsum(rng.normal(0, 0.05, size=(40, 7)), axis=0)
    w[:, 6] = np.linspace(0, 0.03, 40)
    seg = MO.Segment("t", {"left": w, "right": np.zeros((40, 7))}, MO.min_jerk_time({"left": w}, 0.2, MO.speed_caps()))
    ts = np.linspace(0, seg.duration, 4001)
    q = np.array([seg.at(t)["left"] for t in ts])
    v = np.abs(np.diff(q, axis=0)) / (ts[1] - ts[0])
    assert (v.max(axis=0) <= MO.speed_caps() * 1.001).all()
    assert seg.at(0.0)["left"] == pytest.approx(w[0]) and seg.at(seg.duration)["left"] == pytest.approx(w[-1])


def test_free_moves_follow_decision_021s_rule(ex):
    a = {s: np.r_[ex.park[s], 0.0] for s in MO.SIDES}
    b = {s: a[s] + np.r_[0.4, 0, 0, 0, 0, 0, 0] for s in MO.SIDES}
    segs, checks = ex._free_moves("park", a, b, ["left"])
    assert len(segs) == 1 and segs[0].duration == pytest.approx(1.875 * 0.4 / MO.V_PEAK_RAD_S)
    c = {s: a[s] + np.r_[0.05, 0, 0, 0, 0, 0, 0] for s in MO.SIDES}
    segs, _ = ex._free_moves("park", a, c, ["left"])
    assert segs[0].duration == MO.T_MIN_S


def test_a_reachable_pinch_plans_every_segment_and_checks_it(ex):
    """The left arm folds a point near its base 5 cm inward (top-down reachable, decision 006's ring)."""
    act = Action({"left": ArmAction(True, (-0.2, 0.0), 0.0, "pinch", (-0.15, 0.0), 0.02), "right": ArmAction()}, label="t")
    plan = ex.plan(act, {s: np.r_[ex.park[s], 0.0] for s in MO.SIDES})
    assert plan.ok, plan.infeasible
    names = [s.name for s in plan.segments]
    assert names == ["approach", "descend", "close", "carry", "release", "rise", "park"]
    assert all(c["ok"] for c in plan.checks)
    arm = plan.arms["left"]
    for path in (arm.descend, arm.carry, arm.rise):  # one IK branch: no joint jumps more than JUMP_RAD
        assert np.abs(np.diff(path, axis=0)).max() <= MO.JUMP_RAD + 1e-12
        assert (path >= ex.kin.lo["left"] - 1e-9).all() and (path <= ex.kin.hi["left"] + 1e-9).all()
    grasp_q = plan.segments[1].q["left"][-1, :6]
    p_tip, r = ex.kin.ik["left"].fk(grasp_q)
    assert p_tip[2] == pytest.approx(ex.script.grasp_tip_height, abs=6e-4)  # decision 006's IK tolerance
    right = plan.segments[3].q["right"]
    assert np.allclose(right[:, :6], ex.park["right"])  # the waiting arm stays parked


def test_a_pick_beyond_the_arm_is_infeasible_with_the_reason(ex):
    """The right arm cannot reach the far left of the table (0.85 m from its base; decision 007: 0.52 m at most)."""
    act = Action({"right": ArmAction(True, (-0.45, 0.2), 0.0, "pinch", (-0.4, 0.2), 0.02), "left": ArmAction()}, label="t")
    plan = ex.plan(act, {s: np.r_[ex.park[s], 0.0] for s in MO.SIDES})
    assert not plan.ok and plan.infeasible["reason"] == "ik" and plan.infeasible["arms"] == {"right": "pick"}
    assert plan.segments == []


def test_the_check_catches_an_arm_in_the_table(ex):
    """A joint-space move that drives the jaw 30 mm into the table fails decision 006's check (fingertips may go 3 mm)."""
    g, r = MO.frame_for(np.array([-0.2, 0.0]), -0.03, 0.0, 90)
    res = ex.kin.ik["left"].solve(MO.tip_of(g, r), r, q_init=ex.park["left"])
    assert res.success
    a = {s: np.r_[ex.park[s], 0.0] for s in MO.SIDES}
    b = dict(a, left=np.r_[res.q, 0.0])
    rec = ex._check(MO.Segment("t", ex._joint_line(a, b), 1.0))
    assert not rec["ok"] and rec["kind"] == "arm-table"


def test_scoop_is_refused(ex):
    act = Action({"left": ArmAction(True, (-0.2, 0.0), 0.0, "scoop", (-0.15, 0.0), 0.02), "right": ArmAction()}, label="t")
    with pytest.raises(NotImplementedError):
        ex.plan(act, {s: np.r_[ex.park[s], 0.0] for s in MO.SIDES})


def test_the_platform_and_zed_boxes_are_beyond_both_arms_guaranteed_envelope_plus_30_mm():
    """Decision 045, option 6: the pre-run check leaves the camera platform's post, boom and clamp and the ZED body out
    because no arm box can come within 30 mm of them at any joint angles (decision 008's margin, the camera study's
    envelope method on decision 031's cloth arm, jaw open and closed)."""
    clr = MO.platform_clearance()
    assert set(clr["boxes"]) == {"platform_placeholder_post", "platform_placeholder_boom", "platform_placeholder_clamp",
                                 "zed_mini_body"}
    assert clr["clear"]
    for rec in clr["boxes"].values():
        for s in MO.SIDES:
            assert rec[s]["spare_beyond_margin_m"] >= 0.0


def test_the_envelope_bounds_every_sampled_configuration_of_the_cloth_arm():
    """The bound is a bound: no box corner of the cloth arm, at random joint angles (planning limits widened to a full
    turn) with the jaw open or closed, is higher or farther from the pan axis than arm_envelope_bounds says."""
    from hardware.gripper import model as M
    from training.kinematics.collision import CollisionChecker
    from training.kinematics.rig import ArmPlacement
    from training.studies.camera.platform import box_corners

    env = MO.arm_envelope_bounds("left")
    rng = np.random.default_rng(45)
    seen = [0.0, 0.0]
    for jaw_q in (MO.JAW_OPEN_Q, MO.JAW_CLOSED_Q):
        rig = M.compose_cloth_rig([ArmPlacement("left")], table=False, jaw_q=jaw_q)
        cc = CollisionChecker(rig)
        for q in rng.uniform(-math.pi, math.pi, size=(300, 6)):
            cc.set_config({"left_": q})
            c = box_corners(rig.model, cc.data, cc.arm_geoms["left_"])
            seen = [max(seen[0], float(c[:, 2].max())), max(seen[1], float(np.hypot(c[:, 0], c[:, 1]).max()))]
    assert seen[0] <= env["height_m"] + 1e-9 and seen[1] <= env["radius_m"] + 1e-9
    assert seen[0] > 0.5 and seen[1] > 0.4  # the samples did reach out
