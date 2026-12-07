"""Connor's answer A of 7 Dec 2026 (~12:40) on the pinch rule's 5 mm (decision 048): "The 5 mm rule is about dragging
the jaw, not the jaw's own stroke. The fixed finger stays within 5 mm of touchdown; the moving finger may travel along
the closing direction and drift no more than 5 mm in any other direction; both tips stay within 3 mm depth."

The fixed finger is the lower one (Fixed_Jaw); the moving finger is the upper one, on the slide (`<side>_gripper`,
axis -x_F). Its drift is its displacement since its touchdown (decision 047's body-fixed point) in the table plane, less
the component along the jaw's closing direction. The plan check and the runtime count read it the same way.

Committed failing on the code before answer A (training/executor at 78b76f8, decision 047's literal reading: each
finger within 5 mm of its touchdown, the stroke included): the monitor had no closing axis, the plan check refused a
top-down close for the upper tip's 48 mm stroke, and the runtime count called that stroke a drift."""

from __future__ import annotations

import dataclasses
import math

import mujoco
import numpy as np
import pytest

from training.cloth import scripted_fold as sf
from training.cloth import sweep
from training.executor import episode as EP
from training.executor import motion as MO
from training.executor import pinch as PR
from training.executor.scene import build_arm_scene, park_q
from training.expert.primitive import Action, ArmAction

PICK = (-0.2, 0.0)  # the left arm's reachable pinch of tests/test_executor_motion.py
LOWER, UPPER = 10, 11
I3 = np.eye(3)
X = np.array([1.0, 0.0, 0.0])


def _mon() -> PR.PinchRuleMonitor:
    return PR.PinchRuleMonitor({"left": {LOWER: "lower_wedge_grip", UPPER: "upper_tip"}})


def _close(mon, upper_path, lower_path=None, axis=X, n=10):
    """A pick of the left arm: both tips touch down in the descend; over the close the upper tip's body moves along
    `upper_path(k / n)` and the lower one's along `lower_path(k / n)` (3-vectors from where they touched down), each
    contact at its body's origin; the carry lifts off."""
    lower_path = lower_path or (lambda f: np.zeros(3))
    p_lo, p_up = np.array([0.0, 0.0, 0.0]), np.array([0.05, 0.0, 0.0])

    def step(seg, f, touching=True):
        lo, up = p_lo + lower_path(f), p_up + upper_path(f)
        c = [(LOWER, lo), (UPPER, up)] if touching else []
        mon.update(seg, "left", c, {LOWER: (lo, I3), UPPER: (up, I3)}, {"lower": 0.001, "upper": 0.001}, [],
                   axis=np.asarray(axis, float))

    mon.begin_step(["left"])
    step("approach", 0.0, touching=False)
    step("descend", 0.0)
    step("arrive_close", 0.0)
    for k in range(1, n + 1):
        step("close", k / n)
    step("carry", 1.0, touching=False)
    return mon.end_step()["arms"]["left"]


def _along(axis, s):
    a = np.asarray(axis, float)
    return lambda f: s * f * a / np.linalg.norm(a)


# -- the runtime count (synthetic contacts) -----------------------------------------------------------------------


def test_the_fixed_and_the_moving_finger_are_the_lower_and_the_upper():
    assert PR.FIXED_FINGER == "lower" and PR.MOVING_FINGER == "upper"
    assert {f for f in PR.TIP_FINGER.values()} == {PR.FIXED_FINGER, PR.MOVING_FINGER}


def test_the_moving_finger_sliding_along_the_closing_axis_during_the_close_is_allowed():
    """Top-down, the upper tip slides its whole 48 mm closing travel on the table: the jaw's own stroke."""
    arm = _close(_mon(), _along(-X, 0.048))
    assert arm["violation_steps"] == 0 and not any(arm["kinds"].values())
    assert arm["max_drift_m"]["upper"] == pytest.approx(0.0, abs=1e-12)
    assert arm["max_stroke_m"]["upper"] == pytest.approx(0.048)


def test_the_closing_axis_is_the_jaws_not_the_worlds():
    yawed = np.array([math.cos(0.6), math.sin(0.6), 0.0])
    arm = _close(_mon(), _along(yawed, 0.03), axis=yawed)
    assert arm["violation_steps"] == 0 and arm["max_drift_m"]["upper"] == pytest.approx(0.0, abs=1e-12)
    # the same stroke against an axis 90 deg off is all drift
    arm = _close(_mon(), _along(yawed, 0.03), axis=np.array([-math.sin(0.6), math.cos(0.6), 0.0]))
    assert arm["kinds"]["drift_over_5mm"] > 0 and arm["max_drift_m"]["upper"] == pytest.approx(0.03)


def test_a_tilted_closing_axis_counts_its_horizontal_direction():
    """At 80 deg tilt the slide is 10 deg off the table plane (grasp_rotation's x_F): the stroke along it is allowed;
    the drift is read in the table plane, the depth is the 3 mm limit's."""
    t = math.radians(80)
    x_f = np.array([math.sin(t), 0.0, math.cos(t)])
    arm = _close(_mon(), _along(x_f, 0.02), axis=x_f)
    assert arm["violation_steps"] == 0 and arm["max_drift_m"]["upper"] == pytest.approx(0.0, abs=1e-12)
    assert arm["max_stroke_m"]["upper"] == pytest.approx(0.02 * math.sin(t), abs=1e-6)  # the record keeps 1 um


def test_the_moving_finger_drifting_6_mm_across_the_closing_axis_is_a_violation_and_4_9_mm_is_not():
    y = np.array([0.0, 1.0, 0.0])
    arm = _close(_mon(), lambda f: _along(-X, 0.03)(f) + 0.006 * f * y)
    assert arm["kinds"]["drift_over_5mm"] > 0 and arm["max_drift_m"]["upper"] == pytest.approx(0.006)
    assert all(v["finger"] == "upper" for v in arm["violations"] if v["kind"] == "drift_over_5mm")
    assert arm["max_stroke_m"]["upper"] == pytest.approx(0.03)
    arm = _close(_mon(), lambda f: _along(-X, 0.03)(f) + 0.0049 * f * y)
    assert arm["violation_steps"] == 0 and arm["max_drift_m"]["upper"] == pytest.approx(0.0049)


def test_the_fixed_finger_sliding_6_mm_is_a_violation_even_along_the_closing_axis():
    """Answer A: "The fixed finger stays within 5 mm of touchdown" (dragging the jaw along its axis moves it)."""
    for d in (X, np.array([0.0, 1.0, 0.0])):
        arm = _close(_mon(), _along(-X, 0.03), lower_path=_along(d, 0.006))
        assert arm["kinds"]["drift_over_5mm"] > 0 and arm["max_drift_m"]["lower"] == pytest.approx(0.006)
        assert all(v["finger"] == "lower" for v in arm["violations"] if v["kind"] == "drift_over_5mm")
        assert _close(_mon(), _along(-X, 0.03), lower_path=_along(d, 0.0049))["violation_steps"] == 0


def test_the_monitor_needs_the_jaws_closing_axis():
    mon = _mon()
    mon.begin_step(["left"])
    with pytest.raises(TypeError):
        mon.update("descend", "left", [], {LOWER: (np.zeros(3), I3), UPPER: (np.zeros(3), I3)},
                   {"lower": 0.0, "upper": 0.0}, [])


# -- the plan check -----------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ex():
    cfg, script = sweep.candidate(sweep.TRAINING_CLOTH)
    return MO.Executor(script, park_q(), sf.max_carry_distance(cfg, script))


def test_top_down_the_upper_tips_48_mm_stroke_keeps_the_rule_and_the_upper_post_refuses_the_tilt(ex):
    """Answer A lets the stroke through, so a top-down close keeps the tips' rule. What still refuses 90 and 85 deg is
    the upper post (not a tip, decision 047), held to decision 006's 5 mm table margin (decision 048, option 3): 4.0 mm
    over the table at 90 deg with the jaw closed, 4.8 mm at 85 deg. At 80 deg the jaw passes."""
    for tilt, stroke in ((90, 0.048), (85, 0.0042), (80, 0.0013)):
        g, r = MO.frame_for(np.array(PICK), 0.0, 0.0, tilt)
        rec = ex.kin.plan_walk("left", ex.kin.close_states(g, r))
        assert rec["ok"], (tilt, rec["violation"])
        assert rec["max_drift_m"]["upper"] == pytest.approx(0.0, abs=1e-9) and rec["max_drift_m"]["lower"] == 0.0
        assert rec["max_stroke_m"]["upper"] == pytest.approx(stroke, abs=1e-4)
        assert ex.kin.jaw_close_drift("left", g, r)["upper"] == pytest.approx(0.0, abs=1e-9)
    v = ex.kin.jaw_rule("left", *MO.frame_for(np.array(PICK), 0.0, 0.0, 90))
    assert v["kind"] == "non_tip" and v["geom"] == "upper_post" and v["value_m"] == pytest.approx(0.004, abs=2e-4)
    v = ex.kin.jaw_rule("left", *MO.frame_for(np.array(PICK), 0.0, 0.0, 85))
    assert v["kind"] == "non_tip" and v["geom"] == "upper_post" and 0.0045 < v["value_m"] < 0.005
    assert ex.kin.jaw_rule("left", *MO.frame_for(np.array(PICK), 0.0, 0.0, 80)) is None
    assert ex.kin.jaw_clearance("left", *MO.frame_for(np.array(PICK), 0.0, 0.0, 80))["upper_post"] >= 0.005


def test_a_top_down_step_is_refused_for_the_post_with_a_reason_the_planner_sees(ex):
    top_down = MO.Executor(ex.script, ex.park, ex.carry_cap_m, kin=ex.kin, tilts_deg=(90,))
    act = Action({"left": ArmAction(True, PICK, 0.0, "pinch", (-0.15, 0.0), 0.02), "right": ArmAction()}, label="t")
    plan = top_down.plan(act, {s: np.r_[ex.park[s], 0.0] for s in MO.SIDES})
    assert not plan.ok and plan.segments == []
    rep = plan.infeasible
    assert rep["reason"] == "pinch_rule" and rep["arms"] == {"left": "pick"} and rep["kind"] == "non_tip"
    assert rep["violation"]["geom"] == "upper_post"
    assert EP.INFEASIBLE_FAILURE["pinch_rule"] == "pinch_rule" and "pinch_rule" in EP.FAILURE_REASONS


@pytest.mark.parametrize("tilt", [90, 80])
def test_the_plan_check_refuses_the_jaw_dragged_6_mm_while_closing_along_or_across_its_axis(ex, tilt):
    """Dragging the whole jaw moves the fixed finger: refused along the closing axis (the fixed finger) and across it
    (both fingers); 4.9 mm is not."""
    g, r = MO.frame_for(np.array(PICK), 0.0, 0.0, tilt)
    u = r[:, 0].copy()
    u[2] = 0.0
    u /= np.linalg.norm(u)
    across = np.cross([0.0, 0.0, 1.0], u)

    def dragged(direction, dist):
        states = ex.kin.close_states(g, r)
        n = len(states) - 1
        return [(seg, o + direction * dist * max(k, 0) / n, rr, q) for k, (seg, o, rr, q) in enumerate(states)]

    rec = ex.kin.plan_walk("left", dragged(u, 0.006))
    assert not rec["ok"] and rec["violation"]["kind"] == "drift_over_5mm" and rec["violation"]["finger"] == "lower"
    rec = ex.kin.plan_walk("left", dragged(across, 0.006))
    assert not rec["ok"] and rec["violation"]["kind"] == "drift_over_5mm"
    assert rec["max_drift_m"]["lower"] == pytest.approx(0.006, abs=1e-6)
    if tilt == 90:  # the upper tip is on the table the whole close: its drift across the axis is the drag
        assert rec["max_drift_m"]["upper"] == pytest.approx(0.006, abs=1e-6)
    for d in (u, across):
        assert ex.kin.plan_walk("left", dragged(d, 0.0049))["ok"]


def test_answer_a_never_refuses_what_the_literal_reading_accepts(ex):
    """The moving finger's drift is its displacement less one component, so it is never larger than decision 047's
    literal distance; the fixed finger's is that distance. Every path the earlier reading accepted is accepted."""
    rng = np.random.default_rng(1000)
    for _ in range(200):
        d = rng.normal(size=3) * 0.004
        axis = rng.normal(size=3)
        arm = _close(_mon(), lambda f, d=d: d * f, lower_path=lambda f, d=d: 0.5 * d * f, axis=axis)
        assert arm["max_drift_m"]["upper"] <= math.hypot(d[0], d[1]) + 1e-6  # the record keeps 1 um
        assert arm["max_drift_m"]["lower"] == pytest.approx(0.5 * math.hypot(d[0], d[1]), abs=1e-6)


# -- the runtime count in the scene -------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def setup():
    cfg, script = sweep.candidate(sweep.TRAINING_CLOTH)
    mc = dataclasses.replace(sweep.candidate_mesh(sweep.TRAINING_CLOTH), target_vertices=300)
    mesh = sf.seeded_garment(1000, tuck=False, mesh_config=mc)
    return cfg, script, mesh


def test_the_episode_reads_the_closing_axis_from_the_jaws_slide(setup):
    cfg, script, mesh = setup
    sc = build_arm_scene(mesh, cfg)
    ep = EP.FullArmEpisode(sc, script)
    for s in MO.SIDES:
        _, r = sc.jaw_pose(s)
        assert ep.closing_axis(s) == pytest.approx(-r[:, 0], abs=1e-12)  # <side>_gripper's axis, -x_F


def test_in_the_scene_a_top_down_close_with_the_tips_pressed_keeps_the_rule(setup):
    """At the plan's top-down grasp the servos' sag presses both tips into the table, and the upper tip slides along
    the closing axis on it as the jaw closes (the physics, not the plan): its stroke is allowed, its drift across the
    axis and the lower tip's drift stay small, both depths within 3 mm."""
    cfg, script, mesh = setup
    sc = build_arm_scene(mesh, cfg)
    kin = MO.Kinematics()
    g, r = MO.frame_for(np.array(PICK), 0.0, 0.0, 90)  # the plan's grasp: both rigid tip points on the table top
    res = kin.ik["left"].solve(MO.tip_of(g, r), r, q_init=sc.park["left"])
    assert res.success
    sc.set_arm("left", np.r_[res.q, 0.0])
    mujoco.mj_forward(sc.model, sc.data)
    ep = EP.FullArmEpisode(sc, script)
    ep.pinch.begin_step(["left"])
    assert ep.hold(0.1, "t:descend")
    act = sc.arms["left"].act[6]
    n = math.ceil(MO.JAW_CLOSED_Q / MO.grip_speed_m_s() / sc.model.opt.timestep)
    ep.segment = "close"
    for k in range(1, n + 1):
        sc.data.ctrl[act] = MO.JAW_CLOSED_Q * k / n
        assert ep.step_physics(1, "t:close")
    rec = ep.pinch.end_step()
    arm = rec["arms"]["left"]
    up = rec["by_finger_segment"]["left"]["upper"]["close"]
    assert up["contact"] > 100 and up["allowed"] == up["contact"]
    assert arm["max_stroke_m"]["upper"] > 0.03
    assert arm["max_drift_m"]["upper"] < 0.002 and arm["max_drift_m"]["lower"] < 0.002
    assert arm["kinds"]["drift_over_5mm"] == 0 and arm["violation_steps"] == 0


# -- the run's summary --------------------------------------------------------------------------------------------


def test_the_run_summary_reports_the_stroke_the_arm_steps_by_kind_and_the_contact_only_pairs():
    from training.executor import run as RUN

    mon = _mon()
    arm_ok = _close(mon, _along(-X, 0.03))
    arm_bad = _close(mon, lambda f: _along(-X, 0.03)(f) + 0.006 * f * np.array([0.0, 1.0, 0.0]))
    assert arm_ok["violation_steps"] == 0 and arm_bad["violation_steps"] > 0
    sc = {"steps": 10, "contact_steps": {"left": 0, "right": 0}, "contact_steps_by_segment": {},
          "contact_steps_by_pair": {}, "min_distance_m": {"left": 0.007, "right": 0.008},
          "max_step_sweep_m": {"left": 0.001, "right": 0.001}, "pairs_checked": {"left": 91, "right": 91},
          "contact_only_pairs_checked": {"left": 84, "right": 84},
          "min_contact_only_distance_m": {"left": 0.00045, "right": 0.0003}}
    rs = [{"pinch_rule": mon.result(), "self_contacts": sc, "steps": []},
          {"pinch_rule": mon.result(), "self_contacts": {**sc, "min_contact_only_distance_m": {"left": 0.0002,
                                                                                               "right": 0.0004}},
           "steps": []}]
    out = RUN.pinch_summary(rs)
    assert out["arm_steps"] == 4 and out["arm_steps_ok"] == 2
    assert out["arm_steps_with_kind"]["drift_over_5mm"] == 2 and out["arm_steps_with_kind"]["while_carrying"] == 0
    assert out["max_stroke_m"]["upper"] == pytest.approx(0.03) and len(out["stroke_m"]["upper"]) == 4
    assert out["max_drift_m"]["upper"] == pytest.approx(0.006)
    s = RUN.self_contact_summary(rs)
    assert s["contact_only_pairs_checked"] == {"left": 84, "right": 84}
    assert s["min_contact_only_distance_m"] == {"left": 0.0002, "right": 0.0003}
