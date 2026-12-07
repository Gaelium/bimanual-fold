"""Connor's 7 Dec pinch rule in the full-arm executor (decision 047, answer 2; decision 048), the jaw's closing speed
(answer 13) and a finite start (PR #36's review): the runtime count, the plan check before a step runs, the jaw's
commands, and the refusal of non-finite inputs (training/executor/pinch.py, motion.py, episode.py).

Each test failed on the code before decision 048 (training/executor at 5869b87)."""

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


@pytest.fixture(scope="module")
def ex():
    cfg, script = sweep.candidate(sweep.TRAINING_CLOTH)
    return MO.Executor(script, park_q(), sf.max_carry_distance(cfg, script))


@pytest.fixture(scope="module")
def setup():
    cfg, script = sweep.candidate(sweep.TRAINING_CLOTH)
    mc = dataclasses.replace(sweep.candidate_mesh(sweep.TRAINING_CLOTH), target_vertices=300)
    mesh = sf.seeded_garment(1000, tuck=False, mesh_config=mc)
    return cfg, script, mesh


def _act(pick=PICK, place=(-0.15, 0.0)) -> Action:
    return Action({"left": ArmAction(True, pick, 0.0, "pinch", place, 0.02), "right": ArmAction()}, label="t")


def _start(ex) -> dict:
    return {s: np.r_[ex.park[s], 0.0] for s in MO.SIDES}


# -- the rule's constants -----------------------------------------------------------------------------------------


def test_the_rules_numbers_and_tips_are_connors_and_decision_047s():
    assert PR.DEPTH_MAX_M == 0.003 and PR.DRIFT_MAX_M == 0.005
    # decision 047's reading: the four sprung tip geoms are "the tips"; upper_post is not one
    assert PR.TIP_FINGER == {"lower_wedge_grip": "lower", "lower_wedge_outer": "lower",
                             "upper_tip": "upper", "upper_tip_block": "upper"}
    assert set(PR.TIP_FINGER) < set(MO.FINGER_GEOMS) and "upper_post" not in PR.TIP_FINGER
    assert PR.TOUCHDOWN_SEGMENTS == ("descend", "arrive_close", "close")
    assert set(PR.KINDS) == {"outside_window", "at_place", "while_carrying", "depth_over_3mm", "drift_over_5mm",
                             "non_tip"}


# -- the runtime count (synthetic contacts) -----------------------------------------------------------------------

LOWER, UPPER = 10, 11
I3 = np.eye(3)


def _mon() -> PR.PinchRuleMonitor:
    return PR.PinchRuleMonitor({"left": {LOWER: "lower_wedge_grip", UPPER: "upper_tip"},
                                "right": {20: "lower_wedge_grip", 21: "upper_tip"}})


def _step(mon, seg, contacts=(), shift=(0.0, 0.0, 0.0), depth=0.001, nontip=(), side="left"):
    """One physics step of `side`: the tip bodies translated by `shift` from their start, each contact a (geom, point)."""
    sh = np.asarray(shift, float)
    poses = {LOWER: (np.array([0.0, 0.0, 0.01]) + sh, I3), UPPER: (np.array([0.05, 0.0, 0.01]) + sh, I3)}
    if side == "right":
        poses = {20: poses[LOWER], 21: poses[UPPER]}
    mon.update(seg, side, [(g, np.asarray(p, float)) for g, p in contacts], poses, {"lower": depth, "upper": depth},
               list(nontip))


def _pinch(mon, close_shift=0.0, carry_after_liftoff=(), depth=0.001, place=()):
    """A step of the left arm: approach, descend to touchdown, the wait, the close (the lower tip's body moving
    close_shift in x), the carry lifting off, then the place."""
    mon.begin_step(["left"])
    for _ in range(3):
        _step(mon, "approach")
    _step(mon, "descend")
    c = [(LOWER, (0.0, 0.0, 0.0))]
    for _ in range(3):
        _step(mon, "descend", c, depth=depth)
    for _ in range(4):
        _step(mon, "arrive_close", c, depth=depth)
    for k in range(1, 11):
        s = close_shift * k / 10
        _step(mon, "close", [(LOWER, (s, 0.0, 0.0))], shift=(s, 0, 0), depth=depth)
    s = close_shift
    _step(mon, "carry", [(LOWER, (s, 0.0, 0.0))], shift=(s, 0, 0))  # still on the table: inside the window
    _step(mon, "carry", shift=(s, 0, 0.002))  # lift-off
    for seg in carry_after_liftoff:
        _step(mon, seg, [(LOWER, (s + 0.03, 0.0, 0.0))], shift=(s + 0.03, 0, 0))
    _step(mon, "carry", shift=(s + 0.04, 0, 0.02))
    for seg in place:
        _step(mon, seg, [(LOWER, (s + 0.08, 0.0, 0.0))], shift=(s + 0.08, 0, 0))
    for seg in ("arrive_release", "release", "rise", "park", "settle"):
        _step(mon, seg, shift=(s + 0.08, 0, 0.03))
    return mon.end_step()


def test_a_pinch_that_keeps_the_rule_has_one_window_from_touchdown_to_lift_off_and_no_violation():
    rec = _pinch(_mon(), close_shift=0.002)
    arm = rec["arms"]["left"]
    assert arm["touchdown"]["segment"] == "descend" and arm["liftoff"]["segment"] == "carry"
    assert arm["violation_steps"] == 0 and not any(arm["kinds"].values())
    lower = rec["by_finger_segment"]["left"]["lower"]
    assert lower["descend"]["contact"] == lower["descend"]["allowed"] == 3
    assert lower["arrive_close"]["allowed"] == 4 and lower["close"]["allowed"] == 10 and lower["carry"]["allowed"] == 1
    assert arm["max_drift_m"]["lower"] == pytest.approx(0.002)
    assert arm["max_depth_m"]["lower"] == pytest.approx(0.001)


def test_contact_while_carrying_after_lift_off_is_a_violation():
    arm = _pinch(_mon(), carry_after_liftoff=("carry",))
    rec = arm["by_finger_segment"]["left"]["lower"]["carry"]
    assert arm["arms"]["left"]["kinds"]["while_carrying"] == 1 and rec["while_carrying"] == 1
    assert rec["allowed"] == 1  # the step before lift-off


@pytest.mark.parametrize("seg", ["arrive_release", "release", "rise"])
def test_contact_at_the_place_is_a_violation(seg):
    rec = _pinch(_mon(), place=(seg,))
    assert rec["arms"]["left"]["kinds"]["at_place"] == 1
    assert rec["by_finger_segment"]["left"]["lower"][seg]["at_place"] == 1


def test_a_tip_3_2_mm_deep_is_a_violation_and_3_0_mm_is_not():
    rec = _pinch(_mon(), depth=0.0032)
    arm = rec["arms"]["left"]
    assert arm["kinds"]["depth_over_3mm"] > 0 and arm["max_depth_m"]["lower"] == pytest.approx(0.0032)
    assert rec["by_finger_segment"]["left"]["lower"]["close"]["depth_over_3mm"] == 10
    assert _pinch(_mon(), depth=0.003)["arms"]["left"]["violation_steps"] == 0  # "up to 3 mm", no tolerance


def test_a_6_mm_slide_during_the_close_is_a_violation_and_4_9_mm_is_not():
    rec = _pinch(_mon(), close_shift=0.006)
    arm = rec["arms"]["left"]
    assert arm["kinds"]["drift_over_5mm"] > 0 and arm["max_drift_m"]["lower"] == pytest.approx(0.006)
    assert rec["by_finger_segment"]["left"]["lower"]["close"]["drift_over_5mm"] > 0
    assert _pinch(_mon(), close_shift=0.0049)["arms"]["left"]["violation_steps"] == 0


def test_the_drift_follows_the_touching_point_of_the_tip_not_the_contact_points_jump():
    """A box rocking from one edge onto the other makes its contact jump without sliding: no drift (decision 047)."""
    mon = _mon()
    mon.begin_step(["left"])
    _step(mon, "descend", [(LOWER, (-0.002, 0.0, 0.0))])
    _step(mon, "close", [(LOWER, (0.002, 0.0, 0.0))])  # the other edge, 4 mm away, the body unmoved
    _step(mon, "close", [(LOWER, (0.009, 0.0, 0.0))])  # a point 11 mm away on an unmoved body: still no slide
    rec = mon.end_step()
    assert rec["arms"]["left"]["max_drift_m"]["lower"] == pytest.approx(0.0) and rec["arms"]["left"]["violation_steps"] == 0


def test_each_finger_has_its_own_touchdown():
    mon = _mon()
    mon.begin_step(["left"])
    _step(mon, "descend", [(LOWER, (0.0, 0.0, 0.0))])
    _step(mon, "close", [(LOWER, (0.0, 0.0, 0.0))], shift=(0.0, 0, 0))
    # the upper tip touches down only now, 4 mm farther on: its drift counts from here
    _step(mon, "close", [(LOWER, (0.0, 0.0, 0.0)), (UPPER, (0.05, 0.0, 0.0))])
    rec = mon.end_step()
    arm = rec["arms"]["left"]
    assert arm["finger_touchdown"]["lower"]["segment"] == "descend" and arm["finger_touchdown"]["upper"]["segment"] == "close"
    assert arm["max_drift_m"]["upper"] == pytest.approx(0.0)


def test_contact_outside_the_window_and_by_a_waiting_arm_and_by_a_non_tip_geom_are_violations():
    mon = _mon()
    mon.begin_step(["left"])
    _step(mon, "approach", [(LOWER, (0.0, 0.0, 0.0))])  # before the descend
    _step(mon, "close", side="right", contacts=[(20, (0.0, 0.0, 0.0))])  # the waiting arm
    _step(mon, "descend", nontip=["left_upper_post"])  # decision 047: the post is not a tip
    rec = mon.end_step()
    assert rec["by_finger_segment"]["left"]["lower"]["approach"]["outside_window"] == 1
    assert rec["by_finger_segment"]["right"]["lower"]["close"]["outside_window"] == 1
    assert rec["by_finger_segment"]["left"]["non_tip"]["descend"]["non_tip"] == 1
    assert rec["arms"]["left"]["kinds"]["non_tip"] == 1 and rec["arms"]["left"]["violation_steps"] == 2
    mon.update("start_settle", "left", [(LOWER, np.zeros(3))], {LOWER: (np.zeros(3), I3), UPPER: (np.zeros(3), I3)},
               {"lower": 0.0, "upper": 0.0}, [])  # between steps: no window
    out = mon.result()
    assert out["between_steps"]["by_finger_segment"]["left"]["lower"]["start_settle"]["outside_window"] == 1
    assert out["violation_steps"] == 3 + 1 and not out["ok"]


# -- the runtime count in the scene -------------------------------------------------------------------------------


def _press(sc, depth_m: float, tilt: float = 90):
    kin = MO.Kinematics()
    g, r = MO.frame_for(np.array(PICK), -depth_m, 0.0, tilt)
    res = kin.ik["left"].solve(MO.tip_of(g, r), r, q_init=sc.park["left"])
    assert res.success
    sc.set_arm("left", np.r_[res.q, 0.0])
    mujoco.mj_forward(sc.model, sc.data)


def test_the_episode_counts_the_rule_every_physics_step_from_the_scenes_contacts(setup):
    cfg, script, mesh = setup
    sc = build_arm_scene(mesh, cfg)
    _press(sc, 0.0)
    ep = EP.FullArmEpisode(sc, script)
    ep.pinch.begin_step(["left"])
    assert ep.hold(0.1, "t:release")  # tips on the table at the place, no window: a violation
    rec = ep.pinch.end_step()
    assert rec["by_finger_segment"]["left"]["lower"]["release"]["at_place"] > 0
    ep.pinch.begin_step(["left"])
    assert ep.hold(0.1, "t:descend") and ep.hold(0.1, "t:carry")  # touchdown, then still down: in the window
    rec = ep.pinch.end_step()
    arm = rec["arms"]["left"]
    assert arm["touchdown"]["segment"] == "descend" and arm["liftoff"] is None
    assert rec["by_finger_segment"]["left"]["lower"]["carry"]["allowed"] > 0
    assert 0.0005 < arm["max_depth_m"]["lower"] < PR.DEPTH_MAX_M  # the rigid tip point (C2's reading)
    assert arm["max_drift_m"]["lower"] < 0.001
    sc.reset()


def test_the_rigid_tip_points_are_c2s_lower_point_and_the_upper_tips_matching_edge(setup):
    from hardware.gripper import model as M

    cfg, _, mesh = setup
    sc = build_arm_scene(mesh, cfg)
    m, d = sc.model, sc.data
    for s in MO.SIDES:
        pts = PR.rigid_tip_points(m, d, s)
        o, r = sc.jaw_pose(s)
        assert pts["lower"] == pytest.approx(o + r @ np.asarray(M.TIP_POINT_F_M), abs=1e-9)
        # the upper finger's tip face edge toward the lower finger, at the jaw's opening (open: 48 mm)
        assert r.T @ (pts["upper"] - o) == pytest.approx([-0.0095 + 0.048, 0.0, 0.104], abs=1e-9)


def test_an_episode_reports_the_rule_and_its_steps(setup, monkeypatch):
    from training.expert.planner import Planner
    from training.expert.primitive import done

    cfg, script, mesh = setup

    class Done(Planner):
        def next_action(self, xw, steps_taken):
            return done("nothing to do")

    monkeypatch.setattr(EP, "Planner", Done)
    r = EP.run_full_arm_episode(mesh, cfg, script=dataclasses.replace(script, start_settle=0.05, final_settle=0.05))
    pr = r["pinch_rule"]
    assert pr["ok"] and pr["violation_steps"] == 0 and pr["steps"] == []
    assert pr["between_steps"]["physics_steps"] == r["physics_steps"]


# -- the plan check -----------------------------------------------------------------------------------------------


def test_a_top_down_pinch_slides_the_upper_tip_48_mm_on_the_table_and_breaks_the_rule(ex):
    """Top-down the upper tip lies on the tip plane, so it slides the whole 48 mm closing travel across the table. At
    85 deg it touches (within the plan's touch band, the IK's 0.5 mm) for the last 4.2 mm of travel only, but the upper
    post, not a tip (decision 047), comes 4.8 mm over the table when the jaw closes: inside decision 006's 5 mm table
    margin, which the post had been let through as a "finger" geom. At 80 deg the rule holds."""
    assert PR.PLAN_TOUCH_M == 0.0005
    v = ex.kin.jaw_rule("left", *MO.frame_for(np.array(PICK), 0.0, 0.0, 90))
    assert v["kind"] == "drift_over_5mm" and v["finger"] == "upper" and v["value_m"] > 0.045
    v = ex.kin.jaw_rule("left", *MO.frame_for(np.array(PICK), 0.0, 0.0, 85))
    assert v["kind"] == "non_tip" and v["geom"] == "upper_post" and 0.0045 < v["value_m"] < 0.005
    assert ex.kin.jaw_rule("left", *MO.frame_for(np.array(PICK), 0.0, 0.0, 80)) is None
    drift = {t: ex.kin.jaw_close_drift("left", *MO.frame_for(np.array(PICK), 0.0, 0.0, t)) for t in (90, 85, 80)}
    assert drift[90]["upper"] == pytest.approx(0.048, abs=1e-4) and drift[90]["lower"] == 0.0
    assert 0.004 < drift[85]["upper"] < 0.0045 and 0.001 < drift[80]["upper"] < 0.0015
    low = {t: ex.kin.jaw_clearance("left", *MO.frame_for(np.array(PICK), 0.0, 0.0, t))["upper_post"] for t in (90, 85, 80)}
    assert low[90] == pytest.approx(0.004, abs=2e-4) and low[85] < 0.005 <= low[80]


def test_the_reachable_pinch_plans_at_a_tilt_whose_tips_keep_the_rule(ex):
    plan = ex.plan(_act(), _start(ex))
    assert plan.ok, plan.infeasible
    arm = plan.arms["left"]
    assert arm.tilt_deg < 85
    rule = plan.pinch["left"]
    assert rule["ok"] and rule["max_drift_m"]["upper"] <= PR.DRIFT_MAX_M and rule["max_drift_m"]["lower"] <= PR.DRIFT_MAX_M
    assert rule["touchdown"]["segment"] == "descend" and rule["liftoff"]["segment"] == "carry"
    assert any(t.get("pinch") for t in arm.tried if t["stage"] == "pick")  # 90 and 85 deg were refused by the rule


def test_a_step_whose_tips_cannot_keep_the_rule_is_infeasible_with_a_reason_the_planner_sees(ex):
    top_down = MO.Executor(ex.script, ex.park, ex.carry_cap_m, kin=ex.kin, tilts_deg=(90,))
    plan = top_down.plan(_act(), _start(ex))
    assert not plan.ok and plan.segments == []
    rep = plan.infeasible
    assert rep["reason"] == "pinch_rule" and rep["arms"] == {"left": "pick"} and rep["kind"] == "drift_over_5mm"
    assert EP.INFEASIBLE_FAILURE["pinch_rule"] == "pinch_rule" and "pinch_rule" in EP.FAILURE_REASONS


def test_the_tips_get_no_table_allowance_outside_the_window(ex):
    """Tips 2 mm above the table: allowed in the descend, the close and the carry, a collision elsewhere."""
    g, r = MO.frame_for(np.array(PICK), 0.002, 0.0, 80)
    res = ex.kin.ik["left"].solve(MO.tip_of(g, r), r, q_init=ex.park["left"])
    assert res.success
    q = {s: np.vstack([np.r_[ex.park[s], 0.0]] * 2) for s in MO.SIDES}
    q["left"] = np.vstack([np.r_[res.q, 0.0]] * 2)
    for name in ("descend", "carry"):
        assert ex._check(MO.Segment(name, q, 1.0))["ok"]
    for name in ("approach", "release", "rise", "park", "park:left"):
        rec = ex._check(MO.Segment(name, q, 1.0))
        assert not rec["ok"] and rec["kind"] == "arm-table"


def _ik_path(ex, pts, tilt, q0):
    out, q = [], q0
    for xy, h in pts:
        g, r = MO.frame_for(np.array(xy), h, 0.0, tilt)
        res = ex.kin.ik["left"].solve(MO.tip_of(g, r), r, q_init=q)
        assert res.success
        q = res.q
        out.append(q)
    return np.array(out)


def test_the_plan_check_refuses_a_carry_that_touches_down_again_or_drags_the_tips(ex):
    tilt = 80
    g, r = MO.frame_for(np.array(PICK), 0.0, 0.0, tilt)
    q_grasp = ex.kin.ik["left"].solve(MO.tip_of(g, r), r, q_init=ex.park["left"]).q
    descend = _ik_path(ex, [(PICK, h) for h in (0.04, 0.02, 0.01, 0.005, 0.0)], tilt, q_grasp)
    x0 = PICK[0]
    up_and_down = _ik_path(ex, [((x0, 0), 0.0), ((x0 + 0.005, 0), 0.01), ((x0 + 0.02, 0), 0.02), ((x0 + 0.04, 0), 0.0),
                               ((x0 + 0.05, 0), 0.01)], tilt, descend[-1])
    v = ex.pinch_check("left", descend, up_and_down)
    assert not v["ok"] and v["violation"]["kind"] == "while_carrying"
    drag = _ik_path(ex, [((x0 + dx, 0), 0.0) for dx in (0.0, 0.002, 0.004, 0.006)] + [((x0 + 0.01, 0), 0.02)], tilt,
                    descend[-1])
    v = ex.pinch_check("left", descend, drag)
    # dragged in the carry, the tips are still down when the grasp point has moved 5 mm: contact while carrying
    # (decision 047's review reading closes the window there, before the 6 mm drift is read)
    assert not v["ok"] and v["violation"]["kind"] == "while_carrying" and v["carry_bound"]["segment"] == "carry"
    assert 0.004 < v["max_drift_m"]["lower"] <= 0.005
    lift = _ik_path(ex, [((x0, 0), h) for h in (0.0, 0.005, 0.01, 0.02)], tilt, descend[-1])
    assert ex.pinch_check("left", descend, lift)["ok"]


# -- the jaw's speed (Connor's answer 13) -------------------------------------------------------------------------


def test_no_physics_step_commands_the_jaw_faster_than_the_servos_no_load_speed(setup, monkeypatch):
    """A jaw move whose time is not a whole number of 5 ms steps: rounding the step count down would command the jaw
    faster than the cap (the code before decision 048 rounded to nearest)."""
    cfg, script, mesh = setup
    sc = build_arm_scene(mesh, cfg)
    ep = EP.FullArmEpisode(sc, script)
    dt = sc.model.opt.timestep
    cap = MO.grip_speed_m_s()
    delta = 162.3 * dt * cap  # 162.3 steps at the cap
    q = {s: np.array([np.r_[sc.park[s], 0.0], np.r_[sc.park[s], delta if s == "left" else 0.0]]) for s in MO.SIDES}
    seg = MO.Segment("close", q, MO.ramp_time(q, MO.speed_caps()), "ramp", "both")
    jaw = []
    monkeypatch.setattr(ep, "step_physics", lambda n, phase: jaw.append(float(sc.data.ctrl[sc.arms["left"].act[6]])) or True)
    assert ep.run_segment(seg, ["left"], "t")
    v = np.abs(np.diff([0.0] + jaw)) / dt
    assert v.max() <= cap * (1 + 1e-12) and jaw[-1] == pytest.approx(delta)
    assert len(jaw) == seg.n_steps(dt) == 163


def test_the_close_and_the_release_take_the_jaws_48_mm_at_the_no_load_speed(ex):
    plan = ex.plan(_act(), _start(ex))
    dt = 0.005
    for seg in plan.segments:
        if seg.name in ("close", "release"):
            assert seg.duration == pytest.approx(0.048 / MO.grip_speed_m_s())  # 0.814 s
            assert seg.n_steps(dt) == math.ceil(0.048 / MO.grip_speed_m_s() / dt) == 163  # 0.815 s
            jaw = np.array([seg.at(seg.duration * k / seg.n_steps(dt))["left"][6] for k in range(seg.n_steps(dt) + 1)])
            assert np.abs(np.diff(jaw)).max() / dt <= MO.grip_speed_m_s() * (1 + 1e-12)
        else:  # no other segment moves the jaw
            w = seg.q["left"][:, 6]
            assert np.ptp(w) == 0.0


# -- non-finite inputs (PR #36's review) ---------------------------------------------------------------------------


def test_a_non_finite_start_is_refused_with_a_reason(ex):
    start = _start(ex)
    start["left"] = start["left"].copy()
    start["left"][6] = math.nan  # a NaN jaw gave ok=True with NaN in every segment
    plan = ex.plan(_act(), start)
    assert not plan.ok and plan.segments == []
    assert plan.infeasible["reason"] == "non_finite" and plan.infeasible["what"] == "start"
    assert plan.infeasible["arm"] == "left"
    start["left"][6] = 0.0
    start["right"] = np.r_[ex.park["right"][:5], math.inf, 0.0]
    assert ex.plan(_act(), start).infeasible["arm"] == "right"


@pytest.mark.parametrize("field, value", [("pick", (math.nan, 0.0)), ("place", (-0.15, math.inf)), ("yaw", math.nan),
                                          ("lift", math.nan)])
def test_a_non_finite_target_is_refused_with_a_reason(ex, field, value):
    kw = {"act": True, "pick": PICK, "yaw": 0.0, "mode": "pinch", "place": (-0.15, 0.0), "lift": 0.02, field: value}
    act = Action({"left": ArmAction(**kw), "right": ArmAction()}, label="t")
    plan = ex.plan(act, _start(ex))
    assert not plan.ok and plan.infeasible["reason"] == "non_finite" and plan.infeasible["what"] == "target"
    assert plan.infeasible["arm"] == "left" and plan.infeasible["field"] == field
    rep = ex.arm_plan("left", kw["pick"], kw["place"], kw["yaw"], kw["lift"])
    assert rep["reason"] == "non_finite"


def test_a_non_finite_duration_is_refused_with_a_reason(ex):
    nan_rise = MO.Executor(dataclasses.replace(ex.script, rise_time=math.nan), ex.park, ex.carry_cap_m, kin=ex.kin)
    plan = nan_rise.plan(_act(), _start(ex))
    assert not plan.ok and plan.infeasible["reason"] == "non_finite"
    assert plan.infeasible["what"] == "duration" and plan.infeasible["segment"] == "rise"


def test_the_planner_hears_of_a_non_finite_step_and_the_episode_names_it(ex):
    class Hook:
        heard: list = []

        def step_infeasible(self, action, report):
            self.heard.append(report)
            return None

    start = _start(ex)
    start["left"] = np.r_[ex.park["left"], math.nan]
    plan = ex.plan(_act(), start)
    hp = Hook()
    a, p, reps, _ = EP.replan_infeasible(hp, ex, _act(), plan, start, 1)
    assert hp.heard and hp.heard[0]["reason"] == "non_finite" and reps[-1]["reason"] == "non_finite"
    assert EP.INFEASIBLE_FAILURE["non_finite"] == "non_finite" and "non_finite" in EP.FAILURE_REASONS
    r = {"metric": {"success": False}, "infeasible": reps[-1], "steps": []}
    assert EP.failure_reason(r) == "non_finite"


# -- where "carrying" starts (decision 047's reading added in review) --------------------------------------------------


def test_a_tip_still_down_when_the_carry_has_moved_the_grasp_point_5_mm_is_contact_while_carrying():
    """Decision 047: lift-off must come before the carry's commanded path has moved the grasp point 5 mm horizontally;
    a tip still on the table at or after that step is contact while carrying, even with no drift."""
    mon = _mon()
    mon.begin_step(["left"])
    c = [(LOWER, (0.0, 0.0, 0.0))]
    _step(mon, "descend", c)
    _step(mon, "close", c)
    _step(mon, "carry", c)  # in the window: the commanded grasp point has not moved 5 mm yet
    mon.update("carry", "left", [(LOWER, np.zeros(3))], {LOWER: (np.array([0, 0, 0.01]), I3), UPPER: (np.zeros(3), I3)},
               {"lower": 0.001, "upper": 0.0}, [], carrying=True)
    _step(mon, "carry")
    rec = mon.end_step()
    arm = rec["arms"]["left"]
    assert arm["kinds"]["while_carrying"] == 1 and arm["kinds"]["drift_over_5mm"] == 0
    assert arm["liftoff"] is None and arm["carry_bound"]["segment"] == "carry"
    assert rec["by_finger_segment"]["left"]["lower"]["carry"]["allowed"] == 1


def test_the_plan_marks_where_the_carry_has_moved_the_grasp_point_5_mm_and_the_episode_reads_the_same_step(ex, setup,
                                                                                                            monkeypatch):
    plan = ex.plan(_act(), _start(ex))
    carry = next(s for s in plan.segments if s.name == "carry")
    s5 = carry.carry_start["left"]
    assert 0.0 < s5 < 1.0 and "right" not in carry.carry_start

    def gp(s):
        q = carry.at_s(s)["left"][:6]
        o, r = ex.kin.fk_origin("left", q)
        return o + r @ np.asarray(MO.GRASP_POINT_F)

    d = lambda s: float(np.hypot(*(gp(s) - gp(0.0))[:2]))  # noqa: E731
    assert d(s5) == pytest.approx(PR.CARRY_START_M, abs=5e-4) and d(0.9 * s5) < PR.CARRY_START_M
    cfg, script, mesh = setup
    sc = build_arm_scene(mesh, cfg)
    ep = EP.FullArmEpisode(sc, script)
    seen = []
    monkeypatch.setattr(ep, "step_physics", lambda n, phase: seen.append(ep.carrying["left"]) or True)
    assert ep.run_segment(carry, ["left"], "t")
    dt = sc.model.opt.timestep
    n = carry.n_steps(dt)
    want = [carry.s_at(carry.duration * k / n) >= s5 for k in range(1, n + 1)]
    assert seen == want and any(want) and not all(want)
    assert ep.carrying == {"left": False, "right": False}  # reset after the segment


def test_a_pick_the_arm_cannot_descend_to_at_any_tilt_is_an_ik_failure_not_the_rules(ex):
    """The reason pinch_rule means the rule refused a pick the old search would have taken (a pre-grasp with a clear
    descent). Seed 1000's third step in 20261206-065817-D-expert-dev, the left hem corner: no tilt has such a descent
    (20261207-072854-D-executor-audit: stage pick), though its 90 deg grasp pose alone has an IK solution."""
    pick, yaw = (-0.10601807842169836, -0.25735002328531265), 1.1513849592436844
    rep = ex.arm_plan("left", pick, (-0.06504461993027355, 0.26898864135203226), yaw, 0.21117242781877446)
    assert isinstance(rep, dict) and rep["reason"] == "ik" and rep["stage"] == "pick"
    refused = [t for t in rep["tried"] if t["stage"] == "pick" and t.get("pinch")]
    assert refused and not any(t["feasible_without_rule"] for t in refused)
    # the tests' pinch: 90 deg would have been taken without the rule
    top = MO.Executor(ex.script, ex.park, ex.carry_cap_m, kin=ex.kin, tilts_deg=(90,))
    rep = top.arm_plan("left", PICK, (-0.15, 0.0), 0.0, 0.02)
    assert rep["reason"] == "pinch_rule" and rep["tried"][0]["feasible_without_rule"]
