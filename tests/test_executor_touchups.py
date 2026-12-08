"""Expert v2's executor touch-ups (decision 051, section 1): the lift-off reading, the upper post's margin refusal as its
own kind with the margin a parameter of the executor, plan_step's order of checks and the carry search's stage.

Each test failed on training/executor at d51d865 (the code before decision 051), except the guard that a re-touch once
carrying has started stays contact while carrying."""

from __future__ import annotations

import math

import numpy as np
import pytest

from training.cloth import scripted_fold as sf
from training.cloth import sweep
from training.executor import episode as EP
from training.executor import motion as MO
from training.executor import pinch as PR
from training.executor.scene import park_q
from training.expert.primitive import Action, ArmAction

PICK = (-0.2, 0.0)  # the left arm's reachable pinch of tests/test_executor_motion.py


@pytest.fixture(scope="module")
def ex():
    cfg, script = sweep.candidate(sweep.TRAINING_CLOTH)
    return MO.Executor(script, park_q(), sf.max_carry_distance(cfg, script))


def _start(ex) -> dict:
    return {s: np.r_[ex.park[s], 0.0] for s in MO.SIDES}


# -- (a) lift-off: the last step with tip contact before carrying starts (decision 051, in Connor's place) ------------

LOWER, UPPER = 10, 11
I3 = np.eye(3)
X = np.array([1.0, 0.0, 0.0])


def _mon(**kw) -> PR.PinchRuleMonitor:
    return PR.PinchRuleMonitor({"left": {LOWER: "lower_wedge_grip", UPPER: "upper_tip"},
                                "right": {20: "lower_wedge_grip", 21: "upper_tip"}}, **kw)


def _step(mon, seg, contacts=(), shift=(0.0, 0.0, 0.0), depth=0.001, carrying=False):
    sh = np.asarray(shift, float)
    poses = {LOWER: (np.array([0.0, 0.0, 0.01]) + sh, I3), UPPER: (np.array([0.05, 0.0, 0.01]) + sh, I3)}
    return mon.update(seg, "left", [(g, np.asarray(p, float)) for g, p in contacts], poses,
                      {"lower": depth, "upper": depth}, [], carrying, axis=X)


def _retouch(mon, dx=0.001, depth=0.001, carrying_at_retouch=False):
    """Touchdown, the close, a one-step gap in the carry, a re-touch dx from the touchdown spot, then the carry."""
    mon.begin_step(["left"])
    c = [(LOWER, (0.0, 0.0, 0.0))]
    _step(mon, "descend", c)
    for _ in range(3):
        _step(mon, "close", c)
    _step(mon, "carry", c)  # still down, the grasp point not yet 5 mm on
    _step(mon, "carry", shift=(0.0, 0.0, 0.001))  # a one-step gap
    _step(mon, "carry", [(LOWER, (dx, 0.0, 0.0))], shift=(dx, 0.0, 0.0), depth=depth, carrying=carrying_at_retouch)
    _step(mon, "carry", shift=(dx, 0.0, 0.002))  # off again
    for _ in range(3):
        _step(mon, "carry", shift=(0.02, 0.0, 0.02), carrying=True)  # now carrying, the tips in the air
    for seg in ("arrive_release", "release", "rise"):
        _step(mon, seg, shift=(0.08, 0.0, 0.03))
    return mon.end_step()


def test_a_retouch_at_the_pick_spot_before_carrying_within_the_limits_is_part_of_the_pick():
    rec = _retouch(_mon(), dx=0.001)
    arm = rec["arms"]["left"]
    assert arm["violation_steps"] == 0 and not any(arm["kinds"].values())
    # lift-off: the last contact before carrying starts was the re-touch (step 6); the first step without it is 7
    assert arm["liftoff"] == {"segment": "carry", "step": 7} and arm["retouches"] == 1
    assert rec["by_finger_segment"]["left"]["lower"]["carry"]["allowed"] == 2


@pytest.mark.parametrize("dx, depth", [(0.006, 0.001), (0.001, 0.0035)])
def test_a_retouch_before_carrying_beyond_the_drift_or_depth_limit_is_contact_while_carrying(dx, depth):
    rec = _retouch(_mon(), dx=dx, depth=depth)
    arm = rec["arms"]["left"]
    assert arm["kinds"]["while_carrying"] == 1 and arm["violation_steps"] == 1
    assert arm["kinds"]["drift_over_5mm"] == 0 and arm["kinds"]["depth_over_3mm"] == 0
    assert arm["liftoff"] == {"segment": "carry", "step": 5} and arm["retouches"] == 0
    v = arm["violations"][0]
    assert v["kind"] == "while_carrying" and v["retouch"]["drift_m"] == pytest.approx(dx)
    assert v["retouch"]["depth_m"] == pytest.approx(depth)


def test_a_retouch_once_carrying_has_started_is_contact_while_carrying_even_at_the_pick_spot():
    rec = _retouch(_mon(), dx=0.001, carrying_at_retouch=True)
    arm = rec["arms"]["left"]
    assert arm["kinds"]["while_carrying"] == 1 and arm["liftoff"] == {"segment": "carry", "step": 5}


def test_the_earlier_reading_is_kept_for_the_recount_and_counts_the_same_retouch_as_while_carrying():
    rec = _retouch(_mon(retouch=False), dx=0.001)
    arm = rec["arms"]["left"]
    assert arm["kinds"]["while_carrying"] == 1 and arm["liftoff"] == {"segment": "carry", "step": 5}
    assert PR.PinchRuleMonitor({"left": {}}).retouch is True  # the reading in force


def test_the_plan_check_reads_lift_off_the_same_way():
    """pinch.walk on a synthetic jaw: the tip leaves the table, touches again 2 mm on (the grasp point not yet 5 mm
    from the close), then leaves: one pick under decision 051's reading, contact while carrying under the earlier one."""
    box = np.array([[x, y, z] for x in (-0.001, 0.001) for y in (-0.001, 0.001) for z in (0.0, 0.002)])
    tips = {"lower_wedge_grip": (box, False)}
    rigid = {"lower": (np.zeros(3), False), "upper": (np.array([0.0, 0.0, 0.01]), True)}
    path = [("descend", (0, 0, 0.01)), ("descend", (0, 0, 0.0))] + [("close", (0, 0, 0.0))] * 3
    path += [("carry", (0.001, 0, 0.002)), ("carry", (0.002, 0, 0.0)), ("carry", (0.003, 0, 0.003)),
             ("carry", (0.006, 0, 0.01)), ("carry", (0.03, 0, 0.03))]
    states = [(seg, np.array(o, float), I3, 0.0) for seg, o in path]
    rec = PR.walk(tips, rigid, states, grasp_f=np.zeros(3))
    assert rec["ok"] and rec["retouches"] == 1 and rec["liftoff"]["step"] == 7
    old = PR.walk(tips, rigid, states, grasp_f=np.zeros(3), retouch=False)
    assert not old["ok"] and old["violation"]["kind"] == "while_carrying"


def test_the_episode_counts_both_readings_on_the_same_contacts():
    """The exercise re-count (decision 051): the episode's monitor is the rule in force; a second monitor with the
    earlier reading sees the same contacts, so the before / after counts come from one run."""
    assert EP.PINCH_READINGS == {"rule": True, "answer_a_liftoff": False}


# -- (b) the upper post's planning margin: its own kind, the margin a parameter of the executor ---------------------


def test_the_posts_margin_refusal_is_reported_as_post_margin(ex):
    top_down = MO.Executor(ex.script, ex.park, ex.carry_cap_m, kin=ex.kin, tilts_deg=(90,))
    rep = top_down.arm_plan("left", PICK, (-0.15, 0.0), 0.0, 0.02)
    assert rep["refusal"] == "post_margin" and rep["margin_m"] == pytest.approx(0.005)
    assert rep["violation"]["refusal"] == "post_margin" and rep["refusals"] == {"post_margin": 1}
    r = {"metric": {"success": False}, "steps": [], "ok": True, "infeasible": rep}
    assert EP.failure_reason(r) == "post_margin" and "post_margin" in EP.FAILURE_REASONS


def test_the_post_margin_defaults_to_decision_006s_table_margin_and_is_the_executors():
    from training.kinematics.collision import ARM_TABLE_MARGIN_M

    assert MO.POST_MARGIN_M == ARM_TABLE_MARGIN_M == 0.005
    assert MO.config()["post_margin_m"] == 0.005


@pytest.fixture(scope="module")
def relaxed():
    cfg, script = sweep.candidate(sweep.TRAINING_CLOTH)
    return MO.Executor(script, park_q(), sf.max_carry_distance(cfg, script), post_margin_m=0.0035, tilts_deg=(90,))


def test_a_relaxed_post_margin_lets_the_top_down_pinch_plan_and_check(relaxed):
    """At 3.5 mm the post (4.0 mm over the table, jaw closed, top-down) passes both the jaw rule and the pre-run check."""
    assert relaxed.kin.jaw_rule("left", *MO.frame_for(np.array(PICK), 0.0, 0.0, 90)) is None
    plan = relaxed.plan(Action({"left": ArmAction(True, PICK, 0.0, "pinch", (-0.15, 0.0), 0.02),
                                "right": ArmAction()}, label="t"), _start(relaxed))
    assert plan.ok, plan.infeasible
    assert plan.arms["left"].tilt_deg == 90


def test_the_post_margin_only_moves_the_post_and_only_widens(relaxed, ex):
    """Every other geom keeps decision 006's 5 mm; anything feasible at 5 mm stays feasible at 3.5 mm."""
    chk_d, chk_r = ex.kin.check["open"], relaxed.kin.check["open"]
    post = {g for s in MO.SIDES for g in relaxed.kin.post_geoms["open"][f"{s}_"]}
    assert len(post) == 2 and chk_r.table_margin == chk_d.table_margin == 0.005
    assert set(chk_r.geom_table_margins) == post and set(chk_r.geom_table_margins.values()) == {0.0035}
    assert not chk_d.geom_table_margins or set(chk_d.geom_table_margins.values()) == {0.005}
    for tilt in (85, 80, 75):
        g, r = MO.frame_for(np.array(PICK), 0.0, 0.0, tilt)
        if ex.kin.jaw_rule("left", g, r) is None:
            assert relaxed.kin.jaw_rule("left", g, r) is None


# -- (c) plan_step validates before it calls a scoop unsupported (PR #36's review) ---------------------------------------


@pytest.mark.parametrize("bad", [{"lift": 0.9}, {"pick": (0.1,)}])
def test_a_malformed_scoop_is_refused_as_any_malformed_step_before_it_is_called_unsupported(ex, bad):
    kw = {"act": True, "pick": PICK, "yaw": 0.0, "mode": "scoop", "place": (-0.15, 0.0), "lift": 0.02, **bad}
    act = Action({"left": ArmAction(**kw), "right": ArmAction()}, label="scoop")
    with pytest.raises(ValueError):
        EP.plan_step(ex, act, _start(ex))


def test_a_non_finite_scoop_is_reported_non_finite_not_unsupported(ex):
    act = Action({"left": ArmAction(True, PICK, math.nan, "scoop", (-0.15, 0.0), 0.02), "right": ArmAction()},
                 label="scoop")
    plan = EP.plan_step(ex, act, _start(ex))
    assert not plan.ok and plan.infeasible["reason"] == "non_finite" and plan.infeasible["field"] == "yaw"


# -- (c) the carry search's stage: the furthest any candidate reached (PR #39's review, motion.py:757/767) -------------

PLACE = (-0.15, 0.0)


def _kind(gs) -> str:
    a, b = np.asarray(gs[0]), np.asarray(gs[-1])
    if np.allclose(a[:2], PICK, atol=1e-9) and np.allclose(b[:2], PLACE, atol=1e-9):
        return "carry"
    if np.allclose(a[:2], PLACE, atol=1e-9) and b[2] > a[2]:
        return "rise"
    return "other"


def test_the_carry_search_names_the_furthest_stage_reached_and_counts_every_one(ex, monkeypatch):
    """Every rise fails on the slerp and apex carries, and no joint-space carry solves: "rise", with each stage
    counted (the joint-space failures were not counted at all)."""
    real = ex._follow
    monkeypatch.setattr(ex, "_follow", lambda side, q0, gs, rs: None if _kind(gs) == "rise" else real(side, q0, gs, rs))
    monkeypatch.setattr(ex, "_joint_carry", lambda *a, **k: None)
    rep = ex.arm_plan("left", PICK, PLACE, 0.0, 0.02)
    assert isinstance(rep, dict) and rep["reason"] == "ik" and rep["stage"] == "rise"
    assert rep["stages"]["rise"] >= 1 and rep["stages"]["joint_carry"] >= 1 and "pinch_rule" not in rep["stages"]
    monkeypatch.setattr(ex, "_follow", lambda side, q0, gs, rs: None if _kind(gs) == "carry" else real(side, q0, gs, rs))
    rep = ex.arm_plan("left", PICK, PLACE, 0.0, 0.02)
    assert rep["reason"] == "ik" and rep["stage"] == "carry" and set(rep["stages"]) == {"carry", "joint_carry"}


def test_a_carry_the_rule_refused_is_not_hidden_by_a_later_candidates_table_failure(ex, monkeypatch):
    """The first carry passes every check but the pinch rule; the next ones hit the table; no joint-space carry
    solves. The report used to say ik / table (the last stage set); the rule refused the step: pinch_rule."""
    real_clear = ex._clear
    n = {"closed": 0}

    def clear(side, path, jaw, window=True, allowed=None):
        if jaw == "closed":
            n["closed"] += 1
            return None if n["closed"] == 1 else "table"
        return real_clear(side, path, jaw, window, allowed)

    bad = {"ok": False, "violation": {"kind": "while_carrying", "finger": "lower", "value_m": None}}
    monkeypatch.setattr(ex, "_clear", clear)
    monkeypatch.setattr(ex, "pinch_check", lambda *a, **k: dict(bad))
    monkeypatch.setattr(ex, "_joint_carry", lambda *a, **k: None)
    rep = ex.arm_plan("left", PICK, PLACE, 0.0, 0.02)
    assert rep["reason"] == "pinch_rule" and rep["stage"] == "carry" and rep["kind"] == "while_carrying"
    assert rep["stages"]["pinch_rule"] == 1 and rep["stages"]["table"] >= 1 and rep["stages"]["joint_carry"] >= 1
    assert MO.CARRY_STAGE_RANK == {"carry": 0, "joint_carry": 0, "rise": 1, "table": 2, "self": 2, "pinch_rule": 3}


@pytest.mark.parametrize("bad", [0.006, -0.001, float("nan")])
def test_the_post_margin_can_only_widen_what_decision_006_allows(bad):
    with pytest.raises(ValueError):
        MO.Kinematics(post_margin_m=bad)
