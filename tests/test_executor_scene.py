"""The full-arm cloth scene and its attachment grasp (training/executor/scene.py, grasp.py, episode.py; decision 045).
A coarse garment (300 vertices) keeps it short; the cloth's material and solver are the training cloth's."""

from __future__ import annotations

import dataclasses
import math

import mujoco
import numpy as np
import pytest

from training.cloth import scripted_fold as sf
from training.cloth import sweep
from training.cloth.scene import build_scene
from training.executor import episode as EP
from training.executor import jaw as J
from training.executor import motion as MO
from training.executor.grasp import ArmAttachmentGrasp
from training.executor.scene import ARM_CONTYPE, SIDES, build_arm_scene


@pytest.fixture(scope="module")
def setup():
    cfg, script = sweep.candidate(sweep.TRAINING_CLOTH)
    mc = dataclasses.replace(sweep.candidate_mesh(sweep.TRAINING_CLOTH), target_vertices=300)
    mesh = sf.seeded_garment(1000, tuck=False, mesh_config=mc)
    return cfg, script, mesh, build_arm_scene(mesh, cfg)


def test_the_cloth_part_is_the_floating_scene(setup):
    cfg, _, mesh, sc = setup
    fl = build_scene(mesh, cfg)
    m, f = sc.model, fl.model
    assert m.opt.timestep == f.opt.timestep == cfg.timestep and m.opt.solver == f.opt.solver
    assert m.nflex == f.nflex and sc.cloth.n_vertices == fl.n_vertices
    assert np.allclose(sc.positions(), fl.positions())


def test_arms_never_collide_with_the_cloth_and_do_with_the_table(setup):
    sc = setup[3]
    m = sc.model
    table = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table")
    for s in SIDES:
        for g in sc.arms[s].geoms:
            assert m.geom_contype[g] == ARM_CONTYPE
            for f in range(m.nflex):
                assert not (m.geom_contype[g] & m.flex_conaffinity[f]) and not (m.flex_contype[f] & m.geom_conaffinity[g])
            for v in sc.cloth.vert_body[:20]:
                for gv in range(m.body_geomadr[v], m.body_geomadr[v] + m.body_geomnum[v]):
                    assert not (m.geom_contype[g] & m.geom_conaffinity[gv]) and not (m.geom_contype[gv] & m.geom_conaffinity[g])
            assert m.geom_contype[g] & m.geom_conaffinity[table] or m.geom_contype[table] & m.geom_conaffinity[g]


def test_attachment_slots_are_on_each_arms_jaw(setup):
    sc = setup[3]
    for s in SIDES:
        assert sc.cloth.eq_slots[s] and all(int(sc.model.eq_obj1id[e]) == sc.arms[s].jaw_body for e in sc.cloth.eq_slots[s])


def test_arms_hold_park_without_contact(setup):
    _, script, _, sc = setup
    sc.reset()
    ep = EP.FullArmEpisode(sc, script)
    q0 = {s: sc.arm_q(s) for s in SIDES}
    assert ep.hold(0.25, "hold")
    for s in SIDES:
        assert np.abs(sc.arm_q(s)[:6] - q0[s][:6]).max() < 5e-3
    assert ep.contacts["arm_arm_steps"] == 0 and ep.contacts["arm_table_nonfinger_steps"] == 0
    assert ep.contacts["finger_table_steps"] == 0 and ep.contacts["arm_platform_steps"] == 0


def test_the_ik_rig_and_the_scene_agree_on_the_jaw_pose(setup):
    sc = setup[3]
    kin = MO.Kinematics()
    rng = np.random.default_rng(0)
    for s in SIDES:
        lo, hi = kin.lo[s], kin.hi[s]
        for _ in range(3):
            q = lo + (hi - lo) * rng.uniform(size=6)
            sc.set_arm(s, np.r_[q, 0.0])
            mujoco.mj_kinematics(sc.model, sc.data)
            o, r = sc.jaw_pose(s)
            o2, r2 = kin.fk_origin(s, q)
            assert np.allclose(o, o2, atol=1e-9) and np.allclose(r, r2, atol=1e-9)
    sc.reset()


def test_close_attaches_exactly_the_vertices_in_the_jaw_volume_and_release_detaches(setup):
    _, script, mesh, sc = setup
    sc.reset()
    kin = MO.Kinematics()
    g, r = MO.frame_for(np.array([-0.2, 0.0]), 0.0, 0.0, 90)  # inside the body, top-down reachable by the left arm
    res = kin.ik["left"].solve(MO.tip_of(g, r), r, q_init=sc.park["left"])
    assert res.success
    sc.set_arm("left", np.r_[res.q, 0.0])
    mujoco.mj_forward(sc.model, sc.data)
    gr = ArmAttachmentGrasp(sc, independent=False)
    o, rr = sc.jaw_pose("left")
    expect, _ = J.caught(sc.positions(), o, rr, J.cloth_jaw(), J.cloth_jaw().aperture)
    att = gr.close("left")
    n_slots = len(sc.cloth.eq_slots["left"])
    assert len(expect) > 0 and set(att.vertices.tolist()) <= set(expect.tolist())
    assert len(att.vertices) == min(len(expect), n_slots) and att.overflow == max(0, len(expect) - n_slots)
    for e in att.slots:
        assert sc.data.eq_active[e] == 1 and int(sc.model.eq_obj1id[e]) == sc.arms["left"].jaw_body
    gr.set_closure("left", 1.0)
    assert np.allclose(sc.model.eq_data[att.slots, 0], J.cloth_jaw().grip_x)
    gr.release("left")
    assert all(sc.data.eq_active[e] == 0 for e in att.slots)
    sc.reset()


def test_infeasible_steps_go_to_the_planner_hook_and_v1_has_none():
    from training.expert.planner import Planner

    assert not hasattr(Planner, "step_infeasible")

    class P:
        def __init__(self):
            self.got = None

        def step_infeasible(self, action, report):
            self.got = report
            return "next"

    p = P()
    assert EP.report_infeasible(p, None, {"reason": "ik"}) == "next" and p.got == {"reason": "ik"}
    assert EP.report_infeasible(object(), None, {"reason": "ik"}) is None


def test_failure_reasons():
    base = {"metric": {"success": False}, "steps": [], "ok": True, "infeasible": None, "steps_taken": 3, "done": "x"}
    assert EP.failure_reason({**base, "metric": {"success": True}}) is None
    assert EP.failure_reason({**base, "infeasible": {"reason": "ik"}}) == "ik_infeasible"
    assert EP.failure_reason({**base, "infeasible": {"reason": "collision"}}) == "collision"
    assert EP.failure_reason({**base, "ok": False}) == "sim_error"
    assert EP.failure_reason({**base, "steps_taken": 12, "done": None}) == "step_limit"
    assert EP.failure_reason({**base, "steps": [{"missed": ["left"]}]}) == "miss"
    assert EP.failure_reason({**base, "steps": [{"missed": [], "slipped": ["right"]}]}) == "slip"
    assert EP.failure_reason(base) == "unfinished_fold"


def test_the_exercise_step_is_v1s_hem_grasps_moved_inward(setup):
    """Decision 045's executor exercise: v1's own hem-fold grasps (planner code unchanged), each carried
    EXERCISE_SHIFT_M along its grasp yaw, v1's lift rule on that distance."""
    from training.expert.planner import Planner, PlannerConfig

    cfg, _, mesh, _ = setup
    pl = Planner(mesh, cfg, PlannerConfig())
    x = np.asarray(mesh.initial)
    hem = pl.plan_fold(x, ("hem_up",), "hem_up", band=False)
    ex = EP.exercise_action(Planner(mesh, cfg, PlannerConfig()), x)
    assert ex.label == "hem_up:exercise" and ex.acting == hem.acting
    for s in ex.acting:
        a, h = ex.arms[s], hem.arms[s]
        assert a.pick == h.pick and a.yaw == h.yaw and a.mode == "pinch"
        d = np.asarray(a.place) - np.asarray(a.pick)
        assert np.linalg.norm(d) == pytest.approx(EP.EXERCISE_SHIFT_M)
        assert math.atan2(d[1], d[0]) == pytest.approx(a.yaw)
        assert a.lift == pytest.approx(PlannerConfig().lift_ratio * 0.5 * EP.EXERCISE_SHIFT_M)


def test_the_sprung_tips_are_resolved_at_the_cloths_step_and_do_not_chatter_on_the_table(setup):
    """Decision 045: at the cloth's 5 ms step decision 031's 2 g tip (omega*dt 4.1) chattered against the table and
    threw the cloth about; the slide's armature sets omega*dt to FLEX_OMEGA_DT. A jaw pressed 2 mm into the table holds
    its flexure deflection steady."""
    from training.executor.scene import FLEX_OMEGA_DT

    sc = setup[3]
    m = sc.model
    for s in SIDES:
        for ja in sc.arms[s].flex_qadr:
            j = int(np.flatnonzero(m.jnt_qposadr == ja)[0])
            dof = m.jnt_dofadr[j]
            mass = m.body_mass[m.jnt_bodyid[j]] + m.dof_armature[dof]
            assert math.sqrt(m.jnt_stiffness[j] / mass) * m.opt.timestep == pytest.approx(FLEX_OMEGA_DT)
    sc.reset()
    kin = MO.Kinematics()
    g, r = MO.frame_for(np.array([-0.2, 0.0]), -0.002, 0.0, 90)
    res = kin.ik["left"].solve(MO.tip_of(g, r), r, q_init=sc.park["left"])
    assert res.success
    sc.set_arm("left", np.r_[res.q, 0.0])
    mujoco.mj_forward(sc.model, sc.data)
    ep = EP.FullArmEpisode(sc, setup[1])
    q = []
    for _ in range(120):
        assert ep.step_physics(1, "press")
        q.append(sc.data.qpos[sc.arms["left"].flex_qadr].copy())
    q = np.array(q[60:])
    assert q.min() < -5e-4  # the tips are pressed
    assert np.abs(np.diff(q, axis=0)).max() < 5e-4  # no step-to-step chatter (0.18 mm; 3.4 mm with the bare 2 g tip)
    sc.reset()


# -- review round 3 (PR #32) ------------------------------------------------------------------------------------------


def test_the_runtime_finger_set_is_the_plan_checks_both_fingers_upper_post_included(setup):
    """The runtime contact classifier counts as "finger" exactly the geoms the pre-run check lets go 3 mm into the
    table (decision 031's FINGER_GEOMS, motion.FINGER_GEOMS), with the sprung copies where a flexure carries them."""
    from training.executor.scene import FINGER_OF

    sc = setup[3]
    m = sc.model
    for s in SIDES:
        a = sc.arms[s]
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g).removeprefix(f"{s}_").removesuffix("_sprung")
                 for g in a.finger_geoms]
        assert sorted(names) == sorted(MO.FINGER_GEOMS) and "upper_post" in names
        assert a.finger_kind == [FINGER_OF[n] for n in names]
        assert {n for n, k in zip(names, a.finger_kind) if k == "lower"} == {"lower_wedge_grip", "lower_wedge_outer"}
        for g in a.finger_geoms:
            assert m.geom_contype[g] == ARM_CONTYPE and g in a.geoms
    ep = EP.FullArmEpisode(sc, setup[1])
    for s in SIDES:
        up = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{s}_upper_post")
        assert ep._finger[up] and ep._finger_kind[up] == 2


def test_fingertip_table_contacts_are_counted_by_finger_segment_and_geom(setup):
    """A jaw pressed 2 mm into the table (top-down) through a hold: every step's fingertip contact is counted under
    the hold's segment, split by finger, by geom, with the largest normal force; no non-finger geom touches."""
    sc = setup[3]
    sc.reset()
    kin = MO.Kinematics()
    g, r = MO.frame_for(np.array([-0.2, 0.0]), -0.002, 0.0, 90)
    res = kin.ik["left"].solve(MO.tip_of(g, r), r, q_init=sc.park["left"])
    assert res.success
    sc.set_arm("left", np.r_[res.q, 0.0])
    mujoco.mj_forward(sc.model, sc.data)
    ep = EP.FullArmEpisode(sc, setup[1])
    assert ep.hold(0.3, "probe:settle") and ep.segment == "settle"
    c = ep.contacts
    seg = c["finger_table_steps_by_segment"]
    assert set(seg) == {"settle"} and seg["settle"]["any"] > 30
    assert seg["settle"]["lower"] == c["finger_table_steps_by_finger"]["lower"] > 0
    assert seg["settle"]["upper"] == c["finger_table_steps_by_finger"]["upper"]
    assert c["arm_table_nonfinger_steps"] == 0 and c["finger_table_steps"] == seg["settle"]["any"]
    assert c["finger_geoms"] and all(n.startswith("left_") for n in c["finger_geoms"])
    assert max(c["finger_geoms"].values()) <= seg["settle"]["any"]
    assert c["finger_table_max_normal_N"]["lower"] > 0.0
    sc.reset()


def test_a_step_limit_episode_is_a_step_limit_failure_with_the_planners_own_done_action(setup):
    """Expert v1's planner ends a 12-step episode with done("step limit"), and the episode loop stores its label in
    `done`; failure_reason must call that step_limit (first match, before miss and slip; study section 1.3)."""
    from training.expert.planner import Planner, PlannerConfig
    from training.expert.primitive import MAX_STEPS

    cfg, _, mesh, _ = setup
    act = Planner(mesh, cfg, PlannerConfig()).next_action(np.asarray(mesh.initial), MAX_STEPS)
    assert act.done
    steps = [{"missed": [], "slipped": []} for _ in range(MAX_STEPS)]
    r = {"metric": {"success": False}, "steps": steps, "ok": True, "infeasible": None, "steps_taken": MAX_STEPS,
         "done": act.label}
    assert EP.failure_reason(r) == "step_limit"
    steps[4] = {"missed": ["left"], "slipped": []}
    assert EP.failure_reason(r) == "step_limit"
    assert EP.failure_reason({**r, "metric": {"success": True}}) is None


def _arm_step(label: str) -> "EP.Action":
    from training.expert.primitive import ArmAction

    return EP.Action({"left": ArmAction(True, (-0.2, 0.0), 0.0, "pinch", (-0.15, 0.0), 0.02), "right": ArmAction()},
                     label=label)


class _FakeExecutor:
    """Plans only the labels in `feasible` (an empty step plan), every other step infeasible ("ik", left, pick)."""

    def __init__(self, feasible=()):
        self.feasible = set(feasible)
        self.calls: list[str] = []

    def plan(self, action, start):
        self.calls.append(action.label)
        if action.label in self.feasible:
            return MO.StepPlan(True, [], {}, None)
        return MO.StepPlan(False, [], {}, {"reason": "ik", "arm": "left", "stage": "pick"})


class _HookPlanner:
    def __init__(self, answers):
        self.answers = list(answers)
        self.reports: list[dict] = []

    def step_infeasible(self, action, report):
        self.reports.append(report)
        return self.answers.pop(0) if self.answers else None


def test_replan_infeasible_uses_the_planners_answer():
    from training.expert.primitive import done

    bad = _arm_step("bad")
    infeasible = _FakeExecutor().plan(bad, None)
    # no hook (expert v1): stop on the first report, nothing re-planned
    ex = _FakeExecutor()
    a, p, reps, plans = EP.replan_infeasible(object(), ex, bad, infeasible, {}, 1)
    assert a is bad and not p.ok and len(reps) == 1 and reps[0]["replan"] == 0 and reps[0]["step"] == 1
    assert reps[0]["reason"] == "ik" and plans == [] and ex.calls == []
    # a feasible answer is planned and returned to run in the step's place
    ex, hp = _FakeExecutor({"good"}), _HookPlanner([_arm_step("good")])
    a, p, reps, plans = EP.replan_infeasible(hp, ex, bad, infeasible, {}, 3)
    assert a.label == "good" and p.ok and len(reps) == 1 and ex.calls == ["good"]
    assert hp.reports == [infeasible.infeasible] and plans[0]["replan"] == 1 and plans[0]["ok"]
    # an infeasible answer, then a feasible one
    ex, hp = _FakeExecutor({"good"}), _HookPlanner([_arm_step("bad2"), _arm_step("good")])
    a, p, reps, plans = EP.replan_infeasible(hp, ex, bad, infeasible, {}, 1)
    assert a.label == "good" and p.ok and [r["label"] for r in reps] == ["bad", "bad2"] and len(plans) == 2
    # a done answer ends the episode as the planner's done
    hp = _HookPlanner([done("planner stops")])
    a, p, reps, _ = EP.replan_infeasible(hp, _FakeExecutor(), bad, infeasible, {}, 1)
    assert a.done and a.label == "planner stops" and p is None and len(reps) == 1
    # None after an infeasible answer stops on the answer's report
    hp = _HookPlanner([_arm_step("bad2")])
    a, p, reps, _ = EP.replan_infeasible(hp, _FakeExecutor(), bad, infeasible, {}, 1)
    assert a.label == "bad2" and not p.ok and len(reps) == 2 and "replans_exhausted" not in reps[-1]


def test_replan_infeasible_is_bounded():
    """A planner that keeps answering with infeasible steps gets MAX_REPLANS answers planned, then the episode stops."""
    bad = _arm_step("bad")
    ex = _FakeExecutor()
    hp = _HookPlanner([_arm_step(f"bad{k}") for k in range(20)])
    a, p, reps, plans = EP.replan_infeasible(hp, ex, bad, ex.plan(bad, None), {}, 1)
    assert not p.ok and len(plans) == EP.MAX_REPLANS == len(hp.reports) and len(ex.calls) == EP.MAX_REPLANS + 1
    assert len(reps) == EP.MAX_REPLANS + 1 and reps[-1]["replans_exhausted"] and reps[-1]["replan"] == EP.MAX_REPLANS


def test_the_episode_loop_runs_the_planners_answer_to_an_infeasible_step(setup, monkeypatch):
    """run_full_arm_episode: a planner with step_infeasible gets the report, and its answer runs as the step (here
    an executor stub plans v1's step infeasible and the answer as a short hold at the arms' configuration)."""
    from training.expert.planner import Planner
    from training.expert.primitive import done

    cfg, script, mesh, _ = setup

    class StubExecutor:
        def __init__(self, *a, **k):
            self.calls = []

        def plan(self, action, start):
            self.calls.append(action.label)
            if action.label != "answer":
                return MO.StepPlan(False, [], {}, {"reason": "collision", "segment": "approach"})
            seg = MO.Segment("park", {s: np.array([start[s], start[s]]) for s in SIDES}, 0.05, "minjerk", "open")
            return MO.StepPlan(True, [seg], {}, None)

    class HookPlanner(Planner):
        reports: list = []

        def next_action(self, xw, steps_taken):
            return done("test done") if steps_taken >= 1 else super().next_action(xw, steps_taken)

        def step_infeasible(self, action, report):
            HookPlanner.reports.append(report)
            return _arm_step("answer")

    monkeypatch.setattr(MO, "Executor", StubExecutor)
    monkeypatch.setattr(EP, "Planner", HookPlanner)
    script = dataclasses.replace(script, start_settle=0.05, settle_time=0.05, final_settle=0.05)
    r = EP.run_full_arm_episode(mesh, cfg, script=script)
    assert HookPlanner.reports == [{"reason": "collision", "segment": "approach"}]
    assert r["ok"] and r["infeasible"] is None and r["steps_taken"] == 1 and r["done"] == "test done"
    assert [s["step"] for s in r["steps"]] == ["answer"] and r["steps"][0]["ok"]
    assert len(r["infeasible_reports"]) == 1 and r["infeasible_reports"][0]["reason"] == "collision"
    assert [p["label"] for p in r["plans"]][-1] == "answer" and r["failure"] not in ("ik_infeasible", "collision")
