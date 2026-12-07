"""The full-arm executor with the per-arm self-collision check (decision 045's addendum): the pre-run check, the
grasp-pose search, the runtime count, and the scoop reported as an infeasible step (training/executor/)."""

from __future__ import annotations

import dataclasses

import mujoco
import numpy as np
import pytest

from training.cloth import scripted_fold as sf
from training.cloth import sweep
from training.executor import episode as EP
from training.executor import motion as MO
from training.executor import selfcheck as SCK
from training.executor.scene import SIDES, build_arm_scene, park_q
from training.expert.primitive import Action, ArmAction
from training.kinematics.collision import SELF_MARGIN_M
from training.kinematics.ik import ARM_JOINTS

WRIST_INTO_UPPER_ARM = np.array([0.0, 0.0, 0.093, -2.459, 0.0, 0.0])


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


# -- the pre-run check ----------------------------------------------------------------------------------------------


def test_a_segment_through_a_self_collision_is_infeasible_with_kind_self(ex):
    a = {s: np.r_[ex.park[s], 0.0] for s in MO.SIDES}
    b = dict(a, left=np.r_[WRIST_INTO_UPPER_ARM, 0.0])
    rec = ex._check(MO.Segment("t", ex._joint_line(a, b), 1.0))
    assert not rec["ok"] and rec["kind"] == "self"
    assert any(v["a"].startswith("left_") and v["b"].startswith("left_") for v in rec["first_bad"])
    for jaw in ("open",):
        assert rec[jaw]["min_self_m"] < SELF_MARGIN_M


def test_a_reachable_pinch_still_plans_and_every_check_reports_the_self_clearance(ex):
    act = Action({"left": ArmAction(True, (-0.2, 0.0), 0.0, "pinch", (-0.15, 0.0), 0.02), "right": ArmAction()}, label="t")
    plan = ex.plan(act, {s: np.r_[ex.park[s], 0.0] for s in MO.SIDES})
    assert plan.ok, plan.infeasible
    for c in plan.checks:
        for jaw in ("open", "closed"):
            if jaw in c:
                assert c[jaw]["min_self_m"] >= SELF_MARGIN_M


def test_the_grasp_pose_search_treats_a_self_collision_as_it_treats_a_table_collision(ex):
    """The single-arm path check (`_clear`) the grasp-pose search uses rejects a path through a self-collision, as it
    rejects one into the table, and names which."""
    park = ex.park["left"]
    assert ex._clear("left", np.array([park]), "open") is None and ex._table_ok("left", np.array([park]), "open")
    assert ex._clear("left", np.array([park, WRIST_INTO_UPPER_ARM]), "open") == "self"
    assert not ex._table_ok("left", np.array([park, WRIST_INTO_UPPER_ARM]), "open")
    g, r = MO.frame_for(np.array([-0.2, 0.0]), -0.03, 0.0, 90)
    res = ex.kin.ik["left"].solve(MO.tip_of(g, r), r, q_init=park)
    assert res.success and ex._clear("left", np.array([res.q]), "open") == "table"


def test_the_motion_config_records_the_self_check():
    c = MO.config()
    assert c["self_margin_m"] == SELF_MARGIN_M
    assert c["self_pairs_checked"] == sum(1 for p in SCK.load()["pairs"] if p["class"] == "checked")
    assert c["self_exemptions_sha256"] == SCK.file_sha256()


# -- the runtime count ----------------------------------------------------------------------------------------------


def test_the_runtime_count_sees_a_self_contact_by_arm_segment_and_pair(setup):
    cfg, _, mesh = setup
    sc = build_arm_scene(mesh, cfg)
    mon = SCK.SelfContactMonitor(sc.model, sc.arms)
    mon.update(sc.data, "settle")
    assert mon.result()["contact_steps"] == {"left": 0, "right": 0}  # the parks are clear
    sc.set_arm("left", np.r_[WRIST_INTO_UPPER_ARM, 0.0])
    mujoco.mj_forward(sc.model, sc.data)
    mon.update(sc.data, "carry")
    r = mon.result()
    assert r["contact_steps"] == {"left": 1, "right": 0} and r["steps"] == 2
    assert r["contact_steps_by_segment"] == {"carry": {"left": 1, "right": 0}}
    assert "left: link:Upper_Arm / link:wrist_yaw" in r["contact_steps_by_pair"]
    assert r["min_distance_m"]["left"] < 0 <= r["min_distance_m"]["right"] or r["min_distance_m"]["right"] >= SELF_MARGIN_M


def test_the_runtime_count_does_not_change_the_physics(setup):
    """Two copies of the scene stepped 200 times with the same commands, one counting self-contacts every step: the
    states are bit for bit equal."""
    cfg, _, mesh = setup
    a, b = build_arm_scene(mesh, cfg), build_arm_scene(mesh, cfg)
    mon = SCK.SelfContactMonitor(b.model, b.arms)
    for sc in (a, b):
        for s in SIDES:
            sc.data.ctrl[sc.arms[s].act] = np.r_[sc.park[s] + 0.2, 0.02]
    for _ in range(200):
        mujoco.mj_step(a.model, a.data)
        mujoco.mj_step(b.model, b.data)
        mon.update(b.data, "approach")
    assert np.array_equal(a.data.qpos, b.data.qpos) and np.array_equal(a.data.qvel, b.data.qvel)
    assert mon.result()["steps"] == 200


def test_the_episode_reports_self_contacts(setup, monkeypatch):
    from training.expert.planner import Planner
    from training.expert.primitive import done

    cfg, script, mesh = setup

    class Done(Planner):
        def next_action(self, xw, steps_taken):
            return done("nothing to do")

    monkeypatch.setattr(EP, "Planner", Done)
    script = dataclasses.replace(script, start_settle=0.05, final_settle=0.05)
    r = EP.run_full_arm_episode(mesh, cfg, script=script)
    sc = r["self_contacts"]
    assert sc["steps"] == r["physics_steps"] and sc["contact_steps"] == {"left": 0, "right": 0}
    assert sc["pairs_checked"]["left"] == sc["pairs_checked"]["right"] > 0


# -- the scoop: an infeasible step, not a crash ---------------------------------------------------------------------


def _scoop() -> Action:
    return Action({"left": ArmAction(True, (-0.2, 0.0), 0.0, "scoop", (-0.15, 0.0), 0.02), "right": ArmAction()},
                  label="scoop")


def test_a_scoop_is_planned_as_an_unsupported_infeasible_step(ex):
    plan = EP.plan_step(ex, _scoop(), {s: np.r_[ex.park[s], 0.0] for s in MO.SIDES})
    assert not plan.ok and plan.infeasible["reason"] == "unsupported" and plan.infeasible["arms"] == {"left": "scoop"}
    assert EP.failure_reason({"metric": {"success": False}, "steps": [], "ok": True,
                              "infeasible": plan.infeasible}) == "unsupported"
    assert "unsupported" in EP.FAILURE_REASONS


def test_a_scoop_reaches_the_planners_hook_and_is_not_a_sim_error(setup, monkeypatch):
    from training.expert.planner import Planner
    from training.expert.primitive import done

    cfg, script, mesh = setup

    class ScoopPlanner(Planner):
        reports: list = []

        def next_action(self, xw, steps_taken):
            return _scoop()

        def step_infeasible(self, action, report):
            ScoopPlanner.reports.append(report)
            return done("gave up on the scoop")

    class NoHook(Planner):
        def next_action(self, xw, steps_taken):
            return _scoop()

    script = dataclasses.replace(script, start_settle=0.05, final_settle=0.05)
    monkeypatch.setattr(EP, "Planner", ScoopPlanner)
    r = EP.run_full_arm_episode(mesh, cfg, script=script)
    assert ScoopPlanner.reports and ScoopPlanner.reports[0]["reason"] == "unsupported"
    assert r["ok"] and r["done"] == "gave up on the scoop" and r["failure"] != "sim_error"
    monkeypatch.setattr(EP, "Planner", NoHook)
    r = EP.run_full_arm_episode(mesh, cfg, script=script)
    assert r["infeasible"]["reason"] == "unsupported" and r["failure"] == "unsupported"


# -- the wrist against the forearm: decision 003's CAD rule on a joint-space map ----------------------------------


def _wrist_into_forearm(park6: np.ndarray) -> np.ndarray:
    """The park with the wrist flexed to its planning limit's end and turned: the CAD meshes of Lower_Arm and
    wrist_yaw collide (decision 003's rule), inside the planning limits."""
    q = np.array(park6, float)
    q[3], q[4] = -1.50, -1.30
    return q


def test_the_wrist_folded_into_the_forearm_inside_the_limits_is_a_self_collision(ex):
    from tools.joint_limit_sweep import N_MIN, Arm
    from training.kinematics.ik import load_planning_limits

    q = _wrist_into_forearm(ex.park["left"])
    lim = load_planning_limits()
    assert np.all(q >= lim[:, 0]) and np.all(q <= lim[:, 1])
    arm = Arm("left")
    assert arm.overlap("Lower_Arm", "wrist_yaw", arm.poses(np.r_[q, 0.0])) > N_MIN
    assert SCK.cad_map_hit(q)
    for s in MO.SIDES:
        assert not SCK.cad_map_hit(ex.park[s])
        assert arm.overlap("Lower_Arm", "wrist_yaw", arm.poses(np.r_[ex.park[s], 0.0])) <= N_MIN
    assert ex._clear("left", np.array([ex.park["left"], q]), "open") == "self"
    a = {s: np.r_[ex.park[s], 0.0] for s in MO.SIDES}
    rec = ex._check(MO.Segment("t", ex._joint_line(a, dict(a, left=np.r_[q, 0.0])), 1.0))
    assert not rec["ok"] and rec["kind"] == "self"


def test_each_cad_map_is_decision_003s_rule_at_its_nodes():
    from tools.joint_limit_sweep import N_MIN, Arm

    maps = [p for p in SCK.load()["pairs"] if p["class"] == "cad_map"]
    assert SCK.CAD_MAP_PAIR in {(p["a"], p["b"]) for p in maps}
    arm = Arm("left")
    rng = np.random.default_rng(3)
    for rec in maps:
        m = rec["cad_map"]
        assert m["joints"] == rec["path_dofs"] and len(m["joints"]) == 2
        rows = m["rows"]
        assert [len(rows), len(rows[0])] == m["points"] and sum(r.count("1") for r in rows) == m["overlapping_nodes"]
        grid = np.array([[c == "1" for c in r] for r in rows])
        k = [ARM_JOINTS.index(j) for j in m["joints"]]
        idx = [tuple(x) for x in np.column_stack([rng.integers(0, len(rows), 12), rng.integers(0, len(rows[0]), 12)])]
        idx += [tuple(x) for x in np.argwhere(grid)[[0, -1]]] if grid.any() else []
        for i, j in idx:
            q7 = np.zeros(7)
            q7[k[0]], q7[k[1]] = m["lo"][0] + i * m["step"][0], m["lo"][1] + j * m["step"][1]
            a, b = rec["a"][len("link:"):], rec["b"][len("link:"):]
            assert (arm.overlap(a, b, arm.poses(q7)) > N_MIN) == bool(grid[i, j])
            if grid[i, j]:
                assert (rec["a"], rec["b"]) in SCK.cad_map_hits(q7[:6])
    lw = next(p for p in maps if (p["a"], p["b"]) == SCK.CAD_MAP_PAIR)
    assert lw["cad_map"]["overlapping_nodes"] > 0


def test_every_two_joint_pair_of_stock_links_is_checked_on_the_cad_meshes():
    """A pair of the stock links (their boxes are Simulo's mesh bounding boxes) moved by two arm joints is checked on
    decision 003's CAD meshes, not on its boxes, unless it is in contact everywhere (adjacent links)."""
    for p in SCK.load()["pairs"]:
        stock = p["a"].startswith("link:") and p["b"].startswith("link:")
        two = len(p["path_dofs"]) == 2 and all(d in ARM_JOINTS for d in p["path_dofs"])
        if stock and two and p["class"] != "contact_everywhere":
            assert p["class"] == "cad_map", (p["a"], p["b"])
        if p["class"] == "cad_map":
            assert stock and two


def test_the_base_against_the_upper_arm_is_a_box_artefact_the_cad_map_does_not_reject(ex):
    """With the shoulder lifted far back, the boxes of Base and Upper_Arm come within the margin, but the CAD meshes
    are clear: the self check does not reject it."""
    from tools.joint_limit_sweep import N_MIN, Arm
    from training.kinematics.ik import load_planning_limits

    chk = ex.kin.check["open"]
    lim = load_planning_limits()
    arm = Arm("left")
    base = next(g for g in chk.arm_geoms["left_"] if SCK.geom_label(chk.model, g, "left_") == "link:Base")
    upper = next(g for g in chk.arm_geoms["left_"] if SCK.geom_label(chk.model, g, "left_") == "link:Upper_Arm")
    assert not any({int(a), int(b)} == {base, upper} for a, b in chk.self_pairs["left_"])
    found = 0
    for lift in np.linspace(lim[1, 0], lim[1, 1], 40):
        q = np.array(ex.park["left"])
        q[1] = lift
        chk.set_config({"left_": q, "right_": ex.park["right"]})
        if chk.geom_distance(base, upper) < SELF_MARGIN_M:
            found += 1
            assert arm.overlap("Base", "Upper_Arm", arm.poses(np.r_[q, 0.0])) <= N_MIN
            assert ("link:Base", "link:Upper_Arm") not in SCK.cad_map_hits(q)
    assert found > 0


def test_the_runtime_count_sees_the_wrist_in_the_forearm(setup):
    cfg, _, mesh = setup
    sc = build_arm_scene(mesh, cfg)
    mon = SCK.SelfContactMonitor(sc.model, sc.arms)
    sc.set_arm("right", np.r_[_wrist_into_forearm(sc.park["right"]), 0.0])
    mujoco.mj_forward(sc.model, sc.data)
    mon.update(sc.data, "place")
    r = mon.result()
    assert r["contact_steps"] == {"left": 0, "right": 1}
    assert r["contact_steps_by_pair"].get("right: link:Lower_Arm / link:wrist_yaw (CAD map)") == 1


def test_a_runs_summary_adds_up_the_self_contacts():
    from training.executor import run as R

    def one(left, right, seg, pair, dmin):
        return {"self_contacts": {"steps": 10, "contact_steps": {"left": left, "right": right},
                                  "contact_steps_by_segment": {seg: {"left": left, "right": right}} if left + right else {},
                                  "contact_steps_by_pair": {pair: left + right} if left + right else {},
                                  "min_distance_m": {"left": dmin, "right": 0.02}, "max_step_sweep_m": {"left": 0.001, "right": 0.002},
                                  "pairs_checked": {"left": 94, "right": 94}}}

    s = R.self_contact_summary([one(0, 0, "carry", "x", 0.01), one(2, 1, "park", "left: a / b", -0.001), {"seed": 3}])
    assert s["episodes"] == 2 and s["steps"] == 20 and s["episodes_with_contact"] == 1
    assert s["contact_steps"] == {"left": 2, "right": 1} and s["by_segment"] == {"park": {"left": 2, "right": 1}}
    assert s["by_pair"] == {"left: a / b": 3} and s["min_distance_m"] == {"left": -0.001, "right": 0.02}
    assert s["max_step_sweep_m"] == {"left": 0.001, "right": 0.002}
