"""Expert v2 (decision 051): the planner's choices against a stand-in executor, the hidden-pick reading, the servo
tracking error, and the run's guards (seeds, the frozen protocol, decision 043's rule)."""

from __future__ import annotations

import dataclasses
import json
import math
import types

import numpy as np
import pytest

from training.cloth import scripted_fold as sf
from training.cloth import sweep
from training.executor import servo as SV
from training.expert import planner_v2 as P2
from training.expert import visibility as VIS
from training.expert.primitive import ARMS, Action, ArmAction


@pytest.fixture(scope="module")
def setup():
    cfg, script = sweep.candidate(sweep.TRAINING_CLOTH)
    mc = dataclasses.replace(sweep.candidate_mesh(sweep.TRAINING_CLOTH), target_vertices=300)
    mesh = sf.seeded_garment(1000, tuck=False, mesh_config=mc)
    return cfg, script, mesh


class FakeEx:
    """A stand-in executor: `ok(side, pick, place, yaw)` decides arm_plan, `pick_ok(side, pick, yaw)` the grasp-pose
    search, `place_ok(side, place)` the place-and-rise poses; ex.plan follows `two_arm_ok`."""

    def __init__(self, ok, place_ok=lambda side, place: True, two_arm_ok=True, pick_ok=lambda side, pick, yaw: True,
                 max_lift=None):
        self.ok, self.place_ok, self.two_arm_ok, self.pick_ok = ok, place_ok, two_arm_ok, pick_ok
        self.max_lift = max_lift  # a carry above this lift fails at the carry (stage "carry")
        self.park = {s: np.zeros(6) for s in ARMS}
        self.calls: list[tuple] = []
        self.pick_calls: list[tuple] = []
        self.memo = None

    def enable_memo(self, n):
        self.memo = n

    def _pick_candidates(self, side, pick, yaw):
        self.pick_calls.append((side, tuple(pick), yaw))
        return ([{"tilt": 80.0}] if self.pick_ok(side, pick, yaw) else []), []

    def place_poses(self, side, place, yaw):
        return [{"tilt": 80.0}] if self.place_ok(side, place) else []

    def arm_plan(self, side, pick, place, yaw, lift):
        self.calls.append((side, pick, place, yaw, lift))
        if self.max_lift is not None and lift > self.max_lift:
            return {"reason": "ik", "stage": "carry", "arm": side}
        if self.ok(side, pick, place, yaw):
            return types.SimpleNamespace(tilt_deg=80.0)
        return {"reason": "ik", "stage": "pick", "arm": side}

    def plan(self, action, start):
        if self.two_arm_ok:
            return types.SimpleNamespace(ok=True, infeasible=None)
        return types.SimpleNamespace(ok=False, infeasible={"reason": "collision", "segment": "approach", "kind": "arm-arm"})


def _planner(setup, ex, **kw):
    cfg, _, mesh = setup
    return P2.make_factory(**kw)(mesh, cfg, ex)


# -- the planner ------------------------------------------------------------------------------------------------------


def test_v2_keeps_v1s_settings_but_four_attempts_per_fold():
    from training.expert.planner import PlannerConfig

    p = P2.v2_planner_config()
    assert p == dataclasses.replace(PlannerConfig(), max_attempts=4) and p.sequence == "band"


def test_a_side_fold_is_its_own_arms_one_grasp_per_step_the_larger_support_score_first(setup):
    ex = FakeEx(lambda side, pick, place, yaw: side == "left")
    pl = _planner(setup, ex)
    assert ex.memo == 64
    a = pl.next_action(setup[2].initial, 0)
    assert a.label == "left_side" and a.acting == ["left"]
    g = a.note["grasps"]["left"]
    scores = [x["score"] for x in pl.support(pl.f.to_shirt(setup[2].initial), setup[2].initial,
                                              pl.f.lines["left_side"])]
    assert g["score"] == max(scores) and len(scores) == 2
    assert g["yaw_offset_deg"] == 0  # the first yaw the executor takes
    # the place is the first along the pulls within decision 007's reach (the band place lies past 0.50 m)
    base = P2.base_xy()["left"]
    r = float(np.linalg.norm(np.asarray(a.arms["left"].place) - base))
    assert P2.REACH_M[0] <= r <= P2.REACH_M[1]
    if g["pull_m"] > 0:
        ps, pk = np.array(g["place_shirt"]), np.array(g["pick_shirt"])
        back = pl.f.to_world(ps + (ps - pk) / np.linalg.norm(ps - pk) * P2.PLACE_PULL_M)[0]  # one pull less
        assert float(np.linalg.norm(back - base)) > P2.REACH_M[1]


def test_the_yaw_is_the_first_the_executor_can_plan_smallest_turn_first(setup):
    seen = []

    def ok(side, pick, place, yaw):
        seen.append(yaw)
        return side == "left" and len(seen) >= 4  # 0, +30, -30 refused; +60 taken
    pl = _planner(setup, FakeEx(ok))
    a = pl.next_action(setup[2].initial, 0)
    assert a.note["grasps"]["left"]["yaw_offset_deg"] == 60
    d = [math.degrees(math.atan2(math.sin(y - seen[0]), math.cos(y - seen[0]))) for y in seen]
    assert [round(x) for x in d] == [0, 30, -30, 60]


def test_a_place_out_of_reach_is_pulled_toward_the_pick_and_stays_across_the_line(setup):
    def place_ok(side, place):
        return place[0] < -0.02  # the left arm reaches the place only left of x = -2 cm (world)
    pl = _planner(setup, FakeEx(lambda side, pick, place, yaw: side == "left" and place[0] < -0.02, place_ok))
    a = pl.next_action(setup[2].initial, 0)
    g = a.note["grasps"]["left"]
    assert g["pull_m"] > 0 and a.arms["left"].place[0] < -0.02
    assert pl.f.lines["left_side"].past(np.array([g["place_shirt"]]))[0] <= -pl.p.tol_m


def test_a_yaw_without_a_pick_pose_is_never_planned_and_the_turn_order_is_kept(setup):
    first: dict = {}

    def turn(key, yaw):
        y0 = first.setdefault(key, yaw)  # the first yaw asked for a pick is v1's
        return abs(math.degrees(math.atan2(math.sin(yaw - y0), math.cos(yaw - y0))))

    def pick_ok(side, pick, yaw):  # a pick pose only turned more than 45 deg from v1's yaw
        return turn((side, tuple(np.round(pick, 6))), yaw) > 45

    ex = FakeEx(lambda side, pick, place, yaw: side == "left", pick_ok=pick_ok)
    pl = _planner(setup, ex)
    a = pl.next_action(setup[2].initial, 0)
    assert a.note["grasps"]["left"]["yaw_offset_deg"] == 60  # 0, +30, -30 have no pick pose; +60 is next
    assert ex.calls and all(turn((c[0], tuple(np.round(c[1], 6))), c[3]) > 45 for c in ex.calls)


def test_a_place_without_a_place_and_rise_pose_is_pulled_before_any_plan_is_asked(setup):
    ex = FakeEx(lambda side, pick, place, yaw: side == "left",
                place_ok=lambda side, place: side == "left" and place[0] < -0.04)
    pl = _planner(setup, ex)
    a = pl.next_action(setup[2].initial, 0)
    assert a.arms["left"].place[0] < -0.04
    assert all(c[2][0] < -0.04 for c in ex.calls)  # no plan asked for a place without its pose


def test_each_arms_reasons_are_its_own(setup):
    ex = FakeEx(lambda side, pick, place, yaw: False, pick_ok=lambda side, pick, yaw: side == "left")
    pl = _planner(setup, ex)
    pl.next_action(setup[2].initial, 0)
    tried = next(e for e in pl.log if e.get("fold") == "left_side" and "tried" in e)["tried"]
    right = [t for t in tried if t["arm"] == "right"]
    left = [t for t in tried if t["arm"] == "left"]
    assert right and all(set(t["reasons"]) <= {"reach:pick", "reach:place", "pick"} for t in right)
    assert left and any(k.startswith("ik:") for t in left for k in t["reasons"])


def test_the_same_grasp_is_asked_once_per_observation(setup):
    ex = FakeEx(lambda side, pick, place, yaw: False)  # nothing plans: every fold and correction asks again
    pl = _planner(setup, ex)
    xw = setup[2].initial
    pl.next_action(xw, 0)
    asked = [(c[0], tuple(np.round(c[1], 6)), tuple(np.round(c[2], 6)), round(c[3], 6)) for c in ex.calls]
    assert asked and len(asked) == len(set(asked))  # no full plan asked twice for one cloth state
    n = len(ex.calls)
    pl.next_action(xw + np.array([0.0, 0.0, 1e-4]), 1)  # a new observation asks again
    assert len(ex.calls) > n


def test_a_carry_the_executor_cannot_follow_at_v1s_lift_is_asked_lower_and_only_then(setup):
    ex = FakeEx(lambda side, pick, place, yaw: side == "left", max_lift=0.05)
    pl = _planner(setup, ex)
    a = pl.next_action(setup[2].initial, 0)
    g = a.note["grasps"]["left"]
    d = float(np.linalg.norm(np.subtract(a.arms["left"].place, a.arms["left"].pick)))
    assert a.arms["left"].lift <= 0.05 and g["lift_ratio"] < pl.p.lift_ratio
    assert a.arms["left"].lift == pytest.approx(g["lift_ratio"] * 0.5 * d)
    c0 = next(c for c in ex.calls if c[0] == "left")  # each pick and place asked at v1's lift first
    assert c0[4] == pytest.approx(pl.p.lift_ratio * 0.5 * float(np.linalg.norm(np.subtract(c0[2], c0[1]))))
    assert sorted(set(P2.LOWER_LIFT_RATIOS)) and all(r < pl.p.lift_ratio for r in P2.LOWER_LIFT_RATIOS)
    ex2 = FakeEx(lambda side, pick, place, yaw: side == "left")  # a carry that follows at v1's lift: v1's lift
    b = _planner(setup, ex2).next_action(setup[2].initial, 0)
    assert b.note["grasps"]["left"]["lift_ratio"] == pl.p.lift_ratio


def test_the_hem_fold_takes_both_arms_at_once_when_the_executor_plans_both(setup):
    pl = _planner(setup, FakeEx(lambda side, pick, place, yaw: True))
    xw = setup[2].initial
    a = pl.plan_fold(xw, ("hem_up",), "hem_up", band=False)
    assert sorted(a.acting) == ["left", "right"] and a.note["hem_both"] is True
    assert a.arms["left"].pick[0] < a.arms["right"].pick[0]  # v1's rule: the left arm the lower-x corner


def test_the_hem_fold_falls_back_to_one_arm_with_the_reason_when_both_cannot_run_at_once(setup):
    pl = _planner(setup, FakeEx(lambda side, pick, place, yaw: True, two_arm_ok=False))
    a = pl.plan_fold(setup[2].initial, ("hem_up",), "hem_up", band=False)
    assert len(a.acting) == 1 and a.note["hem_both"] is False and a.note["hem_both_reason"]["kind"] == "arm-arm"


def test_no_grasp_the_executor_can_plan_moves_on_to_the_next_fold(setup):
    pl = _planner(setup, FakeEx(lambda side, pick, place, yaw: side == "right"))
    a = pl.next_action(setup[2].initial, 0)
    assert a.label == "right_side" and "left_side" in pl.phase_end
    assert any(e.get("v2") == "no grasp the executor can plan" for e in pl.log)


def test_an_infeasible_two_arm_step_is_retried_with_one_arm_and_a_one_arm_step_with_another_grasp(setup):
    pl = _planner(setup, FakeEx(lambda side, pick, place, yaw: side == "left"))
    a = pl.next_action(setup[2].initial, 0)
    v0 = a.note["grasps"]["left"]["vertex"]
    b = pl.step_infeasible(a, {"reason": "collision", "segment": "park", "arms": {"left": "park"}})
    assert b.label == "left_side" and b.note["grasps"]["left"]["vertex"] != v0
    two = Action({"left": a.arms["left"], "right": ArmAction(True, (0.1, -0.2), 0.0, "pinch", (0.1, 0.2), 0.1)},
                 label="hem_up", note={"grasps": {"left": {"score": 0.1}, "right": {"score": 0.2}}, "lines": ["hem_up"]})
    c = pl.step_infeasible(two, {"reason": "collision", "segment": "approach"})
    assert c.acting == ["right"] and c.note["hem_both"] is False


def test_the_grasped_vertex_is_the_highest_near_the_support_point(setup):
    cfg, _, mesh = setup
    pl = _planner(setup, FakeEx(lambda *a: True))
    xw = mesh.initial.copy()
    line = pl.f.lines["left_side"]
    g0 = pl.support(pl.f.to_shirt(xw), xw, line)[0]
    sv = g0["support_vertex"]
    assert g0["vertex"] == sv or xw[g0["vertex"], 2] >= xw[sv, 2]
    xs = pl.f.to_shirt(xw)
    past = line.past(xs)
    j = int(next(v for v in np.argsort(-past) if v != sv))  # another vertex past the line
    xw[j, :2] = xw[sv, :2] + 0.0003  # laid 0.4 mm from the support point, 1 cm higher: the top layer there
    xw[j, 2] = xw[sv, 2] + 0.01
    g1 = pl.support(pl.f.to_shirt(xw), xw, line)[0]
    assert g1["vertex"] == j and g1["support_vertex"] in (sv, j)
    xw[j, :2] = xw[sv, :2] + 0.03  # 3 cm away (past VISIBLE_RADIUS_M) it is not taken for the support point's layer
    g2 = pl.support(pl.f.to_shirt(xw), xw, line)
    assert all(g["vertex"] != j or g["support_vertex"] == j for g in g2)


def test_the_planner_assumes_no_margin_tilt_or_reach_of_its_own_but_decision_007s_prefilter():
    import inspect

    src = inspect.getsource(P2)
    assert "post_margin_m" not in src and "TILTS" not in src and "table_margin" not in src  # reads refusals only
    assert P2.REACH_M == (0.12, 0.50)


def test_the_executors_place_poses_are_its_place_candidates_with_a_rise():
    from training.executor import motion as MO
    from training.executor.scene import park_q

    cfg, script = sweep.candidate(sweep.TRAINING_CLOTH)
    ex = MO.Executor(script, park_q(), sf.max_carry_distance(cfg, script))
    up = np.array([0.0, 0.0, script.approach_height])
    for place in ((-0.2, 0.0), (0.0, 0.2), (0.05, 0.3)):
        cands, _ = ex._place_candidates("left", place, 0.0)
        poses = ex.place_poses("left", place, 0.0)
        key = [(c["tilt"], c["yaw_offset"]) for c in cands]
        assert all((p["tilt"], p["yaw_offset"]) in key for p in poses)
        for c in cands:
            rise = ex.kin.ik["left"].solve(MO.tip_of(c["g"] + up, c["r"]), c["r"], q_init=ex.park["left"]).success
            assert ((c["tilt"], c["yaw_offset"]) in [(p["tilt"], p["yaw_offset"]) for p in poses]) == bool(rise)
    assert ex.place_poses("left", (-0.2, 0.0), 0.0)  # 0.17 m from the left arm's base


# -- the hidden-pick reading ------------------------------------------------------------------------------------------


def _two_layers(gap: float):
    """A 4 x 4 cm square of two triangles on the table and a second square `gap` above its right half."""
    x = np.array([[0, 0, 0], [0.04, 0, 0], [0.04, 0.04, 0], [0, 0.04, 0], [0.02, 0.02, 0],
                  [0.03, 0.0, gap], [0.06, 0.0, gap], [0.06, 0.04, gap], [0.03, 0.04, gap]], float)
    tris = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4], [5, 6, 7], [5, 7, 8]])
    return x, tris


def test_a_vertex_under_another_layer_is_hidden_and_one_in_the_open_is_not():
    x, tris = _two_layers(0.002)
    eye = (0.035, 0.02, 0.94)
    r = VIS.hidden_pick(x, tris, 1, eye)  # (0.04, 0, 0): under the upper square
    assert r["hidden"] and r["layers"] >= 1 and r["cover_m"] == pytest.approx(0.002, abs=2e-4)
    assert not VIS.hidden_pick(x, tris, 0, (0.0, 0.0, 0.94))["hidden"]  # (0, 0): open sky
    assert not VIS.hidden_pick(x, tris, 6, eye)["hidden"]  # the upper layer itself


def test_its_own_surface_and_a_layer_closer_than_1_mm_do_not_hide_it():
    x, tris = _two_layers(0.0008)
    assert not VIS.hidden_pick(x, tris, 1, (0.04, 0.0, 0.94))["hidden"]
    assert VIS.COVER_MIN_M == 0.001


def test_the_eye_is_decision_008s_left_optical_centre():
    d = json.loads(VIS.CAMERA_JSON.read_text())
    assert VIS.left_optical_centre() == tuple(d["pose"]["left_optical_centre_m"]) == (-0.0365, 0.0, 0.94)


def test_a_steps_reading_names_each_acting_arms_vertex_and_the_episode_adds_them_up():
    x, tris = _two_layers(0.002)
    a = Action({"left": ArmAction(True, (0.04, 0.0), 0.0, "pinch", (0.0, 0.0), 0.02), "right": ArmAction()}, label="t",
               note={"grasps": {"left": {"vertex": 1}}})
    s = VIS.step_hidden(x, tris, a)
    assert s["picks"] == 1 and set(s["arms"]) == {"left"}
    e = VIS.episode_hidden([s, {"picks": 2, "hidden": 0}])
    assert e["picks"] == 3 and e["hidden"] == s["hidden"] and e["steps"] == 2


# -- servo tracking error ---------------------------------------------------------------------------------------------


def test_the_servo_draw_is_the_seeds_and_inside_decision_035s_prior_ranges():
    a, b = SV.draw(1000), SV.draw(1000)
    assert a == b and a != SV.draw(1001)
    for s in ARMS:
        assert all(0.5 <= v <= 1.5 for v in a[s]["gain_scale"]) and len(a[s]["gain_scale"]) == 6
        assert all(0.8 <= v <= 1.9 for v in a[s]["speed_cap_rad_s"])
        assert all(0.001 <= v <= 0.006 for v in a[s]["deadband_rad"])


def test_applying_it_scales_kp_keeps_the_damping_ratio_and_sets_the_deadband(setup):
    from training.executor.scene import build_arm_scene

    cfg, _, mesh = setup
    sc = build_arm_scene(mesh, cfg)
    m = sc.model
    act, dof = int(sc.arms["left"].act[1]), int(sc.arms["left"].dofadr[1])
    kp0, kv0 = float(m.actuator_gainprm[act][0]), float(m.actuator_biasprm[act][2])
    grip0 = float(m.actuator_gainprm[int(sc.arms["left"].act[6])][0])
    d = SV.draw(1000)
    caps = SV.apply(sc, d)
    s = d["left"]["gain_scale"][1]
    assert m.actuator_gainprm[act][0] == pytest.approx(kp0 * s) and m.actuator_biasprm[act][1] == pytest.approx(-kp0 * s)
    assert m.actuator_biasprm[act][2] == pytest.approx(kv0 * math.sqrt(s))
    assert m.dof_frictionloss[dof] == pytest.approx(kp0 * s * d["left"]["deadband_rad"][1])
    assert m.actuator_gainprm[int(sc.arms["left"].act[6])][0] == grip0  # the gripper is not drawn
    assert caps["left"] == pytest.approx(d["left"]["speed_cap_rad_s"])


def test_a_speed_cap_slews_the_set_point_and_the_plan_reads_the_command(setup):
    from training.executor import episode as EP
    from training.executor import motion as MO
    from training.executor.scene import build_arm_scene

    cfg, script, mesh = setup
    sc = build_arm_scene(mesh, cfg)
    caps = {s: np.full(6, 0.8) for s in ARMS}
    ep = EP.FullArmEpisode(sc, script, speed_caps=caps)
    q0 = ep.current_q7()
    q1 = {s: q0[s].copy() for s in ARMS}
    q1["left"][0] += 0.2
    seg = MO.Segment("approach", {s: np.vstack([q0[s], q1[s]]) for s in ARMS}, 0.05, "ramp", "open")
    assert ep.run_segment(seg, ["left"], "t")
    act = sc.arms["left"].act
    moved = float(sc.data.ctrl[act[0]] - q0["left"][0])
    assert moved == pytest.approx(0.8 * 0.005 * seg.n_steps(0.005), rel=1e-6)  # capped: 0.04 of the 0.2 rad
    assert ep.current_q7()["left"][0] == pytest.approx(q1["left"][0])  # the plan chains on the command


# -- the run's guards -------------------------------------------------------------------------------------------------


def test_development_takes_seeds_1000_to_1049_only_and_never_gate_b_or_v1s_confirmation_seeds():
    from training.expert import run_v2 as R

    assert R.check_seeds([1000, 1049], dev=True) == [1000, 1049]
    for bad in ([1050], [999], [7000], [20000]):
        with pytest.raises(ValueError):
            R.check_seeds(bad, dev=True)
    with pytest.raises(ValueError):
        R.check_seeds([7100], dev=False)


def test_the_stretch_rule_block_is_decision_043s_and_counts_unstable_and_flagged_episodes(tmp_path, monkeypatch):
    from training.expert import run_v2 as R

    reg = tmp_path / "experiments"
    reg.mkdir()
    (reg / "registry.jsonl").write_text("")
    monkeypatch.setattr(R, "REPO_ROOT", tmp_path)
    ok = {"seed": 1, "ok": True, "finite": True, "exploded": False, "warnings": {}, "rest_stretch": 1.05,
          "steps": [{"ok": True, "rest_stretch": 1.1}], "final_rest_stretch": 1.1}
    flagged = {**ok, "seed": 2, "final_rest_stretch": 1.31}
    crashed = {"seed": 3, "ok": False, "finite": False, "steps": [], "error": "boom"}
    blk, verdicts = R.rule_check([ok, flagged, crashed], "L", "run-1")
    assert blk["kind"] == "expert" and blk["logical_run"] == "L" and blk["chunk"]["episodes"] == 3
    assert blk["chunk"]["flagged"] == 1 and blk["chunk"]["unstable"] == 1 and blk["stop"]  # 2 of 3
    assert verdicts[2]["flagged"] and verdicts[3]["unstable"]


def test_a_gate_chunk_refuses_a_dirty_tree_or_code_off_the_frozen_commit(monkeypatch):
    from training.expert import run_v2 as R

    calls = {"status": " M training/expert/planner_v2.py\n", "diff": ""}
    monkeypatch.setattr(R, "_git", lambda *a: calls["status"] if a[0] == "status" else calls["diff"])
    with pytest.raises(RuntimeError, match="clean"):
        R.check_frozen({"frozen_commit": "abc"})
    calls["status"], calls["diff"] = "", ("experiments/registry.jsonl\ndocs/journal/2026-12-07.md\n"
                                          "experiments/expert_v2_gate_protocol.json\nmedia/manifest.csv\n")
    R.check_frozen({"frozen_commit": "abc"})  # the protocol file itself is committed after its frozen commit
    calls["diff"] += "training/expert/planner_v2.py\n"
    with pytest.raises(RuntimeError, match="frozen"):
        R.check_frozen({"frozen_commit": "abc"})


def test_s3_counts_read_the_episodes_own_records():
    from training.expert import run_v2 as R

    r = {"contacts": {"arm_arm_steps": 2, "arm_table_nonfinger_steps": 0, "arm_platform_steps": 0},
         "pinch_rule": {"violation_steps": 3, "kinds": {"while_carrying": 3, "at_place": 0}},
         "self_contacts": {"contact_steps": {"left": 1, "right": 0}},
         "servo_load": {"left": {"joints": {"wrist_flex": {"max_frac_stall": 0.61, "steps_failed": 4}}}},
         "joint_limit_hit_steps": {"left": 0, "right": 5}}
    c = R.s3_counts(r)
    assert c["arm_arm_steps"] == 2 and c["pinch_rule_violation_steps"] == 3 and c["pinch_rule_kinds"] == {"while_carrying": 3}
    assert c["self_contact_steps"] == {"left": 1, "right": 0} and c["joints_over_60pct_stall"] == 1
    assert c["servo_steps_failed"] == 4 and c["joint_limit_hit_steps"]["right"] == 5


def test_the_protocols_reading_passes_at_45_of_50_and_stops_only_when_fail_is_settled():
    from training.expert import run_v2 as R

    proto = {"seeds": [9000, 9050], "chunk_size": 10, "gated_condition": "on"}
    seeds = list(range(9000, 9050))
    full = {s: s % 10 != 0 for s in seeds}  # 45 of 50
    r = R.reading(full, proto, "on")
    assert r["verdict"] == "PASS" and not r["curtailed"] and not r["problems"] and r["success"] == 45
    full[9001] = False  # 44 of 50
    assert R.reading(full, proto, "on")["verdict"] == "FAIL"
    first = {s: s >= 9006 for s in seeds[:10]}  # 6 failures in the first chunk: FAIL is settled, the rest need not run
    r = R.reading(first, proto, "on")
    assert r["verdict"] == "FAIL" and r["curtailed"] and not r["problems"] and r["episodes"] == 10
    unsettled = {s: s >= 9005 for s in seeds[:10]}  # 5 failures: 45 of 50 is still possible
    r = R.reading(unsettled, proto, "on")
    assert r["verdict"] is None and r["problems"]
    late = {s: (s >= 9006 if s < 9010 else True) for s in seeds[:20]}  # settled after chunk 0, yet chunk 1 ran
    assert R.reading(late, proto, "on")["problems"]
    gap = {s: True for s in seeds[10:20]}  # not the first chunks
    assert R.reading(gap, proto, "on")["problems"]
    off = R.reading({s: True for s in seeds[:10]}, proto, "off")  # "off" decides nothing, on any first chunks
    assert off["verdict"] is None and off["curtailed"] and not off["problems"]


def test_a_timed_run_reads_real_sleeps_and_wakes_only(monkeypatch):
    import datetime as dt
    import subprocess

    from training.expert import run_v2 as R

    log = "\n".join([
        "2026-12-07 16:46:36 -0500 Assertions          \tPID 1(Chrome) Created NoDisplaySleepAssertion \"Video Wake Lock\"",
        "2026-12-07 16:47:16 -0500 Sleep               \tEntering Sleep state due to 'Maintenance Sleep'",
        "2026-12-07 16:47:17 -0500 Wake Requests       \t[process=dasd request=SleepService]",
        "2026-12-07 16:48:31 -0500 DarkWake            \tDarkWake from Deep Idle",
        "2026-12-07 16:50:30 -0500 Wake                \tWake from Deep Idle",
        "2026-12-07 18:00:00 -0500 Sleep               \tEntering Sleep state (after the run)"])
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout=log))
    got = R.sleeps_during(dt.datetime(2026, 12, 7, 16, 40), dt.datetime(2026, 12, 7, 17, 0))
    assert [g.split()[3] for g in got] == ["Sleep", "DarkWake", "Wake"]


def test_an_episodes_failure_mode_names_the_fold_v2_could_not_plan_before_the_metric():
    from training.expert import run_v2 as R

    ok = {"metric": {"success": True}, "steps": [], "planner_log": []}
    assert R.failure_mode(ok) is None
    base = {"metric": {"success": False, "iou_ok": False, "area_ok": True, "on_table_ok": True}, "ok": True,
            "steps": [{"step": "left_side"}, {"step": "left_side"}, {"step": "right_side"}], "steps_taken": 3}
    nohem = {**base, "planner_log": [{"fold": "hem_up", "v2": "no grasp the executor can plan"}]}
    assert R.failure_mode(nohem) == "unreached:hem_up"
    left = {**base, "planner_log": [{"fold": "left_side", "v2": "no grasp the executor can plan"},
                                    {"fold": "hem_up", "v2": "no grasp the executor can plan"}]}
    assert R.failure_mode(left) == "unfinished:left_side"  # the first fold given up, in the band's order
    assert R.failure_mode({**base, "planner_log": []}) == "metric:iou"
    assert R.failure_mode({**base, "planner_log": [], "infeasible": {"reason": "ik"}}) == "infeasible:ik"
    assert R.failure_mode({**base, "planner_log": [], "steps_taken": 12}) == "step_limit"
    assert R.failure_mode({"metric": {"success": False}, "ok": False, "steps": [], "error": "boom"}) == "sim_error"


def test_the_executor_can_take_only_place_poses_with_a_rise_top_and_does_not_by_default():
    from training.executor import motion as MO
    from training.executor.scene import park_q

    cfg, script = sweep.candidate(sweep.TRAINING_CLOTH)
    ex = MO.Executor(script, park_q(), sf.max_carry_distance(cfg, script))
    assert ex.place_rise_first is False
    up = np.array([0.0, 0.0, script.approach_height])
    far = (-0.05, -0.26)  # a side fold's band place at the hem, about 0.37 m from the left arm's base
    default = ex._place_candidates("left", far, 0.9)[0]
    ex.place_rise_first = True
    rising = ex._place_candidates("left", far, 0.9)[0]
    assert all(ex.kin.ik["left"].solve(MO.tip_of(p["g"] + up, p["r"]), p["r"], q_init=ex.park["left"]).success
               for p in rising)
    assert len(rising) <= MO.N_END_TILTS
    ex.place_rise_first = False
    assert [(p["tilt"], p["yaw_offset"]) for p in ex._place_candidates("left", far, 0.9)[0]] == \
        [(p["tilt"], p["yaw_offset"]) for p in default]


def test_a_development_run_may_ask_another_post_margin_and_the_gate_may_not():
    from training.expert import run_v2 as R

    k = R._kin(0.0035)
    assert k.post_margin_m == 0.0035 and R._kin(0.0035) is k and R._kin(None).post_margin_m == 0.005
    with pytest.raises(SystemExit):
        R.main(["gate", "--condition", "on", "--chunk", "0", "--post-margin-m", "0.0035"])


def test_a_run_records_the_whole_configs_it_ran_with_not_only_the_overrides():
    from training.expert import run_v2 as R

    p, v = R.configs(None, '{"place_rise_first": true}')
    assert v == {**P2.V2Config().to_dict(), "place_rise_first": True}
    assert p == P2.v2_planner_config().to_dict()
    p2, _ = R.configs('{"max_attempts": 3}', None)
    assert p2["max_attempts"] == 3 and p2["sequence"] == "band" and p2["lift_ratio"] == 0.8


def test_the_study_table_counts_grasps_steps_by_fold_pinch_arm_steps_and_why_folds_were_given_up():
    import importlib.util

    spec = importlib.util.spec_from_file_location("fig_expert_v2", "figures/expert_v2.py")
    F = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(F)
    note = {"grasps": {"left": {"tilt_deg": 80.0}}}
    ep = {"seed": 1000, "metric": {"success": False}, "steps_taken": 2,
          "steps": [{"step": "left_side", "acting": ["left"], "missed": [], "slipped": ["left"], "held": {"left": 3},
                     "action": {"note": note}},
                    {"step": "hem_up", "acting": ["left", "right"], "missed": ["right"], "slipped": [],
                     "held": {"left": 2, "right": 0}, "action": {"note": {}}}],
          "pinch_rule": {"steps": [{"arms": {"left": {"acting": True, "violation_steps": 4}}},
                                   {"arms": {"left": {"acting": True, "violation_steps": 0},
                                             "right": {"acting": True, "violation_steps": 0}}}]},
          "planner_log": [{"fold": "left_side", "v2": "no grasp the executor can plan",
                           "tried": [{"arm": "left", "reasons": {"pick:post_margin": 3, "place": 24}},
                                     {"arm": "right", "reasons": {"reach:pick": 1}}]}]}
    t = F.table([ep])
    assert t["grasps"] == {"arm_steps": 3, "missed": 1, "slipped": 1, "held_mean": 5 / 3, "held_zero": 1}
    assert t["steps_by_fold"] == {"left_side": 1, "hem_up": 1}
    assert t["pinch_rule_arm_steps"] == {"arm_steps": 3, "with_violation": 1}
    assert t["gave_up_reasons"] == {"place": 24, "pick:post_margin": 3, "reach:pick": 1}


# -- candidate 3's option: the two side folds in one step, one arm each (decision 051) -----------------------------


def _paired(setup, ex):
    return _planner(setup, ex, vcfg=P2.V2Config(paired_sides=True))


def test_paired_side_folds_are_off_by_default_and_the_band_sequence_is_v1s():
    assert P2.V2Config().paired_sides is False
    assert P2.V2Config(paired_sides=True).to_dict()["paired_sides"] is True


def test_paired_side_folds_take_each_side_with_its_own_arm_in_one_step(setup):
    ex = FakeEx(lambda side, pick, place, yaw: True)
    pl = _paired(setup, ex)
    assert pl.folds == [("left_side", "right_side"), ("hem_up",)]
    a = pl.next_action(setup[2].initial, 0)
    assert a.label == "sides" and sorted(a.acting) == ["left", "right"] and a.note["pair_both"] is True
    g = a.note["grasps"]
    assert g["left"]["line"] == "left_side" and g["right"]["line"] == "right_side"
    assert a.arms["left"].pick[0] < 0 < a.arms["right"].pick[0]
    assert all(c[0] == ("left" if c[1][0] < 0 else "right") for c in ex.calls)  # never the other side's arm


def test_paired_side_folds_fall_back_to_one_arm_with_the_reason(setup):
    pl = _paired(setup, FakeEx(lambda side, pick, place, yaw: True, two_arm_ok=False))
    a = pl.next_action(setup[2].initial, 0)
    assert a.label == "sides" and len(a.acting) == 1 and a.note["pair_both"] is False
    assert a.note["pair_both_reason"]["kind"] == "arm-arm"
    pl = _paired(setup, FakeEx(lambda side, pick, place, yaw: side == "right"))
    a = pl.next_action(setup[2].initial, 0)
    assert a.acting == ["right"] and a.note["pair_both"] is False
    assert a.note["pair_both_reason"] == "one arm has no plan for its side"


def test_paired_side_folds_retry_one_arm_after_an_infeasible_pair_and_end_at_the_hem(setup):
    pl = _paired(setup, FakeEx(lambda side, pick, place, yaw: True))
    a = pl.next_action(setup[2].initial, 0)
    b = pl.step_infeasible(a, {"reason": "collision", "segment": "carry", "kind": "arm-arm"})
    assert b.label == "sides" and len(b.acting) == 1 and b.note["pair_both"] is False
    assert "hem_both" not in b.note
    pl2 = _paired(setup, FakeEx(lambda side, pick, place, yaw: False))
    c = pl2.next_action(setup[2].initial, 0)
    assert c.done or c.label != "sides"
    assert pl2.phase_end["sides"] == pl2.phase_end["left_side"] == pl2.phase_end["right_side"] == 0
    assert any(e.get("fold") == "sides" and e.get("v2") == "no grasp the executor can plan" for e in pl2.log)


def test_a_paired_side_fold_given_up_is_the_episodes_failure_mode():
    from training.expert import run_v2 as R

    base = {"metric": {"success": False, "iou_ok": False}, "ok": True, "steps": [{"step": "sides"}], "steps_taken": 1,
            "planner_log": [{"fold": "sides", "v2": "no grasp the executor can plan"}]}
    assert R.failure_mode(base) == "unfinished:sides"


@pytest.mark.parametrize("condition", ["on", "off"])
def test_the_protocols_reading_is_recorded_outside_expert_v1s_lines_and_names_the_training_cloth(monkeypatch, tmp_path,
                                                                                              condition):
    """tests/test_expert.py reads every registry line whose run id has "-D-expert" as expert v1's (training cloth, no
    gate). The protocol's reading of "on" is a gate line, so it is recorded under a run id outside that pattern; both
    readings name the training cloth."""
    from training.expert import run_v2 as R

    proto = {**json.loads(R.PROTOCOL.read_text()), "frozen_commit": "abc"}
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "registry.jsonl").write_text(json.dumps(
        {"run_id": "CHUNK", "dirty": False, "bimanual_fold_commit": "abc",
         "config": {"logical_run": proto["conditions"][condition]["logical_run"]}}) + "\n")
    pfile = tmp_path / "experiments" / "expert_v2_gate_protocol.json"
    pfile.write_text(json.dumps(proto))
    monkeypatch.setattr(R, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(R, "PROTOCOL", pfile)
    monkeypatch.setattr(R, "load_protocol", lambda: proto)
    monkeypatch.setattr(R, "_git", lambda *a: "")
    monkeypatch.setattr(R.XR, "_load_episodes", lambda rid: [{"seed": s, "metric": {"success": False}}
                                                            for s in range(9000, 9010)])
    monkeypatch.setattr(R, "summarize", lambda *a: {})
    monkeypatch.setattr(R.sweep, "power_state", lambda: "AC Power")
    monkeypatch.setattr(R.fr, "record_fields", lambda: {"bimanual_fold_commit": "def", "dirty": False,
                                                       "robot_sim_commit": "7ef1a21"})
    lines = []
    monkeypatch.setattr(R.fr, "_append_registry", lines.append)
    assert R.main(["score", "--condition", condition, "CHUNK"]) == 0
    (line,) = lines
    assert "-D-expert" not in line["run_id"] and line["run_id"].endswith(f"-D-gate-expert-v2-{condition}")
    assert line["config"]["cloth"] == sweep.TRAINING_CLOTH and line["kind"] == "eval"
    assert line["gate"] == ("D-expert-v2-protocol" if condition == "on" else None)
