"""Exact verification of a placement (decision 007): park pose, per-target IK with both arms, summary logic."""

from __future__ import annotations

import math

import numpy as np
import pytest

from training.garment import flat_shirt as fs
from training.garment.tier1 import Tier1Config
from training.kinematics import grasp
from training.kinematics.ik import rotvec_from_matrix
from training.studies.placement import geometry as geo
from training.studies.placement import reach_map as rm
from training.studies.placement import verify as ve
from training.studies.placement.search import Pose


@pytest.fixture(scope="module")
def park():
    return ve.park_pose()


def test_park_pose_is_compact_and_collision_free(park):
    q, info = park
    assert q[0] == 0.0
    assert info["horizontal_reach_m"] < 0.2  # folded over its base
    sc = rm.SelfCollision("left")
    assert sc.free(q)
    from training.kinematics.collision import CollisionChecker
    from training.kinematics.rig import ArmPlacement, compose_rig

    cc = CollisionChecker(compose_rig([ArmPlacement("left")]))
    assert cc.arm_table({"left_": q}).ok
    q2, info2 = ve.park_pose(sc)  # deterministic
    np.testing.assert_array_equal(q, q2)


# Both bases on the hem side, arms facing +y (base -y = world +y at yaw 180 deg).
PLACEMENT = ve.Placement(Pose(-0.25, -0.45, math.pi), Pose(0.25, -0.45, math.pi))


@pytest.fixture(scope="module")
def worker(park):
    shape = (len(rm.R_GRID_M), len(rm.PHI_GRID_DEG), len(rm.PSI_GRID_DEG))
    ok = {n: np.ones(shape, bool) for n in rm.FAMILIES}  # every yaw tried, in grid order
    sig = {n: np.zeros(shape) for n in rm.FAMILIES}
    ve._init(PLACEMENT, park[0], ok, sig)
    return ve._V


def test_assign_sides_matches_the_test_placement():
    p = ve.assign_sides(PLACEMENT.right, PLACEMENT.left)
    assert p == PLACEMENT


def test_a_reachable_top_down_target(worker):
    # 0.25 m in front of the left base
    xy = np.array([-0.25, -0.45]) + 0.25 * np.array([0.0, 1.0])
    r = ve.solve_target("left_", xy, ("td_pick",))
    assert r["ok"] and r["family"] == "td_pick"
    ik = worker["ik"]["left_"]
    p, rot = ik.fk(np.array(r["q"]))
    assert np.linalg.norm(p - [xy[0], xy[1], rm.TOP_DOWN_PICK_Z_M]) <= 5e-4 + 1e-12
    psi = math.radians(r["psi_base_deg"]) + PLACEMENT.left.yaw
    assert np.linalg.norm(rotvec_from_matrix(grasp.top_down(psi) @ rot.T)) <= 5e-3 + 1e-12
    assert r["arm_arm_min"] >= 0.010 and r["table_min"] >= 0.005
    assert r["r_base"] == pytest.approx(0.25)


def test_a_target_beyond_top_down_reach_fails_but_a_scoop_reaches_it(worker):
    xy = np.array([-0.25, -0.45]) + 0.45 * np.array([0.0, 1.0])
    assert not ve.solve_target("left_", xy, ("td_pick",))["ok"]
    r = ve.solve_target("left_", xy, ("td_pick", "scoop30"))
    assert r["ok"] and r["family"] == "scoop30"
    assert -0.003 <= r["table_min"] <= 0.0


def test_the_other_arm_is_held_where_asked(worker):
    # A point between the bases, 0.29 m from each: holding the left arm there must keep the right arm off it.
    xy = np.array([0.0, -0.30])
    rl = ve.solve_target("left_", xy, ("td_pick",))
    assert rl["ok"]
    rr = ve.solve_target("right_", xy + [0.0, 0.0], ("td_pick",), hold={"left_": np.array(rl["q"])})
    assert not rr["ok"]  # same point: the grippers would overlap
    rr2 = ve.solve_target("right_", np.array([0.25, -0.20]), ("td_pick",), hold={"left_": np.array(rl["q"])})
    assert rr2["ok"] and rr2["arm_arm_min"] >= 0.010


def _fake_results(S, T, ok_left, ok_right, hem):
    res = []
    for s in range(S):
        arms = {}
        for p, okm in (("left_", ok_left), ("right_", ok_right)):
            arms[p] = [
                {"ok": bool(okm[s, t]), "family": "td_pick", "q": [0.0] * 6, "pos_err": 1e-4, "rot_err": 1e-3,
                 "sigma_min": 0.05, "joint_margin": 0.2, "table_min": 0.006, "arm_arm_min": 0.05, "tried": 1, "r_base": 0.2}
                if okm[s, t] else {"ok": False, "tried": 0, "map_skip": True, "r_base": 0.5}
                for t in range(T)
            ]
        res.append({"sample": s, "arms": arms, "hem2": {"left_BL+right_BR": {"ok": bool(hem[s])}, "right_BL+left_BR": {"ok": False}}})
    return res


def test_summary_items_follow_the_arm_results():
    shirt = fs.size_candidates()["gildan_5000B_youth_XS"].params
    samples = geo.zone_samples()[:4]
    targets = geo.targets_zone(shirt, samples, Tier1Config())
    S, T = targets.shape[:2]
    names = geo.target_names()
    it = geo.items()
    left = np.zeros((S, T), bool)
    right = np.zeros((S, T), bool)
    left[:, names.index("kp:hem_left")] = True
    right[:2, names.index("kp:hem_left")] = True
    right[:, names.index("kp:hem_right")] = True
    # relay: every stage of both corners on samples 0 and 1 only, by the left arm
    for name, (p, q) in it.relay.items():
        left[:2, p] = left[:2, q] = True
    hem = np.array([True, False, False, False])
    shape = (len(rm.R_GRID_M), len(rm.PHI_GRID_DEG), len(rm.PSI_GRID_DEG))
    maps = {n: rm.ReachMap(n, np.ones(shape, bool), np.ones(shape, bool), np.zeros(shape + (6,)), *(np.zeros(shape),) * 5)
            for n in rm.FAMILIES}
    s = ve.summarize(_fake_results(S, T, left, right, hem), PLACEMENT, maps, targets, "top_down", samples)
    assert s["items"]["kp:hem_left"]["fraction"] == 1.0
    assert s["items"]["kp:hem_left"]["by_arm"] == {"left": 1.0, "right": 0.5}
    assert s["items"]["kp:shoulder_left"]["fraction"] == 0.0
    assert s["items"]["hem2"]["fraction"] == 0.25
    assert s["items"]["hem_relay"]["fraction"] == 0.5
    assert s["items"]["hem_any"]["fraction"] == 0.5  # sample 0 both ways, sample 1 relay only
    assert s["items"]["flat_hem_corners_by_each_arm"]["fraction"] == 0.0  # left arm never reaches hem_right
    assert not s["gate_a_items_all_covered"] and s["gate_a_worst_fraction"] == 0.0
    assert s["map_skipped"] == int((~left).sum() + (~right).sum())
