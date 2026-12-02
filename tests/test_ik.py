"""DLS IK (decision 006): FK round trips, determinism, limits, placement invariance, grasp targets."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from training.kinematics import grasp
from training.kinematics.ik import (
    ARM_JOINTS,
    ArmIK,
    IKConfig,
    halton_starts,
    load_planning_limits,
    radical_inverse,
    rotvec_from_matrix,
)
from training.kinematics.rig import ArmPlacement, compose_rig, yaw_matrix
from training.seeds import training_rng

# Two arms at placeholder base poses (the placement study, spec 5.4, picks the real ones).
LEFT = ArmPlacement("left", (-0.35, 0.0, 0.0), 0.0)
RIGHT = ArmPlacement("right", (0.35, 0.05, 0.0), 0.4)


@pytest.fixture(scope="module")
def rig():
    return compose_rig([LEFT, RIGHT], "box")


def test_config_is_the_frozen_decision_006_values() -> None:
    c = IKConfig()
    assert (c.pos_tol, c.rot_tol, c.rot_weight, c.damping, c.max_step, c.max_iters, c.n_restarts, c.stall_tol) == (
        5e-4, 5e-3, 0.1, 1e-2, 0.2, 100, 31, 1e-9,
    )


def test_planning_limits_come_from_joint_limits_json() -> None:
    lim = load_planning_limits()
    assert lim.shape == (6, 2)
    assert np.all(lim[:, 0] < lim[:, 1])
    np.testing.assert_allclose(lim[3], [-1.539, 1.461])  # wrist_flex (models/joint-limits.json)


def test_halton_and_radical_inverse() -> None:
    assert radical_inverse(1, 2) == 0.5
    assert radical_inverse(3, 2) == 0.75
    assert math.isclose(radical_inverse(1, 3), 1 / 3)
    assert math.isclose(radical_inverse(5, 3), 7 / 9)
    lo, hi = np.zeros(6), np.arange(1.0, 7.0)
    h = halton_starts(lo, hi, 31)
    assert h.shape == (31, 6)
    assert np.all((h > lo) & (h < hi))
    np.testing.assert_array_equal(h, halton_starts(lo, hi, 31))


def test_rotvec_matches_scipy_including_near_pi() -> None:
    rng = training_rng(11)
    rots = list(Rotation.random(200, random_state=rng.integers(1 << 30)).as_matrix())
    for ang in (math.pi - 1e-9, math.pi - 1e-4, 1e-10, 0.0):
        for axis in np.eye(3):
            rots.append(Rotation.from_rotvec(axis * ang).as_matrix())
    for r in rots:
        ours = rotvec_from_matrix(r)
        ref = Rotation.from_matrix(r).as_rotvec()
        if np.linalg.norm(ref) > math.pi - 1e-3:  # +-axis ambiguity at pi
            assert math.isclose(np.linalg.norm(ours), np.linalg.norm(ref), abs_tol=1e-7)
            np.testing.assert_allclose(Rotation.from_rotvec(ours).as_matrix(), r, atol=1e-7)
        else:
            np.testing.assert_allclose(ours, ref, atol=1e-9)


@pytest.mark.parametrize("prefix", ["left_", "right_"])
def test_fk_round_trip_on_random_reachable_targets(rig, prefix: str) -> None:
    """Targets = FK of uniform joint vectors inside the planning limits (training-range seed 20261201)."""
    ik = ArmIK(rig.model, prefix)
    rng = training_rng(20261201)
    check = mujoco.MjData(rig.model)
    body = mujoco.mj_name2id(rig.model, mujoco.mjtObj.mjOBJ_BODY, prefix + "Fixed_Jaw")
    qadr = [rig.model.jnt_qposadr[mujoco.mj_name2id(rig.model, mujoco.mjtObj.mjOBJ_JOINT, prefix + n)] for n in ARM_JOINTS]
    n, ok, pos, rot = 150, 0, [], []
    for _ in range(n):
        q = ik.lo + rng.random(6) * (ik.hi - ik.lo)
        p, r = ik.fk(q)
        res = ik.solve(p, r)
        if not res.success:
            continue
        ok += 1
        assert np.all(res.q >= ik.lo) and np.all(res.q <= ik.hi)
        # Independent FK on a fresh MjData.
        check.qpos[qadr] = res.q
        mujoco.mj_kinematics(rig.model, check)
        rr = check.xmat[body].reshape(3, 3)
        pp = check.xpos[body] + rr @ np.asarray(grasp.TCP_FIXED_JAW)
        pos.append(float(np.linalg.norm(pp - p)))
        rot.append(float(np.linalg.norm(rotvec_from_matrix(r @ rr.T))))
    rate = ok / n
    print(
        f"\n{prefix} IK round trip: success {ok}/{n} = {rate:.3f}; pos err max {max(pos) * 1e3:.3f} mm, "
        f"median {np.median(pos) * 1e3:.4f} mm; rot err max {max(rot):.2e} rad"
    )
    assert rate >= 0.97
    assert max(pos) <= IKConfig().pos_tol + 1e-12
    assert max(rot) <= IKConfig().rot_tol + 1e-12


def test_deterministic(rig) -> None:
    ik = ArmIK(rig.model, "left_")
    p, r = np.array([-0.35, -0.25, 0.03]), grasp.top_down(math.pi / 2)
    a = ik.solve(p, r)
    b = ArmIK(rig.model, "left_").solve(p, r)
    assert a.success and b.success
    np.testing.assert_array_equal(a.q, b.q)
    assert (a.start_index, a.iterations) == (b.start_index, b.iterations)


def test_identical_arms_give_identical_solutions_in_their_base_frames(rig) -> None:
    """The right arm is a renamed copy (decision 002): same base-frame target -> same joints."""
    ikl, ikr = ArmIK(rig.model, "left_"), ArmIK(rig.model, "right_")
    p_base = np.array([0.02, -0.27, 0.04])
    r_base = grasp.top_down(1.3)

    def world(a: ArmPlacement):
        ry = yaw_matrix(a.base_yaw)
        return ry @ p_base + np.asarray(a.base_pos), ry @ r_base

    sl = ikl.solve(*world(LEFT))
    sr = ikr.solve(*world(RIGHT))
    assert sl.success and sr.success
    np.testing.assert_allclose(sl.q, sr.q, atol=1e-6)


def test_accept_predicate_rejects_and_moves_on(rig) -> None:
    ik = ArmIK(rig.model, "left_")
    p, r = np.array([-0.35, -0.25, 0.03]), grasp.top_down(math.pi / 2)
    first = ik.solve(p, r)
    seen: list[np.ndarray] = []

    def refuse_first(q: np.ndarray) -> bool:
        seen.append(q)
        return len(seen) > 1

    second = ik.solve(p, r, accept=refuse_first)
    assert second.rejected == 1
    assert second.success and second.start_index > first.start_index
    never = ik.solve(p, r, accept=lambda q: False)
    assert not never.success and never.rejected >= 1 and never.start_index == -1


def test_unreachable_target_fails_cleanly(rig) -> None:
    ik = ArmIK(rig.model, "left_")
    res = ik.solve([-0.35, -1.5, 0.1], grasp.top_down(0.0))
    assert not res.success
    assert res.pos_err > 0.5
    assert len(res.errors) == 1 + IKConfig().n_restarts


@pytest.mark.parametrize("yaw", [math.pi / 2, -math.pi / 2, math.pi])
def test_top_down_grasp_at_table_height(rig, yaw: float) -> None:
    """Base frame: TCP 3 cm above the table, 25 cm in front of the base."""
    ik = ArmIK(rig.model, "left_")
    target = np.array([-0.35, -0.25, 0.03])
    res = ik.solve(target, grasp.top_down(yaw))
    assert res.success
    p, r = ik.fk(res.q)
    np.testing.assert_allclose(r[:, 2], [0, 0, -1], atol=6e-3)
    np.testing.assert_allclose(r[:, 0], [math.cos(yaw), math.sin(yaw), 0], atol=6e-3)


def test_top_down_yaw_window_closed_by_the_wrist_roll_limit(rig) -> None:
    """At this point yaw 0 needs wrist_roll ~ 3.16 rad, beyond the 3.04 planning limit (decision 006)."""
    ik = ArmIK(rig.model, "left_")
    assert not ik.solve([-0.35, -0.25, 0.03], grasp.top_down(0.0)).success
    relaxed = ArmIK(rig.model, "left_", limits=np.array([[-3.14, 3.14]] * 6))
    res = relaxed.solve([-0.35, -0.25, 0.03], grasp.top_down(0.0))
    assert res.success and abs(res.q[5]) > 3.04


@pytest.mark.parametrize("heading_deg", [-120, -90, -60])
def test_scoop_grasp(rig, heading_deg: float) -> None:
    ik = ArmIK(rig.model, "left_")
    h = math.radians(heading_deg)
    target = np.array([-0.35 + 0.35 * math.cos(h), 0.35 * math.sin(h), 0.012])
    rot = grasp.scoop(h, math.radians(30))
    res = ik.solve(target, rot)
    assert res.success
    _, r = ik.fk(res.q)
    z = r[:, 2]
    assert math.isclose(math.degrees(math.asin(-z[2])), 30.0, abs_tol=0.5)
    assert z[:2] @ np.array([math.cos(h), math.sin(h)]) > 0.85
