"""Arm-arm and arm-table checks (decision 006)."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from training.kinematics import grasp
from training.kinematics import collision as collision_mod
from training.kinematics.collision import (
    ALLOWED_TABLE_MIN_M,
    ARM_ARM_MARGIN_M,
    ARM_TABLE_MARGIN_M,
    TRAJ_MAX_STEP_RAD,
    TRAJ_MAX_SWEEP_M,
    CollisionChecker,
    box_box_distance,
    plane_distance,
)
from training.kinematics.ik import ArmIK
from training.kinematics.rig import ArmPlacement, compose_rig
from training.seeds import training_rng

# Two arms facing each other across x = 0 (left points +x, right points -x).
FACING = [ArmPlacement("left", (-0.28, 0.0, 0.0), math.pi / 2), ArmPlacement("right", (0.28, 0.0, 0.0), -math.pi / 2)]


def test_margins_are_the_frozen_decision_006_values() -> None:
    assert (ARM_ARM_MARGIN_M, ARM_TABLE_MARGIN_M, TRAJ_MAX_STEP_RAD) == (0.010, 0.005, 0.02)
    # The scoop fingertip may go at most 3 mm into the table (spec C2's give); samples sweep at most 10 mm.
    assert (ALLOWED_TABLE_MIN_M, TRAJ_MAX_SWEEP_M) == (-0.003, 0.010)


# -- exact box-box distance --------------------------------------------------


def _box(c, rotvec=(0, 0, 0), s=(0.5, 0.5, 0.5)):
    return np.asarray(c, float), Rotation.from_rotvec(rotvec).as_matrix(), np.asarray(s, float)


@pytest.mark.parametrize(
    "b2, expected",
    [
        (_box((1.1, 0, 0)), 0.1),  # face-face gap
        (_box((1.1, 1.2, 0)), math.hypot(0.1, 0.2)),  # edge-edge, axis-aligned
        (_box((1.1, 1.2, 1.3)), math.sqrt(0.01 + 0.04 + 0.09)),  # corner-corner
        (_box((0.98, 0, 0)), -0.02),  # 2 cm overlap
        (_box((0, 0, 0)), -1.0),  # coincident unit cubes
        (_box((0.5 + math.sqrt(0.5) + 0.05, 0, 0), (0, 0, math.pi / 4)), 0.05),  # edge onto a face
    ],
)
def test_box_box_distance_exact(b2, expected: float) -> None:
    b1 = _box((0, 0, 0))
    assert math.isclose(box_box_distance(*b1, *b2), expected, abs_tol=1e-9)
    assert math.isclose(box_box_distance(*b2, *b1), expected, abs_tol=1e-9)


def test_box_box_distance_raises_when_the_solver_does_not_converge(monkeypatch) -> None:
    real = collision_mod.lsq_linear

    def unconverged(*args, **kwargs):
        res = real(*args, **kwargs)
        res.status = 0  # BVLS: iteration limit reached
        return res

    monkeypatch.setattr(collision_mod, "lsq_linear", unconverged)
    with pytest.raises(RuntimeError, match="did not converge"):
        box_box_distance(*_box((0, 0, 0)), *_box((1.1, 0, 0)))


def test_native_geom_distance_never_exceeds_the_exact_box_distance() -> None:
    """Evidence for decision 006: mj_geomDistance (3.7.0, native CCD) is exact or under-reports, never over."""
    rig = compose_rig(FACING, "box")
    cc = CollisionChecker(rig)
    ik = ArmIK(rig.model, "left_")
    rng = training_rng(31)
    m, d = rig.model, cc.data
    n = agree = 0
    for _ in range(30):
        cc.set_config({p: np.r_[ik.lo + rng.random(6) * (ik.hi - ik.lo), rng.uniform(-1.9, 1.0)] for p in cc.prefixes})
        for g1 in cc.arm_geoms["left_"]:
            for g2 in cc.arm_geoms["right_"]:
                exact = cc.geom_distance(g1, g2)
                native = mujoco.mj_geomDistance(m, d, g1, g2, 1.0, None)
                n += 1
                assert native <= exact + 1e-6
                agree += abs(native - exact) < 1e-6
    assert agree / n > 0.98


def test_plane_distance_matches_mujoco_table_contacts() -> None:
    """Cross-check against MuJoCo's own contacts with the (thick) table box."""
    rig = compose_rig(FACING[:1], "box")
    cc = CollisionChecker(rig)
    ik = ArmIK(rig.model, "left_")
    m, d = rig.model, cc.data
    table = rig.table_geom
    skip = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_" + b) for b in ("Base", "Rotation_Pitch")}
    rng = training_rng(32)
    below = 0
    for _ in range(300):
        cc.set_config({"left_": ik.lo + rng.random(6) * (ik.hi - ik.lo)})
        mujoco.mj_collision(m, d)
        touching = {c.geom1 if c.geom2 == table else c.geom2 for c in d.contact[: d.ncon] if table in (c.geom1, c.geom2) and c.dist < 0}
        for g in cc.table_check_geoms["left_"]:
            if m.geom_bodyid[g] in skip:
                continue
            pd = plane_distance(m, d, g)
            if abs(pd) < 1e-6:
                continue
            below += pd < 0
            assert (pd < 0) == (g in touching), (g, pd)
    assert below > 20


# -- arm-arm ------------------------------------------------------------------


def _facing_solutions(rig, gap: float):
    """Both arms top-down at z = 3 cm, TCPs `gap` apart on the x axis, closing axes toward their own bases."""
    ikl, ikr = ArmIK(rig.model, "left_"), ArmIK(rig.model, "right_")
    sl = ikl.solve([-gap / 2, 0.0, 0.03], grasp.top_down(math.pi))
    sr = ikr.solve([gap / 2, 0.0, 0.03], grasp.top_down(0.0))
    assert sl.success and sr.success
    return {"left_": sl.q, "right_": sr.q}


@pytest.mark.parametrize("collision", ["box", "hull"])
def test_detects_a_constructed_arm_arm_collision(collision: str) -> None:
    rig = compose_rig(FACING, collision)
    cc = CollisionChecker(rig)
    q = _facing_solutions(rig, 0.0)  # both TCPs at the same point
    res = cc.arm_arm(q)
    assert not res.ok
    assert res.min_distance < 0 and res.contacts
    hit = {b for v in res.contacts for b in (v.body_a, v.body_b)}
    assert {"left_Fixed_Jaw", "right_Fixed_Jaw"} <= hit  # the two grippers interpenetrate
    assert cc.arm_arm_contacts_mujoco(), "MuJoCo's own narrowphase must agree there is contact"


@pytest.mark.parametrize("collision", ["box", "hull"])
def test_passes_a_separated_pair(collision: str) -> None:
    rig = compose_rig(FACING, collision)
    cc = CollisionChecker(rig)
    q = _facing_solutions(rig, 0.24)
    res = cc.arm_arm(q)
    assert res.ok and res.min_distance > ARM_ARM_MARGIN_M and not res.violations
    assert not cc.arm_arm_contacts_mujoco()


def test_margin_band_is_a_violation_but_not_a_contact() -> None:
    rig = compose_rig(FACING, "box")
    q = _facing_solutions(rig, 0.24)
    d = CollisionChecker(rig).arm_arm(q).min_distance
    strict = CollisionChecker(rig, arm_margin=d + 0.001).arm_arm(q)
    assert not strict.ok and not strict.contacts


def test_screened_minimum_equals_brute_force() -> None:
    rig = compose_rig(FACING, "box")
    cc = CollisionChecker(rig)
    ik = ArmIK(rig.model, "left_")
    rng = training_rng(33)
    for _ in range(25):
        cc.set_config({p: ik.lo + rng.random(6) * (ik.hi - ik.lo) for p in cc.prefixes})
        res = cc.arm_arm_now()
        brute = [cc.geom_distance(a, b) for a in cc.arm_geoms["left_"] for b in cc.arm_geoms["right_"]]
        assert math.isclose(res.min_distance, min(brute), abs_tol=1e-12)
        assert len(res.violations) == sum(x < ARM_ARM_MARGIN_M for x in brute)


def _expected_steps(cc: CollisionChecker, a: dict, b: dict) -> int:
    """Decision 006: n = max(1, ceil(max|dq| / TRAJ_MAX_STEP), ceil(sum_arms sum_j |dq_j| L_j / TRAJ_MAX_SWEEP))."""
    span = max(float(np.max(np.abs(np.asarray(b[k]) - np.asarray(a[k])))) for k in a)
    sweep = sum(float(np.abs(np.asarray(b[k]) - np.asarray(a[k])) @ cc.levers[k][: len(a[k])]) for k in a)
    return max(1, math.ceil(span / TRAJ_MAX_STEP_RAD), math.ceil(sweep / TRAJ_MAX_SWEEP_M))


def test_trajectory_check() -> None:
    rig = compose_rig(FACING, "box")
    cc = CollisionChecker(rig)
    apart, apart2, together = _facing_solutions(rig, 0.20), _facing_solutions(rig, 0.24), _facing_solutions(rig, 0.0)
    ok = cc.trajectory([apart2, apart, apart2])
    assert ok.ok and ok.n_samples == 1 + 2 * _expected_steps(cc, apart2, apart)
    assert ok.min_arm_arm > ARM_ARM_MARGIN_M
    bad = cc.trajectory([apart2, apart, together])
    assert not bad.ok and bad.first_bad_segment == 1
    assert 0 < bad.first_bad_sample < bad.n_samples


def _corners(m: mujoco.MjModel, d: mujoco.MjData, geoms) -> np.ndarray:
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)
    out = []
    for g in geoms:
        assert m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
        r = d.geom_xmat[g].reshape(3, 3)
        out.append(d.geom_xpos[g] + (signs * m.geom_size[g]) @ r.T)
    return np.vstack(out)


def test_joint_levers_bound_how_far_any_geom_point_moves() -> None:
    """|displacement of any collision-geom point| <= sum_j |dq_j| L_j for a straight joint-space move."""
    rig = compose_rig(FACING, "box")
    cc = CollisionChecker(rig)
    ik = ArmIK(rig.model, "left_")
    lo, hi = np.r_[ik.lo, -1.9], np.r_[ik.hi, 1.0]
    rng = training_rng(34)
    worst = 0.0
    for _ in range(300):
        q0 = {p: lo + rng.random(7) * (hi - lo) for p in cc.prefixes}
        dq = {p: rng.uniform(-0.05, 0.05, 7) for p in cc.prefixes}
        cc.set_config(q0)
        before = {p: _corners(rig.model, cc.data, cc.arm_geoms[p]) for p in cc.prefixes}
        cc.set_config({p: q0[p] + dq[p] for p in cc.prefixes})
        for p in cc.prefixes:
            moved = float(np.max(np.linalg.norm(_corners(rig.model, cc.data, cc.arm_geoms[p]) - before[p], axis=1)))
            bound = float(np.abs(dq[p]) @ cc.levers[p])
            assert moved <= bound + 1e-12
            worst = max(worst, moved / bound)
    assert worst > 0.3  # the bound is conservative but not vacuous
    # Levers shrink toward the tool, and the shoulder lever spans the arm (about its 52 cm reach).
    for p in cc.prefixes:
        assert np.all(np.diff(cc.levers[p][:6]) <= 1e-12)
        assert 0.4 < cc.levers[p][0] < 0.8


def test_trajectory_samples_bound_the_joint_step_and_the_swept_distance() -> None:
    rig = compose_rig(FACING, "box")
    cc = CollisionChecker(rig)
    ik = ArmIK(rig.model, "left_")
    rng = training_rng(35)
    for _ in range(20):
        wps = [{p: ik.lo + rng.random(6) * (ik.hi - ik.lo) for p in cc.prefixes} for _ in range(3)]
        samples = cc.trajectory_samples(wps)
        assert len(samples) == 1 + sum(_expected_steps(cc, wps[i], wps[i + 1]) for i in range(2))
        for (_, a), (_, b) in zip(samples, samples[1:]):
            dq = {p: np.abs(b[p] - a[p]) for p in cc.prefixes}
            assert max(float(v.max()) for v in dq.values()) <= TRAJ_MAX_STEP_RAD + 1e-12
            assert sum(float(dq[p] @ cc.levers[p][:6]) for p in cc.prefixes) <= TRAJ_MAX_SWEEP_M + 1e-12


def test_a_passing_trajectory_keeps_the_guaranteed_clearance_between_samples() -> None:
    """Between samples the arms come at most TRAJ_MAX_SWEEP / 2 closer, so a pass means >= 5 mm everywhere."""
    rig = compose_rig(FACING, "box")
    cc = CollisionChecker(rig)
    wps = [_facing_solutions(rig, 0.24), _facing_solutions(rig, 0.20), _facing_solutions(rig, 0.24)]
    coarse = cc.trajectory(wps)
    assert coarse.ok
    dense = cc.trajectory_samples(wps, max_step=TRAJ_MAX_STEP_RAD / 10, max_sweep=TRAJ_MAX_SWEEP_M / 10)
    assert len(dense) > 5 * coarse.n_samples
    aa, tb = math.inf, math.inf
    for _, q in dense:
        cc.set_config(q)
        aa, tb = min(aa, cc.arm_arm_now().min_distance), min(tb, cc.arm_table_now().min_distance)
    assert aa >= ARM_ARM_MARGIN_M - TRAJ_MAX_SWEEP_M / 2
    assert tb >= ARM_TABLE_MARGIN_M - TRAJ_MAX_SWEEP_M / 2


def test_every_call_sets_every_arm() -> None:
    """No arm keeps a configuration from an earlier call: results never depend on call history."""
    rig = compose_rig(FACING, "box")
    cc = CollisionChecker(rig)
    q = _facing_solutions(rig, 0.24)
    with pytest.raises(ValueError, match="right_"):
        cc.arm_arm({"left_": q["left_"]})
    with pytest.raises(ValueError, match="right_"):
        cc.arm_table({"left_": q["left_"]})
    with pytest.raises(ValueError, match="right_"):
        cc.trajectory([{"left_": q["left_"]}])
    with pytest.raises(ValueError, match="other_"):
        cc.set_config({**q, "other_": q["left_"]})
    first = cc.arm_arm(q).min_distance
    cc.arm_arm(_facing_solutions(rig, 0.0))
    assert cc.arm_arm(q).min_distance == first
    # Six values put the gripper at its qpos0, whatever an earlier seven-value call set.
    cc.arm_arm({p: np.r_[v, 0.9] for p, v in q.items()})
    assert cc.arm_arm(q).min_distance == first
    gadr = cc.qadr["left_"][6]
    assert cc.data.qpos[gadr] == rig.model.qpos0[gadr]


# -- arm-table ----------------------------------------------------------------


def test_arm_table_top_down_clearance() -> None:
    rig = compose_rig([ArmPlacement("left")], "box")
    cc = CollisionChecker(rig)
    ik = ArmIK(rig.model, "left_")
    fin = grasp.lower_fingertip_geom(rig.model, "left_")
    # Top-down with the TCP 2 cm up: the fin tip (11 mm past the TCP) clears the table by 9 mm.
    hi = ik.solve([0.0, -0.25, 0.02], grasp.top_down(math.pi / 2))
    assert hi.success
    r = cc.arm_table({"left_": hi.q})
    assert r.ok and math.isclose(r.min_distance, 0.02 - (grasp.FINGERTIP_PLANE_Z_F - grasp.TCP_FIXED_JAW[2]), abs_tol=1e-3)
    # TCP at the table: the fin goes 11 mm into the table -> violation and contact on the fin.
    lo = ik.solve([0.0, -0.25, 0.0], grasp.top_down(math.pi / 2))
    assert lo.success
    r = cc.arm_table({"left_": lo.q})
    assert not r.ok and r.contacts and r.closest.geom_a == fin


SCOOP = grasp.scoop(-math.pi / 2, math.radians(30))


def test_scoop_allowance_has_a_depth_limit() -> None:
    """S3 allows the lower fingertip to touch during a scoop, not to sink 2 cm into the table."""
    rig = compose_rig([ArmPlacement("left")], "box")
    cc = CollisionChecker(rig)
    ik = ArmIK(rig.model, "left_")
    fin = grasp.lower_fingertip_geom(rig.model, "left_")
    allow = {"left_": [fin]}
    # TCP 1.2 cm up (what the superseded reach profile called a scoop): the fin box is about 20 mm into the table.
    deep = ik.solve([0.0, -0.35, 0.012], SCOOP)
    assert deep.success
    r = cc.arm_table({"left_": deep.q}, allowed=allow)
    assert not r.ok and r.contacts and {v.geom_a for v in r.violations} == {fin}
    assert r.min_distance < -0.015
    # TCP set so the fin's lowest point is 1 mm into the table: passes only with the fin allowed.
    z = grasp.tcp_height_for_fin(rig.model, "left_", SCOOP, fin_z=-0.001)
    touch = ik.solve([0.0, -0.35, z], SCOOP)
    assert touch.success
    plain = cc.arm_table({"left_": touch.q})
    assert not plain.ok and {v.geom_a for v in plain.violations} == {fin}
    r = cc.arm_table({"left_": touch.q}, allowed=allow)
    assert r.ok and r.closest.geom_a == fin and -0.002 < r.min_distance < 0  # reported, though allowed
    # A contact-only allowance (minimum 0) rejects the same 1 mm press.
    assert not CollisionChecker(rig, allowed_min=0.0).arm_table({"left_": touch.q}, allowed=allow).ok


@pytest.mark.parametrize("fin_z_mm", [-8.0, -4.0, -2.0, -1.0, 0.0, 3.0, 8.0])
def test_allowed_geom_passes_iff_at_or_above_the_allowed_minimum(fin_z_mm: float) -> None:
    rig = compose_rig([ArmPlacement("left")], "box")
    cc = CollisionChecker(rig)
    ik = ArmIK(rig.model, "left_")
    fin = grasp.lower_fingertip_geom(rig.model, "left_")
    z = grasp.tcp_height_for_fin(rig.model, "left_", SCOOP, fin_z=fin_z_mm / 1e3)
    res = ik.solve([0.0, -0.40, z], SCOOP)
    assert res.success
    r = cc.arm_table({"left_": res.q}, allowed={"left_": [fin]})
    depth = plane_distance(rig.model, cc.data, fin)
    assert abs(depth - fin_z_mm / 1e3) < 1e-3  # IK tolerance: 0.5 mm and 5 mrad
    others = [plane_distance(rig.model, cc.data, g) for g in cc.table_check_geoms["left_"] if g != fin]
    assert min(others) >= ARM_TABLE_MARGIN_M  # only the fin is near the table in a scoop
    assert r.ok == (depth >= ALLOWED_TABLE_MIN_M)
    assert r.ok == (fin_z_mm > -3.0)


def test_base_is_excluded_from_the_table_check() -> None:
    rig = compose_rig([ArmPlacement("left")], "box")
    cc = CollisionChecker(rig)
    base_geoms = set(rig.geom_ids("left_")) - set(cc.table_check_geoms["left_"])
    assert base_geoms and all(
        mujoco.mj_id2name(rig.model, mujoco.mjtObj.mjOBJ_BODY, rig.model.geom_bodyid[g]) == "left_Base" for g in base_geoms
    )
