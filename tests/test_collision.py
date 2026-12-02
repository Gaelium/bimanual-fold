"""Arm-arm and arm-table checks (decision 006)."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from training.kinematics import grasp
from training.kinematics.collision import (
    ARM_ARM_MARGIN_M,
    ARM_TABLE_MARGIN_M,
    TRAJ_MAX_STEP_RAD,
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


def test_trajectory_check() -> None:
    rig = compose_rig(FACING, "box")
    cc = CollisionChecker(rig)
    apart, apart2, together = _facing_solutions(rig, 0.20), _facing_solutions(rig, 0.24), _facing_solutions(rig, 0.0)
    ok = cc.trajectory([apart2, apart, apart2])
    span = max(float(np.max(np.abs(apart[k] - apart2[k]))) for k in apart)
    assert ok.ok and ok.n_samples == 1 + 2 * math.ceil(span / TRAJ_MAX_STEP_RAD)
    assert ok.min_arm_arm > ARM_ARM_MARGIN_M
    bad = cc.trajectory([apart2, apart, together])
    assert not bad.ok and bad.first_bad_segment == 1
    assert 0 < bad.first_bad_sample < bad.n_samples


# -- arm-table ----------------------------------------------------------------


def test_arm_table_top_down_clearance_and_scoop_allowance() -> None:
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
    # Scoop: only the lower fingertip touches; allowed under S3 during a scoop.
    sc = ik.solve([0.0, -0.35, 0.012], grasp.scoop(-math.pi / 2, math.radians(30)))
    assert sc.success
    plain = cc.arm_table({"left_": sc.q})
    assert not plain.ok and {v.geom_a for v in plain.violations} == {fin}
    assert cc.arm_table({"left_": sc.q}, allowed={"left_": [fin]}).ok


def test_base_is_excluded_from_the_table_check() -> None:
    rig = compose_rig([ArmPlacement("left")], "box")
    cc = CollisionChecker(rig)
    base_geoms = set(rig.geom_ids("left_")) - set(cc.table_check_geoms["left_"])
    assert base_geoms and all(
        mujoco.mj_id2name(rig.model, mujoco.mjtObj.mjOBJ_BODY, rig.model.geom_bodyid[g]) == "left_Base" for g in base_geoms
    )
