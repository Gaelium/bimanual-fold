"""Arm model variants with the cloth gripper (C8, decision 031): new files only, primitive collisions,
inertia from the CAD, the rig variant composes."""

from __future__ import annotations

import hashlib
import json
import re

import mujoco
import numpy as np
import pytest

from hardware.gripper import model as M
from hardware.gripper.cad import params as P
from tools import arm_model as am

LINKS = ("Fixed_Jaw", "Moving_Jaw")


def _link_block(xml: str, name: str) -> str:
    m = re.search(rf"  <link\s+name=\"{name}\">[\s\S]*?</link>\n", xml)
    assert m, name
    return m.group(0)


@pytest.mark.parametrize("side", am.SIDES)
def test_committed_variant_files_are_what_the_builder_writes(side: str) -> None:
    assert M.variant_urdf_path(side).read_text() == M.variant_urdf(side)
    assert json.loads(M.variant_profile_path(side).read_text()) == M.variant_profile(side)


def test_committed_rig_variant_is_what_the_builder_writes() -> None:
    assert json.loads((M.RIG_DIR / "rig.json").read_text()) == M.variant_manifest()


@pytest.mark.parametrize("side", am.SIDES)
def test_variant_keeps_every_other_link_and_joint_of_the_stock_urdf(side: str) -> None:
    stock = am.urdf_path(side).read_text()
    var = M.variant_urdf(side)
    names = re.findall(r"<link\s+name=\"([^\"]+)\"", stock)
    for n in names:
        if n in (f"{side}_Fixed_Jaw", f"{side}_Moving_Jaw", f"{side}_camera"):
            continue
        assert _link_block(var, n) == _link_block(stock, n), n
    assert f"{side}_camera" not in var


@pytest.mark.parametrize("side", am.SIDES)
def test_gripper_links_have_at_most_8_primitive_collisions(side: str) -> None:
    m = M.variant_arm_spec(side).compile()
    for link in LINKS:
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_{link}")
        geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
        assert 1 <= len(geoms) <= 8, link
        assert all(m.geom_type[g] in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER) for g in geoms)


def test_gripper_joint_is_the_rack() -> None:
    m = M.variant_arm_spec("left").compile()
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "left_gripper")
    assert m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE
    assert m.jnt_range[j].tolist() == pytest.approx([0.0, (P.APERTURE + P.OVERTRAVEL_CMD) / 1000])
    assert m.jnt_axis[j].tolist() == pytest.approx([-1.0, 0.0, 0.0])


def test_collision_primitives_lie_on_the_cad() -> None:
    """Every primitive's corners lie within its link's CAD mesh bounds (+0.5 mm); the grip face and tip are exact."""
    m = M.variant_arm_spec("left").compile()
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    for link in LINKS:
        tris = M.combined_link_mesh(link).reshape(-1, 3)
        lo, hi = tris.min(0) - 5e-4, tris.max(0) + 5e-4
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"left_{link}")
        xb, rb = d.xpos[b], d.xmat[b].reshape(3, 3)
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != b or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
                continue
            c = rb.T @ (d.geom_xpos[g] - xb)
            r = rb.T @ d.geom_xmat[g].reshape(3, 3)
            sg = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
            pts = c + (sg * m.geom_size[g]) @ r.T
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
            assert np.all(pts >= lo) and np.all(pts <= hi), name
    grip = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "left_lower_wedge_grip")
    fj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_Fixed_Jaw")
    c = d.xmat[fj].reshape(3, 3).T @ (d.geom_xpos[grip] - d.xpos[fj])
    assert c[0] + m.geom_size[grip][0] == pytest.approx(P.GRIP_X / 1000, abs=1e-9)
    assert c[2] + m.geom_size[grip][2] == pytest.approx(P.TIP_Z / 1000, abs=1e-9)


def test_inertials_are_the_cad_at_the_cited_densities_plus_screws() -> None:
    inn = M.link_inertials()
    for link, v in inn.items():
        parts = sum(r["mass_g"] for r in v["items"])
        assert v["mass_kg"] * 1000 == pytest.approx(parts, abs=0.05)
        assert np.all(np.linalg.eigvalsh(v["inertia"]) > 0)
    m = M.variant_arm_spec("left").compile()
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_Fixed_Jaw")
    assert m.body_mass[b] == pytest.approx(inn["Fixed_Jaw"]["mass_kg"], rel=1e-5)


def test_rig_variant_composes_and_holds_park() -> None:
    from tools import rig_model as rmod

    man = json.loads((M.RIG_DIR / "rig.json").read_text())
    assert man["variant_of"]["sha256"] == hashlib.sha256((am.REPO_ROOT / "models/rig/rig.json").read_bytes()).hexdigest()
    m = rmod.compose(man).compile()
    assert m.nu == 14
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    for _ in range(500):
        mujoco.mj_step(m, d)
    assert d.ncon == 0
    assert np.abs(d.qvel).max() < 1e-2


def test_profile_keeps_the_stock_keys() -> None:
    for side in am.SIDES:
        stock = json.loads(am.profile_path(side).read_text())
        var = M.variant_profile(side)
        assert set(var) == set(stock)
        for js, jv in zip(stock["joints"], var["joints"]):
            assert set(js) == set(jv)
            if not js["jointName"].endswith("gripper"):
                assert js == jv
        g = var["actuatorConfig"]["perJoint"][f"{side}_gripper"]
        assert g["kp"] == pytest.approx(P.k("upper_x") * 1000, abs=0.1)
        assert g["forcerange"][1] == pytest.approx(1.765 / (P.R_PITCH / 1000), abs=0.1)


def test_variant_gripper_joint_dynamics_are_pinned() -> None:
    """The slide inherits the profile's defaultArmature and defaultFrictionloss (Simulo's actuatorConfig has no
    per-joint armature or friction), read in slide units: 0.1 kg and 0.1 N; no joint damping; the position
    actuator's kv from damping ratio 1. Decision 031 question 2 records the consequence; a profile change that
    moves any of these must show up here."""
    from tools import rig_model as rmod

    rig = rmod.load_rig(M.RIG_DIR / "rig.xml")
    single = M.actuated_variant_spec("left", "left_").compile()
    for m, prefix in ((rig, "left_"), (rig, "right_"), (single, "left_")):
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, prefix + "gripper")
        dof = m.jnt_dofadr[j]
        a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, prefix + "gripper")
        assert m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE
        assert m.dof_armature[dof] == pytest.approx(0.1, abs=1e-12)
        assert m.dof_frictionloss[dof] == pytest.approx(0.1, abs=1e-12)
        assert m.dof_damping[dof] == 0.0
        assert m.actuator_gainprm[a, 0] == pytest.approx(1679.3, abs=1e-9)
        assert m.actuator_forcerange[a].tolist() == pytest.approx([-141.2, 141.2], abs=1e-9)
        assert -m.actuator_biasprm[a, 2] == pytest.approx(30.53, abs=0.01)  # 2 sqrt(kp (0.1 kg + the 38.8 g jaw))
