"""Arm envelope, platform keep-out, park-pose tests and the actuated model (decision 008)."""

from __future__ import annotations

import json
import math

import mujoco
import numpy as np
import pytest

from tools.arm_model import REPO_ROOT
from training.kinematics.rig import ArmPlacement, compose_rig
from training.studies.camera import coverage as cv
from training.studies.camera import park as pk
from training.studies.camera import platform as pf
from training.studies.camera import pose as ps


@pytest.fixture(scope="module")
def placement() -> dict:
    return json.loads((REPO_ROOT / "models" / "rig" / "placement.json").read_text())


@pytest.fixture(scope="module")
def envelope() -> pf.Envelope:
    return pf.arm_envelope(n_samples=300, n_polish=2)


def test_envelope_bounds_hold_and_are_tight(envelope):
    assert envelope.sampled_height_m <= envelope.height_bound_m
    assert envelope.sampled_radius_m <= envelope.radius_bound_m
    # The bounds are within a few centimetres of what the arm actually reaches (decision 008's margins rely on it).
    assert envelope.height_bound_m - envelope.sampled_height_m < 0.03
    assert envelope.radius_bound_m - envelope.sampled_radius_m < 0.03
    assert 0.6 < envelope.height_bound_m < 0.75 and 0.55 < envelope.radius_bound_m < 0.7


def test_box_colliders_contain_the_cad_meshes():
    """The occlusion and envelope checks use the box colliders; every CAD visual vertex must lie inside one of them."""
    from training.studies.placement.render import _arm_visual_spec

    rig = compose_rig([ArmPlacement("left")], "box", table=False)
    m, d = rig.model, mujoco.MjData(rig.model)
    vm = _arm_visual_spec("left").compile()
    vd = mujoco.MjData(vm)
    rng = np.random.default_rng(3)
    for q in rng.uniform(-1.0, 1.0, size=(3, 7)):
        d.qpos[:7] = q
        vd.qpos[:7] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_kinematics(vm, vd)
        for g in range(vm.ngeom):
            if vm.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mid = vm.geom_dataid[g]
            v = vm.mesh_vert[vm.mesh_vertadr[mid]: vm.mesh_vertadr[mid] + vm.mesh_vertnum[mid]]
            pts = vd.geom_xpos[g] + v @ vd.geom_xmat[g].reshape(3, 3).T
            out = np.full(len(pts), np.inf)
            for h in range(m.ngeom):
                loc = (pts - d.geom_xpos[h]) @ d.geom_xmat[h].reshape(3, 3)
                out = np.minimum(out, np.linalg.norm(np.maximum(np.abs(loc) - m.geom_size[h], 0.0), axis=1))
            assert out.max() < 1e-6, mujoco.mj_id2name(vm, mujoco.mjtObj.mjOBJ_BODY, vm.geom_bodyid[g])


def test_keepout_boxes_and_footprint(envelope, placement):
    pose = ps.nadir(0.0, 0.0, 0.94)
    bases = [tuple(a["base_xy"]) for a in placement["arms"].values()]
    r = envelope.radius_bound_m + 0.03
    y0 = pf.min_footprint_y(bases, 0.15, r)
    fp = pf.footprint_rect(0.15, y0, 0.3)
    # Every footprint point is at least r from both pan axes, and the bound is tight at the near corner.
    for x in np.linspace(-0.15, 0.15, 31):
        for bx, by in bases:
            assert math.hypot(x - bx, y0 - by) >= r - 1e-9
    assert min(math.hypot(0.15 * np.sign(bx) - bx, y0 - by) for bx, by in bases) == pytest.approx(r, abs=1e-6)
    boxes = pf.keepout_boxes(pose.centre, pose.R, (0.0, y0 + 0.05), envelope.height_bound_m + 0.03, fp)
    names = [b.name for b in boxes]
    assert names == ["camera_and_clamp", "boom", "post", "footprint_column"]
    cam, boom = boxes[0], boxes[1]
    # The camera box starts just in front of the lens and extends up through the body and the clamp.
    assert cam.zmin == pytest.approx(0.94 - pf.LENS_PROTRUSION_M)
    assert boom.zmin >= cam.zmin
    assert boxes[2].centre[:2] == (0.0, pytest.approx(y0 + 0.05))


def test_shadow_tester():
    region = np.array([[x, y] for x in np.linspace(-0.1, 0.1, 21) for y in np.linspace(-0.1, 0.1, 21)])
    centres = [np.array([0.0, 0.0, 1.0])]
    t = pk.ShadowTester(region, centres)
    sg = pf._SIGNS * np.array([0.02, 0.02, 0.02])
    over = np.array([0.0, 0.0, 0.3]) + sg  # a 4 cm cube 30 cm above the region's centre
    beside = np.array([0.5, 0.0, 0.3]) + sg  # off to the side: its shadow falls outward
    assert t.hits(over) > 0 and t.hits(beside) == 0
    assert t.hits(np.array([0.0, 0.0, 1.2]) + sg) == 10**9  # above the camera: blocking by definition


def test_actuated_spec_compiles_to_actuated_model():
    from tools.actuator_study import actuated_model, actuated_spec
    from tools.arm_model import profile_path, read_assets, urdf_path

    prof = json.loads(profile_path("left").read_text())
    args = (urdf_path("left").read_text(), read_assets("left"), prof["actuatorConfig"], "left_")
    a, b = actuated_model(*args), actuated_spec(*args).compile()
    assert a.nu == b.nu == 7
    assert np.array_equal(a.actuator_gainprm, b.actuator_gainprm) and np.array_equal(a.actuator_forcerange, b.actuator_forcerange)
    assert np.array_equal(a.body_mass, b.body_mass)


def test_hold_test_and_gravity(placement):
    rated, stall = pk.servo_ratings()
    assert rated[0] == pytest.approx(22.5 * 0.0980665) and stall[3] == pytest.approx(30 * 0.0980665)
    h = pk.hold_test("left", np.zeros(6), hold_s=1.5)
    assert h["holds"] and not h["saturated"] and h["max_table_contacts"] == 0
    # With Simulo's box self-contacts the wrist cluster's overlapping boxes drive the wrist even at q = 0 (reported, not the bar).
    hs = pk.hold_test("left", np.zeros(6), hold_s=1.5, self_contacts=True)
    assert "left_Moving_Jaw|left_wrist_yaw" in hs["box_self_contacts_at_end_m"]
    # Folded flat on the table: contact, so not a park.
    flat = pk.hold_test("left", np.array([0.0, -3.0, 0.1, 0.0, 0.0, 0.0]), hold_s=1.0)
    assert flat["max_table_contacts"] > 0 and not flat["holds"]
    g = pk.gravity_torque(pk.actuated_arm("left", ground=False), np.array([0.0, -1.5, 0.1, 0.0, 0.0, 0.0]))
    assert np.abs(g[1]) > np.abs(g[0])


def test_region_shadow_raster_is_larger_than_the_region(placement):
    a = cv.region_raster(placement, cv.REGION_MARGIN_M)
    b = cv.region_raster(placement, cv.REGION_MARGIN_M + pk.SHADOW_MARGIN_M)
    assert np.all(b[a]) and b.sum() > a.sum()
