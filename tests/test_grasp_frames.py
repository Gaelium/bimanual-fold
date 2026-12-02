"""Grasp frames have the intended axes, and the gripper axes match the URDF (decision 006)."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from training.kinematics import grasp
from training.kinematics.rig import ArmPlacement, compose_rig


@pytest.fixture(scope="module", params=["left", "right"])
def arm(request):
    side = request.param
    return compose_rig([ArmPlacement(side)], "box"), f"{side}_"


def test_gripper_axes_derived_from_the_model(arm) -> None:
    rig, prefix = arm
    ax = grasp.gripper_axes_from_model(rig.model, prefix)
    # The URDF writes pi/2 as 1.5708 (and pi as 3.1416), so the axis is off by about 7e-6.
    np.testing.assert_allclose(ax["hinge_axis_F"], grasp.HINGE_AXIS_F, atol=1e-5)
    np.testing.assert_allclose(ax["hinge_anchor_F"], [0.020214, 0.0020289, 0.021614], atol=1e-6)
    assert math.isclose(ax["fingertip_z_F"], grasp.FINGERTIP_PLANE_Z_F, abs_tol=2e-4)
    assert math.isclose(ax["grip_face_x_F"], grasp.FIXED_GRIP_FACE_X_F, abs_tol=2e-4)
    shift = ax["moving_tip_shift_F"]
    # + gripper angle closes: the moving jaw travels toward -x_F (the fin), in the x_F-z_F plane.
    assert shift[0] < -0.01 and abs(shift[1]) < 1e-6
    # Closing axis = +x_F (fixed -> moving); approach = +z_F; hinge = -y_F: right-handed triad check.
    np.testing.assert_allclose(np.cross(grasp.CLOSING_AXIS_F, grasp.APPROACH_AXIS_F), grasp.HINGE_AXIS_F)
    # The collision boxes meet before the meshes do (boxes are coarser): the moving jaw's boxes reach the
    # fin's grip face plane at about 0.835 rad; robot-sim reports mesh contact at about 1.11 rad.
    assert 0.7 < ax["close_contact_angle"] < 1.11


def test_tcp_sits_between_the_jaws_behind_the_tips(arm) -> None:
    tcp = np.asarray(grasp.TCP_FIXED_JAW)
    assert grasp.FIXED_GRIP_FACE_X_F < tcp[0]  # on the moving-jaw side of the fixed grip face
    assert 0 < grasp.FINGERTIP_PLANE_Z_F - tcp[2] < 0.02
    assert tcp[1] == 0.0


@pytest.mark.parametrize("yaw", np.linspace(-math.pi, math.pi, 13))
@pytest.mark.parametrize("tilt_deg", [5, 15, 30, 45, 60, 89.9, 90])
def test_grasp_rotation_is_a_proper_rotation_with_intended_axes(yaw: float, tilt_deg: float) -> None:
    tilt = math.radians(tilt_deg)
    r = grasp.grasp_rotation(yaw, tilt)
    np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-12)
    assert math.isclose(np.linalg.det(r), 1.0, abs_tol=1e-12)
    x, y, z = r[:, 0], r[:, 1], r[:, 2]
    u = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    # Approach heads along u and dips by `tilt` below the table plane.
    assert math.isclose(-z[2], math.sin(tilt), abs_tol=1e-12)
    assert math.isclose(z @ u, math.cos(tilt), abs_tol=1e-12)
    # Hinge axis horizontal and perpendicular to u; closing axis in the vertical plane through u, pointing up.
    assert abs(y[2]) < 1e-12 and abs(y @ u) < 1e-12
    assert x[2] >= -1e-12 and math.isclose(x @ u, math.sin(tilt), abs_tol=1e-12)


@pytest.mark.parametrize("yaw", [-2.0, 0.0, 0.7, math.pi])
def test_top_down_frame(yaw: float) -> None:
    r = grasp.top_down(yaw)
    np.testing.assert_allclose(r[:, 2], [0, 0, -1], atol=1e-15)
    np.testing.assert_allclose(r[:, 0], [math.cos(yaw), math.sin(yaw), 0], atol=1e-15)
    # Scoop converges to top-down as tilt -> pi/2.
    np.testing.assert_allclose(grasp.grasp_rotation(yaw, math.pi / 2 - 1e-9), r, atol=1e-8)


def test_scoop_rejects_top_down_and_flat_tilts() -> None:
    for t in (0.0, math.pi / 2, -0.1, 2.0):
        with pytest.raises(ValueError):
            grasp.scoop(0.3, t)
    with pytest.raises(ValueError):
        grasp.grasp_rotation(0.0, 0.0)


@pytest.mark.parametrize("tilt_deg", [10, 20, 30, 45])
@pytest.mark.parametrize("gripper", [0.0, 0.5, 0.8])
def test_scoop_puts_the_fixed_finger_lowest(arm, tilt_deg: float, gripper: float) -> None:
    """In a scoop the fixed fin is the lowest part of the gripper: it slides under the cloth."""
    rig, prefix = arm
    m = rig.model
    d = mujoco.MjData(m)
    gj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, prefix + "gripper")
    d.qpos[m.jnt_qposadr[gj]] = gripper
    mujoco.mj_kinematics(m, d)
    fj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, prefix + "Fixed_Jaw")
    mj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, prefix + "Moving_Jaw")
    fin = grasp.lower_fingertip_geom(m, prefix)
    rot = grasp.scoop(0.4, math.radians(tilt_deg))
    rf = d.xmat[fj].reshape(3, 3)
    lows = {}
    for g in range(m.ngeom):
        if m.geom_bodyid[g] not in (fj, mj):
            continue
        c = rf.T @ (d.geom_xpos[g] - d.xpos[fj])
        rg = rf.T @ d.geom_xmat[g].reshape(3, 3)
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * m.geom_size[g]
        world_z = ((c + corners @ rg.T) @ rot.T)[:, 2]
        lows[g] = world_z.min()
    assert min(lows, key=lows.get) == fin


def test_fin_lowest_offset_top_down_is_the_fingertip_plane(arm) -> None:
    """Top-down: the fin's lowest point is the fingertip plane, 11 mm below the TCP."""
    rig, prefix = arm
    off = grasp.fin_lowest_offset(rig.model, prefix, grasp.top_down(0.3))
    assert math.isclose(off, -(grasp.FINGERTIP_PLANE_Z_F - grasp.TCP_FIXED_JAW[2]), abs_tol=2e-4)
    # Lowest legal top-down TCP height: the fin tip ARM_TABLE_MARGIN (5 mm) above the table.
    assert math.isclose(grasp.tcp_height_for_fin(rig.model, prefix, grasp.top_down(0.3), fin_z=0.005), 0.016, abs_tol=2e-4)


@pytest.mark.parametrize("tilt_deg", [10, 30, 45, 90])
@pytest.mark.parametrize("fin_z", [-0.003, 0.0, 0.004])
def test_tcp_height_for_fin_puts_the_fin_lowest_point_there(arm, tilt_deg: float, fin_z: float) -> None:
    """Checked through IK and the exact plane distance (independent of the corner arithmetic in grasp.py)."""
    from training.kinematics.collision import plane_distance
    from training.kinematics.ik import ArmIK

    rig, prefix = arm
    rot = grasp.grasp_rotation(-math.pi / 2, math.radians(tilt_deg))
    z = grasp.tcp_height_for_fin(rig.model, prefix, rot, fin_z=fin_z)
    ik = ArmIK(rig.model, prefix)
    res = ik.solve([0.0, -0.40 if tilt_deg < 90 else -0.25, z], rot)
    assert res.success
    fin = grasp.lower_fingertip_geom(rig.model, prefix)
    assert abs(plane_distance(rig.model, ik.data, fin) - fin_z) < 1e-3  # IK tolerance: 0.5 mm and 5 mrad
    # With the current gripper's 24 mm-thick fin box, the TCP sits about 3 cm up when a scoop's fin touches.
    if tilt_deg < 90:
        assert 0.025 < z - fin_z < 0.035
