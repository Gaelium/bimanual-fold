"""Grasp frames for the AM-ARM200's current gripper, derived from the URDF (decision 006).

Gripper frame = the `<side>_Fixed_Jaw` body frame (F). From the URDF (and
checked against the compiled model by tests/test_grasp_frames.py):

- Jaw hinge: the `<side>_gripper` joint turns the Moving_Jaw about -y_F,
  through (0.0202, 0.0020, 0.0216) m in F (joint origin rpy -pi/2 0 pi, axis
  +z of the child frame). The jaws therefore move in the x_F-z_F plane.
- Approach axis: +z_F. The fixed finger (the "fin" collision box, centre
  (-0.0221, -0.0001, 0.0733), half-extent 0.0307 in z) ends at the fingertip
  plane z_F = 0.104; the moving jaw's tip reaches z_F = 0.105-0.108 over its
  closing range. The wrist_roll joint also turns about +z_F.
- Closing axis: +x_F points from the fixed finger to the moving finger. The
  fin's grip face is its +x face at x_F = -0.0100; increasing the gripper
  angle moves the moving jaw toward -x_F until it meets that face at about
  1.11 rad at mesh level (robot-sim src/cloth/foldPreset.ts:188-192 at
  00447662). The coarser collision boxes reach the grip-face plane earlier,
  at about 0.835 rad (gripper_axes_from_model, tests/test_grasp_frames.py).
- Tool centre point (TCP): (-0.003, 0, 0.093) m in F, the closed-gap midpoint
  between the jaws used for robot-sim's baked fold poses and weld-grasp capture
  centre (src/cloth/foldPreset.ts:14-17, 197 at 00447662), 11 mm behind the
  fingertip plane. Phase C's new gripper replaces this TCP and these axes.

Grasp frame family, at commanded yaw psi and tilt theta (u = (cos psi, sin psi, 0)):
    z_F = cos(theta) u - sin(theta) e_z      (approach: forward along u and down)
    x_F = sin(theta) u + cos(theta) e_z      (closing: fixed finger below, moving above)
    y_F = z_F x x_F = (sin psi, -cos psi, 0) (jaw hinge axis, horizontal)
- TOP-DOWN grasp = tilt pi/2: z_F = -e_z, x_F = u. psi is the direction of
  the closing axis (fixed finger at -u, moving finger at +u).
- SCOOP grasp = 0 < tilt < pi/2: the approach is tilted down by `tilt` from
  the table plane while heading along u; the fixed (lower) finger slides
  under the cloth and the moving finger pinches down onto it. tilt -> pi/2
  recovers the top-down frame continuously.

Heights. The fin box is the lowest part of the gripper in every frame of the
family; fin_lowest_offset() gives its lowest point relative to the TCP and
tcp_height_for_fin() the TCP height that puts that point at a chosen height.
Top-down, the offset is -11 mm (the fingertip plane). In a 30 deg scoop it is
about -33 mm, because the fin box (the fixed finger's bounding box) is 24 mm
thick along x_F: a scoop's TCP must sit about 3 cm up for the fin to touch
the table (decision 006).
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

TCP_FIXED_JAW = (-0.003, 0.0, 0.093)  # m, in the Fixed_Jaw frame
APPROACH_AXIS_F = (0.0, 0.0, 1.0)
CLOSING_AXIS_F = (1.0, 0.0, 0.0)  # fixed finger -> moving finger
HINGE_AXIS_F = (0.0, -1.0, 0.0)  # gripper joint axis; + angle closes
FINGERTIP_PLANE_Z_F = 0.104
FIXED_GRIP_FACE_X_F = -0.0100
TOP_DOWN_TILT = math.pi / 2


def grasp_rotation(yaw: float, tilt: float) -> np.ndarray:
    """World rotation of the gripper frame F (columns = x_F, y_F, z_F in world)."""
    if not 0.0 < tilt <= math.pi / 2:
        raise ValueError(f"tilt must be in (0, pi/2], got {tilt}")
    u = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    ez = np.array([0.0, 0.0, 1.0])
    z = math.cos(tilt) * u - math.sin(tilt) * ez
    x = math.sin(tilt) * u + math.cos(tilt) * ez
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def top_down(yaw: float) -> np.ndarray:
    """Top-down pinch: approach straight down, closing axis along (cos yaw, sin yaw, 0)."""
    return grasp_rotation(yaw, TOP_DOWN_TILT)


def scoop(yaw: float, tilt: float) -> np.ndarray:
    """Scoop: approach heading (cos yaw, sin yaw, 0), tilted down by `tilt` (0 < tilt < pi/2)."""
    if not 0.0 < tilt < math.pi / 2:
        raise ValueError(f"scoop tilt must be in (0, pi/2), got {tilt}")
    return grasp_rotation(yaw, tilt)


# ---------------------------------------------------------------------------
# Derivation from the compiled model (used by tests and documentation)
# ---------------------------------------------------------------------------


def _ids(model: mujoco.MjModel, name_prefix: str) -> tuple[int, int, int]:
    fj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name_prefix + "Fixed_Jaw")
    mj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name_prefix + "Moving_Jaw")
    gj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name_prefix + "gripper")
    if min(fj, mj, gj) < 0:
        raise KeyError(f"gripper bodies/joint with prefix {name_prefix!r} not found")
    return fj, mj, gj


def geom_extent_in(data: mujoco.MjData, model: mujoco.MjModel, g: int, body: int) -> tuple[np.ndarray, np.ndarray]:
    """(lo, hi) of a box geom's corners in `body`'s frame (kinematics must be current)."""
    r = data.xmat[body].reshape(3, 3)
    c = r.T @ (data.geom_xpos[g] - data.xpos[body])
    rg = r.T @ data.geom_xmat[g].reshape(3, 3)
    ext = np.abs(rg) @ model.geom_size[g]
    return c - ext, c + ext


def geom_corners_in(data: mujoco.MjData, model: mujoco.MjModel, g: int, body: int) -> np.ndarray:
    """(8, 3) corners of a box geom in `body`'s frame (kinematics must be current)."""
    r = data.xmat[body].reshape(3, 3)
    c = r.T @ (data.geom_xpos[g] - data.xpos[body])
    rg = r.T @ data.geom_xmat[g].reshape(3, 3)
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)
    return c + (signs * model.geom_size[g]) @ rg.T


def fin_lowest_offset(model: mujoco.MjModel, name_prefix: str, rotation: np.ndarray, tcp=TCP_FIXED_JAW) -> float:
    """World-z of the fin box's lowest corner minus the TCP's, with the gripper frame at world `rotation`.

    The fin is on the Fixed_Jaw body, so this depends only on the rotation
    (not on the gripper angle or the arm's joints).
    """
    fj, _, _ = _ids(model, name_prefix)
    fin = lower_fingertip_geom(model, name_prefix)
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    corners = geom_corners_in(data, model, fin, fj) - np.asarray(tcp, dtype=float)
    return float((corners @ np.asarray(rotation, dtype=float).T)[:, 2].min())


def tcp_height_for_fin(model: mujoco.MjModel, name_prefix: str, rotation: np.ndarray, fin_z: float = 0.0, tcp=TCP_FIXED_JAW) -> float:
    """TCP height (world z) that puts the fin's lowest point at `fin_z` (table top = 0; negative = into the table)."""
    return float(fin_z - fin_lowest_offset(model, name_prefix, rotation, tcp))


def lower_fingertip_geom(model: mujoco.MjModel, name_prefix: str) -> int:
    """The fixed finger's geom: the Fixed_Jaw geom reaching furthest along +z_F (the fin)."""
    fj, _, _ = _ids(model, name_prefix)
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    best, best_z = -1, -math.inf
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != fj or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
            continue
        hi = geom_extent_in(data, model, g, fj)[1][2]
        if hi > best_z:
            best, best_z = g, hi
    if best < 0:
        raise KeyError("no box geom on the Fixed_Jaw")
    return best


def gripper_axes_from_model(model: mujoco.MjModel, name_prefix: str, closing_angles=(0.0, 1.0)) -> dict[str, np.ndarray | float]:
    """Hinge axis, approach axis and closing direction in the Fixed_Jaw frame, from the model.

    - hinge_axis_F: the gripper joint axis expressed in F.
    - fingertip_z_F: top of the fixed finger (fin) box along z_F.
    - grip_face_x_F: the fin box's +x face.
    - moving_tip_shift_F: displacement of the moving jaw's furthest-+z corner
      region (mean of its geom centres) when the gripper angle goes from
      closing_angles[0] to closing_angles[1]; its x component is negative if
      + angle closes toward the fin.
    - close_contact_angle: smallest angle (0.005 rad grid from 0) at which a
      moving-jaw box reaches the fin's grip face plane (x_F <= grip face) at
      a height overlapping the fin.
    """
    fj, mj, gj = _ids(model, name_prefix)
    fin = lower_fingertip_geom(model, name_prefix)
    data = mujoco.MjData(model)
    qadr = model.jnt_qposadr[gj]

    def at(angle: float) -> None:
        data.qpos[:] = 0.0
        data.qpos[qadr] = angle
        mujoco.mj_kinematics(model, data)

    at(0.0)
    r = data.xmat[fj].reshape(3, 3)
    hinge = r.T @ data.xaxis[gj]
    anchor = r.T @ (data.xanchor[gj] - data.xpos[fj])
    fin_lo, fin_hi = geom_extent_in(data, model, fin, fj)
    mgeoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == mj]

    def moving_centre(angle: float) -> np.ndarray:
        at(angle)
        rr = data.xmat[fj].reshape(3, 3)
        return np.mean([rr.T @ (data.geom_xpos[g] - data.xpos[fj]) for g in mgeoms], axis=0)

    shift = moving_centre(closing_angles[1]) - moving_centre(closing_angles[0])
    contact = math.nan
    for angle in np.arange(0.0, math.pi, 0.005):
        at(float(angle))
        hit = False
        for g in mgeoms:
            lo, hi = geom_extent_in(data, model, g, fj)
            if lo[0] <= fin_hi[0] and hi[2] > fin_lo[2] and lo[2] < fin_hi[2]:
                hit = True
        if hit:
            contact = float(angle)
            break
    return {
        "hinge_axis_F": hinge,
        "hinge_anchor_F": anchor,
        "fingertip_z_F": float(fin_hi[2]),
        "grip_face_x_F": float(fin_hi[0]),
        "moving_tip_shift_F": shift,
        "close_contact_angle": contact,
    }
