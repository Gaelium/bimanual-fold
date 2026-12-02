"""Park poses that keep both arms out of the camera's view of the placement zone (decision 008).

A park pose q (six arm joints; gripper at 0) of one arm is FEASIBLE when:
- shadows: from every optical centre in the tester's set (both cameras, at
  the nominal pose and at the corners of the mounting tolerance), the shadow
  that each of the arm's moving box colliders casts on the table (the convex
  hull of its 8 corners projected from that centre onto z = 0; the boxes
  contain the CAD meshes) covers no cell of the region grown by
  SHADOW_MARGIN_M. No segment from an optical centre to a region point can
  then touch the arm: the arm is out of the camera's view of the region. The
  base does not move with q; its own occlusion is reported by the coverage
  check (ray casting on the CAD meshes);
- table: every non-base box >= 5 mm above the table (decision 006's rule);
- gravity: the holding torque of every joint at q (qfrc_bias of the rig
  model with decision 003's masses) is at most the servo's RATED torque
  (models/servos.json: STS3095 22.5 kgf.cm, STS3215 10 kgf.cm), so a parked
  arm never holds more than its continuous rating (the actuator force range,
  stall x 0.6, is far above it);
- self-collision: none on the voxelized CAD meshes (the placement study's
  SelfCollision; both arms are the same build, decision 002, so the left
  arm's test serves both);
- holds: hold_test() passes.
The cheap tests (shadow, table, gravity) run on every candidate; the
survivors are ranked by the largest torque-to-rating ratio (the coolest
hold), then the smallest horizontal reach of the boxes from the pan axis
(the most compact), and the self-collision and hold tests run in that order
until one passes. Candidates are deterministic Halton points in the planning
limits (models/joint-limits.json), pan free.

hold_test(): native MuJoCo with decision 003's actuators (Simulo's recipe,
tools.actuator_study: a position actuator per joint with the rig profile's
kp, dampratio 1, force range stall x 0.6, armature and friction loss),
gravity on, and the table as a ground plane that the arm's box colliders
touch. The arm's boxes do not touch each other, as in decision 003's
tracking study (which disabled contacts): the URDF's bounding boxes of the
wrist cluster overlap at every pose (24 mm between wrist_yaw and Moving_Jaw
at q = 0), and with those self-contacts on the wrist saturates at q = 0 as
well, so they would test the colliders, not the park pose. The
self-contact variant (as Simulo collides the boxes; its welded base makes
the base the shoulder's parent, so that pair is excluded) is reported beside
it, at the park pose and at q = 0. Start at rest at q with the targets at
q, run HOLD_S. The pose holds when no actuator saturates, nothing touches
the table and the largest joint speed in the last SETTLE_CHECK_S is below
HOLD_SPEED_RAD_S. The final offset from q (gravity over kp) is reported.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import mujoco
import numpy as np
from matplotlib.path import Path as MplPath
from scipy.spatial import ConvexHull

from tools.arm_model import MODELS_DIR, profile_path, read_assets, urdf_path
from training.kinematics.collision import CollisionChecker
from training.kinematics.ik import ARM_JOINTS, halton_starts, load_planning_limits
from training.kinematics.rig import ArmPlacement, compose_rig
from training.studies.camera.platform import box_corners

N_CANDIDATES = 8192
SHADOW_MARGIN_M = 0.01
HOLD_S = 3.0
SETTLE_CHECK_S = 1.0
HOLD_SPEED_RAD_S = 1e-3
GROUND = "ground"


def servo_ratings() -> tuple[np.ndarray, np.ndarray]:
    """(rated, stall) torque in N.m per arm joint (six joints, ARM_JOINTS order), models/servos.json."""
    s = json.loads((MODELS_DIR / "servos.json").read_text())
    k = s["unit_conversion"]["N_m_per_kgf_cm"]
    rated = np.array([s["servos"][s["joint_servo_models"][j]]["rated_torque_kgf_cm"]["value"] * k for j in ARM_JOINTS])
    stall = np.array([s["servos"][s["joint_servo_models"][j]]["stall_torque_kgf_cm"]["value"] * k for j in ARM_JOINTS])
    return rated, stall


def actuated_arm(side: str, ground: bool = True, self_contacts: bool = False) -> mujoco.MjModel:
    """One arm with decision 003's actuators (tools.actuator_study's recipe); optionally the table as a ground plane.

    self_contacts=False: the arm's boxes collide with the table only (contype 2, conaffinity 1 against the ground's
    1, 2). True: they also collide with each other as in Simulo, without the base-shoulder pair (module docstring).
    """
    from tools.actuator_study import actuated_spec

    prof = json.loads(profile_path(side).read_text())
    spec = actuated_spec(urdf_path(side).read_text(), read_assets(side), prof["actuatorConfig"], f"{side}_")
    if not self_contacts:
        for g in spec.geoms:
            g.contype, g.conaffinity = 2, 1
    if ground:
        spec.worldbody.add_geom(name=GROUND, type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2.0, 2.0, 0.1],
                                contype=1, conaffinity=2 if not self_contacts else 1)
    ex = spec.add_exclude()
    ex.bodyname1 = "world"
    ex.bodyname2 = f"{side}_Rotation_Pitch"
    return spec.compile()


def gravity_torque(model: mujoco.MjModel, q: np.ndarray) -> np.ndarray:
    d = mujoco.MjData(model)
    d.qpos[: len(q)] = q
    mujoco.mj_forward(model, d)
    return d.qfrc_bias[: len(q)].copy()


@dataclass
class ShadowTester:
    """Shadow test of one arm's boxes against a rastered region (cell centres), from a set of optical centres."""

    region_pts: np.ndarray  # (N, 2) cell centres of the region grown by the margin
    centres: list[np.ndarray]

    def hits(self, corners: np.ndarray) -> int:
        """Region cells inside any box shadow; corners (B*8, 3)."""
        pts = self.region_pts
        boxes = corners.reshape(-1, 8, 3)
        cs = np.array(self.centres)
        h = cs[:, None, None, 2] - boxes[None, :, :, 2]  # (C, B, 8)
        if np.any(h <= 1e-6):
            return 10**9  # a box at or above an optical centre: treat as blocking
        s = cs[:, None, None, :2] + (boxes[None, :, :, :2] - cs[:, None, None, :2]) * (cs[:, None, None, 2] / h)[..., None]
        lo, hi = s.reshape(-1, 2).min(axis=0), s.reshape(-1, 2).max(axis=0)
        near = pts[np.all((pts >= lo) & (pts <= hi), axis=1)]
        if len(near) == 0:
            return 0
        n = 0
        for sc in s.reshape(-1, 8, 2):
            blo, bhi = sc.min(axis=0), sc.max(axis=0)
            sel = near[np.all((near >= blo) & (near <= bhi), axis=1)]
            if len(sel):
                n += int(MplPath(sc[ConvexHull(sc).vertices]).contains_points(sel).sum())
        return n


@dataclass
class ParkResult:
    side: str
    q: np.ndarray
    torque_ratio: float  # largest |gravity torque| / rated torque
    gravity_N_m: np.ndarray
    reach_m: float  # farthest moving box corner from the pan axis (horizontal)
    top_m: float
    table_min_m: float
    hold: dict
    candidates: int
    cheap_feasible: int
    rejected: dict = field(default_factory=dict)
    ranked_tried: int = 0

    def to_dict(self) -> dict:
        return {
            "q_rad": [round(float(v), 6) for v in self.q],
            "joints": list(ARM_JOINTS),
            "gripper_rad": 0.0,
            "gravity_torque_N_m": [round(float(v), 4) for v in self.gravity_N_m],
            "max_torque_to_rated": round(self.torque_ratio, 4),
            "horizontal_reach_m": round(self.reach_m, 4),
            "top_z_m": round(self.top_m, 4),
            "table_clearance_m": round(self.table_min_m, 4),
            "hold": self.hold,
            "search": {"candidates": self.candidates, "passed_shadow_table_gravity": self.cheap_feasible,
                       "rejected": self.rejected, "ranked_tried": self.ranked_tried},
        }


def search_park(side: str, base_xy: tuple[float, float], base_yaw_deg: float, tester: ShadowTester,
                n: int = N_CANDIDATES, self_coll=None) -> ParkResult:
    """The coolest feasible park pose of one arm at its base pose (module docstring)."""
    from training.studies.placement import reach_map as rm

    yaw = math.radians(base_yaw_deg)
    rig = compose_rig([ArmPlacement(side, (base_xy[0], base_xy[1], 0.0), yaw)], "box")
    cc = CollisionChecker(rig)
    prefix = f"{side}_"
    geoms = cc.table_check_geoms[prefix]  # every box but the base's (the base does not move with q)
    dyn = actuated_arm(side, ground=False)
    rated, _ = servo_ratings()
    lim = load_planning_limits()
    rej = {"table": 0, "gravity": 0, "shadow": 0, "self_collision": 0, "hold": 0}
    ok: list[tuple[tuple[float, float], int, np.ndarray, np.ndarray, float, float]] = []
    for i, q in enumerate(halton_starts(lim[:, 0], lim[:, 1], n)):
        tb = cc.arm_table({prefix: q})
        if not tb.ok:
            rej["table"] += 1
            continue
        g = gravity_torque(dyn, q)[:6]
        ratio = float(np.max(np.abs(g) / rated))
        if ratio > 1.0:
            rej["gravity"] += 1
            continue
        corners = box_corners(rig.model, cc.data, geoms)
        if tester.hits(corners) > 0:
            rej["shadow"] += 1
            continue
        reach = float(np.hypot(corners[:, 0] - base_xy[0], corners[:, 1] - base_xy[1]).max())
        ok.append(((round(ratio, 6), round(reach, 6)), i, q.copy(), g, float(corners[:, 2].max()), tb.min_distance))
    if not ok:
        raise RuntimeError(f"no park pose of the {side} arm passes the shadow, table and gravity tests ({rej})")
    ok.sort(key=lambda t: (t[0], t[1]))
    sc = self_coll or rm.SelfCollision("left")
    for k, (key, _, q, g, top, tmin) in enumerate(ok):
        if not sc.free(q):
            rej["self_collision"] += 1
            continue
        hold = hold_test(side, q)
        if not hold["holds"]:
            rej["hold"] += 1
            continue
        return ParkResult(side, q, key[0], g, key[1], top, tmin, hold, n, len(ok), rej, k + 1)
    raise RuntimeError(f"no park pose of the {side} arm passes every test ({rej})")


def hold_test(side: str, q: np.ndarray, hold_s: float = HOLD_S, self_contacts: bool = False) -> dict:
    """Native MuJoCo hold at q under gravity with decision 003's actuators and the table (module docstring)."""
    m = actuated_arm(side, ground=True, self_contacts=self_contacts)
    d = mujoco.MjData(m)
    q7 = np.r_[np.asarray(q, float), 0.0]
    d.qpos[:7] = q7
    d.ctrl[:7] = q7
    mujoco.mj_forward(m, d)
    fr = m.actuator_forcerange[:, 1]
    steps = int(round(hold_s / m.opt.timestep))
    tail = int(round(SETTLE_CHECK_S / m.opt.timestep))
    ground = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, GROUND)
    max_v_tail, sat, max_force, ground_contacts = 0.0, False, np.zeros(m.nu), 0
    for k in range(steps):
        mujoco.mj_step(m, d)
        sat |= bool(np.any(np.abs(d.actuator_force) >= 0.999 * fr))
        max_force = np.maximum(max_force, np.abs(d.actuator_force))
        ground_contacts = max(ground_contacts, sum(1 for c in d.contact[: d.ncon] if ground in (c.geom1, c.geom2)))
        if k >= steps - tail:
            max_v_tail = max(max_v_tail, float(np.max(np.abs(d.qvel[:7]))))
    self_pairs: dict[str, float] = {}
    for c in d.contact[: d.ncon]:
        if ground in (c.geom1, c.geom2):
            continue
        names = sorted(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or "" for g in (c.geom1, c.geom2))
        key = "|".join(names)
        self_pairs[key] = round(min(self_pairs.get(key, 0.0), float(c.dist)), 4)
    off = d.qpos[:7] - q7
    _, stall = servo_ratings()
    return {
        "contacts": "arm boxes with each other and the table (as Simulo)" if self_contacts else "arm boxes with the table only",
        "hold_s": hold_s,
        "timestep_s": float(m.opt.timestep),
        "final_offset_rad": [round(float(v), 5) for v in off[:6]],
        "max_final_offset_rad": round(float(np.max(np.abs(off[:6]))), 5),
        "max_speed_last_s_rad_s": round(max_v_tail, 7),
        "saturated": sat,
        "max_actuator_force_N_m": [round(float(v), 4) for v in max_force[:6]],
        "max_force_to_stall": round(float(np.max(max_force[:6] / stall)), 4),
        "max_table_contacts": ground_contacts,
        "box_self_contacts_at_end_m": self_pairs,
        "holds": bool(not sat and max_v_tail < HOLD_SPEED_RAD_S and ground_contacts == 0),
        "criterion": f"no actuator saturates, no contact with the table, largest joint speed in the last {SETTLE_CHECK_S:g} s "
                     f"below {HOLD_SPEED_RAD_S:g} rad/s",
    }
