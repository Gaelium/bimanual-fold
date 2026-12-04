"""One arm's kinematics in its own base frame, for touch-based calibration (decision 035).

The arm model is decision 006's analysis model (training.kinematics.rig: the
URDF of models/am-arm200-<side>/ compiled the way Simulo's worker compiles it)
with the base at the origin, so every position here is in the arm's base frame:
origin on the table plane under the shoulder-pan axis, z up, the arm pointing
along its -y at q = 0.

A touch reads the six arm joints (radians, through the servo profile's mapping)
while a designated point of the gripper, the touch point, sits on a printed
target. The touch point is fixed in the Fixed_Jaw frame F (decision 006). With
the stock jaws it is the fixed finger's outer tip edge, mid-width: the lowest
point of the gripper when it is tilted down by 20-70 degrees, so it is the
point that meets the paper. Phase C's jaws (decision 031) bring their own
point; pass it as a TouchTool.

Joint offsets: the true joint angle is the reading plus an offset,
q_true = q_read + delta. Fitting delta and writing it into the profile's
zeroOffsetTicks (offsets_to_zero_ticks) corrects the readings.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache

import mujoco
import numpy as np

from real.calibration import frames as fr
from tools.arm_model import REPO_ROOT
from training.kinematics import grasp
from training.kinematics.ik import ARM_JOINTS, TOOL_BODY, ArmIK
from training.kinematics.rig import ArmPlacement, compose_rig

PLACEMENT_PATH = REPO_ROOT / "models" / "rig" / "placement.json"
SIDES = ("left", "right")


@dataclass(frozen=True)
class TouchTool:
    """A point fixed in the Fixed_Jaw frame F that touches the printed targets."""

    name: str
    point_F: tuple[float, float, float]  # m
    source: str


def stock_touch_tool(side: str = "left") -> TouchTool:
    """The stock jaws' touch point: the fin box's outer tip edge (min x_F, max z_F), mid-width in y_F.

    Derived from the compiled model (decision 006's fin box). The real stock
    finger is a mesh, not a box, so this point is a model value, UNVERIFIED on
    the part; the hardware phase calibrates with Phase C's jaws anyway.
    """
    return _stock_touch_tool(side)


@lru_cache(maxsize=2)
def _stock_touch_tool(side: str) -> TouchTool:
    m = _model(side)
    prefix = f"{side}_"
    fin = grasp.lower_fingertip_geom(m, prefix)
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    fj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, prefix + TOOL_BODY)
    lo, hi = grasp.geom_extent_in(d, m, fin, fj)
    p = (round(float(lo[0]), 5), round(float((lo[1] + hi[1]) / 2), 5), round(float(hi[2]), 5))
    return TouchTool("stock_fin_tip_edge", p, "decision 006 fin box (training.kinematics.grasp.lower_fingertip_geom): x_F min, z_F max, mid y_F")


@lru_cache(maxsize=2)
def _model(side: str) -> mujoco.MjModel:
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}, got {side!r}")
    return compose_rig([ArmPlacement(side)], collision="box", table=False).model


class ArmKinematics:
    """Forward kinematics of a touch point and its joint Jacobian, in the arm's base frame."""

    def __init__(self, side: str, tool: TouchTool | None = None) -> None:
        self.side = side
        self.prefix = f"{side}_"
        self.model = _model(side)
        self.data = mujoco.MjData(self.model)
        self.tool = tool or stock_touch_tool(side)
        self.point_F = np.asarray(self.tool.point_F, dtype=float)
        jids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, self.prefix + n) for n in ARM_JOINTS]
        self.qadr = np.array([self.model.jnt_qposadr[j] for j in jids])
        self.dadr = np.array([self.model.jnt_dofadr[j] for j in jids])
        self.body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, self.prefix + TOOL_BODY)
        self._jp = np.zeros((3, self.model.nv))
        self._jr = np.zeros((3, self.model.nv))

    def _set(self, q: np.ndarray) -> None:
        self.data.qpos[:] = 0.0
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def frame(self, q) -> tuple[np.ndarray, np.ndarray]:
        """(origin, rotation) of the Fixed_Jaw frame F in the base frame."""
        self._set(np.asarray(q, dtype=float))
        return self.data.xpos[self.body].copy(), self.data.xmat[self.body].reshape(3, 3).copy()

    def point(self, q) -> np.ndarray:
        """Touch point in the base frame for the six arm joints q (rad)."""
        o, r = self.frame(q)
        return o + r @ self.point_F

    def points(self, qs) -> np.ndarray:
        return np.array([self.point(q) for q in np.atleast_2d(qs)])

    def jacobian(self, q) -> np.ndarray:
        """(3, 6) d(touch point)/dq (exact, MuJoCo's mj_jac at the point)."""
        p = self.point(q)
        mujoco.mj_jac(self.model, self.data, self._jp, self._jr, p, self.body)
        return self._jp[:, self.dadr].copy()

    def pan_axis_sign(self) -> float:
        """+1 if a positive shoulder_pan turns the arm counter-clockwise seen from above (axis +z), -1 if clockwise.

        The pan axis is the base frame's z axis through its origin, so turning the base by yaw equals adding
        pan_axis_sign() * yaw to the shoulder_pan reading (shared.pan_corrections).
        """
        self._set(np.zeros(6))
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, self.prefix + ARM_JOINTS[0])
        axis = self.data.xaxis[jid]
        if abs(abs(axis[2]) - 1.0) > 1e-9 or np.linalg.norm(self.data.xanchor[jid][:2]) > 1e-9:
            raise RuntimeError("shoulder_pan is not the base z axis through the origin")
        return float(np.sign(axis[2]))

    def ik(self, *, limits: np.ndarray | None = None) -> ArmIK:
        """Decision 006's IK solving for this touch point (TCP = the touch point)."""
        return ArmIK(self.model, self.prefix, tcp=self.point_F, limits=limits)

    def solve_touch(self, p_base, headings, tilts, ik: ArmIK | None = None) -> tuple[np.ndarray, float, float] | None:
        """First (q, heading, tilt) whose IK puts the touch point on p_base with that grasp frame, else None.

        headings and tilts are tried in the given order (heading outer); the
        frame is decision 006's grasp family (training.kinematics.grasp).
        """
        ik = ik or self.ik()
        for h in headings:
            for t in tilts:
                res = ik.solve(np.asarray(p_base, dtype=float), grasp.grasp_rotation(float(h), float(t)))
                if res.success:
                    return res.q.copy(), float(h), float(t)
        return None


def nominal_base_poses(path=PLACEMENT_PATH) -> dict[str, np.ndarray]:
    """T_W_base (4x4) of each arm in the zone frame W, from models/rig/placement.json (bases on the table, z = 0)."""
    d = json.loads(path.read_text())
    out = {}
    for side, a in d["arms"].items():
        x, y = a["base_xy"]
        out[side] = fr.planar(x, y, math.radians(a["base_yaw_deg"]))
    return out


def offsets_to_zero_ticks(profile: dict, joint_names: list[str], offsets: np.ndarray) -> dict[str, int]:
    """New zeroOffsetTicks per joint that add `offsets` (rad) to the readings.

    robot-sim's mapping (packages/robot-sim-bridge/src/realrobot/jointMapping.ts):
    rad = (ticks - zeroOffsetTicks) / (sign * ticksPerRadian). Wanting
    rad' = rad + delta gives zero' = zero - sign * delta * ticksPerRadian, rounded
    to whole ticks (one tick is 1.53 mrad).
    """
    by_name = {j["jointName"]: j for j in profile["joints"]}
    out = {}
    for name, delta in zip(joint_names, offsets):
        j = by_name[name]
        out[name] = int(round(j["zeroOffsetTicks"] - j["sign"] * float(delta) * j["ticksPerRadian"]))
    return out
