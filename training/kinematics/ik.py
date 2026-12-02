"""Deterministic damped-least-squares IK for one arm of a native MuJoCo model (decision 006).

The algorithm is specified exactly in docs/decisions/006-ik-and-collision-algorithm.md
so that a TypeScript twin in robot-sim can reproduce it under a parity test.
Summary (all float64):

Inputs: target TCP position p* (world, m) and gripper-frame rotation R*
(world, columns = x_F, y_F, z_F); joints J = the arm's six joints
(shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_yaw_joint,
wrist_roll, by name prefix), bounds [lo, hi] = the planning limits in
models/joint-limits.json; tool body b = <prefix>Fixed_Jaw; TCP offset c (in b).

For each start q0 in the restart sequence (the clipped initial guess, then
N_RESTARTS Halton points in the joint box), with q = clip(q0, lo, hi), repeat
for k = 0, 1, ..., MAX_ITERS:
  1. qpos[J] = q; mj_kinematics; mj_comPos.
  2. R = xmat[b]; p = xpos[b] + R c.
  3. e_p = p* - p; e_r = rotvec(R* R^T) (world-frame rotation vector, angle
     in [0, pi], via the quaternion of R* R^T with w >= 0).
  4. If |e_p| <= POS_TOL and |e_r| <= ROT_TOL: converged.
     Else if k == MAX_ITERS: this start fails.
  5. mj_jac(m, d, Jp, Jr, p, b); keep the columns of J's dofs.
  6. e = [e_p; W e_r], A = [Jp; W Jr]   (W = ROT_WEIGHT, m/rad).
  7. dq = A^T (A A^T + LAMBDA^2 I_6)^-1 e.
  8. If max|dq| > MAX_STEP: dq *= MAX_STEP / max|dq|.
  9. q_new = clip(q + dq, lo, hi). If max|q_new - q| < STALL_TOL: this
     start fails (stuck at a limit or a singular point). q = q_new.
A converged q is returned if `accept(q)` (optional) is true; otherwise the
next start is tried. The first accepted start wins (starts are tried in a
fixed order, so the result is deterministic).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

import mujoco
import numpy as np

from tools.arm_model import MODELS_DIR
from training.kinematics.grasp import TCP_FIXED_JAW

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw_joint", "wrist_roll")
TOOL_BODY = "Fixed_Jaw"
JOINT_LIMITS_PATH = MODELS_DIR / "joint-limits.json"
HALTON_BASES = (2, 3, 5, 7, 11, 13)


@dataclass(frozen=True)
class IKConfig:
    """Frozen IK constants (decision 006). Changing one needs a new decision record and the TS twin's update."""

    pos_tol: float = 5e-4  # m
    rot_tol: float = 5e-3  # rad
    rot_weight: float = 0.1  # m per rad: 1 rad of orientation error weighs like 10 cm
    damping: float = 1e-2  # LAMBDA, in units of the weighted error (m)
    max_step: float = 0.2  # rad, per iteration, infinity norm
    max_iters: int = 100
    n_restarts: int = 31  # Halton starts after the initial guess
    stall_tol: float = 1e-9  # rad


@dataclass
class IKResult:
    q: np.ndarray
    success: bool
    pos_err: float
    rot_err: float
    iterations: int  # of the returned start
    start_index: int  # 0 = initial guess, k >= 1 = k-th Halton start; -1 if none converged
    total_iterations: int
    rejected: int = 0  # converged starts refused by `accept`
    errors: list[tuple[float, float]] = field(default_factory=list, repr=False)  # final (pos, rot) error per start tried


def load_planning_limits(names: Sequence[str] = ARM_JOINTS) -> np.ndarray:
    """(len(names), 2) planning limits (rad) from models/joint-limits.json (unprefixed names)."""
    joints = json.loads(JOINT_LIMITS_PATH.read_text())["joints"]
    return np.array([[joints[n]["lower"], joints[n]["upper"]] for n in names], dtype=float)


def radical_inverse(k: int, base: int) -> float:
    """Van der Corput radical inverse of integer k >= 0 in `base` (exact, no RNG)."""
    f, r = 1.0, 0.0
    while k > 0:
        f /= base
        r += f * (k % base)
        k //= base
    return r


def halton_starts(lo: np.ndarray, hi: np.ndarray, n: int) -> np.ndarray:
    """Halton points k = 1..n mapped into [lo, hi] (bases 2, 3, 5, 7, 11, 13 per joint)."""
    if len(lo) > len(HALTON_BASES):
        raise ValueError("more joints than Halton bases")
    h = np.array([[radical_inverse(k, b) for b in HALTON_BASES[: len(lo)]] for k in range(1, n + 1)])
    return lo + h * (hi - lo)


def rotvec_from_matrix(r: np.ndarray) -> np.ndarray:
    """Rotation vector (axis * angle, angle in [0, pi]) of a rotation matrix.

    Quaternion by Shepperd's method (branch on the largest of trace, r00,
    r11, r22), sign fixed so w >= 0, then angle = 2 atan2(|v|, w).
    """
    t = r[0, 0] + r[1, 1] + r[2, 2]
    if t >= r[0, 0] and t >= r[1, 1] and t >= r[2, 2]:
        s = math.sqrt(1.0 + t) * 2.0
        w, x, y, z = 0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] >= r[1, 1] and r[0, 0] >= r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        w, x, y, z = (r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] >= r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        w, x, y, z = (r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        w, x, y, z = (r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s
    if w < 0:
        w, x, y, z = -w, -x, -y, -z
    v = np.array([x, y, z])
    nv = float(np.linalg.norm(v))
    if nv < 1e-15:
        return np.zeros(3)
    return v * (2.0 * math.atan2(nv, w) / nv)


class ArmIK:
    """DLS IK and FK for one arm (joints and tool body found by name prefix)."""

    def __init__(
        self,
        model: mujoco.MjModel,
        name_prefix: str,
        *,
        tcp: Sequence[float] = TCP_FIXED_JAW,
        limits: np.ndarray | None = None,
        config: IKConfig = IKConfig(),
    ) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        self.prefix = name_prefix
        self.config = config
        jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name_prefix + n) for n in ARM_JOINTS]
        if min(jids) < 0:
            missing = [n for n, j in zip(ARM_JOINTS, jids) if j < 0]
            raise KeyError(f"joints {missing} with prefix {name_prefix!r} not in the model")
        self.joint_ids = np.array(jids)
        self.qadr = np.array([model.jnt_qposadr[j] for j in jids])
        self.dadr = np.array([model.jnt_dofadr[j] for j in jids])
        self.body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name_prefix + TOOL_BODY)
        if self.body < 0:
            raise KeyError(f"tool body {name_prefix + TOOL_BODY!r} not in the model")
        self.tcp = np.asarray(tcp, dtype=float)
        lim = load_planning_limits() if limits is None else np.asarray(limits, dtype=float)
        self.lo, self.hi = lim[:, 0].copy(), lim[:, 1].copy()
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    # -- kinematics -------------------------------------------------------

    def _set(self, q: np.ndarray) -> None:
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(TCP position, gripper-frame rotation) in world for the arm's six joints."""
        self._set(np.asarray(q, dtype=float))
        r = self.data.xmat[self.body].reshape(3, 3).copy()
        return self.data.xpos[self.body] + r @ self.tcp, r

    def pose_error(self, q: np.ndarray, p_target: np.ndarray, r_target: np.ndarray) -> tuple[float, float]:
        p, r = self.fk(q)
        return float(np.linalg.norm(p_target - p)), float(np.linalg.norm(rotvec_from_matrix(r_target @ r.T)))

    def starts(self, q_init: np.ndarray | None) -> np.ndarray:
        """The fixed restart sequence: clip(q_init) (or the box centre), then Halton points."""
        first = (self.lo + self.hi) / 2 if q_init is None else np.clip(np.asarray(q_init, float), self.lo, self.hi)
        return np.vstack([first, halton_starts(self.lo, self.hi, self.config.n_restarts)])

    # -- solver -----------------------------------------------------------

    def _run(self, q0: np.ndarray, p_t: np.ndarray, r_t: np.ndarray) -> tuple[np.ndarray, bool, float, float, int]:
        c = self.config
        q = np.clip(q0, self.lo, self.hi)
        w = c.rot_weight
        lam2 = c.damping * c.damping
        ep = er = math.inf
        k = 0
        for k in range(c.max_iters + 1):
            self._set(q)
            r = self.data.xmat[self.body].reshape(3, 3)
            p = self.data.xpos[self.body] + r @ self.tcp
            e_p = p_t - p
            e_r = rotvec_from_matrix(r_t @ r.T)
            ep, er = float(np.linalg.norm(e_p)), float(np.linalg.norm(e_r))
            if ep <= c.pos_tol and er <= c.rot_tol:
                return q, True, ep, er, k
            if k == c.max_iters:
                break
            mujoco.mj_jac(self.model, self.data, self._jacp, self._jacr, p, self.body)
            a = np.vstack([self._jacp[:, self.dadr], w * self._jacr[:, self.dadr]])
            e = np.concatenate([e_p, w * e_r])
            dq = a.T @ np.linalg.solve(a @ a.T + lam2 * np.eye(6), e)
            m = float(np.max(np.abs(dq)))
            if m > c.max_step:
                dq *= c.max_step / m
            q_new = np.clip(q + dq, self.lo, self.hi)
            if float(np.max(np.abs(q_new - q))) < c.stall_tol:
                break
            q = q_new
        return q, False, ep, er, k

    def solve(
        self,
        p_target: Sequence[float],
        r_target: np.ndarray,
        q_init: Sequence[float] | None = None,
        accept: Callable[[np.ndarray], bool] | None = None,
    ) -> IKResult:
        """Solve for the TCP at p_target with the gripper frame at r_target.

        Returns the first converged start that `accept` (if given) approves.
        On failure, q (with pos_err, rot_err) is the initial guess's final
        iterate, and `errors` holds every start's final error.
        """
        p_t = np.asarray(p_target, dtype=float)
        r_t = np.asarray(r_target, dtype=float)
        total, rejected = 0, 0
        errors: list[tuple[float, float]] = []
        fallback: tuple[np.ndarray, float, float, int] | None = None
        for i, q0 in enumerate(self.starts(None if q_init is None else np.asarray(q_init, float))):
            q, ok, ep, er, its = self._run(q0, p_t, r_t)
            total += its
            errors.append((ep, er))
            if fallback is None:
                fallback = (q.copy(), ep, er, its)
            if ok:
                if accept is not None and not accept(q.copy()):
                    rejected += 1
                    continue
                self._set(q)
                return IKResult(q.copy(), True, ep, er, its, i, total, rejected, errors)
        assert fallback is not None
        q, ep, er, its = fallback
        self._set(q)
        return IKResult(q, False, ep, er, its, -1, total, rejected, errors)
