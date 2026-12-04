"""Servo-response fit: the sim actuators' gain, speed cap and deadband from commanded-vs-measured logs (decision 035).

Spec 9 E3, "Servos": fit the sim actuators (gain, speed cap, deadband) until
tracking error matches within 20%.

The model is the actuator Simulo injects (decision 003; robot-sim
packages/mujoco-web-loader/src/physics/actuatorInjection.ts, reproduced by
tools.actuator_study.actuated_spec): one MuJoCo <position> servo per joint with
the profile's kp, dampratio 1 (kv = 2 sqrt(kp I), I the joint's reflected
inertia at qpos0, so kv scales with sqrt(kp)), force range = stall x the 0.6
torque cap, armature 0.1 and frictionloss 0.1 on every joint; the rig arm URDF
(models/am-arm200-<side>, decision 003's masses); timestep 2 ms, Euler, gravity
on, contacts off (as the actuator study: this is actuator tracking only).

The three fitted parameters per joint map onto knobs Simulo already has:
- gain: the actuator's kp (actuatorConfig.perJoint.kp), kv following through dampratio;
- speed cap: a per-joint limit on how fast the actuator's set point may move
  (rad/s), applied to the commands the way robot-sim's TrajectoryRunner applies
  `maxSpeed` and the real-robot mirror its `motion.maxVelocityRadS` slew cap;
- deadband: the half-width of the error band in which the servo does not push,
  modelled as joint dry friction, frictionloss = kp x deadband: the actuator's
  force kp e cannot beat frictionloss while |e| < deadband, so the joint stops
  anywhere in that band, and while moving it lags by the same amount, as a
  servo with an error deadband does (to first order).
Simulo's injection takes kp per joint, but frictionloss and maxSpeed only per
robot today: per-joint values that differ need a robot-sim change at the
hardware-phase refit (decision 035, "What would reverse it").

The fit replays the logged commands through the model, starting from the first
measured pose, and minimises the squared difference between simulated and
measured joint angles at the read times. Tracking error = RMS(command - angle)
over the joint's segments; the spec's bar compares the simulated and the real
one (within 20%).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace

import mujoco
import numpy as np
from scipy.optimize import least_squares

from real.calibration.servo_log import ServoLog
from tools.actuator_study import actuated_spec
from tools.arm_model import JOINTS, profile_path, read_assets, urdf_path

MATCH_BAR = 0.20  # spec 9 E3: tracking error matches within 20%
PRIOR_SPEED_CAP = 2.0  # rad/s: the profile's default mirror slew cap (robot-sim profileDefaults.ts:46), decision 003
BOUNDS = {"kp": (5.0, 2000.0), "speed_cap": (0.05, 20.0), "deadband": (0.0, 0.05)}


@dataclass
class ActuatorParams:
    """Per joint (JOINTS order: six arm joints, then the gripper)."""

    kp: np.ndarray
    speed_cap: np.ndarray  # rad/s
    deadband: np.ndarray  # rad

    def copy(self) -> "ActuatorParams":
        return ActuatorParams(self.kp.copy(), self.speed_cap.copy(), self.deadband.copy())

    def as_dict(self, names=JOINTS) -> dict:
        return {n: {"kp": float(k), "speed_cap_rad_s": float(v), "deadband_rad": float(d), "frictionloss_N_m": float(k * d)}
                for n, k, v, d in zip(names, self.kp, self.speed_cap, self.deadband)}


class ActuatorModel:
    """One arm with Simulo's actuators; kp, kv, frictionloss and the speed cap are set per joint without recompiling."""

    def __init__(self, side: str = "left", profile: dict | None = None) -> None:
        self.side = side
        self.profile = profile or json.loads(profile_path(side).read_text())
        spec = actuated_spec(urdf_path(side).read_text(), read_assets(side), self.profile["actuatorConfig"], f"{side}_")
        self.model = spec.compile()
        self.model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        m = self.model
        self.names = [f"{side}_{j}" for j in JOINTS]
        jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.names]
        self.qadr = np.array([m.jnt_qposadr[j] for j in jids])
        self.dadr = np.array([m.jnt_dofadr[j] for j in jids])
        aids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in self.names]
        self.aid = np.array(aids)
        kp0 = m.actuator_gainprm[self.aid, 0].copy()
        kv0 = -m.actuator_biasprm[self.aid, 2].copy()
        self.dampratio = float(self.profile["actuatorConfig"].get("defaultDampratio", 1.0))
        self.inertia = kv0**2 / (4.0 * self.dampratio**2 * kp0)  # reflected inertia MuJoCo used for dampratio
        self.ctrlrange = m.actuator_ctrlrange[self.aid].copy()
        self.data = mujoco.MjData(m)
        self.prior = ActuatorParams(kp0, np.full(len(JOINTS), PRIOR_SPEED_CAP), m.dof_frictionloss[self.dadr] / kp0)

    def set_params(self, p: ActuatorParams) -> None:
        m = self.model
        kv = 2.0 * self.dampratio * np.sqrt(p.kp * self.inertia)
        m.actuator_gainprm[self.aid, 0] = p.kp
        m.actuator_biasprm[self.aid, 1] = -p.kp
        m.actuator_biasprm[self.aid, 2] = -kv
        m.dof_frictionloss[self.dadr] = p.kp * p.deadband

    def simulate(self, p: ActuatorParams, cmd_t: np.ndarray, cmd: np.ndarray, q0: np.ndarray, t_eval: np.ndarray,
                 t0: float | None = None, accel_cap: float | None = None) -> np.ndarray:
        """Joint angles (len(t_eval), 7) when the logged commands drive the model from rest at q0 (time t0).

        The set point starts at q0 and moves toward the latest command no faster than the speed cap.
        accel_cap (rad/s^2, truth only: the fitted model has none) also limits the set point's acceleration and
        brakes it into the target, the way the servo's own acceleration register shapes its moves; it is how the
        tests check that a servo the model cannot copy exactly is still fitted within the bar.
        """
        m, d = self.model, self.data
        self.set_params(p)
        mujoco.mj_resetData(m, d)
        d.qpos[self.qadr] = q0
        mujoco.mj_forward(m, d)
        dt = m.opt.timestep
        t0 = float(t_eval[0] if t0 is None else t0)
        t_end = float(t_eval[-1])
        n = int(math.ceil((t_end - t0) / dt)) + 1
        if n > 2_000_000:
            raise ValueError("log window too long to simulate in one go")
        step = p.speed_cap * dt
        sp = np.asarray(q0, float).copy()
        times = t0 + dt * np.arange(n + 1)
        qs = np.empty((n + 1, len(self.qadr)))
        qs[0] = d.qpos[self.qadr]
        ci = np.searchsorted(cmd_t, times, side="right") - 1
        lo, hi = self.ctrlrange[:, 0], self.ctrlrange[:, 1]
        v = np.zeros_like(sp)
        for k in range(n):
            tgt = cmd[ci[k]] if ci[k] >= 0 else q0
            tgt = np.where(np.isnan(tgt), sp, tgt)
            if accel_cap is None:
                sp = sp + np.clip(tgt - sp, -step, step)
            else:
                err = tgt - sp
                v_want = np.sign(err) * np.minimum(p.speed_cap, np.sqrt(2.0 * accel_cap * np.abs(err)))
                v = v + np.clip(v_want - v, -accel_cap * dt, accel_cap * dt)
                sp = sp + np.where(np.abs(v * dt) > np.abs(err), err, v * dt)
            d.ctrl[self.aid] = np.clip(sp, lo, hi)
            mujoco.mj_step(m, d)
            qs[k + 1] = d.qpos[self.qadr]
        out = np.empty((len(t_eval), qs.shape[1]))
        for j in range(qs.shape[1]):
            out[:, j] = np.interp(t_eval, times, qs[:, j])
        return out


def _windows(log: ServoLog, joint: str, pad_s: float = 0.0) -> list[tuple[float, float]]:
    segs = [(s["t_start"], s["t_end"] + pad_s) for s in log.segments if s["joint"] == joint]
    if not segs:
        raise ValueError(f"no segments for {joint} in the log")
    return segs


def tracking_error(cmd_at_t: np.ndarray, q: np.ndarray) -> float:
    ok = ~np.isnan(cmd_at_t) & ~np.isnan(q)
    return float(np.sqrt(np.mean((cmd_at_t[ok] - q[ok]) ** 2)))


@dataclass
class JointFit:
    joint: str
    params: dict  # kp, speed_cap, deadband
    prior: dict
    err_real: float  # RMS(command - measured), rad
    err_sim_prior: float
    err_sim_fit: float
    rms_fit_residual: float  # RMS(simulated - measured), rad
    speed_cap_binding: bool  # False: the commands never asked for more than the fitted cap, so it is a lower bound only
    nfev: int
    extra: dict = field(default_factory=dict)

    @property
    def match_prior(self) -> float:
        return abs(self.err_sim_prior - self.err_real) / self.err_real

    @property
    def match_fit(self) -> float:
        return abs(self.err_sim_fit - self.err_real) / self.err_real

    @property
    def passes(self) -> bool:
        return self.match_fit <= MATCH_BAR


def _segment_data(model: ActuatorModel, log: ServoLog, j: int, joint: str):
    """Per segment: (t_eval, measured, command at t_eval, start pose, start time)."""
    out = []
    for a, b in _windows(log, joint):
        sel = (log.read_t >= a) & (log.read_t <= b) & ~np.isnan(log.meas_rad).any(axis=1)
        if sel.sum() < 5:
            continue
        t = log.read_t[sel]
        out.append((t, log.meas_rad[sel], log.command_at(t), log.meas_rad[sel][0], float(t[0])))
    if not out:
        raise ValueError(f"no usable reads for {joint}")
    return out


def fit_joint(model: ActuatorModel, log: ServoLog, joint: str, base: ActuatorParams | None = None,
              fit=("kp", "speed_cap", "deadband")) -> JointFit:
    """Fit one joint's parameters on its own segments; the other joints keep `base` (default: the prior)."""
    names = model.names
    if joint not in names:
        raise KeyError(joint)
    if log.joint_names != names:
        raise ValueError(f"log joints {log.joint_names} differ from the model's {names}")
    j = names.index(joint)
    base = (base or model.prior).copy()
    segs = _segment_data(model, log, j, joint)
    keys = list(fit)

    def params_of(x) -> ActuatorParams:
        p = base.copy()
        for k, v in zip(keys, x):
            if k == "kp":
                p.kp[j] = math.exp(v)
            elif k == "speed_cap":
                p.speed_cap[j] = v
            else:
                p.deadband[j] = v
        return p

    def residual(x):
        p = params_of(x)
        return np.concatenate([model.simulate(p, log.cmd_t, log.cmd_rad, q0, t, t0)[:, j] - meas[:, j]
                               for t, meas, _, q0, t0 in segs])

    x0, lo, hi = [], [], []
    for k in keys:
        b = BOUNDS[k]
        if k == "kp":
            x0.append(math.log(base.kp[j])), lo.append(math.log(b[0])), hi.append(math.log(b[1]))
        elif k == "speed_cap":
            x0.append(base.speed_cap[j]), lo.append(b[0]), hi.append(b[1])
        else:
            x0.append(min(max(base.deadband[j], b[0]), b[1])), lo.append(b[0]), hi.append(b[1])
    sol = least_squares(residual, np.array(x0), bounds=(lo, hi), method="trf", diff_step=1e-3, x_scale="jac",
                        xtol=1e-8, ftol=1e-10, max_nfev=200)
    fitted = params_of(sol.x)

    def err_sim(p):
        num, den = 0.0, 0
        for t, _, c, q0, t0 in segs:
            q = model.simulate(p, log.cmd_t, log.cmd_rad, q0, t, t0)[:, j]
            ok = ~np.isnan(c[:, j])
            num += float(np.sum((c[ok, j] - q[ok]) ** 2))
            den += int(ok.sum())
        return math.sqrt(num / den)

    num, den = 0.0, 0
    max_cmd_speed = 0.0
    for t, meas, c, _, _ in segs:
        ok = ~np.isnan(c[:, j])
        num += float(np.sum((c[ok, j] - meas[ok, j]) ** 2))
        den += int(ok.sum())
        sel = (log.cmd_t >= t[0]) & (log.cmd_t <= t[-1])
        if sel.sum() > 1:
            v = np.abs(np.diff(log.cmd_rad[sel, j]) / np.maximum(np.diff(log.cmd_t[sel]), 1e-6))
            max_cmd_speed = max(max_cmd_speed, float(np.max(v)))
    err_real = math.sqrt(num / den)
    res = residual(sol.x)
    pd = {"kp": float(fitted.kp[j]), "speed_cap": float(fitted.speed_cap[j]), "deadband": float(fitted.deadband[j])}
    pr = {"kp": float(base.kp[j]), "speed_cap": float(base.speed_cap[j]), "deadband": float(base.deadband[j])}
    return JointFit(joint, pd, pr, err_real, err_sim(base), err_sim(fitted), float(np.sqrt(np.mean(res**2))),
                    bool(fitted.speed_cap[j] < 0.95 * max_cmd_speed), int(sol.nfev),
                    {"max_command_speed_rad_s": max_cmd_speed, "status": int(sol.status)})


def fit_all(model: ActuatorModel, log: ServoLog, joints=None) -> tuple[ActuatorParams, list[JointFit]]:
    """Fit every joint with segments in the log, one at a time, each on top of the joints fitted before it."""
    p = model.prior.copy()
    fits = []
    seg_joints = {s["joint"] for s in log.segments}
    for name in (joints or model.names):
        if name not in seg_joints:
            continue
        f = fit_joint(model, log, name, p)
        j = model.names.index(name)
        p.kp[j], p.speed_cap[j], p.deadband[j] = f.params["kp"], f.params["speed_cap"], f.params["deadband"]
        fits.append(f)
    return p, fits


# ---------------------------------------------------------------------------
# Excitation plans and synthetic logs
# ---------------------------------------------------------------------------

SMALL_STEPS = (0.006, -0.006, 0.012, -0.012)  # rad (4 and 8 encoder steps): deadband
MEDIUM_STEPS = (0.15, -0.15)  # rad: gain and damping
RAMPS = ((0.3, 1.0), (-0.3, 1.0), (0.3, 2.0), (-0.3, 2.0))  # (rad, rad/s): speed cap up to the 2 rad/s mirror cap
SMALL_HOLD_S, MEDIUM_HOLD_S, RAMP_HOLD_S = 0.8, 1.0, 0.6
# The bridge's default servo acceleration register value 50, "units ~100 steps/s^2" (robot-sim
# packages/robot-sim-bridge/bridge/drivers/feetech.py:28 and base.py:97), at 4096 steps per turn: about
# 5000 / 651.9 = 7.7 rad/s^2. Approximate (the driver's own "~"); used only as a truth the model lacks.
BRIDGE_ACCEL_RAD_S2 = 5000.0 / (4096.0 / (2.0 * math.pi))


def excitation_plan(base_q: np.ndarray, joints: list[int], names: list[str], dt: float = 0.025,
                    max_speed: float = PRIOR_SPEED_CAP) -> dict:
    """Commanded trajectories (one joint at a time, the others held at base_q), sampled every dt seconds.

    Each step is sent as a ramp at max_speed (the mirror slew cap), so the plan never asks a joint to move
    faster than the safety stack allows. Returns {"t": (T,), "q": (T, J), "segments": [...]}.
    """
    base_q = np.asarray(base_q, float)
    ts, qs, segs = [0.0], [base_q.copy()], []
    t = 0.0

    def go(target_j, j, speed, hold):
        nonlocal t
        q = qs[-1].copy()
        start = q[j]
        dist = abs(target_j - start)
        n = max(1, int(math.ceil(dist / (speed * dt))))
        for k in range(1, n + 1):
            q = q.copy()
            q[j] = start + (target_j - start) * k / n
            t += dt
            ts.append(t)
            qs.append(q)
        for _ in range(int(round(hold / dt))):
            t += dt
            ts.append(t)
            qs.append(q.copy())

    for j in joints:
        t_start = t
        c = base_q[j]
        for s in SMALL_STEPS:
            go(c + s, j, max_speed, SMALL_HOLD_S)
            go(c, j, max_speed, SMALL_HOLD_S)
        for s in MEDIUM_STEPS:
            go(c + s, j, max_speed, MEDIUM_HOLD_S)
            go(c, j, max_speed, MEDIUM_HOLD_S)
        for a, v in RAMPS:
            go(c + a, j, min(v, max_speed), RAMP_HOLD_S)
            go(c, j, min(v, max_speed), RAMP_HOLD_S)
        segs.append({"joint": names[j], "segment": "excite", "t_start": t_start, "t_end": t})
    return {"t": np.array(ts), "q": np.array(qs), "segments": segs, "dt": dt, "max_speed": max_speed,
            "small_steps": SMALL_STEPS, "medium_steps": MEDIUM_STEPS, "ramps": RAMPS}


def synthetic_log(model: ActuatorModel, truth: ActuatorParams, plan: dict, *, read_period: float = 0.025,
                  read_latency: float = 0.004, jitter: float = 0.002, ticks_per_rad: float | None = 651.9,
                  rng: np.random.Generator | None = None, accel_cap: float | None = None) -> ServoLog:
    """A ServoLog of the plan as a servo following `truth` would produce it, in radians.

    Reads every read_period (+- jitter, uniform), each dated at its round trip's midpoint, rounded to encoder
    ticks; commands at the plan's own times (already slew-limited).
    """
    rng = rng or np.random.default_rng(0)
    t_cmd, q_cmd = plan["t"], plan["q"]
    n_reads = int(t_cmd[-1] / read_period)
    t_read = (np.arange(1, n_reads) * read_period + rng.uniform(-jitter, jitter, n_reads - 1)).clip(1e-3, t_cmd[-1])
    t_read = np.sort(t_read) + read_latency / 2
    q = model.simulate(truth, t_cmd, q_cmd, q_cmd[0], t_read, t0=0.0, accel_cap=accel_cap)
    if ticks_per_rad:
        q = np.round(q * ticks_per_rad) / ticks_per_rad
    segs = [dict(s) for s in plan["segments"]]
    return ServoLog({"format": "synthetic", "plan": {k: plan[k] for k in ("dt", "max_speed")}}, list(model.names),
                    t_cmd.copy(), q_cmd.copy(), t_read, q, np.full_like(q, np.nan), segs, [])


def with_params(p: ActuatorParams, j: int, **kw) -> ActuatorParams:
    q = p.copy()
    for k, v in kw.items():
        getattr(q, k)[j] = v
    return q


# ---------------------------------------------------------------------------
# The hardware-session plan: excitation pose, collision check, JSON for capture.py
# ---------------------------------------------------------------------------

from real.calibration.capture import PLAN_FORMAT, plan_checksum  # noqa: E402  (capture.py reads and verifies the plan)
EXCITE_RADIUS_M = 0.25  # TCP over the table, toward the zone origin
EXCITE_HEIGHT_M = 0.15
EXCITE_GRIPPER_RAD = 0.3
APPROACH_SPEED_RAD_S = 0.3  # park -> excitation pose and back (capture.RAMP_SPEED_RAD_S)
EXCITE_TILT = math.pi / 4  # approach tilted 45 deg down, heading away from the base (top-down is out of reach this high)


def excitation_pose(side: str) -> np.ndarray:
    """Seven joints (arm + gripper): the TCP EXCITE_HEIGHT_M over the table, EXCITE_RADIUS_M toward the zone, tilted 45 deg."""
    from real.calibration import frames as fr
    from real.calibration.arm import nominal_base_poses
    from training.kinematics import grasp
    from training.kinematics.ik import ArmIK
    from training.kinematics.rig import ArmPlacement, compose_rig

    t_wb = nominal_base_poses()[side]
    o = fr.apply(fr.inv(t_wb), np.zeros(3))[:2]
    d = o / np.linalg.norm(o)
    rig = compose_rig([ArmPlacement(side)], collision="box", table=False)
    ik = ArmIK(rig.model, f"{side}_")
    res = ik.solve([*(EXCITE_RADIUS_M * d), EXCITE_HEIGHT_M], grasp.grasp_rotation(math.atan2(d[1], d[0]), EXCITE_TILT))
    if not res.success:
        raise RuntimeError(f"no excitation pose for the {side} arm")
    return np.r_[res.q, EXCITE_GRIPPER_RAD]


def hardware_plan(side: str, joints: list[int] | None = None) -> dict:
    """The excitation plan for one arm, checked against the table and the other (parked) arm (decision 006 rules)."""
    from real.calibration.arm import nominal_base_poses
    from real.calibration import frames as fr
    from training.kinematics.collision import CollisionChecker
    from training.kinematics.ik import load_planning_limits
    from training.kinematics.rig import ArmPlacement, compose_rig
    from tools.arm_model import REPO_ROOT

    names = [f"{side}_{j}" for j in JOINTS]
    limits = load_planning_limits(JOINTS)
    base = excitation_pose(side)
    joints = list(range(len(JOINTS))) if joints is None else joints
    plan = excitation_plan(base, joints, names)
    if np.any(plan["q"] < limits[:, 0]) or np.any(plan["q"] > limits[:, 1]):
        raise RuntimeError("excitation plan leaves the planning limits")
    poses = nominal_base_poses()
    arms = [ArmPlacement(s, (*poses[s][:2, 3], 0.0), fr.yaw_of(poses[s][:3, :3])) for s in ("left", "right")]
    checker = CollisionChecker(compose_rig(arms, collision="box"))
    parks = json.loads((REPO_ROOT / "models" / "rig" / "park_poses.json").read_text())["arms"]
    other = "right" if side == "left" else "left"
    # The plan starts and ends at this arm's park pose: a straight joint-space approach at APPROACH_SPEED_RAD_S.
    park = np.r_[parks[side]["q_rad"], parks[side]["gripper_rad"]]
    dt = plan["dt"]

    def line(a, b):
        n = max(1, int(math.ceil(np.max(np.abs(b - a)) / (APPROACH_SPEED_RAD_S * dt))))
        return [a + (b - a) * k / n for k in range(1, n + 1)]

    approach, back = line(park, base), line(base, park)
    t_a = dt * len(approach)
    q = np.array([park, *approach, *plan["q"][1:], *back])
    t = np.r_[0.0, dt * np.arange(1, len(approach) + 1), t_a + plan["t"][1:],
              t_a + plan["t"][-1] + dt * np.arange(1, len(back) + 1)]
    segments = [{**sg, "t_start": sg["t_start"] + t_a, "t_end": sg["t_end"] + t_a} for sg in plan["segments"]]
    if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
        raise RuntimeError("the approach leaves the planning limits")
    # Waypoints: every turning point (straight joint-space lines between them, decision 006 sampling).
    keep = [0] + [k for k in range(1, len(q) - 1) if np.any(np.sign(q[k] - q[k - 1]) != np.sign(q[k + 1] - q[k]))] + [len(q) - 1]
    way = [{f"{side}_": q[k], f"{other}_": np.r_[parks[other]["q_rad"], parks[other]["gripper_rad"]]} for k in keep]
    res = checker.trajectory(way)
    if not res.ok:
        raise RuntimeError(f"excitation plan collides (sample {res.first_bad_sample}): arm-arm {res.min_arm_arm:.4f} m, table {res.min_arm_table:.4f} m")
    out = {"format": PLAN_FORMAT, "arm": side, "joint_names": names, "t": t.round(6).tolist(),
            "q": q.round(6).tolist(), "segments": segments, "limits": limits.tolist(),
            "config": {"base_q": base.round(6).tolist(), "joints": [names[j] for j in joints], "dt": plan["dt"],
                       "max_speed_rad_s": plan["max_speed"], "small_steps_rad": list(SMALL_STEPS),
                       "medium_steps_rad": list(MEDIUM_STEPS), "ramps_rad_rad_s": [list(r) for r in RAMPS],
                       "holds_s": [SMALL_HOLD_S, MEDIUM_HOLD_S, RAMP_HOLD_S],
                       "start_end": "this arm's park pose (models/rig/park_poses.json)", "approach_rad_s": APPROACH_SPEED_RAD_S,
                       "excitation_pose": {"radius_m": EXCITE_RADIUS_M, "height_m": EXCITE_HEIGHT_M, "tilt_deg": 45.0,
                                           "gripper_rad": EXCITE_GRIPPER_RAD}},
            "collision": {"other_arm": f"{other} at its park pose (models/rig/park_poses.json)", "samples": res.n_samples,
                          "min_arm_arm_m": round(res.min_arm_arm, 4), "min_arm_table_m": round(res.min_arm_table, 4)}}
    out = json.loads(json.dumps(out))  # plain JSON types, exactly as the file will hold them
    out["checksum"] = plan_checksum(out)
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse
    from pathlib import Path

    from real.calibration import servo_log

    ap = argparse.ArgumentParser(description="E3 servo-response fit: write a hardware plan, or fit a log")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--arm", choices=("left", "right"), required=True)
    p.add_argument("--out", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--arm", choices=("left", "right"), required=True)
    f.add_argument("--log", required=True)
    f.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out_path = Path(a.out)
    if out_path.exists():  # a session record is never overwritten (docs/hardware/calibration.md): fail before any work
        raise FileExistsError(f"{out_path} exists; write to a new file")

    def write(obj: dict) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("x") as fh:
            fh.write(json.dumps(obj, indent=1) + "\n")

    if a.cmd == "plan":
        write(hardware_plan(a.arm))
        print(a.out)
        return 0
    model = ActuatorModel(a.arm)
    log = servo_log.load(a.log)
    params, fits = fit_all(model, log)
    out = {"arm": a.arm, "log": Path(a.log).name, "match_bar": MATCH_BAR, "params": params.as_dict(),
           "joints": [{"joint": x.joint, "params": x.params, "prior": x.prior, "err_real_rad": x.err_real,
                       "err_sim_prior_rad": x.err_sim_prior, "err_sim_fit_rad": x.err_sim_fit, "match_prior": x.match_prior,
                       "match_fit": x.match_fit, "passes": x.passes, "speed_cap_binding": x.speed_cap_binding} for x in fits]}
    write(out)
    print(json.dumps({x.joint: round(x.match_fit, 3) for x in fits}))
    return 0 if all(x.passes for x in fits) else 1


__all__ = ["ActuatorModel", "ActuatorParams", "JointFit", "excitation_plan", "fit_all", "fit_joint",
           "synthetic_log", "tracking_error", "with_params", "hardware_plan", "excitation_pose", "BRIDGE_ACCEL_RAD_S2"]


if __name__ == "__main__":
    raise SystemExit(main())
