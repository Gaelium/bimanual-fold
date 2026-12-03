"""Time the planned two-arm motion and run it on the rig's actuators (decision 021).

Timing. Each segment of the plan is one move of both arms together. Each arm follows its knots (six joints
and the gripper) along its own normalized arc length s (training.studies.two_arm_motion.plan.arc_param), and
both arms share one minimum-jerk progress s(t) = 10 u^3 - 15 u^4 + 6 u^5, u = (t - t0) / T. An arm's joint
speed is then at most 1.875 L / T, where L is its path's infinity-norm length, so
T = max(T_MIN_S, 1.875 max(L_left, L_right) / V_PEAK_RAD_S) keeps every joint at or below V_PEAK_RAD_S. That
is half the mirror's 2.0 rad/s slew cap (robot-sim packages/robot-sim-bridge docs/profiles-and-calibration.md,
`motion`), a choice for this clip. Dwells hold the last command; stage_at names one "hold after <segment>".

Simulation. models/rig/rig.xml from its `park` keyframe, MuJoCo 3.7.0 at the rig's 2 ms step, ctrl = the
commanded joint values at every step (the position servos of decision 003). Recorded: the tracking error
q - q_cmd of every joint at every step (max and RMS, per joint), the TCP position error at every frame, every
MuJoCo contact by kind (arm-arm, arm-table, arm-platform; an arm's own pairs are excluded in the rig) with its
deepest penetration, largest normal force and the stages it occurs in, the
largest actuator force over its range (the range is stall x 0.6, decision 003), and the state at each video
frame (the step nearest each 1 / FPS s).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

from tools import rig_model as rmod
from training.kinematics.ik import ArmIK
from training.studies.two_arm_motion.plan import PREFIXES, Segment, arc_param, at

V_PEAK_RAD_S = 1.0
T_MIN_S = 0.5
FPS = 30
HOLD_START_S = 0.5
HOLD_END_S = 1.0
DWELL_S = {"close": 0.3, "open": 0.3}  # extra hold after these segments
PLATFORM_PREFIXES = ("platform_placeholder_", "zed_mini")


def min_jerk(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


@dataclass
class Timed:
    name: str
    t0: float
    T: float
    knots: dict[str, np.ndarray]  # prefix -> (n, 7)
    s: dict[str, np.ndarray]  # prefix -> (n,)
    path_len: dict[str, float]

    @property
    def t1(self) -> float:
        return self.t0 + self.T

    def q(self, prefix: str, t: float) -> np.ndarray:
        u = (t - self.t0) / self.T if self.T > 0 else 1.0
        return at(self.knots[prefix], self.s[prefix], min_jerk(u))


@dataclass
class Schedule:
    stages: list[Timed]
    duration: float
    start: dict[str, np.ndarray]

    def q(self, t: float) -> dict[str, np.ndarray]:
        if t <= self.stages[0].t0:
            return {p: v.copy() for p, v in self.start.items()}
        for st in self.stages:
            if t <= st.t1:
                return {p: st.q(p, t) for p in PREFIXES}
        last = self.stages[-1]
        return {p: last.knots[p][-1].copy() for p in PREFIXES}

    def stage_at(self, t: float) -> str:
        """The segment running at t; "hold after <segment>" in a dwell; "park" before the first and after the last."""
        if t < self.stages[0].t0 or t > self.stages[-1].t1:
            return "park"
        prev = self.stages[0]
        for st in self.stages:
            if st.t0 <= t <= st.t1:
                return st.name
            if st.t0 > t:
                break
            prev = st
        return f"hold after {prev.name}"


def schedule(segments: list[Segment]) -> Schedule:
    stages, t = [], HOLD_START_S
    for seg in segments:
        knots = {p: np.asarray(seg.knots[p], float) for p in PREFIXES}
        s = {p: arc_param(list(k)) for p, k in knots.items()}
        L = {p: float(np.max(np.abs(np.diff(k, axis=0)), axis=1).sum()) if len(k) > 1 else 0.0 for p, k in knots.items()}
        T = max(T_MIN_S, 1.875 * max(L.values()) / V_PEAK_RAD_S)
        stages.append(Timed(seg.name, t, T, knots, s, L))
        t += T + DWELL_S.get(seg.name, 0.0)
    start = {p: np.asarray(segments[0].knots[p][0], float) for p in PREFIXES}
    return Schedule(stages, t + HOLD_END_S, start)


def peak_command_speed(sch: Schedule, dt: float = 1e-3) -> float:
    """Largest joint speed of the commanded trajectory (finite differences), rad/s."""
    best, prev = 0.0, sch.q(0.0)
    for k in range(1, int(math.ceil(sch.duration / dt)) + 1):
        cur = sch.q(k * dt)
        best = max(best, max(float(np.max(np.abs(cur[p] - prev[p]))) / dt for p in PREFIXES))
        prev = cur
    return best


@dataclass
class Frame:
    time: float
    stage: str
    qpos: np.ndarray
    q_cmd: dict[str, np.ndarray]


@dataclass
class SimResult:
    frames: list[Frame]
    metrics: dict
    per_joint: dict = field(default_factory=dict)


def _contact_kind(m: mujoco.MjModel, g1: int, g2: int) -> str:
    def owner(g: int) -> str:
        b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or ""
        for p in PREFIXES:
            if b.startswith(p):
                return p
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if n == "work_surface":
            return "table"
        if n.startswith(PLATFORM_PREFIXES) or b.startswith(PLATFORM_PREFIXES):
            return "platform"
        return "other"

    a, b = sorted((owner(g1), owner(g2)))
    arms = [x for x in (a, b) if x in PREFIXES]
    if len(arms) == 2:
        return "arm_arm" if a != b else "arm_self"
    if len(arms) == 1:
        other = b if a in PREFIXES else a
        return f"arm_{other}"
    return "static"


def simulate(sch: Schedule, model: mujoco.MjModel | None = None, fps: int = FPS) -> SimResult:
    m = rmod.load_rig() if model is None else model
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, rmod.keyframe(m, "park"))
    qadr = {p: rmod.joint_qpos_adr(m, p) for p in PREFIXES}
    act = {p: rmod.actuator_ids(m, p) for p in PREFIXES}
    q_start = {p: d.qpos[qadr[p]].copy() for p in PREFIXES}
    for p in PREFIXES:
        if float(np.max(np.abs(q_start[p] - sch.start[p]))) > 1e-5:
            raise ValueError(f"{p}: the schedule does not start at the rig's park keyframe")
        d.ctrl[act[p]] = sch.start[p]
    mujoco.mj_forward(m, d)
    dt = float(m.opt.timestep)
    n_steps = int(math.ceil(sch.duration / dt))
    frame_steps = sorted({int(round(f / fps / dt)) for f in range(int(math.floor(sch.duration * fps)) + 1)})
    frame_set = set(frame_steps)
    fr = m.actuator_forcerange[:, 1].copy()
    err_max = {p: np.zeros(7) for p in PREFIXES}
    err_sq = {p: np.zeros(7) for p in PREFIXES}
    force_ratio = np.zeros(m.nu)
    contacts: dict[str, dict] = {}
    f6 = np.zeros(6)
    frames: list[Frame] = []
    if 0 in frame_set:
        frames.append(Frame(0.0, sch.stage_at(0.0), d.qpos.copy(), {p: v.copy() for p, v in sch.start.items()}))
    for k in range(1, n_steps + 1):
        t_cmd = (k - 1) * dt
        cmd = sch.q(t_cmd)
        for p in PREFIXES:
            d.ctrl[act[p]] = cmd[p]
        mujoco.mj_step(m, d)
        t = k * dt
        now = sch.q(t)
        for p in PREFIXES:
            e = d.qpos[qadr[p]] - now[p]
            err_max[p] = np.maximum(err_max[p], np.abs(e))
            err_sq[p] += e * e
        force_ratio = np.maximum(force_ratio, np.abs(d.actuator_force) / fr)
        stage = sch.stage_at(t) if d.ncon else ""
        for i in range(d.ncon):
            c = d.contact[i]
            kind = _contact_kind(m, c.geom1, c.geom2)
            mujoco.mj_contactForce(m, d, i, f6)
            e = contacts.setdefault(kind, {"steps_x_contacts": 0, "min_dist_m": math.inf, "max_normal_force_N": 0.0, "stages": {}})
            e["steps_x_contacts"] += 1
            e["min_dist_m"] = min(e["min_dist_m"], float(c.dist))
            e["max_normal_force_N"] = max(e["max_normal_force_N"], float(f6[0]))
            e["stages"][stage] = e["stages"].get(stage, 0) + 1
        if k in frame_set:
            frames.append(Frame(t, sch.stage_at(t), d.qpos.copy(), now))
    names = list(rmod.ARM_JOINTS7)
    per_joint = {p: {n: {"max_abs_error_rad": round(float(err_max[p][i]), 6),
                         "rms_error_rad": round(float(math.sqrt(err_sq[p][i] / n_steps)), 6)} for i, n in enumerate(names)}
                 for p in PREFIXES}
    tcp = tcp_errors(m, frames)
    final = {p: float(np.max(np.abs(frames[-1].qpos[qadr[p]] - frames[-1].q_cmd[p]))) for p in PREFIXES}
    metrics = {
        "duration_s": round(sch.duration, 4),
        "steps": n_steps,
        "timestep_s": dt,
        "frames": len(frames),
        "fps": fps,
        "peak_command_speed_rad_s": round(peak_command_speed(sch), 4),
        "tracking_max_abs_error_rad": {p: round(float(err_max[p][:6].max()), 6) for p in PREFIXES},
        "tracking_rms_error_rad": {p: round(float(math.sqrt(err_sq[p][:6].sum() / (6 * n_steps))), 6) for p in PREFIXES},
        "gripper_max_abs_error_rad": {p: round(float(err_max[p][6]), 6) for p in PREFIXES},
        "tcp_max_error_mm": {p: round(v * 1000, 3) for p, v in tcp["max"].items()},
        "tcp_rms_error_mm": {p: round(v * 1000, 3) for p, v in tcp["rms"].items()},
        "final_max_abs_error_rad": {p: round(v, 6) for p, v in final.items()},
        "max_actuator_force_over_range": {p: round(float(force_ratio[act[p]].max()), 4) for p in PREFIXES},
        "max_actuator_force_over_stall": {p: round(float(force_ratio[act[p]].max()) * 0.6, 4) for p in PREFIXES},
        "contacts": {k: {**v, "min_dist_m": round(v["min_dist_m"], 6), "max_normal_force_N": round(v["max_normal_force_N"], 4)}
                     for k, v in sorted(contacts.items())},
        "arm_arm_contacts": contacts.get("arm_arm", {}).get("steps_x_contacts", 0),
        "arm_table_contacts": contacts.get("arm_table", {}).get("steps_x_contacts", 0),
        "arm_platform_contacts": contacts.get("arm_platform", {}).get("steps_x_contacts", 0),
    }
    return SimResult(frames, metrics, per_joint)


def tcp_errors(m: mujoco.MjModel, frames: list[Frame]) -> dict:
    """TCP position error (actual vs commanded joints, decision 006's TCP) at every recorded frame, per arm (m).

    The frames are the 30 fps video frames, not every 2 ms physics step (the joint errors are taken per step), so
    the TCP maximum can miss a peak between frames."""
    iks = {p: ArmIK(m, p) for p in PREFIXES}
    qadr = {p: rmod.joint_qpos_adr(m, p)[:6] for p in PREFIXES}
    mx = {p: 0.0 for p in PREFIXES}
    sq = {p: 0.0 for p in PREFIXES}
    for f in frames:
        for p in PREFIXES:
            pa, _ = iks[p].fk(f.qpos[qadr[p]])
            pc, _ = iks[p].fk(f.q_cmd[p][:6])
            e = float(np.linalg.norm(pa - pc))
            mx[p] = max(mx[p], e)
            sq[p] += e * e
    n = max(1, len(frames))
    return {"max": mx, "rms": {p: math.sqrt(v / n) for p, v in sq.items()}}
