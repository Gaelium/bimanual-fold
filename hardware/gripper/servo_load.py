"""The servo-load check of Gate C and C5 (decision 031), every step of a simulation.

Spec S3 and C5 bound a servo's torque at 60% of its stall torque. The arm models cap every position actuator's force
at the bridge's torque cap, 0.6 x 30 kgf cm = 1.765 N m = 0.59993 of the STS3215's 2.942 N m stall (the gripper's
slide at the same torque on its pinion, 141.2 N x 12.5 mm), so the force MuJoCo applies can never read above 60% of
stall: a servo pinned at its cap reads 0.5999 (review of PR #21, round 3). The check therefore fails a step when an
actuator sits at its force cap (|force| >= AT_CAP_FRAC x forcerange), as well as when its torque exceeds 60% of
stall (or, for the gripper, when its slide is past the grip flexure's stop, below), and it reports the unclipped demand, the force the position servo asks for before the cap clips it,

    gain * ctrl + bias0 + bias1 * length + bias2 * velocity  (kp (ctrl - q) - kv qdot for a position actuator),

against 60% of stall.

The gripper's slide is a special case. Its actuator's kp is the grip flexure (decision 031), so ctrl - q is the
flexure's deflection, and the model has no flexure stop: past the stop (8.8 mm) the real servo's own position loop
pushes on, up to its cap, while the model's force keeps rising along the soft spring and never reaches its 141.2 N cap
within the slide's range. stop_error gives each actuator the position error beyond which the real servo is at its
stop; a step past it fails as a step at the cap does (the gripper: the grip flexure's travel; inf elsewhere).

Usage: ServoLoad(model, actuator_ids, names, torque_per_force, stop_error=...) once, update(data) after every
mj_step, result() at the end. torque_per_force converts an actuator's force to the servo's torque (1 for a joint
servo; the pinion's pitch radius in metres for the gripper's slide). offset_torque adds a known torque the model
leaves out (the closed jaw's grip preload in the C2 press) to |torque| and |demand|; it does not move the cap.
"""

from __future__ import annotations

import mujoco
import numpy as np

STALL_N_M = 2.942  # models/servos.json STS3215 derived stall_torque_N_m (sim_checks.run checks it)
LIMIT_FRAC = 0.6  # spec S3 and C5: servo torque <= 60% of stall
AT_CAP_FRAC = 0.999  # a force within 0.1% of its forcerange counts as at the cap (the C2 press's `saturated` rule)


def _ctrl(m: mujoco.MjModel, d: mujoco.MjData, aid: np.ndarray) -> np.ndarray:
    """ctrl as MuJoCo applies it: clamped to ctrlrange where limited."""
    ctrl = d.ctrl[aid].copy()
    lim = m.actuator_ctrllimited[aid].astype(bool)
    if lim.any():
        ctrl = np.where(lim, np.clip(ctrl, m.actuator_ctrlrange[aid, 0], m.actuator_ctrlrange[aid, 1]), ctrl)
    return ctrl


def demand(m: mujoco.MjModel, d: mujoco.MjData, aid: np.ndarray) -> np.ndarray:
    """Unclipped actuator force (actuator units) of affine-bias, fixed-gain actuators, from the current state."""
    ctrl = _ctrl(m, d, aid)
    g, b = m.actuator_gainprm[aid], m.actuator_biasprm[aid]
    return g[:, 0] * ctrl + b[:, 0] + b[:, 1] * d.actuator_length[aid] + b[:, 2] * d.actuator_velocity[aid]


def ctrl_error(m: mujoco.MjModel, d: mujoco.MjData, aid: np.ndarray) -> np.ndarray:
    """ctrl (clamped to ctrlrange where limited) minus the actuator length: a position servo's error."""
    return _ctrl(m, d, aid) - d.actuator_length[aid]


class ServoLoad:
    def __init__(self, m: mujoco.MjModel, aid, names, torque_per_force=None, offset_torque=None, stop_error=None,
                 stall=STALL_N_M) -> None:
        """stall: one stall torque (N m) for every actuator, or one per actuator (the arm's shoulder and elbow are
        STS3095s, models/servos.json)."""
        self.m = m
        self.aid = np.asarray(aid, int)
        self.names = list(names)
        n = len(self.aid)
        self.scale = np.ones(n) if torque_per_force is None else np.asarray(torque_per_force, float)
        self.offset = np.zeros(n) if offset_torque is None else np.asarray(offset_torque, float)
        self.stop = np.full(n, np.inf) if stop_error is None else np.asarray(stop_error, float)
        if not (m.actuator_gaintype[self.aid] == mujoco.mjtGain.mjGAIN_FIXED).all() or not (
                m.actuator_biastype[self.aid] == mujoco.mjtBias.mjBIAS_AFFINE).all():
            raise ValueError("ServoLoad's demand needs fixed-gain, affine-bias actuators (position servos)")
        self.stall = np.broadcast_to(np.asarray(stall, float), (n,)).copy()
        limited = m.actuator_forcelimited[self.aid].astype(bool)
        self.cap = np.where(limited, np.minimum(np.abs(m.actuator_forcerange[self.aid, 0]),
                                                np.abs(m.actuator_forcerange[self.aid, 1])), np.inf)
        # per-step constants (update() runs every simulation step)
        lim = m.actuator_ctrllimited[self.aid].astype(bool)
        self._lo = np.where(lim, m.actuator_ctrlrange[self.aid, 0], -np.inf)
        self._hi = np.where(lim, m.actuator_ctrlrange[self.aid, 1], np.inf)
        self._g = m.actuator_gainprm[self.aid, 0].copy()
        self._b = m.actuator_biasprm[self.aid, :3].copy()
        self._cap_force = AT_CAP_FRAC * self.cap
        self._limit = LIMIT_FRAC * self.stall
        self.steps = 0
        self.max_force = np.zeros(n)
        self.max_demand = np.zeros(n)
        self.at_cap = np.zeros(n, int)
        self.past_stop = np.zeros(n, int)
        self.max_error = np.zeros(n)
        self.over = np.zeros(n, int)
        self.demand_over = np.zeros(n, int)
        self.failed = np.zeros(n, int)

    def update(self, d: mujoco.MjData) -> np.ndarray:
        """Account one step; returns the per-actuator failure flags of this step. The same arithmetic as demand() and
        ctrl_error(), with the model's constants taken once."""
        aid = self.aid
        f = np.abs(d.actuator_force[aid])
        ctrl = np.clip(d.ctrl[aid], self._lo, self._hi)
        length = d.actuator_length[aid]
        dm = np.abs(self._g * ctrl + self._b[:, 0] + self._b[:, 1] * length + self._b[:, 2] * d.actuator_velocity[aid])
        err = np.abs(ctrl - length)
        tq = f * self.scale + self.offset
        dm = dm * self.scale + self.offset
        cap = f >= self._cap_force
        over = tq > self._limit
        stop = err > self.stop
        fail = cap | over | stop
        self.steps += 1
        np.maximum(self.max_force, tq, out=self.max_force)
        np.maximum(self.max_demand, dm, out=self.max_demand)
        np.maximum(self.max_error, err, out=self.max_error)
        self.at_cap += cap
        self.past_stop += stop
        self.over += over
        self.demand_over += dm > self._limit
        self.failed += fail
        return fail

    def result(self) -> dict:
        per = {}
        for i, n in enumerate(self.names):
            per[n] = {"stall_N_m": float(self.stall[i]), "max_frac_stall": round(float(self.max_force[i] / self.stall[i]), 4),
                      "max_demand_frac_stall": round(float(self.max_demand[i] / self.stall[i]), 4),
                      "steps_at_cap": int(self.at_cap[i]), "steps_over_limit": int(self.over[i]),
                      "steps_past_stop": int(self.past_stop[i]), "max_ctrl_error": round(float(self.max_error[i]), 6),
                      "steps_demand_over_limit": int(self.demand_over[i]), "steps_failed": int(self.failed[i])}
        return {"steps": self.steps, "limit_frac_stall": LIMIT_FRAC, "at_cap_frac": AT_CAP_FRAC,
                "stop_error": {n: (None if not np.isfinite(e) else float(e)) for n, e in zip(self.names, self.stop)},
                "cap_frac_stall": {n: round(float(c * s / st), 5) for n, c, s, st in zip(self.names, self.cap, self.scale, self.stall)},
                "joints": per, "failed": sorted(n for n in self.names if per[n]["steps_failed"]),
                "pass": not any(per[n]["steps_failed"] for n in self.names)}
