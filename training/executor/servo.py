"""Servo tracking error for the full-arm executor's randomized episodes (spec 8's randomization list; decision 051).

Spec 8 lists "servo tracking error" among the randomizations. Nothing modelled it before decision 051. The servo model
is decision 035's (Simulo's own actuator, fitted): a MuJoCo position servo per joint with three parameters, the gain kp
(kv following through dampratio 1), a speed cap on the set point, and a deadband as dry friction (frictionloss = kp x
deadband). Decision 035's calibration study drew the true servos from these **PRIOR** ranges (decision 035, Evidence,
"Servos"): true gains x0.5-1.5 of the profile's, speed caps 0.8-1.9 rad/s, deadbands 1-6 mrad. Decision 051 draws each
of the six arm joints of each arm from the same ranges, uniform, per episode, from the episode's seed:

- **gain**: kp x s (s ~ U(0.5, 1.5)) and kv x sqrt(s), so the damping ratio the scene compiled stays (kv = 2 zeta
  sqrt(kp m));
- **deadband**: frictionloss = kp' x b (b ~ U(0.001, 0.006) rad), replacing decision 003's nominal 0.1 N m on that
  joint;
- **speed cap**: the commanded set point moves toward the plan's command by at most c x dt per physics step
  (c ~ U(0.8, 1.9) rad/s), as `TrajectoryRunner`'s maxSpeed and the mirror's slew cap apply it (decision 035).

The gripper slide is not drawn: its kp is decision 031's grip flexure, not a servo's tracking, and the grasp is an
attachment (decision 045). The plan is unchanged (its timing keeps decision 021's 1.0 rad/s peak); a cap under 1.0
rad/s makes the arm lag the plan, which is the tracking error this models. Drawn from its own stream (spawn key
STREAM_KEY on the seed), so no other draw of an episode changes.
"""

from __future__ import annotations

import math

import numpy as np

GAIN_SCALE = (0.5, 1.5)  # decision 035, PRIOR
SPEED_CAP_RAD_S = (0.8, 1.9)  # decision 035, PRIOR
DEADBAND_RAD = (0.001, 0.006)  # decision 035, PRIOR (1-6 mrad)
STREAM_KEY = (51, 1)  # SeedSequence spawn key (the decision number): servo draws
SIDES = ("left", "right")
N_JOINTS = 6


def config() -> dict:
    return {"gain_scale": list(GAIN_SCALE), "speed_cap_rad_s": list(SPEED_CAP_RAD_S), "deadband_rad": list(DEADBAND_RAD),
            "law": "uniform, per joint, per episode", "joints": "the six arm joints of each arm (not the gripper)",
            "source": "decision 035, Evidence, Servos (PRIOR ranges)", "stream_key": list(STREAM_KEY)}


def draw(seed: int) -> dict:
    """The episode's servos: per arm, per joint, the gain scale, the speed cap (rad/s) and the deadband (rad)."""
    rng = np.random.default_rng(np.random.SeedSequence(int(seed), spawn_key=STREAM_KEY))
    out = {}
    for s in SIDES:
        u = rng.uniform(size=(3, N_JOINTS))
        out[s] = {"gain_scale": [float(GAIN_SCALE[0] + x * (GAIN_SCALE[1] - GAIN_SCALE[0])) for x in u[0]],
                  "speed_cap_rad_s": [float(SPEED_CAP_RAD_S[0] + x * (SPEED_CAP_RAD_S[1] - SPEED_CAP_RAD_S[0]))
                                      for x in u[1]],
                  "deadband_rad": [float(DEADBAND_RAD[0] + x * (DEADBAND_RAD[1] - DEADBAND_RAD[0])) for x in u[2]]}
    return out


def apply(arm_scene, servo: dict) -> dict[str, np.ndarray]:
    """Set the drawn gains and deadbands on the compiled model (in place); returns each arm's speed caps (6,)."""
    m = arm_scene.model
    caps = {}
    for s in SIDES:
        a = arm_scene.arms[s]
        d = servo[s]
        for j in range(N_JOINTS):
            act, dof = int(a.act[j]), int(a.dofadr[j])
            sc = float(d["gain_scale"][j])
            if not (math.isfinite(sc) and sc > 0):
                raise ValueError(f"{s} joint {j}: gain scale {sc!r}")
            kp = float(m.actuator_gainprm[act][0]) * sc
            m.actuator_gainprm[act][0] = kp
            m.actuator_biasprm[act][1] = -kp
            m.actuator_biasprm[act][2] = float(m.actuator_biasprm[act][2]) * math.sqrt(sc)
            m.dof_frictionloss[dof] = kp * float(d["deadband_rad"][j])
        caps[s] = np.asarray(d["speed_cap_rad_s"], float)
    return caps
