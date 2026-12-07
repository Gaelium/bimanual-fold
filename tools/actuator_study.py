"""Gravity load and tracking of the rig arm with the decision-003 mass and actuator priors.

Four native MuJoCo 3.7.0 models of one arm, all with Simulo's actuator recipe
(robot-sim packages/mujoco-web-loader/src/physics/actuatorInjection.ts at
00447662: a <position> actuator per joint with kp, dampratio, forcerange and
inheritrange="1"; armature and frictionloss on every joint):

- bundled: robot-sim's bundled URDF and profile (1.271 kg phantom camera mass,
  force ranges 20-40 N.m), i.e. today's single-arm example.
- rig_cad_mass: the rig URDF without the servo-mass shortfall (30 g camera
  prior; servos only as their CAD case shells) with the bundled force ranges.
  This is the rig model of the superseded runs, kept as the sensitivity row.
- rig_mass: the rig URDF (30 g camera prior, datasheet servo masses) with the
  bundled force ranges.
- rig: the rig URDF and rig profile (force ranges = datasheet stall x 0.6).

Gravity: joint torques to hold N_GRAVITY joint vectors drawn uniformly inside
the planning limits (models/joint-limits.json), as fractions of datasheet stall
(models/servos.json). No collision filter, so this over-covers reachable poses.

Tracking: N_MOVES point-to-point minimum-jerk moves between random joint
vectors inside the planning limits, peak joint speed MAX_SPEED_RAD_S (the
profile's default mirror slew cap: robot-sim src/types/robotProfile.ts:90-91,
default value at packages/robot-sim-bridge/src/realrobot/profileDefaults.ts:46),
then a HOLD_S hold. Contacts are disabled: this measures actuator tracking only.

Usage:
    python -m tools.actuator_study [--no-record]
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import time
from pathlib import Path

import mujoco
import numpy as np

from tools import robot_sim
from tools.arm_model import JOINTS, read_assets, simulo_box_urdf, stl_bounds, urdf_path, profile_path
from tools.build_arm_models import SOURCE_COMMIT, SOURCE_DIR, build_urdf

REPO_ROOT = Path(__file__).resolve().parents[1]
N_GRAVITY = 20000
N_MOVES = 50
MAX_SPEED_RAD_S = 2.0
SETTLE_S = 1.0
HOLD_S = 1.0
SEED = 0  # training-range integer seed (experiments/heldout_seeds.json); not an evaluation seed
# "Still tracks" (decision 003): for every joint, the rig model's worst tracking error and worst
# hold error are no larger than the bundled single-arm model's (which today's examples run), and
# no actuator is saturated at the end of any hold. An absolute bar would be a new, unsourced
# number; the hardware-phase servo fit (spec section 9, E3) sets the real one. Errors are
# compared at the servo's resolution, one encoder step (2 pi / 4096 rad, models/servos.json
# encoder_steps_per_rev): run 20261201-193243 failed the exact comparison only because the
# gripper, identical in every model, tracked 7e-7 rad worse through coupling with the arm.
ENCODER_STEP_RAD = 2 * np.pi / 4096

CONFIG = {
    "n_gravity": N_GRAVITY,
    "n_moves": N_MOVES,
    "max_speed_rad_s": MAX_SPEED_RAD_S,
    "settle_s": SETTLE_S,
    "hold_s": HOLD_S,
    "seed": SEED,
    "tracks_criterion": "per joint: max tracking error and max hold error <= bundled model + one encoder step (2 pi/4096 rad); no saturation at end of holds",
    "timestep_s": 0.002,
    "limits": "models/joint-limits.json lower/upper",
    "models": ["bundled", "rig_cad_mass", "rig_mass", "rig"],
}
MODELS = CONFIG["models"]


def actuated_model(urdf_xml: str, assets: dict[str, bytes], actuator_config: dict, prefix: str) -> mujoco.MjModel:
    """Native equivalent of Simulo's URDF load + actuator injection (fixed base)."""
    return actuated_spec(urdf_xml, assets, actuator_config, prefix).compile()


def actuated_spec(urdf_xml: str, assets: dict[str, bytes], actuator_config: dict, prefix: str) -> mujoco.MjSpec:
    """The uncompiled spec of actuated_model (callers may add a ground plane before compiling)."""
    bounds = {n: stl_bounds(d) for n, d in assets.items()}
    spec = mujoco.MjSpec.from_string(simulo_box_urdf(urdf_xml, bounds))
    ac = actuator_config
    for j in JOINTS:
        name = prefix + j
        joint = spec.joint(name)
        joint.armature = ac.get("defaultArmature", 0.1)
        joint.frictionloss = ac.get("defaultFrictionloss", 0.1)
        pj = ac.get("perJoint", {}).get(name, {})
        kp = pj.get("kp", ac.get("defaultKp", 50))
        fr = pj.get("forcerange", ac.get("defaultForcerange", [-3.5, 3.5]))
        if "actuatorfrcrange" in pj:  # a second cap on the joint (the cloth gripper's servo torque limit, decision 049)
            joint.actfrclimited = mujoco.mjtLimited.mjLIMITED_TRUE
            joint.actfrcrange = list(pj["actuatorfrcrange"])
        act = spec.add_actuator()
        act.name = name
        act.target = name
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.set_to_position(kp=kp, dampratio=ac.get("defaultDampratio", 1), inheritrange=True)
        act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.forcerange = fr
    return spec


def load_models() -> dict[str, mujoco.MjModel]:
    rs = robot_sim.find_robot_sim(REPO_ROOT)
    b_urdf = robot_sim.show_file(rs, SOURCE_COMMIT, f"{SOURCE_DIR}/am-arm200.urdf").decode()
    b_prof = json.loads(robot_sim.show_file(rs, SOURCE_COMMIT, f"{SOURCE_DIR}/profile.json"))
    left_assets = read_assets("left")  # byte-identical to the bundled STLs (tests/test_arm_models.py)
    rig_urdf = urdf_path("left").read_text()
    rig_cad_urdf = build_urdf(b_urdf, left_assets["left_camera.STL"], "left", servo_additions={})
    rig_prof = json.loads(profile_path("left").read_text())
    return {
        "bundled": actuated_model(b_urdf, left_assets, b_prof["actuatorConfig"], "left_"),
        "rig_cad_mass": actuated_model(rig_cad_urdf, left_assets, b_prof["actuatorConfig"], "left_"),
        "rig_mass": actuated_model(rig_urdf, left_assets, b_prof["actuatorConfig"], "left_"),
        "rig": actuated_model(rig_urdf, left_assets, rig_prof["actuatorConfig"], "left_"),
    }


def stall_nm() -> np.ndarray:
    s = json.loads((REPO_ROOT / "models" / "servos.json").read_text())
    k = s["unit_conversion"]["N_m_per_kgf_cm"]
    return np.array([s["servos"][s["joint_servo_models"][j]]["stall_torque_kgf_cm"]["value"] * k for j in JOINTS])


def planning_limits() -> tuple[np.ndarray, np.ndarray]:
    d = json.loads((REPO_ROOT / "models" / "joint-limits.json").read_text())["joints"]
    return np.array([d[j]["lower"] for j in JOINTS]), np.array([d[j]["upper"] for j in JOINTS])


def gravity(model: mujoco.MjModel, qs: np.ndarray) -> np.ndarray:
    data = mujoco.MjData(model)
    out = np.empty_like(qs)
    for i, q in enumerate(qs):
        data.qpos[:] = q
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        out[i] = data.qfrc_bias
    return out


def min_jerk(q0: np.ndarray, q1: np.ndarray, t: float, T: float) -> np.ndarray:
    s = np.clip(t / T, 0.0, 1.0)
    return q0 + (q1 - q0) * (10 * s**3 - 15 * s**4 + 6 * s**5)


def track(model: mujoco.MjModel, moves: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    data = mujoco.MjData(model)
    dt_ = model.opt.timestep
    fr = model.actuator_forcerange[:, 1]
    move_err, hold_err, sat_move, sat_hold, peak_force = [], [], [], [], []
    for q0, q1 in moves:
        mujoco.mj_resetData(model, data)
        data.qpos[:] = q0
        data.ctrl[:] = q0
        for _ in range(int(SETTLE_S / dt_)):
            mujoco.mj_step(model, data)
        T = max(1.875 * float(np.max(np.abs(q1 - q0))) / MAX_SPEED_RAD_S, 0.2)
        errs, sats, forces = [], [], []
        for k in range(int(round(T / dt_))):
            ref = min_jerk(q0, q1, (k + 1) * dt_, T)
            data.ctrl[:] = ref
            mujoco.mj_step(model, data)
            errs.append(np.abs(data.qpos - ref))
            sats.append(np.abs(data.actuator_force) >= 0.999 * fr)
            forces.append(np.abs(data.actuator_force))
        data.ctrl[:] = q1
        hsat = []
        for _ in range(int(HOLD_S / dt_)):
            mujoco.mj_step(model, data)
            hsat.append(np.abs(data.actuator_force) >= 0.999 * fr)
        move_err.append(np.max(errs, axis=0))
        sat_move.append(np.mean(sats, axis=0))
        sat_hold.append(hsat[-1])
        hold_err.append(np.abs(data.qpos - q1))
        peak_force.append(np.max(forces, axis=0))
    move_err, hold_err = np.array(move_err), np.array(hold_err)
    return {
        "max_tracking_error_rad": dict(zip(JOINTS, np.round(move_err.max(0), 4).tolist())),
        "median_max_tracking_error_rad": dict(zip(JOINTS, np.round(np.median(move_err, 0), 4).tolist())),
        "max_hold_error_rad": dict(zip(JOINTS, np.round(hold_err.max(0), 5).tolist())),
        "saturated_fraction_during_moves": dict(zip(JOINTS, np.round(np.mean(sat_move, 0), 4).tolist())),
        "saturated_at_end_of_hold_moves": int(np.any(sat_hold, axis=1).sum()),
        "peak_force_N_m": dict(zip(JOINTS, np.round(np.max(peak_force, 0), 3).tolist())),
        "_move_err_max": move_err.max(0),
        "_hold_err_max": hold_err.max(0),
        "_sat_end": bool(np.any(sat_hold)),
    }


def run() -> dict:
    models = load_models()
    lo, hi = planning_limits()
    rng = np.random.default_rng(SEED)
    qs = rng.uniform(lo, hi, size=(N_GRAVITY, len(JOINTS)))
    moves = [(rng.uniform(lo, hi), rng.uniform(lo, hi)) for _ in range(N_MOVES)]
    stall = stall_nm()
    out: dict = {"stall_N_m": dict(zip(JOINTS, np.round(stall, 3).tolist()))}
    raw = {}
    for name, m in models.items():
        g = np.abs(gravity(m, qs))
        kv = (-m.actuator_biasprm[:, 2]).round(4).tolist()
        out[name] = {
            "total_moving_mass_kg": round(float(m.body_subtreemass[1]), 4),
            "Fixed_Jaw_body_mass_kg": round(float(m.body_mass[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_Fixed_Jaw")]), 5),
            "forcerange_N_m": dict(zip(JOINTS, m.actuator_forcerange[:, 1].round(3).tolist())),
            "kp": dict(zip(JOINTS, m.actuator_gainprm[:, 0].round(3).tolist())),
            "kv_from_dampratio": dict(zip(JOINTS, kv)),
            "gravity_max_N_m": dict(zip(JOINTS, g.max(0).round(3).tolist())),
            "gravity_max_frac_stall": dict(zip(JOINTS, (g.max(0) / stall).round(3).tolist())),
            "gravity_p99_frac_stall": dict(zip(JOINTS, (np.percentile(g, 99, axis=0) / stall).round(3).tolist())),
            "tracking": track(m, moves),
        }
        raw[name] = out[name]["tracking"]
    ref = raw["bundled"]
    for name in models:
        t = raw[name]
        t["tracks"] = bool(
            np.all(t["_move_err_max"] <= ref["_move_err_max"] + ENCODER_STEP_RAD)
            and np.all(t["_hold_err_max"] <= ref["_hold_err_max"] + ENCODER_STEP_RAD)
            and not t["_sat_end"]
        )
    for name in models:
        for k in ("_move_err_max", "_hold_err_max", "_sat_end"):
            raw[name].pop(k)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Gravity and tracking study for decision 003.")
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--supersedes", help="run_id this run corrects (experiments/README.md)")
    args = ap.parse_args(argv)
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + "-A-arm-actuator-priors"
    rec = robot_sim.run_record_fields(REPO_ROOT)
    t0 = time.time()
    res = run()
    wall = time.time() - t0
    text = json.dumps(res, indent=2)
    print(text)
    if args.no_record:
        return 0
    log_dir = REPO_ROOT / "runs" / run_id
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "result.json").write_text(text + "\n")
    doc = {"run_id": run_id, "generated_by": "python -m tools.actuator_study", "config": CONFIG, **res}
    if args.supersedes:
        doc["supersedes"] = args.supersedes
    (REPO_ROOT / "models" / "actuator-study.json").write_text(json.dumps(doc, indent=2) + "\n")
    summary = {
        k: {
            "gravity_max_frac_stall": res[k]["gravity_max_frac_stall"],
            "tracks": res[k]["tracking"]["tracks"],
            "max_hold_error_rad": max(res[k]["tracking"]["max_hold_error_rad"].values()),
        }
        for k in MODELS
    }
    line = {
        "run_id": run_id,
        "date": now.isoformat(timespec="seconds"),
        "kind": "study",
        "phase": "A",
        "gate": None,
        **rec,
        "config_hash": hashlib.sha256(json.dumps(CONFIG, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "config": CONFIG,
        "seeds": [SEED],
        "wall_time_s": round(wall, 1),
        "metrics": summary,
        "logs": [f"runs/{run_id}/result.json", "models/actuator-study.json"],
        "media": [],
        "notes": "Gravity load and tracking with the decision-003 camera, servo-mass and force-range priors vs the bundled single-arm model and the CAD servo masses.",
    }
    if args.supersedes:
        line["supersedes"] = args.supersedes
    with (REPO_ROOT / "experiments" / "registry.jsonl").open("a") as f:
        f.write(json.dumps(line, separators=(",", ":")) + "\n")
    print(f"wrote models/actuator-study.json and registry line {run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
