"""Gate A bullet 2, second half: native replay of a scripted two-arm motion on the rig arms matches WASM within
robot-sim's T1 identity tolerance (1e-6 rad), with robot-sim PR #51's recorder and runner.

The motion is the first two-arm motion's (decision 021, run 20261202-204552-A-two-arm-motion) hem fold in the
air: the planner (training.studies.two_arm_motion.plan) is re-run, and each arm then goes from park to 5 cm above
its hem corner, closes its gripper there, follows its planned carry knots over the 10 cm apex to 5 cm above the
collar line, opens, and returns to park. The descents to the table are left out, so no jaw touches the table.
The key poses are robot-sim TrajectoryConfig poses (actuator order: six joints, then the gripper), run by
robot-sim's TrajectoryRunner, which moves every value of a command toward its key pose at one speed; the path it
commands is therefore piecewise linear in joint space (command_vertices), and that path, both arms on one time
axis, is checked with decision 006's sweep-bounded check plus the CAD self-collision and platform checks of the
first two-arm motion (MotionChecker). The check is reported, not the gate.

Recording (WASM, robot-sim): `pnpm headless rigid-multi --scene recording.json` composes both arms from this
repo's URDFs, meshes and servo profiles at rig.json's base poses (each profile's home is the park keyframe, as in
robot-sim's rig example) in robot-sim's `empty` environment through the worker's N-robot pipeline, runs both
trajectories through the worker's per-robot tick, and writes the package (scene.xml dumped from the live model)
with a ctrl-trace-v2. The recorder takes no scene options at the pin (robot-sim PR #54, "Not verified"): the
scene has MuJoCo's default pyramidal cone and no contact excludes, unlike rig.json. Replay (native, robot-sim):
`python -m training.runner --package <dir> --replay`, which applies the unchanged IDENTITY_TOLERANCE_RAD = 1e-6
and exits 4 on a miss. The committed stock fixture training/tests/fixtures/two-arm-v1 is replayed too, as the
reference.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tools import robot_sim
from tools import rig_model as rmod
from training.studies.gate_a import common as C

SLUG = "native-replay-rig"
SCENE_FORMAT = "robot-sim-rigid-multi/1"
ENVIRONMENT = "empty"
SPEED_RAD_S = 0.8  # one speed for every value of a command (robot-sim's two-arm-v1 fixture uses 0.8 and 0.7)
DWELL_S = {"above pick": 0.5, "close": 0.3, "open": 0.3}
MAX_TICKS = 60 * 60  # 57.6 s of simulation at the recorder's 8 x 2 ms per tick; the motion takes about 19 s
T1_TOLERANCE_RAD = 1e-6  # robot-sim training/runner/replay.py IDENTITY_TOLERANCE_RAD (frozen); the runner applies it
STOCK_FIXTURE = "training/tests/fixtures/two-arm-v1"
SIDES = ("left", "right")


@dataclass
class KeyPose:
    name: str
    ctrl: np.ndarray  # 7 values: six joints, then the gripper
    dwell: float


def air_knots(carry) -> list[np.ndarray]:
    """The carry's knots from 5 cm above the pick, over the apex, to 5 cm above the place (training.studies.
    two_arm_motion.plan.carry: knots = [pick, *lift, *(above pick -> apex), *(apex -> above place), *(down to
    the place)]); the last part is left out."""
    from training.studies.two_arm_motion import plan as P

    a = carry.pick.p + [0, 0, P.LIFT_M]
    b = carry.place.p + [0, 0, P.LIFT_M]
    apex = (a + b) / 2
    apex[2] = max(P.APEX_Z_M, apex[2])
    eye = np.eye(3)
    n_a, n_b = len(P.line(a, apex, eye, eye)), len(P.line(apex, b, eye, eye))
    i0 = len(carry.pick.up)  # carry.knots[i0] is carry.pick.up[-1], 5 cm above the pick
    return [np.asarray(q, float) for q in carry.knots[i0:i0 + 1 + n_a + n_b]]


def key_poses(plan, parks: dict[str, np.ndarray]) -> dict[str, list[KeyPose]]:
    """Per arm prefix: park -> above pick (dwell) -> close -> carry knots -> open -> park (module docstring)."""
    from training.studies.two_arm_motion import plan as P

    out = {}
    for pre, c in plan.carries.items():
        air = air_knots(c)
        g_open, g_closed = P.GRIP_OPEN_RAD, float(plan.grip[pre])
        poses = [KeyPose("above pick", np.r_[air[0], g_open], DWELL_S["above pick"]),
                 KeyPose("close", np.r_[air[0], g_closed], DWELL_S["close"])]
        poses += [KeyPose("carry", np.r_[q, g_closed], 0.0) for q in air[1:]]
        poses += [KeyPose("open", np.r_[air[-1], g_open], DWELL_S["open"]),
                  KeyPose("park", np.r_[parks[pre], g_open], 0.0)]
        out[pre] = poses
    return out


def command_vertices(c0: np.ndarray, poses: list[KeyPose], speed: float) -> tuple[np.ndarray, np.ndarray]:
    """The command robot-sim's TrajectoryRunner writes, as polyline vertices (times, commands).

    TrajectoryRunner.step moves every value toward the key pose by speed * dt, clipped at the pose, so value i
    arrives after |gap_i| / speed and the command is linear between consecutive arrivals; a pose is reached when
    the largest gap closes, and its dwell holds it."""
    t, c = 0.0, np.asarray(c0, float).copy()
    times, cmds = [0.0], [c.copy()]
    for kp in poses:
        g = np.asarray(kp.ctrl, float) - c
        arrive = np.unique(np.abs(g)) / speed
        for ta in arrive[arrive > 0]:
            times.append(t + ta)
            cmds.append(c + np.sign(g) * np.minimum(np.abs(g), speed * ta))
        t += float(np.max(np.abs(g))) / speed
        c = np.asarray(kp.ctrl, float).copy()
        cmds[-1] = c.copy()  # exact at the pose (the runner assigns it)
        if kp.dwell > 0:
            t += kp.dwell
            times.append(t)
            cmds.append(c.copy())
    return np.asarray(times), np.asarray(cmds)


def command_at(times: np.ndarray, cmds: np.ndarray, t: float) -> np.ndarray:
    return np.array([np.interp(t, times, cmds[:, j]) for j in range(cmds.shape[1])])


def merged_waypoints(paths: dict[str, tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, list[dict[str, np.ndarray]]]:
    """Both arms on one time axis, a waypoint at every vertex of either; between two waypoints every command is
    linear in time, so the two-arm configuration moves on a straight joint-space segment (an arm that has
    finished holds its last command)."""
    union = np.unique(np.concatenate([t for t, _ in paths.values()]))
    return union, [{p: command_at(t, q, float(u)) for p, (t, q) in paths.items()} for u in union]


class _Path:
    """The merged commanded path as one stage for MotionChecker.check."""

    def __init__(self, name: str, wps: list[dict[str, np.ndarray]]):
        self.name, self._wps = name, wps

    def waypoints(self) -> list[dict[str, np.ndarray]]:
        return self._wps


def derived_profile(profile: dict, joints: list[str], home: list[float]) -> dict:
    """The arm's servo profile with actuatorConfig.homeQpos = the park keyframe (robot-sim's rig example does the
    same, PR #54): the recorder starts every robot at its home."""
    names = [j["jointName"] for j in profile["joints"]]
    if names != joints:
        raise ValueError(f"profile joints {names} != manifest joints {joints}")
    out = json.loads(json.dumps(profile))
    out["actuatorConfig"]["homeQpos"] = [float(v) for v in home]
    return out


def recording(manifest: dict, poses: dict[str, list[KeyPose]], speed: float, repo_root: Path) -> dict:
    """The robot-sim-rigid-multi/1 scene description (robot-sim training/cloth-headless/src/rigidMulti.ts
    readRecordingFile). Paths are absolute (the file lives in the raw folder, not in the repo); each profile is
    written beside it as profiles/<id>.profile.json."""
    robots = []
    for r in manifest["robots"]:
        pre = r["namePrefix"]
        robots.append({
            "id": r["id"], "name": r["name"],
            "urdf": str(repo_root / r["urdf"]), "meshDir": str(repo_root / r["meshDir"]),
            "profile": f"profiles/{r['id']}.profile.json",
            "position": [float(v) for v in r["basePosition"]], "quaternion": [float(v) for v in r["baseQuaternion"]],
            "fixedBase": bool(r["fixedBase"]),
            "trajectory": {"id": f"gate-a-{r['id']}", "maxSpeed": speed,
                           "poses": [{"ctrl": [float(v) for v in kp.ctrl], "dwell": kp.dwell} for kp in poses[pre]]},
        })
    return {"format": SCENE_FORMAT, "id": "bimanual-fold-gate-a-rig", "environment": ENVIRONMENT, "robots": robots}


def park_home(manifest: dict, joints: list[str]) -> list[float]:
    park = next(k for k in manifest["keyframes"] if k["name"] == "park")
    return [float(park["qpos"][park["joints"].index(j)]) for j in joints]


_IDENTITY = re.compile(r"identity: (\d+) ticks, max \|dq\| = (\S+) rad at tick (\d+) \(tolerance (\S+)\) \S+ (PASS|MISS)")
_ROBOT = re.compile(r"^\s+robot (\S+): max \|dq\| = (\S+) rad", re.M)
_RECORDER = re.compile(r"== rigid-multi fixture: (\d+) ticks \((\S+)s sim\), nq=(\d+) nu=(\d+), trajDone=(\w+), "
                       r"max hinge travel (.*?) →")


def parse_replay(text: str) -> dict:
    """The runner's identity line and per-robot lines (robot-sim training/runner/__main__.py)."""
    m = _IDENTITY.search(text)
    if m is None:
        raise ValueError("no identity line in the runner's output")
    return {"ticks": int(m[1]), "max_abs_dqpos_rad": float(m[2]), "max_tick": int(m[3]), "tolerance_rad": float(m[4]),
            "verdict": m[5], "per_robot_max_abs_dqpos_rad": {k: float(v) for k, v in _ROBOT.findall(text)}}


def parse_recorder(text: str) -> dict:
    m = _RECORDER.search(text)
    if m is None:
        raise ValueError("no summary line in the recorder's output")
    travel = dict(re.findall(r"(\S+) ([0-9.]+) rad", m[6]))
    return {"ticks": int(m[1]), "sim_time_s": float(m[2]), "nq": int(m[3]), "nu": int(m[4]),
            "trajectories_done": m[5] == "true", "max_hinge_travel_rad": {k: float(v) for k, v in travel.items()}}


def tracking(trace: dict, robots_json: dict) -> dict:
    """How closely the recorded (WASM) joints followed their commands: per robot, the largest and the final |q - ctrl|
    over the six arm joints, and the largest over the gripper. Each robot's qpos range is its fixed base's free joint
    (7 values) and then one value per hinge in actuator order (checked by name)."""
    q, u = np.asarray(trace["qpos"], float), np.asarray(trace["ctrl"], float)
    out = {}
    for r in robots_json["robots"]:
        if r["joints"][1:] != r["actuatorJoints"] or not r["joints"][0].endswith("_simulo_floating_base"):
            raise ValueError(f"{r['id']}: unexpected joint layout {r['joints']}")
        q0, c0 = r["qposRange"][0] + 7, r["ctrlRange"][0]
        n = len(r["actuators"])
        err = np.abs(q[:, q0:q0 + n] - u[:, c0:c0 + n])
        out[r["id"]] = {"max_abs_error_rad": round(float(err[:, :-1].max()), 6), "final_max_abs_error_rad": round(float(err[-1, :-1].max()), 6),
                        "gripper_max_abs_error_rad": round(float(err[:, -1].max()), 6)}
    return out


def main(argv: list[str] | None = None) -> int:
    from training.studies.two_arm_motion import plan as P

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-record", action="store_true", help="plan, check and replay into a scratch folder; no records")
    args = ap.parse_args(argv)
    now = dt.datetime.now()
    run = C.run_id(now, SLUG)
    t0 = time.perf_counter()
    rs = robot_sim.find_robot_sim(C.REPO_ROOT)
    rec = robot_sim.run_record_fields(C.REPO_ROOT)
    raw = C.raw_root() / ("scratch" if args.no_record else "runs") / run
    raw.mkdir(parents=True, exist_ok=True)
    subs = {str(rs): "<robot-sim>", str(raw): C.raw_rel(run), str(C.REPO_ROOT): "<bimanual-fold>"}

    manifest = rmod.load_manifest()
    plan_log = []
    plan = P.plan_motion(log=plan_log.append)
    (raw / "plan.log").write_text("\n".join(plan_log) + "\n")
    parks = P.park_poses()
    poses = key_poses(plan, parks)
    paths = {pre: command_vertices(np.r_[parks[pre], P.GRIP_OPEN_RAD], poses[pre], SPEED_RAD_S) for pre in poses}
    union, wps = merged_waypoints(paths)
    check = P.MotionChecker(P.planning_rig()).check([_Path("commanded path (both arms)", wps)])
    seg = check["segments"][0]
    commanded = {"ok": check["ok"], "samples": check["samples"], "min_arm_arm_m": seg["min_arm_arm_m"],
                 "min_table_m": seg["min_table_m"], "min_platform_m": seg["min_platform_m"],
                 "self_collisions": seg["self_collisions"], "duration_s": round(float(union[-1]), 4),
                 "key_poses": {pre: len(v) for pre, v in poses.items()}}
    print(f"commanded path: {json.dumps(commanded)}")

    (raw / "profiles").mkdir(exist_ok=True)
    for r in manifest["robots"]:
        prof = json.loads((C.REPO_ROOT / r["servoProfile"]).read_text())
        out = derived_profile(prof, r["joints"], park_home(manifest, r["joints"]))
        (raw / "profiles" / f"{r['id']}.profile.json").write_text(json.dumps(out, indent=1) + "\n")
    scene = recording(manifest, poses, SPEED_RAD_S, C.REPO_ROOT)
    (raw / "recording.json").write_text(json.dumps(scene, indent=1) + "\n")
    np.savez_compressed(raw / "commanded_path.npz", **{f"{pre}times": t for pre, (t, _) in paths.items()},
                        **{f"{pre}commands": q for pre, (_, q) in paths.items()})

    py = C.robot_sim_python(rs)
    subs[str(py)] = "<robot-sim python>"
    env = {"PYTHONPATH": str(rs)}
    ran = {
        "build": C.run_logged(["pnpm", "headless:build"], rs, raw / "logs" / "build.log"),
    }
    ran["record"] = C.run_logged(["node", "training/cloth-headless/dist/main.js", "rigid-multi", "--scene",
                                  str(raw / "recording.json"), "--out", str(raw / "package"), "--max-ticks", str(MAX_TICKS)],
                                 rs, raw / "logs" / "record.log")
    ran["replay"] = C.run_logged([str(py), "-m", "training.runner", "--package", str(raw / "package"), "--replay"],
                                 rs, raw / "logs" / "replay.log", env=env)
    ran["stock_replay"] = C.run_logged([str(py), "-m", "training.runner", "--package", STOCK_FIXTURE, "--replay"],
                                       rs, raw / "logs" / "stock-replay.log", env=env)
    rec = C.recheck_clean(rec)
    recorder = parse_recorder(ran["record"].text)
    identity = parse_replay(ran["replay"].text)
    stock = parse_replay(ran["stock_replay"].text)
    robots_json = json.loads((raw / "package" / "robots.json").read_text())
    order_ok = all(rj["actuators"] == r["joints"] for rj, r in zip(robots_json["robots"], manifest["robots"]))
    tracked = tracking(json.loads((raw / "package" / "ctrl_trace.json").read_text()), robots_json)
    if not order_ok:
        raise RuntimeError("the composed actuator order differs from rig.json's joints: the key poses would be misread")
    expected_exit = 0 if identity["verdict"] == "PASS" else 4
    if ran["replay"].returncode != expected_exit or identity["tolerance_rad"] != T1_TOLERANCE_RAD:
        raise RuntimeError(f"runner exit {ran['replay'].returncode} / tolerance {identity['tolerance_rad']} unexpected")
    wall = time.perf_counter() - t0
    gate_ok = not rec["dirty"] and rec["robot_sim_matches_lock"]
    metrics = {
        "gate_a_native_replay": {
            "wording": "native replay matches WASM within the existing T1 identity tolerance (spec 5, Gate A bullet 2)",
            "reading": ("a scripted two-arm motion on the rig arms (this repo's URDFs, meshes and profiles at rig.json's "
                        "base poses, home = park) recorded by robot-sim's WASM recorder and replayed by its native runner "
                        "from ctrl-trace-v2; max |dqpos| over every qpos value and tick"),
            **identity,
        },
        "stock_fixture_reference": {"package": STOCK_FIXTURE, **stock},
        "recorder": recorder,
        "commanded_path_check": commanded,
        "tracking_wasm": tracked,
        "actuator_order_matches_rig_json": order_ok,
        "scene_options": "none: rigid-multi composes without the rig's cone, excludes and cameras at this pin",
    }
    conf = {
        "motion": ("first two-arm motion's plan (training.studies.two_arm_motion.plan.plan_motion), hem fold in the air: "
                   "park -> above pick -> close -> carry knots over the apex -> above place -> open -> park"),
        "speed_rad_s": SPEED_RAD_S, "dwell_s": DWELL_S, "environment": ENVIRONMENT, "max_ticks": MAX_TICKS,
        "home": "rig.json park keyframe", "tolerance_rad": T1_TOLERANCE_RAD, "stock_fixture": STOCK_FIXTURE,
        "rig_json_sha256": rmod.file_sha256(rmod.RIG_JSON), "plan": P.config(),
        "tools": C.tool_versions(rs),
        "commands": {k: v.record(C.raw_rel(run, "logs", v.log.name), subs) for k, v in ran.items()},
    }
    verdict = identity["verdict"]
    print(f"native replay of the rig motion: {identity['max_abs_dqpos_rad']:.3e} rad at tick {identity['max_tick']} of "
          f"{identity['ticks']} -> {verdict}; stock fixture {stock['max_abs_dqpos_rad']:.3e}")
    if args.no_record:
        print(json.dumps(metrics, indent=1))
        return 0
    line = C.registry_line(
        run=run, now=now, gate="A-native-replay" if gate_ok else None, rec=rec, conf=conf, wall_s=wall, metrics=metrics,
        logs=[C.raw_rel(run, n) for n in ("recording.json", "profiles/", "package/", "commanded_path.npz", "plan.log")]
        + [C.raw_rel(run, "logs", v.log.name) for v in ran.values()],
        media=[],
        notes=(f"Gate A bullet 2 (native replay): the rig arms' scripted hem-fold-in-the-air motion, WASM recording vs "
               f"native replay, {verdict} at {identity['max_abs_dqpos_rad']:.3e} rad (T1 tolerance 1e-6); robot-sim's "
               f"recorder composes without the rig's scene options."),
    )
    C.append_registry(line)
    print(f"registry line {run}; raw output in {raw}")
    return 0 if verdict == "PASS" else 4


if __name__ == "__main__":
    raise SystemExit(main())
