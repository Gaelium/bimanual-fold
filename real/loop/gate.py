"""Spec 9 E4's Phase E readiness gate on mock arms (decision 046; protocol: docs/studies/e4-readiness.md, committed
before any gate run).

    python -m real.loop.gate run --stream <raw>/runs/<stream run>/recording-<seed> --part e2e    --slug e4-gate-e2e
    python -m real.loop.gate run --stream ...                                       --part faults --slug e4-gate-faults

Each case is one trial of the real loop (real/loop/loop.py) with fresh processes: two robot-sim mock bridges (one
per arm, `--watchdog-ms 450`), robot-sim's fleet in the Node runner (`realArmsLoop`, decision 046), the camera service
replaying the stream, the sim twin, decision 045's executor and the plumbing stand-in. Parts:

- `e2e` (criterion a): E2E_TRIALS full trials, first observation to done or the step limit.
- `faults` (criterion b): every fault kind the drill injects (`bridges.FAULT_KINDS`), on each arm, at each of three
  loop points (FAULT_POINTS), then the two lost-camera cases (CAMERA_CASES).

Everything is in the module docstring of real/loop/bridges.py (the faults and their timing) and in the study.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from real.loop import bridges as B
from real.loop import safety
from real.loop.loop import LoopConfig, RealLoop, config_record
from real.loop.policy import StandInPolicy
from real.loop.trial_log import CAMERA_MAX_BYTES, CAMERA_MAX_FRAMES, TrialLog, folder_bytes

REPO_ROOT = Path(__file__).resolve().parents[2]
E2E_TRIALS = 3
FAULT_POINTS = ("stream", "barrier", "observe")
# the stand-in's steps: step 0 moves the left arm, step 1 the right (real/loop/policy.py)
OWN_STEP = {"left": 0, "right": 1}
CAMERA_CASES = ("camera_during_stream", "camera_at_observe")
SETTLE_AFTER_STOP_S = 3.0  # after the loop ends: time for every stop to land in the mocks' logs (the bound is 0.7 s)
PAGE_KINDS = B.PAGE_FAULTS


@dataclass(frozen=True)
class Case:
    name: str
    part: str  # e2e, fault, camera
    kind: str | None = None
    arm: str | None = None
    point: str | None = None
    step: int | None = None

    def trigger(self) -> tuple[str, int] | None:
        """The loop point (RealLoop.point's name) and step at which the fault is injected."""
        if self.part == "e2e":
            return None
        if self.part == "camera":
            return ("marker:s0:carry", 0) if self.name == "camera_during_stream" else ("observe", 1)
        if self.point == "stream":
            return f"marker:s{self.step}:carry", self.step
        return ("barrier", self.step) if self.point == "barrier" else ("observe", self.step)


def fault_step(arm: str, point: str) -> int:
    """Stream: the arm's own primitive (its carry). Barrier: the first primitive's barrier (both arms are in it).
    Observe/plan: the observation before the second step (both arms parked)."""
    return {"stream": OWN_STEP[arm], "barrier": 0, "observe": 1}[point]


def cases(part: str) -> list[Case]:
    if part == "e2e":
        return [Case(f"e2e-{i + 1}", "e2e") for i in range(E2E_TRIALS)]
    out = [Case(f"{k}-{a}-{p}", "fault", k, a, p, fault_step(a, p))
           for a in B.ARMS for k in B.FAULT_KINDS for p in FAULT_POINTS]
    out += [Case(n, "camera") for n in CAMERA_CASES]
    return out


# ---------------------------------------------------------------------------
# Evaluation (pure: the recorded logs in, the verdicts out)
# ---------------------------------------------------------------------------

def evaluate_e2e(trial: dict) -> dict:
    """Criterion (a): first observation to done or the step limit, every primitive complete (not aborted) and through
    each of its barriers (the two arrive barriers and its own), logs complete (protocol 1.6, as amended in 1.8)."""
    v = trial["verdict"]
    steps = [s for s in trial["steps"] if "t_execute" in s]
    barriers_ok = all((s.get("barrier") or {}).get("ok")
                      and [b.get("gate") for b in s.get("arrive_barriers") or []] == ["before_close", "before_release"]
                      and all((b.get("result") or {}).get("ok") for b in s["arrive_barriers"]) for s in steps)
    logs = trial["logs"]
    complete = (logs["camera_frames"] == trial["observations"] and logs["camera_grids"] == trial["observations"]
                and logs["steps_lines"] >= len(steps) and logs["feedback_after_close"] >= len(steps)
                and logs["feedback_after_release"] >= len(steps) and logs["twin_rows"] > 0
                and logs["final_photo"] and logs["bridge_logs"] and logs["trial_json"]
                and not logs["dropped_lines"] and trial["observations"] == len(steps) + 1)
    checks = {"ended_done_or_step_limit": v["reason"] in ("done", "step_limit"),
              "at_least_one_primitive": len(steps) >= 1,
              "every_primitive_passed_the_barrier": barriers_ok,
              "no_aborted_primitive": not any(s.get("aborted") for s in steps),
              "no_fault": trial.get("fault") is None,
              "logs_complete": complete}
    return {"checks": checks, "pass": all(checks.values())}


def fault_timing(case: Case, trial: dict, events: dict[str, list[dict]]) -> dict:
    """The drill's stop timing for a fault case, checked against the case's injection time (review round 5)."""
    return B.stop_timing(case.kind, case.arm, events, t_injected=trial.get("t_injected"))


def evaluate_fault(case: Case, trial: dict, timing: dict) -> dict:
    """Criterion (b) for one injected fault (module docstring of real/loop/bridges.py for the timing). Review round 5
    added two checks of what was reported: the fleet latched the faulted arm, with the kind the drill expects."""
    v = trial["verdict"]
    f = trial.get("fault") or {}
    t_latch = trial.get("t_fault")
    starts = trial["primitive_starts"]
    after_latch = [t for t in starts if t_latch is not None and t > t_latch]
    t_inj = trial.get("t_injected")
    checks = {"injected": t_inj is not None,
              "both_arms_stopped_within_700_ms": bool(timing.get("stop_ok")),
              "no_primitive_after_the_fault": t_latch is not None and not after_latch,
              "fault_verdict": v["reason"] == "fault",
              # review round 5: reported before, now checked (the drill's table, bridges.LATCHED_KIND)
              "latched_on_the_faulted_arm": f.get("armId") == case.arm,
              "latched_kind_as_expected": f.get("kind") is not None and f.get("kind") == B.LATCHED_KIND.get(case.kind),
              "logs_complete": bool(trial["logs"]["trial_json"] and trial["logs"]["bridge_logs"])}
    return {"checks": checks, "pass": all(checks.values()),
            "latched": {"arm": f.get("armId"), "kind": f.get("kind"), "expected_kind": B.LATCHED_KIND.get(case.kind),
                        "on_faulted_arm": f.get("armId") == case.arm},
            "injected_to_latch_ms": (round((t_latch - t_inj) * 1000, 1) if t_latch is not None and t_inj is not None
                                     else None),
            "primitives_started_after_injection": len([t for t in starts if t_inj is not None and t > t_inj]),
            "primitives_started_after_latch": len(after_latch),
            "latched_during": trial.get("latched_during")}


def evaluate_camera(trial: dict, offs: dict) -> dict:
    """A lost camera service: the loop stops (no primitive after it noticed), both arms torqued off by stopAll."""
    v = trial["verdict"]
    t_lost = (v.get("detail") or {}).get("t")
    starts = trial["primitive_starts"]
    off_ms = {a: (round((offs[a] - t_lost) * 1000, 1) if offs.get(a) is not None and t_lost is not None else None)
              for a in B.ARMS}
    checks = {"injected": trial.get("t_injected") is not None,
              "camera_lost_verdict": v["reason"] == "camera_lost",
              "no_primitive_after_the_loss": t_lost is not None and not [t for t in starts if t > t_lost],
              "both_arms_torqued_off": all(offs.get(a) is not None for a in B.ARMS),
              "no_fault": trial.get("fault") is None,
              "logs_complete": bool(trial["logs"]["trial_json"] and trial["logs"]["bridge_logs"])}
    return {"checks": checks, "pass": all(checks.values()), "torque_off_after_detection_ms": off_ms,
            "injected_to_detection_ms": (round((t_lost - trial["t_injected"]) * 1000, 1)
                                         if t_lost is not None and trial.get("t_injected") is not None else None)}


def reevaluate(case_dir: Path) -> dict:
    """A recorded case's evaluation with the current checks (review round 5): its trial.json, and the mocks' event logs
    as they stood at the trial's snapshot (`t_snapshot`: events after it are the teardown's, not the stop measured)."""
    case_dir = Path(case_dir)
    trial = json.loads((case_dir / "trial.json").read_text())
    case = Case(**trial["case"])
    if case.part == "fault":
        t_snap = float(trial["t_snapshot"])
        events = {a: [e for e in B.read_events(case_dir / f"{a}-events.jsonl") if float(e["t"]) <= t_snap]
                  for a in B.ARMS}
        timing = fault_timing(case, trial, events)
        return {"case": case.name, "timing": timing, "evaluation": evaluate_fault(case, trial, timing)}
    if case.part == "camera":
        return {"case": case.name, "evaluation": evaluate_camera(trial, trial["torque_off"])}
    return {"case": case.name, "evaluation": evaluate_e2e(trial)}


def step_phases(s: dict) -> list[tuple[str, list[float]]]:
    """A step record's phases in order: observe (the camera and the joint readback), plan (the policy and the
    executor), the arrive barriers, execute (the twin and the mirror; it contains the arrive barriers), the primitive's
    own barrier and the settle."""
    out = []
    ob = (s.get("observe") or {}).get("t_observe")
    if ob:
        out.append(("observe", ob))
    if s.get("t_policy"):
        out.append(("plan", [s["t_policy"][0], (s.get("t_plan") or s["t_policy"])[1]]))
    for b in s.get("arrive_barriers") or []:
        if b.get("t"):
            out.append((f"barrier {b['gate'].replace('_', ' ')}", b["t"]))
    for key, name in (("t_execute", "execute"), ("t_barrier", "barrier"), ("t_settle", "settle")):
        if s.get(key):
            out.append((name, s[key]))
    return out


def phase_at(trial: dict, t: float | None) -> str | None:
    """Which loop phase a time falls in, from the steps' records (an arrive barrier before the execute that holds it)."""
    if t is None:
        return None
    for s in trial["steps"]:
        for name, span in step_phases(s):
            if span[0] <= t <= span[1]:
                return f"step {s['step']} {name}"
    return "between phases"


# ---------------------------------------------------------------------------
# One trial
# ---------------------------------------------------------------------------

class Injector:
    def __init__(self, case: Case, bridges: dict, fleet, camera, log: TrialLog):
        self.case, self.bridges, self.fleet, self.camera, self.log = case, bridges, fleet, camera, log
        self.t: float | None = None
        self.error: str | None = None
        self._lock = threading.Lock()

    def point(self, name: str, step: int) -> None:
        trig = self.case.trigger()
        if trig is None or (name, step) != trig:
            return
        with self._lock:
            if self.t is not None:
                return
            self.t = -1.0
        c = self.case
        try:
            if c.part == "camera":
                t = self.camera.kill()
            elif c.kind in PAGE_KINDS:
                t = time.monotonic()
                self.fleet.request("inject", timeout_s=5.0, arm=c.arm, kind=c.kind)
            else:
                t = self.bridges[c.arm].inject(c.kind)
            self.t = t
            self.log.event(t, "inject", case=c.name, kind=c.kind or "camera_kill", arm=c.arm, point=name, step=step)
        except Exception as e:  # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"
            self.t = None


def bridge_python(rs_dir: Path) -> str:
    """robot-sim's own Python for its bridge: $ROBOT_SIM_PYTHON, else the robot-sim checkout's training venv."""
    p = os.environ.get("ROBOT_SIM_PYTHON") or str(Path(rs_dir) / "training" / ".venv" / "bin" / "python")
    if not Path(p).exists():
        raise SystemExit(f"no Python for robot-sim's bridge at {p}: set ROBOT_SIM_PYTHON")
    return p


class Rig:
    """What every trial shares in one process: the executor and its kinematics (built once)."""

    def __init__(self):
        from training.cloth import scripted_fold as sf
        from training.cloth import sweep
        from training.executor import motion as MO
        from training.executor import run as xrun
        from training.executor.scene import park_q

        cfg, self.script = sweep.candidate(xrun.CLOTH)
        self.kin = MO.Kinematics()
        self.ex = MO.Executor(self.script, park_q(), sf.max_carry_distance(cfg, self.script), self.kin)


def _count_lines(p: Path, pred=lambda d: True) -> int:
    if not p.exists():
        return 0
    n = 0
    for line in p.read_text().splitlines():
        try:
            if pred(json.loads(line)):
                n += 1
        except json.JSONDecodeError:
            pass
    return n


def start_bridges(start, bridges: dict) -> dict:
    """Start one mock bridge per arm, one at a time, into `bridges`; if one fails, stop the ones already started and
    re-raise (none is left running on its own)."""
    try:
        for a in B.ARMS:
            bridges[a] = start(a)
    except BaseException:
        for b in list(bridges.values()):
            try:
                b.stop()
            except Exception:  # noqa: BLE001
                pass
        bridges.clear()
        raise
    return bridges


ARM_PORT = "mock"  # the one port config: checked here (safety.check_arm_ports) and sent to the runner in `setup`


def arm_setup(bridges: dict, port: str = ARM_PORT) -> list[dict]:
    """The runner's `setup` arms: each arm's mock profile (its bridge's URL), pairing code and port. The port checked is
    the port sent (the runner sets each store's port from it, and refuses anything but 'mock' itself)."""
    from real.loop.fleet import mock_profile

    arms = [{"id": a, "name": f"{a} arm", "profile": mock_profile(a, bridges[a].port), "pairingCode": bridges[a].code,
             "port": port} for a in B.ARMS]
    safety.check_arm_ports({x["id"]: x["port"] for x in arms})
    return arms


def run_trial(case: Case, stream: Path, out: Path, rs_dir: Path, rig: Rig, seed: int,
              config: LoopConfig = LoopConfig()) -> dict:
    from real.loop import start_pose as SP
    from real.loop.camera import CameraService
    from real.loop.fleet import FleetLink
    from real.loop.twin import Twin

    out.mkdir(parents=True, exist_ok=False)
    log = TrialLog(out)
    safety.check_arm_ports({a: ARM_PORT for a in B.ARMS})  # refuse before anything starts; arm_setup checks again
    t_start = time.monotonic()
    trial: dict = {"case": asdict(case), "seed": seed, "stream": stream.name, "loop_config": config_record(config),
                   "policy": StandInPolicy().config(), "t_start": t_start}
    bridges: dict = {}
    cam = fleet = twin = None
    loop = None
    inj = None
    try:
        py = bridge_python(rs_dir)
        start_bridges(lambda a: B.start_bridge(a, rs_dir, py, out), bridges)
        cam = CameraService(stream, out / "camera", out / "camera-console.log", python=sys.executable,
                            client_timeout_s=config.request_timeout_s)
        cam_extra = cam.info()
        trial["camera_info"] = cam_extra.get("camera")
        # the trial runner's start: the Tier-1 draw, its outline on the first image; the replay goes back to frame 0
        st = SP.draw_start(seed)
        trial["start_pose"] = SP.start_record(st)
        o = cam.observe(("left", "mask"))
        cinfo = cam_extra["camera"]
        poly = SP.project_table_points(st.outline_zone(), np.asarray(cinfo["K_rect"]), cinfo["pose"])
        log.image("start_overlay.png", SP.draw_outline(o.arrays["left"], poly))
        trial["start_outline_iou"] = SP.outline_iou(poly, o.arrays["mask"])
        cam.request("replay_seek", index=0)
        fleet = FleetLink(rs_dir, out / "fleet.log")
        twin = Twin(fleet.send_pose)
        twin.start()
        fleet.request("setup", arms=arm_setup(bridges))
        fleet.request("connect", timeout_s=30.0)
        t_m = time.monotonic()
        fleet.request("mirror", timeout_s=60.0)
        r0 = fleet.request("barrier", toleranceRad=list(config.tolerance), timeoutMs=10_000, pollMs=config.poll_ms,
                           timeout_s=30.0)["result"]
        trial["start_barrier"] = {**r0, "mirror_s": time.monotonic() - t_m}
        if not r0.get("ok"):
            raise RuntimeError(f"the arms did not reach park: {r0}")
        cam.request("record_start", trial=case.name)
        inj = Injector(case, bridges, fleet, cam, log)
        loop = RealLoop(cam, fleet, twin, rig.ex, StandInPolicy(), log, config, point=inj.point)
        verdict = loop.run()
        trial["verdict"] = asdict(verdict)
    except Exception as e:  # noqa: BLE001 - a crashed trial is a result (an error verdict)
        trial["verdict"] = {"reason": "error", "steps": loop.step if loop else 0,
                            "detail": {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-3000:]}}
        # the arms may be mirroring with torque on (a failure after `mirror`): both off before anything else
        if twin is not None:
            twin.abort()
        if fleet is not None and not fleet.closed:
            try:
                trial["verdict"]["detail"]["estop_reply"] = fleet.request("estop", timeout_s=10.0,
                                                                          reason="real loop: trial error").get("report")
            except Exception as e2:  # noqa: BLE001
                trial["verdict"]["detail"]["estop_error"] = str(e2)
    t_end = time.monotonic()
    time.sleep(SETTLE_AFTER_STOP_S)
    # the mocks' logs as they stand now, before the teardown: a frozen bridge resumed (SIGCONT) or a hung bus released
    # at teardown may torque its arm off afterwards, which is not the stop being measured
    t_snap = time.monotonic()
    events = {a: [e for e in B.read_events(out / f"{a}-events.jsonl") if float(e["t"]) <= t_snap] for a in B.ARMS}
    trial["t_snapshot"] = t_snap
    if loop is not None:
        loop.join_threads(5.0)
    trial["t_end"] = t_end
    trial["t_injected"] = inj.t if inj is not None and inj.t and inj.t > 0 else None
    trial["inject_error"] = inj.error if inj is not None else None
    trial["fault"] = loop.fault if loop is not None else None
    trial["t_fault"] = loop.fault_t if loop is not None else None
    trial["primitive_starts"] = loop.primitive_starts if loop is not None else []
    trial["steps"] = loop.steps if loop is not None else []
    trial["observations"] = sum(1 for s in trial["steps"] if "observe" in s)
    trial["latched_during"] = phase_at(trial, trial["t_fault"])
    trial["fleet_events"] = fleet.events if fleet is not None else []
    if twin is not None:
        trial["twin_stats"] = twin.stats()
        log.arrays("twin_joints.npz", **twin.log_arrays())
    if loop is not None and loop.last_left is not None:
        log.image("final_photo.png", loop.last_left)
    # the camera's trial log
    cam_rec = None
    if cam is not None and cam.proc.poll() is None:
        try:
            cam_rec = cam.request("record_stop").get("recording")
        except Exception as e:  # noqa: BLE001
            cam_rec = {"error": str(e)}
    trial["camera_recording"] = cam_rec
    # teardown: the twin, the fleet runner, the bridges, the camera
    if twin is not None:
        twin.stop()
    if fleet is not None:
        trial["fleet_exit"] = fleet.close()
    for b in bridges.values():
        b.stop()
    if cam is not None:
        cam.close()
    trial["torque_off"] = {a: B.torque_off(events[a]) for a in B.ARMS}
    trial["temperatures_max"] = max_temperatures(out / "feedback.jsonl")
    cam_dir = out / "camera" / case.name
    frames = _count_lines(cam_dir / "frames.jsonl")
    grids = _count_lines(cam_dir / "frames.jsonl", lambda d: bool(d.get("grid")))
    trial["logs"] = {"camera_frames": frames, "camera_grids": grids, "steps_lines": _count_lines(out / "steps.jsonl"),
                     "feedback_after_close": _count_lines(out / "feedback.jsonl",
                                                          lambda d: str(d.get("why", "")).endswith("after_close")),
                     "feedback_after_release": _count_lines(out / "feedback.jsonl",
                                                            lambda d: str(d.get("why", "")).endswith("after_release")),
                     "twin_rows": int(len(twin.log_arrays()["t_mono"])) if twin is not None else 0,
                     "final_photo": (out / "final_photo.png").exists(),
                     "bridge_logs": all((out / f"{a}-events.jsonl").exists() for a in B.ARMS),
                     "dropped_lines": dict(log.dropped), "trial_json": True}
    if case.part == "fault":
        trial["timing"] = fault_timing(case, trial, events)
        trial["evaluation"] = evaluate_fault(case, trial, trial["timing"])
    elif case.part == "camera":
        trial["evaluation"] = evaluate_camera(trial, trial["torque_off"])
    else:
        trial["evaluation"] = evaluate_e2e(trial)
    log.finish(trial)
    trial.update(log_bytes=log.bytes, log_max_bytes=log.max_bytes, log_dropped_lines=dict(log.dropped))
    trial["bytes"] = folder_bytes(out)
    (out / "trial.json").write_text(json.dumps(trial, indent=1, default=_jsonable) + "\n")
    return trial


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return str(o)


def max_temperatures(feedback: Path) -> dict:
    """The hottest reading of each arm's servos over the trial's feedback (the mock heats with travel, decision 046)."""
    out: dict = {}
    if not feedback.exists():
        return out
    for line in feedback.read_text().splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        for arm, a in (d.get("arms") or {}).items():
            for r in a.get("readings") or []:
                k = f"{arm}:{r.get('id')}"
                out[k] = max(out.get(k, 0), r.get("temperature") or 0)
    return out


# ---------------------------------------------------------------------------
# A gate run
# ---------------------------------------------------------------------------

PMSET_EVENT = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) [+-]\d{4} ([^\t]*?)\s*\t")
SLEEP_EVENTS = ("Sleep", "Wake", "DarkWake")


def sleeps_between(t0: dt.datetime, t1: dt.datetime) -> list[str]:
    """`pmset -g log` Sleep, Wake and DarkWake events between two local times (a timed run spanning one is invalid),
    read from the log's event-type column (so an assertion named "Video Wake Lock" or a "Wake Requests" line is not
    one)."""
    try:
        out = subprocess.run(["pmset", "-g", "log"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return ["pmset unavailable"]
    hits = []
    for line in out.splitlines():
        m = PMSET_EVENT.match(line)
        if m is None or m.group(2) not in SLEEP_EVENTS:
            continue
        ts = dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
        if t0 <= ts <= t1:
            hits.append(line.strip()[:160])
    return hits


def summarize(trials: list[dict], part: str) -> dict:
    rows = []
    for t in trials:
        ev = t["evaluation"]
        row = {"case": t["case"]["name"], "pass": ev["pass"], "verdict": t["verdict"]["reason"],
               "failed_checks": [k for k, v in ev["checks"].items() if not v]}
        if t["case"]["part"] == "fault":
            tm = t["timing"]
            row.update(spread_ms=tm["spread_ms"], reference=tm["reference"], faulted_kept_torque=tm["faulted_kept_torque"],
                       latched=ev["latched"], injected_to_latch_ms=ev["injected_to_latch_ms"],
                       latched_during=ev["latched_during"],
                       primitives_after_injection=ev["primitives_started_after_injection"])
        elif t["case"]["part"] == "camera":
            row.update(torque_off_after_detection_ms=ev["torque_off_after_detection_ms"],
                       injected_to_detection_ms=ev["injected_to_detection_ms"])
        else:
            row.update(steps=t["verdict"]["steps"], per_step=step_latencies(t))
        row["temperatures_max_c"] = max(t["temperatures_max"].values()) if t.get("temperatures_max") else None
        if t["verdict"]["reason"] == "error":
            row["error"] = (t["verdict"].get("detail") or {}).get("error")
        rows.append(row)
    out = {"part": part, "cases": len(rows), "passed": sum(r["pass"] for r in rows),
           "failed": [r["case"] for r in rows if not r["pass"]], "rows": rows}
    spreads = [r["spread_ms"] for r in rows if r.get("spread_ms") is not None]
    if spreads:
        out["spread_ms_max"] = max(spreads)
        out["spread_ms_median"] = float(np.median(spreads))
    return out


def step_latencies(trial: dict) -> list[dict]:
    out = []
    for s in trial["steps"]:
        ob = s.get("observe") or {}
        row = {"step": s["step"], "observe_s": _span(ob.get("t_observe")), "observe_round_trip_s": ob.get("round_trip_s"),
               "service_process_s": (ob.get("timings_s") or {}).get("process")}
        if "t_plan" in s:
            arrive = {b["gate"]: b for b in s.get("arrive_barriers") or []}
            row.update(policy_s=_span(s.get("t_policy")), plan_s=_span(s.get("t_plan")),
                       execute_s=_span(s.get("t_execute")), sim_s=round(s.get("sim_s", 0.0), 3), rtf=s.get("rtf"),
                       twin_wall_s=s.get("twin_wall_s"),
                       barrier_s=_span(s.get("t_barrier")), barrier_polls=(s.get("barrier") or {}).get("polls"),
                       barrier_ms=(s.get("barrier") or {}).get("elapsedMs"),
                       **{f"{g}_ms": (arrive.get(g) or {}).get("result", {}).get("elapsedMs") for g in
                          ("before_close", "before_release")},
                       **{f"{g}_polls": (arrive.get(g) or {}).get("result", {}).get("polls") for g in
                          ("before_close", "before_release")})
        out.append(row)
    return out


def _span(v) -> float | None:
    return round(v[1] - v[0], 4) if v else None


def cmd_run(a) -> int:
    from tools.robot_sim import run_record_fields
    from training.cloth import sweep
    from training.expert import run as xr

    rs_dir = Path(os.environ.get("ROBOT_SIM_DIR") or "")
    if not (rs_dir / "node_modules" / ".bin" / "vitest").exists():
        raise SystemExit("set ROBOT_SIM_DIR to a robot-sim checkout at the lock pin with node_modules (pnpm install)")
    rec0 = run_record_fields(REPO_ROOT)
    if not rec0.get("robot_sim_matches_lock"):
        raise SystemExit(f"robot-sim checkout {rec0.get('robot_sim_commit')} is not the lock's commit")
    stream = Path(a.stream).resolve()
    seed = int(json.loads((stream / "recording.json").read_text())["source"]["seed"])
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + f"-E-{a.slug}"
    from training.cloth import fold_rate as fr

    raw = fr._raw_root()
    smoke = a.only is not None
    if smoke:  # a smoke of chosen cases: under --out, no registry line
        if not a.out:
            raise SystemExit("--only needs --out (a smoke is not a gate run)")
        root = Path(a.out) / run_id
    else:
        root = (raw / "runs" / run_id) if raw is not None else REPO_ROOT / "runs" / run_id
    root.mkdir(parents=True)
    power = {"start": sweep.power_state()}
    t0 = time.perf_counter()
    rig = Rig()
    todo = cases(a.part)
    if a.only:
        todo = [c for c in todo if c.name in set(a.only.split(","))]
    trials = []
    for c in todo:
        t = run_trial(c, stream, root / c.name, rs_dir, rig, seed)
        trials.append(t)
        ev = t["evaluation"]
        print(json.dumps({"case": c.name, "pass": ev["pass"], "verdict": t["verdict"]["reason"],
                          "failed": [k for k, v in ev["checks"].items() if not v],
                          **({"spread_ms": t["timing"]["spread_ms"]} if "timing" in t else {})}), flush=True)
    wall = time.perf_counter() - t0
    power["end"] = sweep.power_state()
    t_end = dt.datetime.now()
    summary = summarize(trials, a.part)
    summary["sleeps_during_run"] = sleeps_between(now, t_end)
    summary.update(run_id=run_id, wall_s=wall, power=power, stream=str(stream.name), seed=seed)
    (root / "summary.json").write_text(json.dumps(summary, indent=1, default=_jsonable) + "\n")
    cfg = {"stage": f"e4-gate-{a.part}", "cases": [c.name for c in todo], "loop": config_record(LoopConfig()),
           "policy": StandInPolicy().config(), "stream_run": stream.parent.name, "stream": stream.name,
           "bridge": {"watchdog_ms": B.WATCHDOG_MS, "driver": "mock", "torque_limit": "bridge default (0.6)",
                      "slew": "profile default"},
           "trial_log": {"camera_max_frames": CAMERA_MAX_FRAMES, "camera_max_bytes": CAMERA_MAX_BYTES},
           "protocol": "docs/studies/e4-readiness.md"}
    decides = "E-readiness" if not rec0.get("dirty") else None  # a dirty run decides no gate (experiments/README.md)
    line = {"run_id": run_id, "date": now.isoformat(timespec="seconds"), "kind": "eval", "phase": "E",
            "gate": decides, **rec0, "config_hash": xr.config_hash(cfg), "config": cfg,
            "seeds": xr.registry_seeds([seed]), "wall_time_s": round(wall, 1), "power": power,
            "metrics": {k: summary[k] for k in summary if k not in ("rows",)} | {"rows": summary["rows"]},
            "logs": [f"../bimanual-fold-raw/runs/{run_id}/summary.json"], "media": [],
            **({"supersedes": a.supersedes} if a.supersedes else {}),
            "notes": f"Decision 046: the Phase E readiness gate on mock arms, part {a.part} (protocol "
                     "docs/studies/e4-readiness.md, committed before the run). robot-sim code runs (its bridge's mock "
                     "driver and its fleet in Node), at the lock's commit."}
    if not smoke:
        fr._append_registry(line)
    print(json.dumps({"run_id": run_id, "passed": summary["passed"], "cases": summary["cases"],
                      "failed": summary["failed"], "sleeps": summary["sleeps_during_run"]}), flush=True)
    return 0


def cmd_reevaluate(run_dir: Path) -> int:
    """Print each recorded case's verdict as recorded and with the current checks (`reevaluate`); exit 1 if any
    differs. Nothing is run and nothing is written."""
    rows = []
    for d in sorted(p for p in run_dir.iterdir() if (p / "trial.json").exists()):
        recorded = json.loads((d / "trial.json").read_text())["evaluation"]["pass"]
        ev = reevaluate(d)["evaluation"]
        rows.append({"case": d.name, "recorded_pass": recorded, "pass": ev["pass"],
                     "failed_checks": [k for k, v in ev["checks"].items() if not v]})
    same = sum(r["recorded_pass"] == r["pass"] for r in rows)
    print(json.dumps({"run": run_dir.name, "cases": len(rows), "same_verdict": same,
                      "pass": sum(r["pass"] for r in rows), "differs": [r for r in rows if r["recorded_pass"] != r["pass"]]},
                     indent=1))
    return 0 if same == len(rows) else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m real.loop.gate")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--stream", required=True, help="the stream's recording directory")
    r.add_argument("--part", choices=("e2e", "faults"), required=True)
    r.add_argument("--slug", required=True)
    r.add_argument("--only", default=None, help="comma-separated case names (a smoke; not a gate run)")
    r.add_argument("--out", default=None, help="a smoke's output folder")
    r.add_argument("--supersedes", default=None, help="run_id of the run this one corrects (experiments/README.md)")
    e = sub.add_parser("reevaluate", help="a recorded run's cases with the current checks (reads its logs only)")
    e.add_argument("run_dir", help="a gate run's raw folder (one sub-folder per case)")
    a = p.parse_args(argv)
    if a.cmd == "reevaluate":
        return cmd_reevaluate(Path(a.run_dir))
    return cmd_run(a)


if __name__ == "__main__":
    raise SystemExit(main())
