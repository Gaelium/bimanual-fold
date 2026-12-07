"""Spec 9 E4's real loop (decision 046): observe -> policy -> executor plan -> the sim twin follows the planned joint
trajectories while robot-sim's mirror streams them to both arms -> the readback barrier after each primitive ->
(the plan's release and park) -> re-observe, until the policy says done or spec 1's 12-step limit.

Inputs are only what the real robot has (spec 3): the camera service's observation (its grid and image, over its wire
protocol) and the arms' joint readback and servo readings (robot-sim's fleet, `feedback`). The executor plans from
the readback (decision 045's `Executor.plan(action, start)`), not from the twin. The twin and the fleet are the
command path; nothing of the simulator reaches the policy or the planner.

Stops (each ends the trial with its verdict; no primitive starts after one):

- `fault`: the fleet latched a fault (robot-sim's group stop already torqued off every arm it could reach, decision
  039). The loop hears it as the fleet's pushed `fault` event, aborts the twin's program at once (so the stream in
  progress ends) and starts nothing more. The fault is also checked before every phase.
- `barrier_failed`: the readback barrier timed out or a read failed without a latched fault: the loop calls
  `realArmsLoop.estopAll` (both arms off), then stops.
- `camera_lost`: the camera service stopped answering (`CameraLost`): the loop calls `realArmsLoop.stopAll` (each
  arm's mirror stopped and its torque off), then stops.
- `infeasible`: the executor could not plan the step and the policy had no other (decision 045's hook):
  `stopAll`, then stop.
- `done` (the policy's) and `step_limit` (12 steps taken): the last observation is the trial's final photo, then
  `stopAll`.

`point(name, step)` hooks (the readiness gate's fault injector) run on their own threads at: `observe` (before each
observe request, arms parked), `barrier` (when robot-sim's barrier starts polling) and every twin marker
(`marker:s<k>:<segment>`, when the twin starts that segment of step k's primitive).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import numpy as np

from real.loop import twin as T
from real.loop.camera import CameraLost
from real.loop.policy import LoopObservation, check_policy
from real.loop.trial_log import TrialLog
from training.cloth.scripted_fold import FoldScript
from training.executor import motion as MO
from training.executor.episode import replan_infeasible
from training.expert.primitive import ARMS, MAX_STEPS

JOINTS7 = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw_joint", "wrist_roll", "gripper")
GRIPPER_SERVO_ID = 7


@dataclass(frozen=True)
class LoopConfig:
    # the barrier (realArmsLoop.waitForReadback): 0.05 rad on the six joints, 2 mm on the jaw slide
    tolerance: tuple[float, ...] = (0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.002)
    barrier_timeout_ms: int = 3000
    poll_ms: int = 100  # decision 046: why 100 ms
    settle_s: float = FoldScript().settle_time  # the cloth's settle after a step, as the simulated episode holds it
    max_steps: int = MAX_STEPS
    observe_include: tuple[str, ...] = ("grid", "left")
    request_timeout_s: float = 30.0


@dataclass
class Verdict:
    reason: str  # done, step_limit, fault, barrier_failed, camera_lost, infeasible, start_failed, error
    steps: int
    detail: dict = field(default_factory=dict)


def program_for(plan: MO.StepPlan, step: int) -> list:
    """The twin's program for a planned step: its segments in order, with the executor's arrive wait before the jaw
    closes or opens (as FullArmEpisode.execute), and a marker at each segment's start and after each jaw move."""
    acting = list(plan.arms)
    items: list = [T.Marker(f"s{step}:start")]
    for seg in plan.segments:
        kind = seg.name.split(":")[0]
        if kind in ("close", "release"):
            items.append(T.Arrive(acting))
        items.append(T.Marker(f"s{step}:{seg.name}"))
        items.append(seg)
        if kind in ("close", "release"):
            items.append(T.Marker(f"s{step}:after_{kind}"))
    items.append(T.Marker(f"s{step}:end"))
    return items


class RealLoop:
    def __init__(self, camera, fleet, twin, executor, policy, log: TrialLog, config: LoopConfig = LoopConfig(),
                 point: Callable[[str, int], None] | None = None):
        check_policy(policy)
        self.camera, self.fleet, self.twin, self.ex, self.policy = camera, fleet, twin, executor, policy
        self.log, self.cfg = log, config
        self._point = point
        self.fault: dict | None = None
        self.fault_t: float | None = None
        self.step = 0
        self.steps: list[dict] = []
        self.primitive_starts: list[float] = []
        self.last_left: np.ndarray | None = None
        self.last_observation: dict | None = None
        self._threads: list[threading.Thread] = []
        self._barrier_step = 0
        fleet.listeners.append(self._on_fleet_event)
        if hasattr(twin, "marker_listeners"):
            twin.marker_listeners.append(self._on_marker)

    # -- hooks and events -------------------------------------------------------------------------------------
    def point(self, name: str, step: int) -> None:
        if self._point is None:
            return
        th = threading.Thread(target=self._point, args=(name, step), name=f"point-{name}", daemon=True)
        th.start()
        self._threads.append(th)

    def _on_fleet_event(self, ev: dict) -> None:
        name = ev.get("event")
        t = ev.get("t_mono", time.monotonic())
        if name == "fault" and self.fault is None:
            self.fault, self.fault_t = ev, t
            self.twin.abort()
        if name == "barrier_started":
            self.point("barrier", self._barrier_step)
        self.log.event(t, f"fleet_{name}", **{k: v for k, v in ev.items() if k not in ("event", "t_mono")})

    def _on_marker(self, entry: dict) -> None:
        name = entry["name"]
        self.log.event(entry["t_mono"], "twin_marker", name=name, sim_t=entry["sim_t"])
        step = int(name[1:].split(":")[0]) if name.startswith("s") and ":" in name else self.step
        self.point(f"marker:{name}", step)
        if name.endswith(":after_close") or name.endswith(":after_release"):
            th = threading.Thread(target=self._feedback, args=(name,), daemon=True)
            th.start()
            self._threads.append(th)

    def _feedback(self, why: str) -> dict | None:
        t0 = time.monotonic()
        try:
            r = self.fleet.request("feedback", timeout_s=5.0)
        except Exception as e:  # noqa: BLE001 - a failed read is logged; the barrier and the fleet's faults decide
            self.log.write("feedback", {"t": t0, "why": why, "error": str(e)})
            return None
        rec = {"t": t0, "t_end": time.monotonic(), "why": why, "arms": r.get("arms", {})}
        for arm, a in (r.get("arms") or {}).items():
            g = next((x for x in a.get("readings") or [] if x.get("id") == GRIPPER_SERVO_ID), None)
            rec.setdefault("gripper", {})[arm] = g
        self.log.write("feedback", rec)
        return rec

    def _fault_from_state(self) -> None:
        """A failed barrier read (a killed bridge, a cut socket) latches the fleet's fault too, but its pushed event can
        come after the barrier's reply: ask the fleet (its reply follows every event already sent) before calling the
        failure the barrier's own."""
        try:
            st = self.fleet.request("state", timeout_s=5.0)
        except Exception:  # noqa: BLE001 - no answer: the barrier failure stands
            return
        f = st.get("fault")
        if f and self.fault is None:
            self.fault, self.fault_t = {"event": "fault", "via": "state", **f}, time.monotonic()
            self.log.event(self.fault_t, "fleet_fault_from_state", **f)

    # -- phases -------------------------------------------------------------------------------------------------
    def _check(self) -> Verdict | None:
        if self.fault is not None:
            return Verdict("fault", self.step, {"fault": self.fault, "t_fault": self.fault_t})
        return None

    def _observe(self) -> tuple[LoopObservation, dict]:
        t0 = time.monotonic()
        self.point("observe", self.step)
        self.log.event(t0, "observe_start", step=self.step)
        obs = self.camera.observe(self.cfg.observe_include)
        t1 = time.monotonic()
        fb = self._feedback(f"observe s{self.step}")
        joints = {}
        grip = {}
        for arm in ARMS:
            a = (fb or {}).get("arms", {}).get(arm) or {}
            if a.get("radians") is not None:
                joints[arm] = np.asarray(a["radians"], float)
            grip[arm] = (fb or {}).get("gripper", {}).get(arm)
        if "left" in obs.arrays:
            self.last_left = obs.arrays["left"]
        h = obs.header
        lo = LoopObservation(self.step, np.asarray(obs.arrays["grid"], np.float32), h["grid"], h["frame"], joints, grip)
        rec = {"t_observe": [t0, t1], "round_trip_s": obs.round_trip_s, "frame": h["frame"],
               "timings_s": h.get("timings_s"), "cloth_cells": int((lo.grid[0] >= 0.5).sum()),
               "joints": {k: v.tolist() for k, v in joints.items()}, "gripper": grip}
        self.last_observation = rec
        self.log.event(t1, "observe_end", step=self.step, frame=h["frame"].get("index"))
        return lo, rec

    def _start_q(self, lo: LoopObservation) -> dict[str, np.ndarray] | None:
        if set(lo.joints) != set(ARMS) or any(len(lo.joints[a]) != 7 for a in ARMS):
            return None
        return {a: np.asarray(lo.joints[a], float) for a in ARMS}

    def run(self) -> Verdict:
        try:
            return self._run()
        except CameraLost as e:
            return self._stop(Verdict("camera_lost", self.step, {"error": str(e), "t": time.monotonic()}), "stop")

    def _stop(self, v: Verdict, how: str | None) -> Verdict:
        """End the trial: `how` is "stop" (stopAll), "estop" (estopAll) or None (the fleet already halted)."""
        t = time.monotonic()
        if how is not None and self.fault is None:
            try:
                r = self.fleet.request(how, timeout_s=10.0, **({"reason": f"real loop: {v.reason}"} if how == "estop"
                                                                 else {}))
                v.detail[f"{how}_reply"] = {k: r.get(k) for k in ("report", "arms", "fault") if k in r}
            except Exception as e:  # noqa: BLE001
                v.detail[f"{how}_error"] = str(e)
        v.detail.setdefault("t_stop_requested", t)
        if self.fault is not None and v.reason != "fault":
            v.detail["fault_meanwhile"] = self.fault
        self.log.event(time.monotonic(), "trial_end", reason=v.reason, how=how, steps=v.steps)
        return v

    def _run(self) -> Verdict:
        cfg = self.cfg
        for self.step in range(cfg.max_steps + 1):
            if (v := self._check()) is not None:
                return self._stop(v, None)
            lo, orec = self._observe()
            if (v := self._check()) is not None:
                return self._stop(v, None)
            rec: dict = {"step": self.step, "observe": orec}
            if self.step >= cfg.max_steps:
                self.steps.append(rec)
                return self._stop(Verdict("step_limit", self.step), "stop")
            start = self._start_q(lo)
            if start is None:
                self.steps.append(rec)
                return self._stop(Verdict("error", self.step, {"error": "no joint readback for both arms"}), "estop")
            t0 = time.monotonic()
            action = self.policy.act(lo)
            rec["action"] = action.to_dict()
            if action.done:
                rec["t_policy"] = [t0, time.monotonic()]
                self.steps.append(rec)
                self.log.write("steps", rec)
                return self._stop(Verdict("done", self.step, {"label": action.label}), "stop")
            t1 = time.monotonic()
            plan = self.ex.plan(action, start)
            replans: list = []
            if not plan.ok:
                action, plan, reports, replans = replan_infeasible(self.policy, self.ex, action, plan, start,
                                                                   self.step + 1)
                rec["infeasible_reports"] = reports
                if plan is None:  # the policy answered done
                    rec["action"] = action.to_dict()
                    self.steps.append(rec)
                    self.log.write("steps", rec)
                    return self._stop(Verdict("done", self.step, {"label": action.label}), "stop")
            t2 = time.monotonic()
            rec.update(t_policy=[t0, t1], t_plan=[t1, t2], plan=plan.to_dict(), replans=replans)
            self.log.event(t2, "plan_end", step=self.step, ok=plan.ok)
            if not plan.ok:
                self.steps.append(rec)
                self.log.write("steps", rec)
                return self._stop(Verdict("infeasible", self.step, {"report": plan.infeasible}), "stop")
            if (v := self._check()) is not None:
                self.steps.append(rec)
                self.log.write("steps", rec)
                return self._stop(v, None)
            # execute: the twin follows the plan; robot-sim's mirror streams it to both arms
            t3 = time.monotonic()
            self.primitive_starts.append(t3)
            self.log.event(t3, "execute_start", step=self.step, acting=list(plan.arms))
            timeline = self.twin.run(program_for(plan, self.step))
            t4 = time.monotonic()
            st = self.twin.stats() if hasattr(self.twin, "stats") else {}
            sim_s = sum(e.get("sim_s", 0.0) for e in timeline)
            rec.update(t_execute=[t3, t4], twin_timeline=timeline, sim_s=sim_s,
                       rtf=st.get("rtf_last_program"), aborted=bool(timeline and timeline[-1].get("aborted")))
            self.log.event(t4, "execute_end", step=self.step, aborted=rec["aborted"])
            if (v := self._check()) is not None:
                self.steps.append(rec)
                self.log.write("steps", rec)
                return self._stop(v, None)
            # the readback barrier after the primitive
            self._barrier_step = self.step
            t5 = time.monotonic()
            self.log.event(t5, "barrier_start", step=self.step)
            try:
                res = self.fleet.request("barrier", timeout_s=cfg.barrier_timeout_ms / 1000.0 + 10.0,
                                         toleranceRad=list(cfg.tolerance), timeoutMs=cfg.barrier_timeout_ms,
                                         pollMs=cfg.poll_ms)["result"]
            except Exception as e:  # noqa: BLE001 - the runner itself failed: stop both arms
                res = {"ok": False, "failure": "runner", "error": str(e)}
            t6 = time.monotonic()
            rec.update(t_barrier=[t5, t6], barrier=res)
            self.log.event(t6, "barrier_end", step=self.step, ok=res.get("ok"), failure=res.get("failure"))
            self.steps.append(rec)
            self.log.write("steps", rec)
            if not res.get("ok") and self.fault is None:
                self._fault_from_state()
            if (v := self._check()) is not None:
                return self._stop(v, None)
            if not res.get("ok"):
                return self._stop(Verdict("barrier_failed", self.step, {"barrier": res}), "estop")
            wait = max(0.0, cfg.settle_s - (t6 - t4))
            if wait > 0:
                time.sleep(wait)
        raise AssertionError("unreachable: the loop ends at the step limit")

    def join_threads(self, timeout_s: float = 10.0) -> None:
        for th in self._threads:
            th.join(timeout_s)


def config_record(cfg: LoopConfig) -> dict:
    return asdict(cfg)
