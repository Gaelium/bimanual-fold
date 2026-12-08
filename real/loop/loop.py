"""Spec 9 E4's real loop (decision 046): observe -> policy -> executor plan -> the sim twin follows the planned joint
trajectories while robot-sim's mirror streams them to both arms -> re-observe, until the policy says done or spec 1's
12-step limit. The readback barrier (`realArmsLoop.waitForReadback`) runs three times per primitive (decision 046,
option 11): at the executor's two arrive points, before the jaw closes and before it opens (decision 045's executor
ties spec 9's readback wait there: the twin's program is split at each arrive wait, and the program that moves the jaw
starts only after the real arms' readback is within tolerance), and after the primitive's release and park.

Inputs are only what the real robot has (spec 3): the camera service's observation (its grid and image, over its wire
protocol) and the arms' joint readback and servo readings (robot-sim's fleet, `feedback`). The executor plans from
the readback (decision 045's `Executor.plan(action, start)`, reached through `episode.plan_step` as decision 045's
episode loop reaches it), not from the twin, and only from a fresh read of both arms with no store error
(`readback_problem`). The twin and the fleet are the command path; nothing of the simulator reaches the policy or the
planner.

Stops (each ends the trial with its verdict; no primitive starts after one):

- `fault`: the fleet latched a fault (robot-sim's group stop already torqued off every arm it could reach, decision
  039). The loop hears it as the fleet's pushed `fault` event, aborts the twin's program at once (so the stream in
  progress ends) and starts nothing more. The fault is also checked before every phase.
- `barrier_failed`: a readback barrier (any of the three) timed out or a read failed without a latched fault: the
  loop calls `realArmsLoop.estopAll` (both arms off), then stops. Before an arrive barrier's failure the jaw has not
  moved.
- `camera_lost`: the camera service stopped answering (`CameraLost`): the loop calls `realArmsLoop.stopAll` (each
  arm's mirror stopped and its torque off), then stops.
- `infeasible`: the executor could not plan the step and the policy had no other (decision 045's hook):
  `stopAll`, then stop. Every step is planned through decision 045's `episode.plan_step`, the first attempt as well as
  each answer of the hook (review round 5), so a valid spec 8 step the executor does not model (a scoop) is an
  infeasible step with the reason `unsupported`, handed to the policy's `step_infeasible` like any other.
- `error`: anything else that goes wrong in the loop (an exception from the policy, the executor, the twin or a
  refused camera request), a primitive the twin aborted with no fault (its deadline: a
  starved or dead twin thread; an empty timeline counts as aborted), an observe whose joint readback is not usable
  for both arms (`readback_problem`: not fresh, a store error, no answer, or (review round 3) a joint missing or not
  finite, as a skipped servo read leaves it; review round 2: the plan's start must be where the arms are, so a stale
  read is never planned from, and the fleet is first asked for a latched fault, as after a failed barrier), or a plan
  with a segment whose waypoints or duration are not finite or malformed (`plan_problem`, review round 3: refused
  before the twin runs any of the step): the twin is aborted and the loop calls `estopAll`, then stops.
- `done` (the policy's) and `step_limit` (12 steps taken): the last observation is the trial's final photo, then
  `stopAll`.

`point(name, step)` hooks (the readiness gate's fault injector) run on their own threads at: `observe` (before each
observe request, arms parked), `barrier` (when robot-sim's barrier starts polling after the primitive),
`barrier:before_close` and `barrier:before_release` (the arrive barriers), and every twin marker
(`marker:s<k>:<segment>`, when the twin starts that segment of step k's primitive).
"""

from __future__ import annotations

import math
import numbers
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import numpy as np

from real.loop import twin as T
from real.loop.camera import CameraLost
from real.loop.policy import LoopObservation, check_policy
from real.loop.trial_log import TrialLog
from training.cloth.scripted_fold import FoldScript
from training.executor import motion as MO
from training.executor.episode import plan_step, replan_infeasible, report_infeasible
from training.expert.primitive import ARMS, MAX_STEPS

JOINTS7 = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw_joint", "wrist_roll", "gripper")
GRIPPER_SERVO_ID = 7
SIX_JOINTS_RAD = (0.05,) * 6
JAW_UNCHECKED_M = 0.06  # beyond the jaw slide's whole 52 mm travel (decision 031): the barrier does not check the jaw
GATES = {"close": "before_close", "release": "before_release"}


@dataclass(frozen=True)
class LoopConfig:
    # the barrier after each primitive (realArmsLoop.waitForReadback; arms parked, jaws open): 0.05 rad on the six
    # joints, 2 mm on the jaw slide
    tolerance: tuple[float, ...] = SIX_JOINTS_RAD + (0.002,)
    # the barriers at the executor's arrive points (decision 046, option 11). Before the close: the six joints and the
    # open jaw (2 mm; no cloth in it yet). Before the release: the six joints only. The jaw then holds cloth, and the
    # twin's jaw (no cloth) is at its closed command, which on the real gripper the cloth stops short of and on the
    # mock is clamped at the encoder's end (decision 046, option 7), so a position check cannot judge it; its servo
    # reading is logged after the close instead.
    tolerance_before_close: tuple[float, ...] = SIX_JOINTS_RAD + (0.002,)
    tolerance_before_release: tuple[float, ...] = SIX_JOINTS_RAD + (JAW_UNCHECKED_M,)
    barrier_timeout_ms: int = 3000
    poll_ms: int = 100  # decision 046: why 100 ms
    settle_s: float = FoldScript().settle_time  # the cloth's settle after a step, as the simulated episode holds it
    max_steps: int = MAX_STEPS
    observe_include: tuple[str, ...] = ("grid", "left")
    # the camera client's per-request timeout (observe, info, replay_seek, record_*; real.camera.client), passed to it
    # by gate.run_trial: a camera service silent this long is lost (CameraLost). The fleet's requests carry their own.
    # PR #36's review: until 7 Dec 2026 this field was 30.0 and used nowhere, while the client ran at CameraService's
    # 10 s default; the recorded gate runs' config says 30.0, and their camera client used 10 s, the value kept here.
    request_timeout_s: float = 10.0


@dataclass
class Verdict:
    reason: str  # done, step_limit, fault, barrier_failed, camera_lost, infeasible, error
    steps: int
    detail: dict = field(default_factory=dict)


def _finite_number(v) -> bool:
    """A real, finite number (JSON null, NaN, infinities, strings and booleans are not)."""
    return isinstance(v, numbers.Real) and not isinstance(v, bool) and math.isfinite(float(v))


def readback_problem(fb: dict | None, arm: str) -> str | None:
    """Why an arm's joint readback from a `feedback` answer cannot be planned from, or None. robot-sim's `refreshState`
    catches a failed read: it sets the store's `error` and leaves `liveRadians` as they were (the last good read,
    usually the arms after the previous release), and the runner answers `fresh: false` with that `error`. A read is
    usable only if it is fresh and the store holds no error (it clears `error` when mirroring starts, so any error is
    one that came during the trial: a failed read, a group stop, a failed target write), and every one of its seven
    joints is a finite number. Review round 3: robot-sim's Feetech driver skips a servo whose read fails
    (`read_positions`: `if comm != COMM_SUCCESS ...: continue`), `servoReadingsToRadiansArray` fills that joint with
    NaN, and `refreshState` succeeds, so such a read comes back fresh with no error and the joint as JSON `null`."""
    if fb is None:
        return "the feedback request failed"
    a = (fb.get("arms") or {}).get(arm)
    if not a:
        return "no readback"
    if a.get("fresh") is not True:
        return f"not fresh ({a.get('error') or 'no error given'})"
    if a.get("error"):
        return f"store error: {a['error']}"
    rad = a.get("radians")
    if not isinstance(rad, (list, tuple)) or len(rad) != len(JOINTS7):
        return "no radians"
    bad = [j for j, v in zip(JOINTS7, rad) if not _finite_number(v)]
    if bad:
        return f"fresh but {', '.join(bad)} missing or not finite (a skipped servo read)"
    return None


def plan_problem(plan: MO.StepPlan) -> str | None:
    """Why a plan's segments must not reach the twin, or None (review round 3, defense in depth): a segment whose
    waypoints or duration are not finite, or malformed (the twin's own rule, `twin.item_problem`). A NaN that reaches
    the twin's ctrl zeroes all 14 controls (MuJoCo's bad-control handling), and the mirror would stream that unplanned
    motion to both arms; decision 045's executor plans ok=True from a start with a NaN jaw."""
    for s in plan.segments:
        if (p := T.item_problem(s)) is not None:
            return p
    return None


class AnsweredHook:
    """Decision 045's `step_infeasible` hook as the loop hands it to `replan_infeasible`: the policy's own hook (a
    policy without one stops the step, as before), with each step it answers with kept, so that the step record can
    hold every refused action whole. Review round 4: the record used to keep the refused action as the step's action
    and the answer that ran only as a label in `replans`."""

    def __init__(self, policy):
        self.policy = policy
        self.answers: list = []

    def step_infeasible(self, action, report):
        nxt = report_infeasible(self.policy, action, report)
        if nxt is not None and not nxt.done:
            self.answers.append(nxt)
        return nxt


def programs_for(plan: MO.StepPlan, step: int) -> list[tuple[list, str | None]]:
    """The twin's programs for a planned step: its segments in order, with a marker at each segment's start and after
    each jaw move, split at the executor's arrive waits (as FullArmEpisode.execute waits before the jaw closes or
    opens). Each program but the last ends with the arrive wait, and its gate ('before_close', 'before_release') names
    the readback barrier the loop runs there before the next program moves the jaw; the last ends at s<k>:end (gate
    None: the primitive's own barrier follows)."""
    acting = list(plan.arms)
    out: list[tuple[list, str | None]] = []
    items: list = [T.Marker(f"s{step}:start")]
    for seg in plan.segments:
        kind = seg.name.split(":")[0]
        if kind in GATES:
            items.append(T.Arrive(acting))
            out.append((items, GATES[kind]))
            items = []
        items.append(T.Marker(f"s{step}:{seg.name}"))
        items.append(seg)
        if kind in GATES:
            items.append(T.Marker(f"s{step}:after_{kind}"))
    items.append(T.Marker(f"s{step}:end"))
    out.append((items, None))
    return out


def program_for(plan: MO.StepPlan, step: int) -> list:
    """The step's programs as one list (what the twin runs, barriers aside)."""
    return [i for items, _ in programs_for(plan, step) for i in items]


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
        self._barrier_point = "barrier"
        self._current: dict | None = None  # the step record being built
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
            self.point(self._barrier_point, self._barrier_step)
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
        """The camera service's observation, then the arms' joint readback and gripper readings: the observe phase
        spans both (`t_observe`; `t_camera` the camera's part)."""
        t0 = time.monotonic()
        self.point("observe", self.step)
        self.log.event(t0, "observe_start", step=self.step)
        obs = self.camera.observe(self.cfg.observe_include)
        t1 = time.monotonic()
        fb = self._feedback(f"observe s{self.step}")
        t2 = time.monotonic()
        joints = {}
        grip = {}
        readback = {}
        for arm in ARMS:
            a = (fb or {}).get("arms", {}).get(arm) or {}
            readback[arm] = {"fresh": a.get("fresh"), "error": a.get("error"), "problem": readback_problem(fb, arm)}
            if readback[arm]["problem"] is None:  # a stale or failed read never reaches the observation
                joints[arm] = np.asarray(a["radians"], float)
            grip[arm] = (fb or {}).get("gripper", {}).get(arm)
        if "left" in obs.arrays:
            self.last_left = obs.arrays["left"]
        h = obs.header
        lo = LoopObservation(self.step, np.asarray(obs.arrays["grid"], np.float32), h["grid"], h["frame"], joints, grip)
        rec = {"t_observe": [t0, t2], "t_camera": [t0, t1], "round_trip_s": obs.round_trip_s, "frame": h["frame"],
               "timings_s": h.get("timings_s"), "cloth_cells": int((lo.grid[0] >= 0.5).sum()),
               "joints": {k: v.tolist() for k, v in joints.items()}, "gripper": grip, "readback": readback}
        self.last_observation = rec
        self.log.event(t2, "observe_end", step=self.step, frame=h["frame"].get("index"))
        return lo, rec

    def _start_q(self, lo: LoopObservation) -> dict[str, np.ndarray] | None:
        """The plan's start: both arms' joint readback from this observe, only if both reads were fresh with no store
        error and every joint finite (`_observe` leaves an unusable read out of `lo.joints`)."""
        if set(lo.joints) != set(ARMS) or any(len(lo.joints[a]) != 7 for a in ARMS):
            return None
        if not all(np.isfinite(np.asarray(lo.joints[a], float)).all() for a in ARMS):
            return None
        return {a: np.asarray(lo.joints[a], float) for a in ARMS}

    def run(self) -> Verdict:
        try:
            return self._run()
        except CameraLost as e:
            self._keep_current()
            return self._stop(Verdict("camera_lost", self.step, {"error": str(e), "t": time.monotonic()}), "stop")
        except Exception as e:  # noqa: BLE001 - anything else: both arms off (module docstring, `error`)
            t = time.monotonic()
            self._abort_twin()
            err = f"{type(e).__name__}: {e}"
            if self._current is not None:
                self._current["error"] = err
            self._keep_current()
            return self._stop(Verdict("error", self.step, {"error": err, "t": t,
                                                            "traceback": traceback.format_exc()[-3000:]}), "estop")

    def _abort_twin(self) -> None:
        try:
            self.twin.abort()
        except Exception:  # noqa: BLE001 - the estop that follows does not depend on it
            pass

    def _keep(self, rec: dict) -> None:
        """Keep a step record once (the trial's steps and steps.jsonl)."""
        if not any(r is rec for r in self.steps):
            self.steps.append(rec)
            self.log.write("steps", rec)

    def _keep_current(self) -> None:
        if self._current is not None:
            self._keep(self._current)

    def _barrier(self, gate: str, tolerance) -> tuple[dict, list[float]]:
        """realArmsLoop.waitForReadback against the twin's current pose (what the mirror streams). `gate` is
        'before_close' or 'before_release' (an arrive barrier) or 'after' (the primitive's own, after its park). A
        failed read whose fault latched first is the fault's (`_fault_from_state`)."""
        cfg = self.cfg
        self._barrier_point = "barrier" if gate == "after" else f"barrier:{gate}"
        self._barrier_step = self.step
        prefix = "" if gate == "after" else "arrive_"
        t0 = time.monotonic()
        self.log.event(t0, f"{prefix}barrier_start", step=self.step, gate=gate)
        try:
            res = self.fleet.request("barrier", timeout_s=cfg.barrier_timeout_ms / 1000.0 + 10.0,
                                     toleranceRad=list(tolerance), timeoutMs=cfg.barrier_timeout_ms,
                                     pollMs=cfg.poll_ms)["result"]
        except Exception as e:  # noqa: BLE001 - the runner itself failed: the caller stops both arms
            res = {"ok": False, "failure": "runner", "error": str(e)}
        t1 = time.monotonic()
        self.log.event(t1, f"{prefix}barrier_end", step=self.step, gate=gate, ok=res.get("ok"),
                       failure=res.get("failure"))
        if not res.get("ok") and self.fault is None:
            self._fault_from_state()
        return res, [t0, t1]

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
            self._current = None
            if (v := self._check()) is not None:
                return self._stop(v, None)
            lo, orec = self._observe()
            rec: dict = {"step": self.step, "observe": orec}
            self._current = rec
            if (v := self._check()) is not None:
                self._keep(rec)  # the observe's record first: a fault found now came during the observe
                return self._stop(v, None)
            if self.step >= cfg.max_steps:
                self._keep(rec)
                return self._stop(Verdict("step_limit", self.step), "stop")
            start = self._start_q(lo)
            if start is None:
                # a failed read (a killed bridge, a cut socket) latches the fleet's fault too, and its pushed event can
                # come after the feedback's answer: ask the fleet, as after a failed barrier
                if self.fault is None:
                    self._fault_from_state()
                self._keep(rec)
                if (v := self._check()) is not None:
                    return self._stop(v, None)
                self._abort_twin()  # it is between programs; it starts nothing more
                bad = {a: r["problem"] for a, r in orec["readback"].items() if r["problem"] is not None}
                return self._stop(Verdict("error", self.step, {
                    "error": "no usable joint readback to plan from: " + "; ".join(f"{a}: {p}" for a, p in bad.items()),
                    "readback": bad}), "estop")
            t0 = time.monotonic()
            action = self.policy.act(lo)
            rec["action"] = action.to_dict()
            if action.done:
                rec["t_policy"] = [t0, time.monotonic()]
                self._keep(rec)
                return self._stop(Verdict("done", self.step, {"label": action.label}), "stop")
            t1 = time.monotonic()
            rec["t_policy"] = [t0, t1]
            # decision 045's rule for every step, as its episode loop plans one (review round 5): a step the executor
            # does not model (a scoop) is an infeasible step with the reason `unsupported`, for the policy's hook
            plan = plan_step(self.ex, action, start)
            replans: list = []
            if not plan.ok:
                hook = AnsweredHook(self.policy)
                tried = [action]
                action, plan, reports, replans = replan_infeasible(hook, self.ex, action, plan, start, self.step + 1)
                tried += hook.answers
                assert len(reports) <= len(tried)
                rec["infeasible_reports"] = reports
                # the step's action is the one that ran, the policy's done, or the one the step stopped on; each action
                # refused as infeasible is kept whole, in the order of `infeasible_reports` (review round 4)
                rec["actions_refused"] = [a.to_dict() for a in tried[:len(reports)]]
                rec["action"] = action.to_dict()
                if plan is None:  # the policy answered done
                    self._keep(rec)
                    return self._stop(Verdict("done", self.step, {"label": action.label}), "stop")
            t2 = time.monotonic()
            rec.update(t_plan=[t1, t2], plan=plan.to_dict(), replans=replans)
            self.log.event(t2, "plan_end", step=self.step, ok=plan.ok)
            if not plan.ok:
                self._keep(rec)
                return self._stop(Verdict("infeasible", self.step, {"report": plan.infeasible}), "stop")
            if (v := self._check()) is not None:
                self._keep(rec)
                return self._stop(v, None)
            if (bad := plan_problem(plan)) is not None:  # never hand the twin a non-finite or malformed segment
                rec["refused"] = bad
                self._keep(rec)
                self._abort_twin()
                return self._stop(Verdict("error", self.step, {"error": f"plan refused before the twin ran it: {bad}"}),
                                  "estop")
            # execute: the twin follows the plan (robot-sim's mirror streams it to both arms), program by program, with
            # the readback barrier at each arrive point before the jaw moves
            t3 = time.monotonic()
            self.primitive_starts.append(t3)
            self.log.event(t3, "execute_start", step=self.step, acting=list(plan.arms))
            timeline: list = []
            arrive: list = []
            twin_sim = twin_wall = 0.0
            rec.update(twin_timeline=timeline, arrive_barriers=arrive, aborted=False)
            failed: tuple[str, dict] | None = None
            for items, gate in programs_for(plan, self.step):
                tl = self.twin.run(items)
                timeline.extend(tl)
                st = self.twin.stats() if hasattr(self.twin, "stats") else {}
                twin_sim += st.get("sim_s_last_program") or 0.0
                twin_wall += st.get("wall_s_last_program") or 0.0
                if not tl or tl[-1].get("aborted"):  # an empty timeline: no item started (twin.py's deadline)
                    rec.update(aborted=True, abort_reason=tl[-1].get("abort_reason") if tl else "empty timeline")
                    break
                if gate is None or self.fault is not None:
                    break
                res, span = self._barrier(gate, getattr(cfg, f"tolerance_{gate}"))
                arrive.append({"gate": gate, "t": span, "result": res})
                if not res.get("ok"):
                    failed = (gate, res)
                    break
            t4 = time.monotonic()
            rec.update(t_execute=[t3, t4], sim_s=sum(e.get("sim_s", 0.0) for e in timeline), twin_sim_s=twin_sim,
                       twin_wall_s=twin_wall, rtf=(twin_sim / twin_wall if twin_wall > 0 else None))
            self.log.event(t4, "execute_end", step=self.step, aborted=rec["aborted"])
            if (v := self._check()) is not None:
                self._keep(rec)
                return self._stop(v, None)
            if failed is not None:
                self._keep(rec)
                return self._stop(Verdict("barrier_failed", self.step, {"barrier": failed[1], "gate": failed[0]}),
                                  "estop")
            if rec["aborted"]:  # with no fault: the twin's deadline (a starved or dead twin thread)
                self._keep(rec)
                return self._stop(Verdict("error", self.step, {
                    "error": f"step {self.step}'s primitive aborted without a fault ({rec.get('abort_reason')})"}),
                    "estop")
            # the primitive's own barrier, after its release and park
            res, span = self._barrier("after", cfg.tolerance)
            rec.update(t_barrier=span, barrier=res)
            if (v := self._check()) is not None:
                self._keep(rec)
                return self._stop(v, None)
            if not res.get("ok"):
                self._keep(rec)
                return self._stop(Verdict("barrier_failed", self.step, {"barrier": res, "gate": "after"}), "estop")
            t6 = span[1]
            wait = max(0.0, cfg.settle_s - (t6 - t4))
            if wait > 0:
                time.sleep(wait)
            rec["t_settle"] = [t6, time.monotonic()]
            self._keep(rec)
        raise AssertionError("unreachable: the loop ends at the step limit")

    def join_threads(self, timeout_s: float = 10.0) -> None:
        for th in self._threads:
            th.join(timeout_s)


def config_record(cfg: LoopConfig) -> dict:
    return asdict(cfg)
