"""Spec 9 E4's real loop as a state machine (real/loop/loop.py; decision 046), with fake camera, fleet, twin and
executor: the readback barrier runs at the executor's arrive points (before the jaw closes and before it opens) and
after each primitive, a fault anywhere stops it with no further primitive, a lost camera stops it safely, any other
error or a primitive aborted without a fault stops both arms, and it ends at done or at spec 1's 12-step limit."""

from __future__ import annotations

import dataclasses
import threading
import time

import numpy as np
import pytest

from real.depth.grid import GridSpec
from real.loop import loop as L
from real.loop import twin as T
from real.loop.camera import CameraLost
from real.loop.policy import StandInPolicy
from real.loop.trial_log import TrialLog
from training.executor import motion as MO
from training.expert.primitive import ARMS, MAX_STEPS, Action, ArmAction, done

SPEC = GridSpec()
PARK7 = {"left": [-1.08, -1.29, 2.76, -0.28, -0.13, 2.78, 0.0], "right": [-1.99, -1.25, 3.02, 0.33, -0.28, 1.32, 0.0]}


def shirt_grid():
    ny, nx = SPEC.shape
    xs = SPEC.x_min + (np.arange(nx) + 0.5) * SPEC.cell_m
    ys = SPEC.y_max - (np.arange(ny) + 0.5) * SPEC.cell_m
    X, Y = np.meshgrid(xs, ys)
    g = np.zeros((2, ny, nx), np.float32)
    g[0] = ((np.abs(X) <= 0.15) & (Y >= -0.2) & (Y <= 0.18)) | ((np.abs(X) <= 0.25) & (Y >= 0.08) & (Y <= 0.18))
    return g


class Obs:
    def __init__(self, k):
        self.header = {"grid": dataclasses.asdict(SPEC), "frame": {"index": k, "source": "replay"}, "timings_s": {}}
        self.arrays = {"grid": shirt_grid(), "left": np.full((4, 6, 3), k, np.uint8)}
        self.round_trip_s = 0.01


class FakeCamera:
    def __init__(self, lose_at=None, on_observe=None):
        self.k = 0
        self.lose_at = lose_at
        self.on_observe = on_observe  # called with the frame index while the observe is in flight
        self.calls = []

    def observe(self, include=("grid",), **kw):
        self.calls.append(tuple(include))
        if self.lose_at is not None and self.k >= self.lose_at:
            raise CameraLost("ConnectionClosedError: no close frame received or sent")
        if self.on_observe is not None:
            self.on_observe(self.k)
        o = Obs(self.k)
        self.k += 1
        return o


class FakeFleet:
    def __init__(self, barrier_result=None):
        self.listeners = []
        self.requests = []
        self.barrier_result = barrier_result or {"ok": True, "elapsedMs": 120, "polls": 2, "arms": []}
        self.on_barrier = None
        self.state_fault = None
        self.calls = []  # (op, fields) in order
        self.trace = None  # a list shared with the twin: one order for requests and twin programs

    def push(self, ev):
        ev = {**ev, "t_mono": time.monotonic()}
        for cb in list(self.listeners):
            cb(ev)

    def request(self, op, timeout_s=30.0, **fields):
        self.requests.append(op)
        self.calls.append((op, fields))
        if self.trace is not None:
            self.trace.append(("fleet", op))
        if op == "feedback":
            # as the runner answers (real/loop/node/fleet.loop.ts, `feedback`): `fresh` and the store's `error` per arm
            return {"ok": True, "arms": {a: {"radians": PARK7[a], "fresh": True, "error": None, "readings": [
                {"id": 7, "ticks": 2048, "load": 0.0, "temperature": 30}]} for a in ARMS}}
        if op == "barrier":
            self.push({"event": "barrier_started"})
            if self.on_barrier:
                self.on_barrier()
            return {"ok": True, "result": self.barrier_result}
        if op == "state":
            return {"ok": True, "arms": [], "fault": self.state_fault}
        return {"ok": True}


class FakeTwin:
    """Runs a program instantly; markers reach the listeners; `fault_at` names a marker at which a fault arrives.
    Its abort is sticky, as the real twin's: a program run after `abort()` does not start."""

    def __init__(self, fleet, fault_at=None):
        self.fleet = fleet
        self.fault_at = fault_at
        self.marker_listeners = []
        self.runs = []
        self._abort = False
        self.trace = None

    def run(self, program):
        self.runs.append(program)
        if self.trace is not None:
            self.trace.append(("twin", [getattr(i, "name", type(i).__name__) for i in program]))
        if self._abort:
            return [{"name": "not_started", "kind": "Abort", "t_mono": time.monotonic(), "sim_t": 0.0, "sim_s": 0.0,
                     "aborted": True, "abort_reason": "abort"}]
        tl = []
        for item in program:
            if self._abort:
                tl[-1]["aborted"] = True
                tl[-1]["abort_reason"] = "abort"
                break
            name = getattr(item, "name", type(item).__name__.lower())
            e = {"name": name, "kind": type(item).__name__, "t_mono": time.monotonic(), "sim_t": 0.0, "sim_s": 0.0}
            tl.append(e)
            if isinstance(item, T.Marker):
                for cb in self.marker_listeners:
                    cb(dict(e))
                if self.fault_at and name == self.fault_at:
                    self.fleet.push({"event": "fault", "armId": "left", "kind": "thermal", "reason": "overheat"})
        return tl

    def abort(self):
        self._abort = True

    def stats(self):
        return {"rtf_last_program": 1.0}


def seg(name, n=3):
    return MO.Segment(name, {s: np.tile(np.array(PARK7[s]), (n, 1)) for s in ARMS}, 0.1)


class FakeExecutor:
    def __init__(self, ok=True):
        self.ok = ok
        self.starts = []

    def plan(self, action, start):
        self.starts.append({k: np.asarray(v).tolist() for k, v in start.items()})
        z = np.zeros((2, 6))
        arms = {s: MO.ArmStepPlan(s, 90.0, 0.0, np.zeros(6), z, z, z) for s in action.acting}
        if not self.ok:
            return MO.StepPlan(False, [], arms, {"reason": "ik", "arm": action.acting[0], "stage": "pick"})
        names = ["approach", "descend", "close", "carry", "release", "rise", "park"]
        return MO.StepPlan(True, [seg(n) for n in names], arms)


class Forever:
    """A policy that never says done."""

    name = "forever"

    def act(self, obs):
        arms = {a: ArmAction() for a in ARMS}
        arms["left"] = ArmAction(True, (-0.1, -0.15), 0.5, "pinch", (-0.03, -0.11), 0.032)
        return Action(arms, label="forever")


def make(tmp_path, *, camera=None, fleet=None, fault_at=None, executor=None, policy=None, point=None, **cfg):
    fleet = fleet or FakeFleet()
    twin = FakeTwin(fleet, fault_at)
    lp = L.RealLoop(camera or FakeCamera(), fleet, twin, executor or FakeExecutor(), policy or StandInPolicy(),
                    TrialLog(tmp_path / "trial"), L.LoopConfig(settle_s=0.0, **cfg), point=point)
    return lp, fleet, twin


def test_two_stand_in_steps_each_followed_by_the_barrier_then_done(tmp_path):
    """Review round 1 changed this test's counts: the barrier now also runs at the executor's two arrive points of
    each primitive (before the jaw closes and before it opens), so a step is three twin programs and three barriers."""
    lp, fleet, twin = make(tmp_path)
    v = lp.run()
    lp.join_threads()
    assert v.reason == "done" and v.steps == 2
    assert len(twin.runs) == 2 * 3
    ops = [o for o in fleet.requests if o in ("barrier", "stop", "estop")]
    assert ops == ["barrier"] * 3 + ["barrier"] * 3 + ["stop"]
    # each primitive ends before its final barrier starts, and the next primitive after that barrier
    ev = [e["event"] for e in map(__import__("json").loads, (tmp_path / "trial" / "events.jsonl").read_text().splitlines())]
    seq = [e for e in ev if e in ("execute_start", "execute_end", "barrier_start", "barrier_end", "observe_start")]
    assert seq == ["observe_start", "execute_start", "execute_end", "barrier_start", "barrier_end",
                   "observe_start", "execute_start", "execute_end", "barrier_start", "barrier_end", "observe_start"]
    assert lp.last_left is not None and lp.last_left[0, 0, 0] == 2  # the final photo is the last observation


def test_the_plan_starts_from_the_joint_readback(tmp_path):
    ex = FakeExecutor()
    lp, *_ = make(tmp_path, executor=ex)
    lp.run()
    assert ex.starts[0] == PARK7


def test_the_twin_waits_for_arrival_before_the_jaw_moves_and_marks_each_segment():
    plan = FakeExecutor().plan(StandInPolicy().act(L.LoopObservation(0, shirt_grid(), dataclasses.asdict(SPEC), {})),
                               {a: np.array(PARK7[a]) for a in ARMS})
    prog = L.program_for(plan, 3)
    kinds = [type(i).__name__ for i in prog]
    names = [getattr(i, "name", "") for i in prog]
    i_close = names.index("close", names.index("s3:close"))
    assert kinds[i_close - 2] == "Arrive" and names[i_close - 1] == "s3:close"
    assert "s3:after_close" in names and "s3:after_release" in names and names[-1] == "s3:end"


def test_a_fault_during_a_primitive_aborts_it_and_no_primitive_follows(tmp_path):
    lp, fleet, twin = make(tmp_path, fault_at="s0:carry")
    v = lp.run()
    assert v.reason == "fault" and v.detail["fault"]["kind"] == "thermal"
    # review round 1: the first program ends at the arrive point before the close, whose barrier passes; the carry is
    # in the second program, and nothing runs after the fault aborts it
    assert len(twin.runs) == 2
    tl_names = [n for n in (getattr(i, "name", "") for i in twin.runs[1])]
    assert lp.steps[0]["aborted"]
    # no barrier after the fault (only the one before the close), and no stop either: the fleet already halted
    assert fleet.requests.count("barrier") == 1
    assert "stop" not in fleet.requests and "estop" not in fleet.requests
    assert "s0:carry" in tl_names


def test_a_fault_during_the_barrier_stops_the_loop(tmp_path):
    """Review round 1: the fault now comes at the primitive's own barrier, the third of the step (the first two are
    the arrive barriers, which pass)."""
    fleet = FakeFleet()

    def third():
        if fleet.requests.count("barrier") == 3:
            fleet.barrier_result = {"ok": False, "failure": "fault", "error": "safety estop on right arm"}
            fleet.push({"event": "fault", "armId": "right", "kind": "disconnect", "reason": "x"})

    fleet.on_barrier = third
    lp, fleet, twin = make(tmp_path, fleet=fleet)
    v = lp.run()
    assert v.reason == "fault" and v.detail["fault"]["armId"] == "right"
    assert len(twin.runs) == 3 and fleet.requests.count("barrier") == 3


def test_a_fault_during_observe_and_plan_starts_no_primitive(tmp_path):
    fleet = FakeFleet()

    class SlowPolicy(StandInPolicy):
        def act(self, obs):
            if obs.step == 1:
                fleet.push({"event": "fault", "armId": "left", "kind": "command", "reason": "bus hang"})
            return super().act(obs)

    lp, fleet, twin = make(tmp_path, fleet=fleet, policy=SlowPolicy())
    v = lp.run()
    assert v.reason == "fault" and v.steps == 1
    assert len(twin.runs) == 3  # step 0's three programs (review round 1: split at the arrive points); none of step 1


def test_a_lost_camera_stops_both_arms_and_the_loop(tmp_path):
    lp, fleet, twin = make(tmp_path, camera=FakeCamera(lose_at=1))
    v = lp.run()
    assert v.reason == "camera_lost" and v.steps == 1
    assert len(twin.runs) == 3 and fleet.requests[-1] == "stop"  # step 0's three programs (review round 1)


def test_a_barrier_timeout_without_a_fault_estops_both_arms(tmp_path):
    fleet = FakeFleet(barrier_result={"ok": False, "failure": "timeout", "elapsedMs": 3000, "polls": 30, "arms": []})
    lp, fleet, twin = make(tmp_path, fleet=fleet)
    v = lp.run()
    assert v.reason == "barrier_failed" and fleet.requests[-1] == "estop"
    # review round 1: the first barrier is now the arrive barrier before the jaw closes, so the jaw never closes
    assert len(twin.runs) == 1 and v.detail["gate"] == "before_close"


def test_the_loop_stops_at_spec_1s_twelve_steps(tmp_path):
    lp, fleet, twin = make(tmp_path, policy=Forever())
    v = lp.run()
    assert v.reason == "step_limit" and v.steps == MAX_STEPS
    assert len(twin.runs) == 3 * MAX_STEPS and fleet.requests.count("barrier") == 3 * MAX_STEPS  # review round 1


def test_an_infeasible_step_with_no_other_from_the_policy_stops(tmp_path):
    lp, fleet, twin = make(tmp_path, executor=FakeExecutor(ok=False))
    v = lp.run()
    assert v.reason == "infeasible" and not twin.runs and fleet.requests[-1] == "stop"


def test_hooks_fire_at_observe_barrier_and_markers(tmp_path):
    seen = []
    lock = threading.Lock()

    def point(name, step):
        with lock:
            seen.append((name, step))

    lp, *_ = make(tmp_path, point=point)
    lp.run()
    lp.join_threads()
    assert ("observe", 0) in seen and ("observe", 2) in seen
    assert ("barrier", 0) in seen and ("barrier", 1) in seen
    assert ("marker:s1:carry", 1) in seen


def test_gripper_feedback_is_logged_after_close_and_release(tmp_path):
    lp, *_ = make(tmp_path)
    lp.run()
    lp.join_threads()
    import json

    fb = [json.loads(l) for l in (tmp_path / "trial" / "feedback.jsonl").read_text().splitlines()]
    whys = [f["why"] for f in fb]
    assert "s0:after_close" in whys and "s1:after_release" in whys
    assert all(f["gripper"]["left"]["id"] == 7 for f in fb)


def test_the_policy_sees_only_the_cameras_grid_and_the_readback(tmp_path):
    seen = []

    class Spy(StandInPolicy):
        def act(self, obs):
            seen.append(obs)
            return super().act(obs)

    lp, *_ = make(tmp_path, policy=Spy())
    lp.run()
    o = seen[0]
    assert o.grid.shape == (2, *SPEC.shape) and set(o.joints) == set(ARMS)
    assert o.frame["source"] == "replay"
    with pytest.raises(TypeError):
        L.RealLoop(FakeCamera(), FakeFleet(), FakeTwin(FakeFleet()), FakeExecutor(), object(), TrialLog(tmp_path / "x"))


def test_a_failed_barrier_read_whose_fault_latched_first_is_a_fault_not_a_barrier_failure(tmp_path):
    """A killed bridge fails the barrier's read and latches the fleet's fault at once; the fault's pushed event may
    come after the barrier's reply, so the loop asks the fleet before it calls the failure its own."""
    fleet = FakeFleet(barrier_result={"ok": False, "failure": "read_failed", "error": "socket closed"})
    fleet.state_fault = {"armId": "right", "kind": "disconnect", "reason": "bridge connection lost"}
    lp, fleet, twin = make(tmp_path, fleet=fleet)
    v = lp.run()
    assert v.reason == "fault" and v.detail["fault"]["armId"] == "right"
    assert "estop" not in fleet.requests and fleet.requests.count("state") == 1


# ---------------------------------------------------------------------------
# Review round 1 (PR #36)
# ---------------------------------------------------------------------------

def test_a_fault_during_observe_keeps_the_observe_record_so_its_phase_is_the_observe(tmp_path):
    """Review item 1: the loop used to return on a fault found after observe before keeping the step's observe record,
    so the gate's phase lookup said 'between phases' for a fault that came during the observe."""
    from real.loop import gate as G

    fleet = FakeFleet()

    def during(k):
        if k == 1:
            fleet.push({"event": "fault", "armId": "left", "kind": "deadman", "reason": "no targets"})

    lp, fleet, twin = make(tmp_path, fleet=fleet, camera=FakeCamera(on_observe=during))
    v = lp.run()
    assert v.reason == "fault" and v.steps == 1
    last = lp.steps[-1]
    assert last["step"] == 1 and "observe" in last and "t_execute" not in last
    assert G.phase_at({"steps": lp.steps}, lp.fault_t) == "step 1 observe"


def test_the_observe_span_includes_the_joint_readback(tmp_path):
    """The observation is the camera's and the arms' readback: its span ends after the readback, so a fault that
    latches during the readback is labelled the observe's."""
    lp, fleet, twin = make(tmp_path)
    lp.run()
    ob = lp.steps[0]["observe"]
    assert ob["t_camera"][0] == ob["t_observe"][0] and ob["t_camera"][1] <= ob["t_observe"][1]


class Scoop(StandInPolicy):
    """A drop-in student whose step is a valid spec 8 step the full-arm executor does not model (a scoop). Its hook is
    the stand-in's, which answers None."""

    name = "scoop"

    def act(self, obs):
        arms = {a: ArmAction() for a in ARMS}
        arms["left"] = ArmAction(True, (-0.1, -0.15), 0.5, "scoop", (-0.03, -0.11), 0.032)
        return Action(arms, label="scoop")


class PinchOnly(FakeExecutor):
    """Decision 045's `Executor.plan` as it stands: it raises on a scoop (training/executor/motion.py). Review round 5:
    the loop must never hand it one, because decision 045's `episode.plan_step` reports a scoop as an infeasible step
    with the reason `unsupported` before `plan` is called. `planned` records each label `plan` was called with."""

    def __init__(self):
        super().__init__()
        self.planned = []

    def plan(self, action, start):
        self.planned.append(action.label)
        if any(action.arms[s].mode != "pinch" for s in action.acting):
            raise NotImplementedError("the full-arm executor models the pinch only (decision 045, as decision 042)")
        return super().plan(action, start)


def test_the_real_executor_raises_on_a_scoop_and_plan_step_reports_it_unsupported():
    """Decision 045's `Executor.plan` still raises on a valid spec 8 scoop (before any planning). Since PR #37 its
    episode loop plans every step through `episode.plan_step`, which turns the scoop into an infeasible step with the
    reason `unsupported` without calling `Executor.plan` (decision 045, section 5). Review round 5: the real loop plans
    through `plan_step` too, so the student meets the same rule in the real loop as in simulation."""
    import types

    from training.executor import episode as EP

    act = Scoop().act(None)
    act.validate()
    start = {a: np.array(PARK7[a]) for a in ARMS}
    with pytest.raises(NotImplementedError):
        MO.Executor.plan(types.SimpleNamespace(script=None), act, start)
    plan = EP.plan_step(types.SimpleNamespace(script=None), act, start)
    assert not plan.ok and plan.infeasible["reason"] == "unsupported" and plan.infeasible["stage"] == "scoop"


def test_an_error_from_the_executor_stops_both_arms_with_an_error_verdict(tmp_path):
    """Review item 2: an exception from the policy, the executor or the twin used to leave RealLoop.run with both arms
    torqued and mirroring; it now ends the trial with the error verdict after estopAll. Review round 5 changed this
    test's executor: it used a scoop, which the loop now plans through decision 045's `plan_step` and hands to the
    policy's hook as an `unsupported` infeasible step (the tests under "Review round 5"). The error path is kept with an
    executor that raises on a pinch."""

    class Crashes(FakeExecutor):
        def plan(self, action, start):
            raise RuntimeError("the IK solver crashed")

    lp, fleet, twin = make(tmp_path, executor=Crashes())
    v = lp.run()
    assert v.reason == "error" and "RuntimeError" in v.detail["error"] and "IK solver" in v.detail["error"]
    assert fleet.requests[-1] == "estop" and not twin.runs
    assert twin._abort  # the twin stops too


@pytest.mark.parametrize("where", ["policy", "twin", "camera"])
def test_any_other_exception_in_the_loop_estops_both_arms(tmp_path, where):
    class Boom(RuntimeError):
        pass

    policy, camera, fleet = StandInPolicy(), FakeCamera(), FakeFleet()
    if where == "policy":
        class P(StandInPolicy):
            def act(self, obs):
                raise Boom("policy")

        policy = P()
    elif where == "camera":
        class C(FakeCamera):
            def observe(self, include=("grid",), **kw):
                raise Boom("a refused request")  # not CameraLost (e.g. the service's own ServiceError)

        camera = C()
    lp, fleet, twin = make(tmp_path, policy=policy, camera=camera, fleet=fleet)
    if where == "twin":
        def run(program):
            raise Boom("twin")

        twin.run = run
    v = lp.run()
    assert v.reason == "error" and "Boom" in v.detail["error"] and fleet.requests[-1] == "estop"


class DeadlineTwin(FakeTwin):
    """A twin whose program ends aborted on its own deadline (a starved or dead twin thread), with no fault."""

    def __init__(self, fleet, at="s0:carry"):
        super().__init__(fleet)
        self.at = at

    def run(self, program):
        names = [getattr(i, "name", "") for i in program]
        if self.at in names:
            self.runs.append(program)
            return [{"name": self.at, "kind": "Marker", "t_mono": time.monotonic(), "sim_t": 0.0, "sim_s": 0.0,
                     "aborted": True, "abort_reason": "deadline"}]
        return super().run(program)


def test_a_primitive_aborted_without_a_fault_stops_both_arms_with_an_error(tmp_path):
    """Review item 3: a primitive the twin aborted on its deadline used to count as complete (its barrier passed
    against the held pose and the next step ran)."""
    fleet = FakeFleet()
    twin = DeadlineTwin(fleet)
    lp = L.RealLoop(FakeCamera(), fleet, twin, FakeExecutor(), StandInPolicy(), TrialLog(tmp_path / "trial"),
                    L.LoopConfig(settle_s=0.0))
    v = lp.run()
    assert v.reason == "error" and "aborted" in v.detail["error"] and v.steps == 0
    assert lp.steps[0]["aborted"] and fleet.requests[-1] == "estop"
    assert fleet.requests.count("barrier") == 1  # the one before the close; none after the aborted program
    assert len(twin.runs) == 2


def test_the_barrier_runs_at_the_arrive_points_before_the_jaw_moves(tmp_path):
    """Review item 4: decision 045's executor ties spec 9's readback wait to its arrive wait before the jaw closes and
    before it opens. The twin's program is split there: the next program (which moves the jaw) starts only after the
    real arms' readback passes; then the primitive's final barrier after release and park."""
    lp, fleet, twin = make(tmp_path)
    trace = []
    fleet.trace = twin.trace = trace
    v = lp.run()
    assert v.reason == "done"
    seq = [(k, x if k == "fleet" else (x[0], x[-1])) for k, x in trace if k == "twin" or x == "barrier"]
    one = [("twin", ("s{k}:start", "Arrive")), ("fleet", "barrier"), ("twin", ("s{k}:close", "Arrive")),
           ("fleet", "barrier"), ("twin", ("s{k}:release", "s{k}:end")), ("fleet", "barrier")]
    want = [(a, tuple(n.format(k=k) for n in b) if a == "twin" else b) for k in (0, 1) for a, b in one]
    assert seq == want
    tols = [f["toleranceRad"] for op, f in fleet.calls if op == "barrier"]
    cfg = L.LoopConfig()
    assert tols[:3] == [list(cfg.tolerance_before_close), list(cfg.tolerance_before_release), list(cfg.tolerance)]
    # the jaw: checked (2 mm) before the close and after the primitive, not checked before the release (it holds
    # cloth, and the mock's closed command is clamped at the encoder's end), beyond its 52 mm travel
    assert cfg.tolerance_before_close[6] == cfg.tolerance[6] == 0.002
    assert cfg.tolerance_before_release[6] == L.JAW_UNCHECKED_M > 0.052
    assert all(t[:6] == [0.05] * 6 for t in tols)
    rec = lp.steps[0]
    assert [b["gate"] for b in rec["arrive_barriers"]] == ["before_close", "before_release"]
    assert all(b["result"]["ok"] for b in rec["arrive_barriers"]) and rec["barrier"]["ok"]


def test_a_failed_arrive_barrier_before_the_release_estops_and_the_jaw_never_opens(tmp_path):
    class SecondFails(FakeFleet):
        def request(self, op, timeout_s=30.0, **fields):
            r = super().request(op, timeout_s, **fields)
            if op == "barrier" and self.requests.count("barrier") == 2:
                return {"ok": True, "result": {"ok": False, "failure": "timeout", "elapsedMs": 3000, "polls": 30,
                                               "arms": []}}
            return r

    fleet = SecondFails()
    lp, fleet, twin = make(tmp_path, fleet=fleet)
    v = lp.run()
    assert v.reason == "barrier_failed" and v.detail["gate"] == "before_release" and fleet.requests[-1] == "estop"
    assert len(twin.runs) == 2 and "s0:release" not in [getattr(i, "name", "") for p in twin.runs for i in p]


def test_a_fault_at_an_arrive_barrier_stops_with_no_further_program(tmp_path):
    fleet = FakeFleet(barrier_result={"ok": False, "failure": "fault", "error": "safety estop on left arm"})
    fleet.on_barrier = lambda: fleet.push({"event": "fault", "armId": "left", "kind": "overload", "reason": "x"})
    lp, fleet, twin = make(tmp_path, fleet=fleet)
    v = lp.run()
    assert v.reason == "fault" and len(twin.runs) == 1 and fleet.requests.count("barrier") == 1
    assert "stop" not in fleet.requests and "estop" not in fleet.requests


def test_the_injector_points_name_each_barrier(tmp_path):
    seen = []
    lock = threading.Lock()

    def point(name, step):
        with lock:
            seen.append((name, step))

    lp, *_ = make(tmp_path, point=point)
    lp.run()
    lp.join_threads()
    names = [n for n, s in seen if n.startswith("barrier") and s == 0]
    assert sorted(names) == ["barrier", "barrier:before_close", "barrier:before_release"]


def test_a_fault_that_arrives_before_the_twin_starts_is_not_cleared(tmp_path):
    """Suggestion 1: the twin used to reset its abort when a program started, so a fault heard between the loop's
    check and the twin's start was erased and the whole program ran. The abort is now sticky."""
    fleet = FakeFleet()
    lp, fleet, twin = make(tmp_path, fleet=fleet)
    orig = lp._check
    calls = {"n": 0}

    def check():
        v = orig()
        calls["n"] += 1
        if calls["n"] == 3:  # the check just before the twin's first program: the fault arrives right after it
            fleet.push({"event": "fault", "armId": "right", "kind": "thermal", "reason": "x"})
        return v

    lp._check = check
    v = lp.run()
    assert v.reason == "fault"
    assert lp.steps[0]["twin_timeline"][0]["name"] == "not_started" and lp.steps[0]["aborted"]


# ---------------------------------------------------------------------------
# Review round 2 (PR #36)
# ---------------------------------------------------------------------------

PLACE7 = {"left": [-0.6, -0.9, 2.1, -0.1, 0.0, 2.6, 0.03], "right": [-2.3, -0.8, 2.4, 0.2, -0.1, 1.5, 0.03]}


class StaleFleet(FakeFleet):
    """robot-sim's `refreshState` catches a failed read: it sets the store's `error` and leaves `liveRadians` as they
    were (realRobotStore.ts at the lock pin), and the runner answers `fresh: False` with that `error`. From read
    `from_read` on (counting from 1; read 1 is step 0's observe), every feedback answers so with stale radians (the
    arms at the last place pose), on `arms` (both by default). `fresh` may be dropped from the answer, or the read may
    be fresh but carry a store error (a group stop's)."""

    def __init__(self, from_read=2, arms=ARMS, how="stale"):
        super().__init__()
        self.from_read, self.stale_arms, self.how = from_read, tuple(arms), how
        self.n_feedback = 0
        self._lock = threading.Lock()

    def request(self, op, timeout_s=30.0, **fields):
        r = super().request(op, timeout_s, **fields)
        if op != "feedback":
            return r
        with self._lock:
            self.n_feedback += 1
            n = self.n_feedback
        if n < self.from_read:
            return r
        for a in self.stale_arms:
            arm = r["arms"][a]
            if self.how == "stale":
                arm.update(radians=PLACE7[a], fresh=False, error="Bridge request 'read_state' timed out")
            elif self.how == "no_fresh_field":
                arm.pop("fresh")
            elif self.how == "store_error":
                arm.update(error="Safety estop: stopped with left arm (target write failed)")
        return r


@pytest.mark.parametrize("how,arms,from_read", [
    ("stale", ARMS, 2), ("stale", ("left",), 2), ("stale", ("right",), 1), ("no_fresh_field", ("left",), 2),
    ("store_error", ("right",), 2)])
def test_a_readback_that_is_not_fresh_or_carries_an_error_is_never_planned_from(tmp_path, how, arms, from_read):
    """Required change 1: the loop used to build the plan's start from the feedback's radians without reading `fresh`
    or `error`, so a failed read (the store keeps its last good radians: the arms at the previous place pose) was
    planned from, and the twin's first segment jumped from park to that pose. Now both arms' readback must be fresh with
    no store error before the policy or the planner runs; otherwise both arms stop (estopAll) with the error verdict."""
    ex = FakeExecutor()
    fleet = StaleFleet(from_read=from_read, arms=arms, how=how)
    lp, fleet, twin = make(tmp_path, fleet=fleet, executor=ex)
    v = lp.run()
    lp.join_threads()
    stop_step = 0 if from_read == 1 else 1
    assert v.reason == "error" and v.steps == stop_step
    assert "readback" in v.detail["error"]
    assert sorted(v.detail["readback"]) == sorted(arms)
    assert len(ex.starts) == stop_step and all(s == PARK7 for s in ex.starts)  # only fresh readback was planned from
    assert len(twin.runs) == 3 * stop_step  # no program for the stopped step
    assert fleet.requests[-1] == "estop" and "state" in fleet.requests  # asked for a latched fault first
    assert twin._abort  # the twin starts nothing more
    last = lp.steps[-1]
    assert last["step"] == stop_step and "action" not in last and "t_plan" not in last
    assert set(last["observe"]["readback"]) == set(ARMS)


def test_a_stale_readback_whose_fault_latched_first_is_the_faults(tmp_path):
    """A read that failed because the bridge died latches the fleet's fault too, and its pushed event may come after the
    feedback's answer: the loop asks the fleet (as after a failed barrier) and stops with the fault verdict, sending
    nothing more (the fleet already halted)."""
    fleet = StaleFleet(from_read=2, arms=("left",))
    fleet.state_fault = {"armId": "left", "kind": "disconnect", "reason": "bridge connection lost"}
    ex = FakeExecutor()
    lp, fleet, twin = make(tmp_path, fleet=fleet, executor=ex)
    v = lp.run()
    lp.join_threads()
    assert v.reason == "fault" and v.steps == 1 and v.detail["fault"]["armId"] == "left"
    assert len(ex.starts) == 1 and "estop" not in fleet.requests and "stop" not in fleet.requests


def test_a_failed_feedback_request_is_not_planned_from(tmp_path):
    """The feedback request itself unanswered (a frozen runner or bridge): no readback, no plan, both arms stopped."""

    class NoAnswer(FakeFleet):
        def request(self, op, timeout_s=30.0, **fields):
            if op == "feedback" and self.requests.count("feedback") >= 1:
                self.requests.append(op)
                raise RuntimeError("feedback: no answer within 5.0 s")
            return super().request(op, timeout_s, **fields)

    ex = FakeExecutor()
    lp, fleet, twin = make(tmp_path, fleet=NoAnswer(), executor=ex)
    v = lp.run()
    lp.join_threads()
    assert v.reason == "error" and v.steps == 1 and "readback" in v.detail["error"]
    assert len(ex.starts) == 1 and fleet.requests[-1] == "estop"


def test_an_empty_twin_timeline_is_an_abort(tmp_path):
    """Suggestion 1: a program that never started (its deadline passed first) used to return an empty timeline, which
    the loop read as complete. The loop now treats an empty timeline as an aborted program."""

    class Empty(FakeTwin):
        def run(self, program):
            self.runs.append(program)
            return []

    fleet = FakeFleet()
    twin = Empty(fleet)
    lp = L.RealLoop(FakeCamera(), fleet, twin, FakeExecutor(), StandInPolicy(), TrialLog(tmp_path / "trial"),
                    L.LoopConfig(settle_s=0.0))
    v = lp.run()
    assert v.reason == "error" and "aborted" in v.detail["error"] and v.steps == 0
    assert lp.steps[0]["aborted"] and fleet.requests[-1] == "estop"
    assert "barrier" not in fleet.requests and len(twin.runs) == 1


# ---------------------------------------------------------------------------
# Review round 3 (PR #36)
# ---------------------------------------------------------------------------


class SkippedServoFleet(FakeFleet):
    """A fresh read with one joint missing. On the real bus robot-sim's Feetech driver skips any servo whose read fails
    (`read_positions`: `if comm != COMM_SUCCESS ...: continue`), `servoReadingsToRadiansArray` fills that joint with
    NaN, and `refreshState` succeeds, so the runner answers `fresh: true`, `error: null`, and JSON carries the NaN as
    `null`. From read `from_read` on, arm `arm`'s joint `index` is `value` (None: JSON null)."""

    def __init__(self, arm="left", index=6, value=None, from_read=2):
        super().__init__()
        self.arm, self.index, self.value, self.from_read = arm, index, value, from_read
        self.n_feedback = 0
        self._lock = threading.Lock()

    def request(self, op, timeout_s=30.0, **fields):
        r = super().request(op, timeout_s, **fields)
        if op != "feedback":
            return r
        with self._lock:
            self.n_feedback += 1
            n = self.n_feedback
        if n >= self.from_read:
            a = r["arms"][self.arm]
            rad = list(a["radians"])
            rad[self.index] = self.value
            a["radians"] = rad
            a["readings"] = [x for x in a["readings"] if x["id"] != self.index + 1]
        return r


@pytest.mark.parametrize("arm,index,value", [
    ("left", 6, None), ("right", 6, None), ("right", 0, None), ("left", 3, float("nan")), ("right", 6, float("inf")),
    ("left", 1, float("-inf"))])
def test_a_fresh_readback_with_a_missing_or_non_finite_joint_is_never_planned_from(tmp_path, arm, index, value):
    """Review round 3, required change: a fresh read with one skipped servo (JSON null, NaN on the Python side) passed
    `readback_problem`, which checked only the length. With the jaw's NaN, decision 045's executor planned ok=True with
    NaN in the jaw, the twin wrote the NaN ctrl, MuJoCo's bad-control handling zeroed all 14 controls, and both twin
    arms swung toward the all-zero pose, which the mirror streams to both arms. Now every joint must be a finite number
    before the policy or the planner runs; otherwise both arms stop (estopAll) with the error verdict, as for a stale
    read."""
    ex = FakeExecutor()
    lp, fleet, twin = make(tmp_path, fleet=SkippedServoFleet(arm, index, value), executor=ex)
    v = lp.run()
    lp.join_threads()
    assert v.reason == "error" and v.steps == 1
    assert "readback" in v.detail["error"] and L.JOINTS7[index] in v.detail["error"]
    assert list(v.detail["readback"]) == [arm]
    assert len(ex.starts) == 1 and ex.starts[0] == PARK7  # step 1 was never planned
    assert len(twin.runs) == 3  # step 0's three programs; none for step 1
    assert fleet.requests[-1] == "estop"
    assert fleet.requests.index("state") < fleet.requests.index("estop")  # a latched fault asked for first
    assert twin._abort
    last = lp.steps[-1]
    assert last["step"] == 1 and "action" not in last and "t_plan" not in last
    assert arm not in last["observe"]["joints"]  # the read never entered the observation


@pytest.mark.parametrize("radians,why", [
    ([0.0] * 6 + [None], "gripper"), ([None] + [0.0] * 6, "shoulder_pan"),
    ([0.0] * 5 + [float("nan"), 0.0], "wrist_roll"), ([0.0] * 6 + ["0.0"], "gripper"), ([0.0] * 6 + [True], "gripper"),
    ("0123456", "no radians"), ([0.0] * 6, "no radians")])
def test_readback_problem_names_a_missing_or_non_finite_joint(radians, why):
    fb = {"arms": {"left": {"radians": radians, "fresh": True, "error": None}}}
    p = L.readback_problem(fb, "left")
    assert p is not None and why in p
    ok = {"arms": {"left": {"radians": [0.1, -0.2, 0.3, 0, 1, 2, 0.01], "fresh": True, "error": None}}}
    assert L.readback_problem(ok, "left") is None


def test_the_stale_readback_test_asks_for_a_latched_fault_before_the_estop(tmp_path):
    """Review round 3, suggestion 2: pin the order the stale test's docstring claims (the fleet's state is asked for,
    then estopAll), not only that both were sent."""
    fleet = StaleFleet(from_read=2, arms=("left",))
    lp, fleet, twin = make(tmp_path, fleet=fleet)
    v = lp.run()
    lp.join_threads()
    assert v.reason == "error"
    assert fleet.requests.count("state") == 1 and fleet.requests.count("estop") == 1
    assert fleet.requests.index("state") < fleet.requests.index("estop") == len(fleet.requests) - 1


def bad_plan(kind, at):
    """FakeExecutor's plan with one segment spoiled: a non-finite waypoint, a non-finite or negative duration, a missing
    arm or a waypoint array of the wrong shape."""
    names = ["approach", "descend", "close", "carry", "release", "rise", "park"]
    segs = [seg(n) for n in names]
    i = names.index(at)
    s = segs[i]
    q = {k: np.array(v, float) for k, v in s.q.items()}
    d = s.duration
    if kind == "nan_jaw":
        q["left"][0, 6] = np.nan  # as decision 045's executor plans the approach from a NaN jaw start
    elif kind == "inf_joint":
        q["right"][1, 2] = np.inf
    elif kind == "nan_duration":
        d = float("nan")
    elif kind == "inf_duration":
        d = float("inf")
    elif kind == "negative_duration":
        d = -0.1
    elif kind == "missing_arm":
        q.pop("right")
    elif kind == "six_columns":
        q["left"] = q["left"][:, :6]
    segs[i] = MO.Segment(s.name, q, d, s.profile, s.jaw)
    return segs


@pytest.mark.parametrize("kind,at", [
    ("nan_jaw", "approach"), ("inf_joint", "carry"), ("nan_duration", "descend"), ("inf_duration", "park"),
    ("negative_duration", "rise"), ("missing_arm", "release"), ("six_columns", "close")])
def test_a_plan_with_a_non_finite_or_malformed_segment_never_reaches_the_twin(tmp_path, kind, at):
    """Review round 3, suggestion 1 (defense in depth): decision 045's executor plans ok=True from a start with a NaN
    jaw, and a NaN that reaches the twin zeroes all 14 controls (MuJoCo's bad-control handling). Whatever the planner
    returns, the loop refuses a segment whose waypoints or duration are not finite (or malformed) before the twin runs
    any of the step: estopAll and the error verdict, no program, no barrier."""

    class Spoiled(FakeExecutor):
        def plan(self, action, start):
            p = super().plan(action, start)
            return MO.StepPlan(True, bad_plan(kind, at), p.arms)

    lp, fleet, twin = make(tmp_path, executor=Spoiled())
    v = lp.run()
    lp.join_threads()
    assert v.reason == "error" and v.steps == 0
    assert "refused" in v.detail["error"] and f"'{at}'" in v.detail["error"]
    assert not twin.runs and "barrier" not in fleet.requests
    assert fleet.requests[-1] == "estop" and twin._abort
    rec = lp.steps[-1]
    assert rec["step"] == 0 and "refused" in rec and "t_execute" not in rec


def test_the_real_executor_plans_a_nan_jaw_start_and_the_loop_refuses_that_plan():
    """The failure mode is real: decision 045's executor (as merged) plans ok=True from a start whose jaw is NaN, with
    the NaN in the approach. Whatever it does with such a start (refuses it, raises, or plans it), no non-finite plan
    passes both it and the loop's check."""
    from real.loop.policy import LoopObservation
    from training.cloth import scripted_fold as sf
    from training.cloth import sweep
    from training.executor.scene import park_q

    cfg, script = sweep.candidate(sweep.TRAINING_CLOTH)
    ex = MO.Executor(script, park_q(), sf.max_carry_distance(cfg, script))
    act = StandInPolicy().act(LoopObservation(0, shirt_grid(), dataclasses.asdict(SPEC), {"index": 0}))
    start = {a: np.r_[np.asarray(q, float), 0.0] for a, q in park_q().items()}
    start["left"][6] = np.nan
    try:
        plan = ex.plan(act, start)
    except ValueError:  # the executor refuses the start itself
        return
    assert not plan.ok or L.plan_problem(plan) is not None


# ---------------------------------------------------------------------------
# Review round 4 (PR #36)
# ---------------------------------------------------------------------------


def step_for(label, x):
    """A one-arm pinch step labelled `label`, its pick at (x, -0.15): each step's pick tells it apart in the log."""
    arms = {a: ArmAction() for a in ARMS}
    arms["left"] = ArmAction(True, (x, -0.15), 0.5, "pinch", (x + 0.07, -0.11), 0.032)
    return Action(arms, label=label)


class Replanner:
    """A drop-in student with decision 045's `step_infeasible` hook: its first step is `first`; each infeasible report
    is answered with the next of `answers` (an Action, or None to stop); after one executed step it is done."""

    name = "replanner"

    def __init__(self, answers):
        self.answers = list(answers)
        self.handed = []  # (label, report) as the hook was called

    def act(self, obs):
        return step_for("first", -0.10) if obs.step == 0 else done("finished")

    def step_infeasible(self, action, report):
        self.handed.append((action.label, report))
        return self.answers.pop(0) if self.answers else None


class RefusesLabels(FakeExecutor):
    """Decision 045's executor as seen by the loop: steps with a label in `bad` are infeasible (out of reach)."""

    def __init__(self, bad):
        super().__init__()
        self.bad = set(bad)
        self.planned = []

    def plan(self, action, start):
        self.planned.append(action.label)
        p = super().plan(action, start)
        if action.label in self.bad:
            return MO.StepPlan(False, [], p.arms, {"reason": "ik", "arm": "left", "stage": "pick"})
        return p


def steps_jsonl(tmp_path):
    import json

    return [json.loads(l) for l in (tmp_path / "trial" / "steps.jsonl").read_text().splitlines()]


def test_a_replanned_step_logs_the_action_that_ran_and_keeps_the_refused_one(tmp_path):
    """Review round 4, required change: after decision 045's hook answered an infeasible step with a feasible one, the
    step record still named the refused action as the step's action (it was set once, before planning), so steps.jsonl
    logged 'first' for a step that ran 'second', and the second's pick, place and yaw were nowhere. The record's
    `action` is now the action that ran; each refused action is kept, whole, in `actions_refused`, in the order of
    `infeasible_reports`."""
    second = step_for("second", -0.05)
    pol = Replanner([second])
    ex = RefusesLabels({"first"})
    lp, fleet, twin = make(tmp_path, policy=pol, executor=ex)
    v = lp.run()
    lp.join_threads()
    assert v.reason == "done" and v.steps == 1
    assert ex.planned == ["first", "second"]
    assert [h[0] for h in pol.handed] == ["first"]
    assert len(twin.runs) == 3  # the second step ran (three programs)
    for rec in (lp.steps[0], steps_jsonl(tmp_path)[0]):
        assert rec["action"] == second.to_dict()
        assert rec["action"]["arms"]["left"]["pick"] == [-0.05, -0.15]
        assert rec["actions_refused"] == [step_for("first", -0.10).to_dict()]
        assert [r["label"] for r in rec["infeasible_reports"]] == ["first"]
        assert [r["label"] for r in rec["replans"]] == ["second"] and rec["replans"][0]["ok"]


def test_each_refused_action_is_kept_in_order_when_the_hook_answers_twice(tmp_path):
    second, third = step_for("second", -0.05), step_for("third", 0.0)
    pol = Replanner([second, third])
    ex = RefusesLabels({"first", "second"})
    lp, fleet, twin = make(tmp_path, policy=pol, executor=ex)
    v = lp.run()
    assert v.reason == "done" and ex.planned == ["first", "second", "third"]
    rec = steps_jsonl(tmp_path)[0]
    assert rec["action"] == third.to_dict()
    assert [a["label"] for a in rec["actions_refused"]] == ["first", "second"]
    assert rec["actions_refused"][1] == second.to_dict()
    assert [r["label"] for r in rec["infeasible_reports"]] == ["first", "second"]


def test_a_hook_that_answers_done_logs_the_done_and_the_refused_step(tmp_path):
    pol = Replanner([done("gave_up")])
    lp, fleet, twin = make(tmp_path, policy=pol, executor=RefusesLabels({"first"}))
    v = lp.run()
    assert v.reason == "done" and v.steps == 0 and v.detail["label"] == "gave_up" and not twin.runs
    rec = steps_jsonl(tmp_path)[0]
    assert rec["action"] == done("gave_up").to_dict()
    assert rec["actions_refused"] == [step_for("first", -0.10).to_dict()]


def test_an_infeasible_stop_logs_the_refused_action_as_the_steps_action(tmp_path):
    """No answer from the hook (None): the step stops on the action it refused, which stays the record's action and is
    the one refused action."""
    pol = Replanner([])
    lp, fleet, twin = make(tmp_path, policy=pol, executor=RefusesLabels({"first"}))
    v = lp.run()
    assert v.reason == "infeasible" and not twin.runs and fleet.requests[-1] == "stop"
    rec = steps_jsonl(tmp_path)[0]
    first = step_for("first", -0.10).to_dict()
    assert rec["action"] == first and rec["actions_refused"] == [first]


def test_a_step_planned_at_once_has_no_refused_actions(tmp_path):
    lp, *_ = make(tmp_path)
    lp.run()
    assert all("actions_refused" not in r for r in steps_jsonl(tmp_path))


# ---------------------------------------------------------------------------
# Review round 5 (PR #36)
# ---------------------------------------------------------------------------


class ScoopFirst(Replanner):
    """A drop-in student whose first step is a scoop; its hook answers each report with the next of `answers`."""

    name = "scoop-first"

    def act(self, obs):
        return Scoop().act(obs) if obs.step == 0 else done("finished")


def test_a_scoop_goes_to_the_policys_hook_and_its_pinch_answer_runs(tmp_path):
    """Review round 5, required change: the loop planned the first attempt with `self.ex.plan`, so a drop-in student's
    first-choice scoop raised NotImplementedError and ended the trial as `error` with estopAll, never reaching its hook.
    Decision 045's rule (section 5; `episode.plan_step`, as its episode loop plans every step) makes a scoop an
    infeasible step with the reason `unsupported`, handed to the policy's `step_infeasible`; the pinch it answers with
    runs as the step."""
    pinch = step_for("pinch", -0.05)
    pol = ScoopFirst([pinch])
    ex = PinchOnly()
    lp, fleet, twin = make(tmp_path, policy=pol, executor=ex)
    v = lp.run()
    lp.join_threads()
    assert v.reason == "done" and v.steps == 1
    assert [(lab, r["reason"]) for lab, r in pol.handed] == [("scoop", "unsupported")]
    assert ex.planned == ["pinch"]  # the executor never saw the scoop
    assert len(twin.runs) == 3 and "estop" not in fleet.requests
    rec = steps_jsonl(tmp_path)[0]
    assert rec["action"] == pinch.to_dict()
    assert rec["actions_refused"] == [Scoop().act(None).to_dict()]
    assert [(r["label"], r["reason"]) for r in rec["infeasible_reports"]] == [("scoop", "unsupported")]
    assert [r["label"] for r in rec["replans"]] == ["pinch"] and rec["replans"][0]["ok"]


@pytest.mark.parametrize("policy", ["stand_in_hook", "no_answer"])
def test_a_scoop_with_no_answer_ends_infeasible_with_stopAll(tmp_path, policy):
    """A scoop the policy's hook does not answer (None) stops the step as any infeasible step does: the `infeasible`
    verdict on the `unsupported` report, stopAll (not estopAll), and no program for the twin."""
    pol = Scoop() if policy == "stand_in_hook" else ScoopFirst([])
    ex = PinchOnly()
    lp, fleet, twin = make(tmp_path, policy=pol, executor=ex)
    v = lp.run()
    lp.join_threads()
    assert v.reason == "infeasible" and v.steps == 0
    assert v.detail["report"]["reason"] == "unsupported" and v.detail["report"]["stage"] == "scoop"
    assert fleet.requests[-1] == "stop" and "estop" not in fleet.requests
    assert not twin.runs and ex.planned == []
    rec = steps_jsonl(tmp_path)[0]
    assert rec["action"]["label"] == "scoop" and [a["label"] for a in rec["actions_refused"]] == ["scoop"]
    if policy == "no_answer":
        assert [(lab, r["reason"]) for lab, r in pol.handed] == [("scoop", "unsupported")]


def test_a_scoop_first_and_a_scoop_answer_meet_the_same_rule(tmp_path):
    """The reviewer's second probe: a scoop given as the hook's answer to another refusal was already planned through
    `plan_step` (inside `replan_infeasible`) and handed back as `unsupported`. Pinned here: both paths report the same
    way."""
    pol = Replanner([Scoop().act(None)])
    ex = RefusesLabels({"first"})
    lp, fleet, twin = make(tmp_path, policy=pol, executor=ex)
    v = lp.run()
    assert v.reason == "infeasible" and fleet.requests[-1] == "stop"
    assert [(lab, r["reason"]) for lab, r in pol.handed] == [("first", "ik"), ("scoop", "unsupported")]
    assert ex.planned == ["first"]
