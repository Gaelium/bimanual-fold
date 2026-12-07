"""Spec 9 E4's real loop as a state machine (real/loop/loop.py; decision 046), with fake camera, fleet, twin and
executor: every primitive is followed by the readback barrier, a fault anywhere stops it with no further primitive,
a lost camera stops it safely, and it ends at done or at spec 1's 12-step limit."""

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
from training.expert.primitive import ARMS, MAX_STEPS, Action, ArmAction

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
    def __init__(self, lose_at=None):
        self.k = 0
        self.lose_at = lose_at
        self.calls = []

    def observe(self, include=("grid",), **kw):
        self.calls.append(tuple(include))
        if self.lose_at is not None and self.k >= self.lose_at:
            raise CameraLost("ConnectionClosedError: no close frame received or sent")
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

    def push(self, ev):
        ev = {**ev, "t_mono": time.monotonic()}
        for cb in list(self.listeners):
            cb(ev)

    def request(self, op, timeout_s=30.0, **fields):
        self.requests.append(op)
        if op == "feedback":
            return {"ok": True, "arms": {a: {"radians": PARK7[a], "readings": [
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
    """Runs a program instantly; markers reach the listeners; `fault_at` names a marker at which a fault arrives."""

    def __init__(self, fleet, fault_at=None):
        self.fleet = fleet
        self.fault_at = fault_at
        self.marker_listeners = []
        self.runs = []
        self._abort = False

    def run(self, program):
        self._abort = False
        self.runs.append(program)
        tl = []
        for item in program:
            if self._abort:
                tl[-1]["aborted"] = True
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
    lp, fleet, twin = make(tmp_path)
    v = lp.run()
    lp.join_threads()
    assert v.reason == "done" and v.steps == 2
    assert len(twin.runs) == 2
    ops = [o for o in fleet.requests if o in ("barrier", "stop", "estop")]
    assert ops == ["barrier", "barrier", "stop"]
    # each primitive ends before its barrier starts, and the next primitive after the barrier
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
    assert len(twin.runs) == 1
    tl_names = [n for n in (getattr(i, "name", "") for i in twin.runs[0])]
    assert lp.steps[0]["aborted"]
    assert "barrier" not in fleet.requests  # no barrier after a fault, and no stop either: the fleet already halted
    assert "stop" not in fleet.requests and "estop" not in fleet.requests
    assert "s0:carry" in tl_names


def test_a_fault_during_the_barrier_stops_the_loop(tmp_path):
    fleet = FakeFleet(barrier_result={"ok": False, "failure": "fault", "error": "safety estop on right arm"})
    fleet.on_barrier = lambda: fleet.push({"event": "fault", "armId": "right", "kind": "disconnect", "reason": "x"})
    lp, fleet, twin = make(tmp_path, fleet=fleet)
    v = lp.run()
    assert v.reason == "fault" and v.detail["fault"]["armId"] == "right"
    assert len(twin.runs) == 1 and fleet.requests.count("barrier") == 1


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
    assert len(twin.runs) == 1


def test_a_lost_camera_stops_both_arms_and_the_loop(tmp_path):
    lp, fleet, twin = make(tmp_path, camera=FakeCamera(lose_at=1))
    v = lp.run()
    assert v.reason == "camera_lost" and v.steps == 1
    assert len(twin.runs) == 1 and fleet.requests[-1] == "stop"


def test_a_barrier_timeout_without_a_fault_estops_both_arms(tmp_path):
    fleet = FakeFleet(barrier_result={"ok": False, "failure": "timeout", "elapsedMs": 3000, "polls": 30, "arms": []})
    lp, fleet, twin = make(tmp_path, fleet=fleet)
    v = lp.run()
    assert v.reason == "barrier_failed" and fleet.requests[-1] == "estop"
    assert len(twin.runs) == 1


def test_the_loop_stops_at_spec_1s_twelve_steps(tmp_path):
    lp, fleet, twin = make(tmp_path, policy=Forever())
    v = lp.run()
    assert v.reason == "step_limit" and v.steps == MAX_STEPS
    assert len(twin.runs) == MAX_STEPS and fleet.requests.count("barrier") == MAX_STEPS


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
