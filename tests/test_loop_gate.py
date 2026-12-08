"""The readiness gate's case list and its pre-registered criteria (real/loop/gate.py; docs/studies/e4-readiness.md)."""

from __future__ import annotations

from real.loop import bridges as B
from real.loop import gate as G


def test_the_case_matrix_is_every_fault_kind_on_each_arm_at_three_points_plus_the_camera():
    cs = G.cases("faults")
    faults = [c for c in cs if c.part == "fault"]
    assert len(faults) == len(B.FAULT_KINDS) * 2 * 3 == 48
    assert {(c.kind, c.arm, c.point) for c in faults} == {(k, a, p) for k in B.FAULT_KINDS for a in B.ARMS
                                                          for p in G.FAULT_POINTS}
    assert [c.name for c in cs if c.part == "camera"] == list(G.CAMERA_CASES)
    assert len(G.cases("e2e")) == G.E2E_TRIALS >= 1
    assert len({c.name for c in cs}) == len(cs)


def test_the_triggers_are_the_pre_registered_loop_points():
    by = {(c.kind, c.arm, c.point): c for c in G.cases("faults") if c.part == "fault"}
    assert by[("thermal", "left", "stream")].trigger() == ("marker:s0:carry", 0)
    assert by[("thermal", "right", "stream")].trigger() == ("marker:s1:carry", 1)
    assert by[("hang", "right", "barrier")].trigger() == ("barrier", 0)
    assert by[("kill", "left", "observe")].trigger() == ("observe", 1)
    cam = {c.name: c for c in G.cases("faults") if c.part == "camera"}
    assert cam["camera_during_stream"].trigger() == ("marker:s0:carry", 0)
    assert cam["camera_at_observe"].trigger() == ("observe", 1)
    assert G.Case("e2e-1", "e2e").trigger() is None


def trial(**k):
    base = {"verdict": {"reason": "fault", "steps": 1, "detail": {}}, "fault": {"armId": "left", "kind": "thermal"},
            "t_fault": 10.0, "t_injected": 8.0, "primitive_starts": [1.0, 9.0], "steps": [],
            "logs": {"trial_json": True, "bridge_logs": True}, "latched_during": "step 1 execute"}
    base.update(k)
    return base


def test_a_fault_case_passes_only_with_the_stop_the_verdict_and_no_primitive_after_the_latch():
    c = G.Case("thermal-left-stream", "fault", "thermal", "left", "stream", 0)
    ok = G.evaluate_fault(c, trial(), {"stop_ok": True})
    assert ok["pass"] and ok["primitives_started_after_injection"] == 1 and ok["injected_to_latch_ms"] == 2000.0
    assert ok["latched"]["on_faulted_arm"] and ok["latched"]["expected_kind"] == "thermal"
    assert not G.evaluate_fault(c, trial(), {"stop_ok": False})["pass"]
    late = G.evaluate_fault(c, trial(primitive_starts=[1.0, 11.0]), {"stop_ok": True})
    assert not late["pass"] and not late["checks"]["no_primitive_after_the_fault"]
    assert not G.evaluate_fault(c, trial(verdict={"reason": "done", "steps": 2}), {"stop_ok": True})["pass"]
    assert not G.evaluate_fault(c, trial(t_injected=None), {"stop_ok": True})["pass"]
    assert not G.evaluate_fault(c, trial(t_fault=None, fault=None), {"stop_ok": True})["pass"]


def test_an_e2e_trial_needs_done_every_barrier_and_complete_logs():
    # review round 1: a primitive's record carries its two arrive barriers too (protocol 1.8)
    arrive = [{"gate": "before_close", "result": {"ok": True}}, {"gate": "before_release", "result": {"ok": True}}]
    steps = [{"step": 0, "observe": {}, "t_execute": [1, 2], "barrier": {"ok": True}, "arrive_barriers": arrive},
             {"step": 1, "observe": {}, "t_execute": [3, 4], "barrier": {"ok": True}, "arrive_barriers": arrive},
             {"step": 2, "observe": {}}]
    logs = {"camera_frames": 3, "camera_grids": 3, "steps_lines": 3, "feedback_after_close": 2,
            "feedback_after_release": 2, "twin_rows": 100, "final_photo": True, "bridge_logs": True, "dropped_lines": {},
            "trial_json": True}
    t = {"verdict": {"reason": "done", "steps": 2}, "steps": steps, "logs": logs, "observations": 3, "fault": None}
    assert G.evaluate_e2e(t)["pass"]
    bad = dict(t, steps=[dict(steps[0], barrier={"ok": False}), *steps[1:]])
    assert not G.evaluate_e2e(bad)["checks"]["every_primitive_passed_the_barrier"]
    assert not G.evaluate_e2e(dict(t, logs=dict(logs, camera_frames=2)))["checks"]["logs_complete"]
    assert not G.evaluate_e2e(dict(t, logs=dict(logs, dropped_lines={"events": 1})))["pass"]
    assert not G.evaluate_e2e(dict(t, verdict={"reason": "fault", "steps": 1}))["pass"]


def test_a_lost_camera_case_needs_both_arms_off_and_nothing_after():
    t = trial(verdict={"reason": "camera_lost", "steps": 1, "detail": {"t": 10.0}}, fault=None, t_fault=None,
              primitive_starts=[1.0])
    ev = G.evaluate_camera(t, {"left": 10.2, "right": 10.25})
    assert ev["pass"] and ev["torque_off_after_detection_ms"] == {"left": 200.0, "right": 250.0}
    assert not G.evaluate_camera(t, {"left": 10.2, "right": None})["pass"]
    assert not G.evaluate_camera(dict(t, primitive_starts=[1.0, 10.5]), {"left": 10.2, "right": 10.25})["pass"]


def test_phase_lookup():
    t = {"steps": [{"step": 0, "observe": {"t_observe": [0.0, 1.0]}, "t_plan": [1.1, 2.0], "t_execute": [2.0, 8.0],
                    "t_barrier": [8.0, 8.3]}]}
    assert G.phase_at(t, 5.0) == "step 0 execute"
    assert G.phase_at(t, 8.1) == "step 0 barrier"
    assert G.phase_at(t, 9.0) == "between phases"
    assert G.phase_at(t, None) is None


# ---------------------------------------------------------------------------
# Review round 1 (PR #36)
# ---------------------------------------------------------------------------

def _e2e(steps):
    logs = {"camera_frames": 3, "camera_grids": 3, "steps_lines": 3, "feedback_after_close": 2,
            "feedback_after_release": 2, "twin_rows": 100, "final_photo": True, "bridge_logs": True, "dropped_lines": {},
            "trial_json": True}
    return {"verdict": {"reason": "done", "steps": 2}, "steps": steps, "logs": logs, "observations": 3, "fault": None}


def _ok_step(k, **extra):
    return {"step": k, "observe": {}, "t_execute": [1, 2], "barrier": {"ok": True}, "aborted": False,
            "arrive_barriers": [{"gate": "before_close", "result": {"ok": True}},
                                {"gate": "before_release", "result": {"ok": True}}], **extra}


def test_an_e2e_trial_with_an_aborted_primitive_fails():
    """Review item 3: criterion (a) needs every primitive complete; an aborted one used to pass."""
    good = _e2e([_ok_step(0), _ok_step(1), {"step": 2, "observe": {}}])
    assert G.evaluate_e2e(good)["pass"]
    bad = _e2e([_ok_step(0, aborted=True), _ok_step(1), {"step": 2, "observe": {}}])
    ev = G.evaluate_e2e(bad)
    assert not ev["pass"] and not ev["checks"]["no_aborted_primitive"]


def test_an_e2e_trial_needs_every_arrive_barrier_too():
    s = _ok_step(0)
    s["arrive_barriers"][1]["result"] = {"ok": False, "failure": "timeout"}
    ev = G.evaluate_e2e(_e2e([s, _ok_step(1), {"step": 2, "observe": {}}]))
    assert not ev["pass"] and not ev["checks"]["every_primitive_passed_the_barrier"]
    missing = _ok_step(0, arrive_barriers=[])
    assert not G.evaluate_e2e(_e2e([missing, _ok_step(1), {"step": 2, "observe": {}}]))["pass"]


def test_phase_lookup_names_the_arrive_barriers_the_settle_and_a_last_observe():
    t = {"steps": [{"step": 0, "observe": {"t_observe": [0.0, 1.0]}, "t_policy": [1.0, 1.1], "t_plan": [1.1, 2.0],
                    "t_execute": [2.0, 8.0], "arrive_barriers": [{"gate": "before_close", "t": [3.0, 3.5]},
                                                                 {"gate": "before_release", "t": [5.0, 5.4]}],
                    "t_barrier": [8.0, 8.3], "t_settle": [8.3, 8.5]},
                   {"step": 1, "observe": {"t_observe": [8.5, 9.5]}}]}
    assert G.phase_at(t, 3.2) == "step 0 barrier before close"
    assert G.phase_at(t, 5.1) == "step 0 barrier before release"
    assert G.phase_at(t, 4.0) == "step 0 execute"
    assert G.phase_at(t, 1.05) == "step 0 plan"
    assert G.phase_at(t, 8.4) == "step 0 settle"
    assert G.phase_at(t, 9.0) == "step 1 observe"


def test_pmset_sleeps_are_read_from_the_event_column(monkeypatch):
    """Suggestion: 'Video Wake Lock' assertions and 'Wake Requests' are not sleeps or wakes."""
    import datetime as dt
    import types

    log = "\n".join([
        "2026-12-06 12:20:13 -0500 Sleep               \tEntering Sleep state due to 'Software Sleep pid=1':",
        "2026-12-06 12:20:20 -0500 Assertions          \tPID 1(Chrome) Created NoDisplaySleepAssertion \"Video Wake Lock\"",
        "2026-12-06 12:21:05 -0500 Wake Requests       \t[process=dasd request=SleepService deltaSecs=951]",
        "2026-12-06 12:40:31 -0500 DarkWake            \tDarkWake from Deep Idle [CDNP] : due to rtc/Maintenance",
        "2026-12-06 13:10:00 -0500 Wake                \tWake from Deep Idle [CDNVA] : due to lid",
        "2026-12-06 14:00:00 -0500 Assertions          \tPID 2(x) Released NoDisplaySleepAssertion \"Video Wake Lock\"",
    ])
    monkeypatch.setattr(G.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout=log))
    hits = G.sleeps_between(dt.datetime(2026, 12, 6, 12, 0), dt.datetime(2026, 12, 6, 15, 0))
    assert [h.split()[3] for h in hits] == ["Sleep", "DarkWake", "Wake"]
    assert G.sleeps_between(dt.datetime(2026, 12, 6, 13, 30), dt.datetime(2026, 12, 6, 15, 0)) == []


def test_bridges_start_one_at_a_time_and_a_failed_start_stops_the_started_ones():
    """Suggestion: a right bridge that failed to start used to orphan the left one."""
    started, stopped = [], []

    class Br:
        def __init__(self, arm):
            self.arm = arm

        def stop(self):
            stopped.append(self.arm)

    def start(arm):
        if arm == "right":
            raise RuntimeError("no pairing code")
        started.append(arm)
        return Br(arm)

    out: dict = {}
    import pytest

    with pytest.raises(RuntimeError):
        G.start_bridges(start, out)
    assert started == ["left"] and stopped == ["left"] and out == {}
    ok = G.start_bridges(lambda a: Br(a), {})
    assert list(ok) == ["left", "right"]


def test_the_arm_port_sent_to_the_runner_is_the_one_checked():
    """Review round 2, suggestion 3: the refusal used to check a hard-coded dict while the runner set its own hard-coded
    'mock'. The setup's arms now carry the port from one config (gate.ARM_PORT), checked on the value sent, and the
    runner sets each store's port from it and refuses anything but 'mock' itself."""
    import types
    from pathlib import Path

    import pytest

    from real.loop import safety

    br = {a: types.SimpleNamespace(port=5400 + i, code=f"code-{a}") for i, a in enumerate(B.ARMS)}
    arms = G.arm_setup(br)
    assert [x["id"] for x in arms] == list(B.ARMS) and {x["port"] for x in arms} == {G.ARM_PORT} == {"mock"}
    assert [x["pairingCode"] for x in arms] == [f"code-{a}" for a in B.ARMS]
    for bad in ("/dev/tty.usbserial-1", "/dev/cu.usbmodem1", "COM3", ""):
        with pytest.raises(safety.SafetyError):
            G.arm_setup(br, port=bad)
    ts = (Path(G.__file__).resolve().parent / "node" / "fleet.loop.ts").read_text()
    assert "setPort(a.port)" in ts and "setPort('mock')" not in ts
    assert "a.port !== 'mock'" in ts  # the runner's own refusal, before any store is touched


# ---------------------------------------------------------------------------
# Review round 5 (PR #36), suggestion 1
# ---------------------------------------------------------------------------


def test_a_fault_case_fails_if_the_fleet_latched_the_other_arm_or_an_unexpected_kind():
    """`evaluate_fault` reported which arm and kind latched but did not check them."""
    c = G.Case("kill-left-stream", "fault", "kill", "left", "stream", 0)
    ok = G.evaluate_fault(c, trial(fault={"armId": "left", "kind": "disconnect"}), {"stop_ok": True})
    assert ok["pass"] and ok["checks"]["latched_on_the_faulted_arm"] and ok["checks"]["latched_kind_as_expected"]
    other = G.evaluate_fault(c, trial(fault={"armId": "right", "kind": "disconnect"}), {"stop_ok": True})
    assert not other["pass"] and not other["checks"]["latched_on_the_faulted_arm"]
    kind = G.evaluate_fault(c, trial(fault={"armId": "left", "kind": "command"}), {"stop_ok": True})
    assert not kind["pass"] and not kind["checks"]["latched_kind_as_expected"]


def _ev(t, event, **k):
    return {"t": t, "event": event, **k}


def test_the_fault_timing_is_checked_against_the_injection():
    c = G.Case("thermal-left-stream", "fault", "thermal", "left", "stream", 0)
    events = {"left": [_ev(0.0, "torque", on=True), _ev(9.0, "fault", faults={"thermal": "all"}),
                       _ev(10.0, "torque", on=False)],
              "right": [_ev(0.0, "torque", on=True), _ev(10.001, "torque", on=False)]}
    assert G.fault_timing(c, trial(t_injected=8.0), events)["stop_ok"]
    assert not G.fault_timing(c, trial(t_injected=10.0005), events)["stop_ok"]


def test_a_recorded_case_is_re_evaluated_from_its_logs_with_the_current_checks(tmp_path):
    """`reevaluate` reads a case's trial.json and the mocks' event logs as they stood at its snapshot (events after it
    are the teardown's, not the stop being measured) and applies the current checks."""
    import json

    c = G.Case("thermal-left-stream", "fault", "thermal", "left", "stream", 0)
    t = trial(case={"name": c.name, "part": c.part, "kind": c.kind, "arm": c.arm, "point": c.point, "step": c.step},
              t_snapshot=12.0)
    (tmp_path / "trial.json").write_text(json.dumps(t))
    left = [_ev(0.0, "torque", on=True), _ev(9.0, "fault", faults={"thermal": "all"}), _ev(10.0, "torque", on=False)]
    right = [_ev(0.0, "torque", on=True), _ev(10.001, "torque", on=False)]
    for arm, evs in (("left", left), ("right", right)):
        (tmp_path / f"{arm}-events.jsonl").write_text("\n".join(json.dumps(e) for e in evs) + "\n")
    r = G.reevaluate(tmp_path)
    assert r["evaluation"]["pass"] and r["timing"]["stop_ok"] and abs(r["timing"]["spread_ms"] - 1.0) < 1e-6
    # an off after the snapshot does not count (a frozen bridge resumed at teardown)
    (tmp_path / "right-events.jsonl").write_text(json.dumps(_ev(0.0, "torque", on=True)) + "\n"
                                                 + json.dumps(_ev(13.0, "torque", on=False)) + "\n")
    r2 = G.reevaluate(tmp_path)
    assert not r2["evaluation"]["pass"] and r2["timing"]["other_off_t"] is None


def test_the_reevaluate_command_reports_each_recorded_verdict_against_the_current_checks(tmp_path, capsys):
    import json

    c = G.Case("thermal-left-stream", "fault", "thermal", "left", "stream", 0)
    case = {"name": c.name, "part": c.part, "kind": c.kind, "arm": c.arm, "point": c.point, "step": c.step}
    left = [_ev(0.0, "torque", on=True), _ev(10.0, "torque", on=False)]
    right = [_ev(0.0, "torque", on=True), _ev(10.001, "torque", on=False)]
    for name, fault in (("a", {"armId": "left", "kind": "thermal"}), ("b", {"armId": "right", "kind": "thermal"})):
        d = tmp_path / name
        d.mkdir()
        t = trial(case=case, t_snapshot=12.0, fault=fault, evaluation={"pass": True})
        (d / "trial.json").write_text(json.dumps(t))
        for arm, evs in (("left", left), ("right", right)):
            (d / f"{arm}-events.jsonl").write_text("\n".join(json.dumps(e) for e in evs) + "\n")
    assert G.main(["reevaluate", str(tmp_path)]) == 1  # case b latched the other arm: its verdict differs
    out = json.loads(capsys.readouterr().out)
    assert out["cases"] == 2 and out["same_verdict"] == 1 and out["pass"] == 1
    assert [r["case"] for r in out["differs"]] == ["b"]
    assert out["differs"][0]["failed_checks"] == ["latched_on_the_faulted_arm"]


def test_the_loop_configs_request_timeout_is_passed_to_the_camera_client(tmp_path, monkeypatch):
    """PR #36's review: `LoopConfig.request_timeout_s` was recorded in every trial's and run's config (30 s) and used
    nowhere; the camera client timed out at CameraService's own 10 s. `run_trial` now passes it to the camera client
    as its per-request timeout. The trial stops at the camera here: nothing else starts (no bridge, runner or twin)."""
    import real.loop.camera as CAM
    from real.loop.loop import LoopConfig

    seen: dict = {}

    class NoService:
        def __init__(self, *a, **k):
            seen.update(k)
            raise RuntimeError("test: no camera service")

    monkeypatch.setattr(CAM, "CameraService", NoService)
    monkeypatch.setattr(G, "bridge_python", lambda rs_dir: "python")
    monkeypatch.setattr(G, "start_bridges", lambda start, bridges: bridges)
    monkeypatch.setattr(G, "SETTLE_AFTER_STOP_S", 0.0)
    cfg = LoopConfig(request_timeout_s=7.5)
    t = G.run_trial(G.Case("e2e-1", "e2e"), tmp_path / "stream", tmp_path / "trial", tmp_path, None, 1000, cfg)
    assert seen.get("client_timeout_s") == 7.5
    assert t["loop_config"]["request_timeout_s"] == 7.5
    assert t["verdict"]["reason"] == "error" and "test: no camera service" in t["verdict"]["detail"]["error"]
    assert not t["evaluation"]["pass"]


def test_the_default_request_timeout_is_the_camera_timeout_the_recorded_gate_runs_used():
    """The recorded gate runs (20261207-080503-E-e4-gate-e2e, 20261207-080714-E-e4-gate-faults) ran the camera client
    at CameraService's default, 10 s, while their config recorded 30.0. The default is now that 10 s, so passing it
    through changes no timeout."""
    import inspect

    from real.loop.camera import CameraService
    from real.loop.loop import LoopConfig

    assert inspect.signature(CameraService).parameters["client_timeout_s"].default == 10.0
    assert LoopConfig().request_timeout_s == 10.0
