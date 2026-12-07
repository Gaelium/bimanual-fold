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
    steps = [{"step": 0, "observe": {}, "t_execute": [1, 2], "barrier": {"ok": True}},
             {"step": 1, "observe": {}, "t_execute": [3, 4], "barrier": {"ok": True}},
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
