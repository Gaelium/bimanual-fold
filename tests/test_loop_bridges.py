"""The drill's stop timing on the mocks' event logs (real/loop/bridges.py; decision 039's measurement, decision 046)."""

from __future__ import annotations

import json
from pathlib import Path

from real.loop import bridges as B


def ev(t, event, **k):
    return {"t": t, "event": event, **k}


def stream(t0, t1, dt=0.025):
    out, t = [], t0
    while t < t1:
        out.append(ev(round(t, 4), "write", n=7))
        t += dt
    return out


def test_torque_off_is_the_first_off_after_the_last_on():
    e = [ev(0.0, "torque", on=True), ev(1.0, "torque", on=False), ev(2.0, "torque", on=True), ev(3.0, "write"),
         ev(4.0, "torque", on=False), ev(5.0, "torque", on=False)]
    assert B.torque_off(e) == 4.0
    assert B.torque_off(e[:4]) is None
    assert B.torque_off([]) is None
    assert B.torque_on_at(e) == 2.0


def test_a_thermal_fault_is_timed_between_the_two_arms_offs():
    left = [ev(0.0, "torque", on=True), *stream(0.0, 2.0), ev(1.0, "fault", faults={"thermal": "all"}),
            ev(3.1, "torque", on=False)]
    right = [ev(0.0, "torque", on=True), *stream(0.0, 3.1), ev(3.1015, "torque", on=False)]
    t = B.stop_timing("thermal", "left", {"left": left, "right": right})
    assert t["spread_ms"] == 1.5 and t["stop_ok"]
    assert t["detection_ms"] == 2100.0
    assert not t["faulted_kept_torque"]


def test_a_killed_bridge_is_timed_from_its_last_write_and_keeps_torque():
    left = [ev(0.0, "torque", on=True), *stream(0.0, 2.0)]
    last = left[-1]["t"]
    right = [ev(0.0, "torque", on=True), *stream(0.0, 2.0), ev(last + 0.017, "torque", on=False)]
    t = B.stop_timing("kill", "left", {"left": left, "right": right})
    assert abs(t["spread_ms"] - 17.0) < 1e-6 and t["stop_ok"]
    assert t["faulted_kept_torque"] and not t["faulted_can_be_cut"]


def test_a_hung_bus_is_timed_from_the_moment_the_mock_applied_it():
    right = [ev(0.0, "torque", on=True), *stream(0.0, 1.0), ev(1.0, "fault", faults={"hang": "all"}),
             ev(1.0, "bus_hang", op="write_positions")]
    left = [ev(0.0, "torque", on=True), *stream(0.0, 1.35), ev(1.353, "torque", on=False)]
    t = B.stop_timing("hang", "right", {"left": left, "right": right})
    assert abs(t["spread_ms"] - 353.0) < 1e-6 and t["stop_ok"]


def test_a_stop_past_700_ms_or_a_missing_stop_fails():
    left = [ev(0.0, "torque", on=True), ev(1.0, "torque", on=False)]
    right = [ev(0.0, "torque", on=True), ev(1.75, "torque", on=False)]
    assert not B.stop_timing("overload", "left", {"left": left, "right": right})["stop_ok"]
    right_never = [ev(0.0, "torque", on=True)]
    t = B.stop_timing("overload", "left", {"left": left, "right": right_never})
    assert t["spread_ms"] is None and not t["stop_ok"]


def test_a_fault_that_can_be_cut_must_cut_both_and_one_that_cannot_must_not_be_claimed():
    # a disconnect: both arms must be off
    left = [ev(0.0, "torque", on=True)]
    right = [ev(0.0, "torque", on=True), ev(1.0, "torque", on=False)]
    assert not B.stop_timing("disconnect", "left", {"left": left, "right": right})["stop_ok"]
    # a buserror whose arm somehow logged a torque-off is not the expected case either
    left2 = [ev(0.0, "torque", on=True), ev(0.5, "fault", faults={"buserror": "all"}), ev(0.6, "torque", on=False)]
    right2 = [ev(0.0, "torque", on=True), ev(0.501, "torque", on=False)]
    assert not B.stop_timing("buserror", "left", {"left": left2, "right": right2})["stop_ok"]


def test_writes_after_a_torque_off_are_counted():
    left = [ev(0.0, "torque", on=True), ev(1.0, "torque", on=False), ev(1.1, "write")]
    right = [ev(0.0, "torque", on=True), ev(1.0005, "torque", on=False)]
    t = B.stop_timing("thermal", "right", {"left": left, "right": right})
    assert t["writes_after_off"] == {"left": 1, "right": 0}


def test_write_gaps_and_event_files(tmp_path):
    e = [ev(1.0, "write"), ev(1.025, "write"), ev(1.3, "write")]
    assert abs(B.max_write_gap_ms(e, 1.0, 1.31) - 275.0) < 1e-6
    p = tmp_path / "x.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in e) + "\n{\"t\": 2.0, \"ev")  # a half-written last line
    assert len(B.read_events(p)) == 3
    assert B.fault_applied([ev(0.1, "fault", faults={}), ev(0.2, "fault", faults={"hang": "all"})]) == 0.2


def test_bridge_commands_go_through_the_safety_check(tmp_path):
    cmd = B.bridge_command("py", 5401, tmp_path / "f.json", tmp_path / "e.jsonl")
    assert "--mock" in cmd and cmd[cmd.index("--watchdog-ms") + 1] == "450"
    import pytest

    from real.loop.safety import SafetyError

    with pytest.raises(SafetyError):
        B.bridge_command("py", 5401, tmp_path / "f.json", tmp_path / "e.jsonl", extra=("--torque-limit", "0.9"))


def test_a_relative_case_folder_reaches_the_bridge_as_an_absolute_path(tmp_path, monkeypatch):
    """Found in review round 4's smoke: the bridge runs with robot-sim's bridge package as its working folder, so a
    relative case folder (a smoke's relative `--out`) gave it fault-file and event-log paths it could not open, and
    both arms failed to connect. The paths it is given are now absolute."""
    import io

    seen = {}

    class FakeProc:
        def __init__(self, cmd, cwd=None, **kw):
            seen["cmd"], seen["cwd"] = cmd, cwd
            self.stdout = io.StringIO("[bridge] pairing code: ABC123\n[bridge] safety: dead-man 450ms\n")

        def poll(self):
            return None

    monkeypatch.setattr(B.subprocess, "Popen", FakeProc)
    monkeypatch.chdir(tmp_path)
    b = B.start_bridge("left", tmp_path / "rs", "py", Path("smoke") / "case", port=5401, timeout_s=5)
    cmd = seen["cmd"]
    for flag, name in (("--mock-fault-file", "left-faults.json"), ("--mock-event-log", "left-events.jsonl")):
        p = Path(cmd[cmd.index(flag) + 1])
        assert p.is_absolute() and p == (tmp_path / "smoke" / "case" / name).resolve()
    assert b.event_log.is_absolute() and b.fault_file.is_absolute()
    assert seen["cwd"] != str(tmp_path)  # the bridge's own folder, not ours


# ---------------------------------------------------------------------------
# Review round 5 (PR #36), suggestion 1: a stop the fault did not cause is not a pass
# ---------------------------------------------------------------------------


def test_a_negative_spread_fails_the_other_arm_off_before_the_reference():
    """`stop_timing` passed a negative spread: the other arm torqued off before the faulted bridge's last write (kill,
    freeze) or before the mock applied the fault (buserror, hang), so its stop came before the fault and was not caused
    by it."""
    left = [ev(0.0, "torque", on=True), *stream(0.0, 2.0)]
    right = [ev(0.0, "torque", on=True), *stream(0.0, 1.0), ev(1.0, "torque", on=False)]
    t = B.stop_timing("kill", "left", {"left": left, "right": right})
    assert t["spread_ms"] < 0 and not t["stop_ok"]
    right2 = [ev(0.0, "torque", on=True), *stream(0.0, 1.0), ev(1.0, "fault", faults={"hang": "all"}),
              ev(1.0, "bus_hang", op="write_positions")]
    left2 = [ev(0.0, "torque", on=True), *stream(0.0, 0.6), ev(0.6, "torque", on=False)]
    t2 = B.stop_timing("hang", "right", {"left": left2, "right": right2})
    assert t2["spread_ms"] < 0 and not t2["stop_ok"]


def test_a_torque_off_before_the_injection_fails():
    """Given the injection time, every torque-off timed must follow it (a stop the fault did not cause is not a pass)."""
    left = [ev(0.0, "torque", on=True), *stream(0.0, 2.0), ev(1.0, "fault", faults={"thermal": "all"}),
            ev(3.1, "torque", on=False)]
    right = [ev(0.0, "torque", on=True), *stream(0.0, 3.1), ev(3.1015, "torque", on=False)]
    evs = {"left": left, "right": right}
    ok = B.stop_timing("thermal", "left", evs, t_injected=0.9)
    assert ok["stop_ok"] and ok["offs_after_injection"] is True
    late = B.stop_timing("thermal", "left", evs, t_injected=3.101)  # after the left arm's off, before the right's
    assert not late["stop_ok"] and late["offs_after_injection"] is False
    assert B.stop_timing("thermal", "left", evs)["offs_after_injection"] is None  # not given: not checked
    # a killed bridge keeps torque: only the other arm's off is compared with the injection
    kl = [ev(0.0, "torque", on=True), *stream(0.0, 2.0)]
    last = kl[-1]["t"]
    kr = [ev(0.0, "torque", on=True), *stream(0.0, 2.0), ev(last + 0.017, "torque", on=False)]
    assert B.stop_timing("kill", "left", {"left": kl, "right": kr}, t_injected=last + 0.005)["stop_ok"]
    assert not B.stop_timing("kill", "left", {"left": kl, "right": kr}, t_injected=last + 0.02)["stop_ok"]
