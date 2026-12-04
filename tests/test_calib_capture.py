"""real.calibration.capture: the hardware-session client, against a fake bridge (protocol v3) and, when robot-sim's
bridge and its Python are on this machine, against the bridge itself in --mock mode (no hardware)."""

from __future__ import annotations

import json
import os
import subprocess
import textwrap
from pathlib import Path

import numpy as np
import pytest

from real.calibration import capture as cap
from real.calibration import servo_log as sl
from tools.arm_model import profile_path

REPO = Path(__file__).resolve().parents[1]


class FakeBridge:
    """Answers like robot-sim's bridge: auth first, then ops by reqId; servos follow their goals instantly."""

    def __init__(self, *, protocol=3, start_ticks=None, wobble=0, estop_after_writes=None):
        self.protocol = protocol
        self.out: list[str] = []
        self.sent: list[dict] = []
        self.ticks = dict(start_ticks or {})
        self.wobble = wobble
        self.torque = False
        self.writes = 0
        self.estop_after = estop_after_writes
        self.n_reads = 0

    def send(self, text):
        msg = json.loads(text)
        self.sent.append(msg)
        op, rid = msg["op"], msg["reqId"]
        ok = {"reqId": rid, "ok": True}
        if op == "auth":
            self.out.append(json.dumps({**ok, "bridge": {"version": "fake", "protocolVersion": self.protocol}}))
        elif op == "connect":
            for i in msg["servoIds"]:
                self.ticks.setdefault(i, 2048)
            self.out.append(json.dumps({**ok, "servos": [{"id": i} for i in msg["servoIds"]], "bridge": {"driver": "fake"}}))
        elif op == "read_state":
            self.n_reads += 1
            w = self.wobble if self.n_reads % 2 else 0
            self.out.append(json.dumps({**ok, "servos": [{"id": i, "ticks": self.ticks[i] + w, "load": 0.01} for i in msg["ids"]]}))
        elif op == "write_targets":
            self.writes += 1
            if self.estop_after is not None and self.writes > self.estop_after:
                self.out.append(json.dumps({"event": "safety_estop", "reason": "fake overload"}))
                self.out.append(json.dumps({"reqId": rid, "ok": False, "error": "safety tripped"}))
                return
            for t in msg["targets"]:
                self.ticks[t["id"]] = t["ticks"]
            self.out.append(json.dumps(ok))
        elif op == "set_torque":
            self.torque = bool(msg["enable"])
            self.out.append(json.dumps(ok))
        elif op in ("estop", "disconnect"):
            self.torque = False
            self.out.append(json.dumps(ok))
        else:
            self.out.append(json.dumps({"reqId": rid, "ok": False, "error": f"unknown op {op}"}))

    def recv(self, timeout):
        return self.out.pop(0)

    def close(self):
        pass


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, dt):
        self.t += max(dt, 0.0)


@pytest.fixture(scope="module")
def profile():
    return json.loads(profile_path("left").read_text())


def _present_ticks(profile, q):
    m = sl.mapping_from_profile(profile)
    return {mm["servoId"]: int(sl.rad_to_ticks(v, mm)) for v, mm in zip(q, m)}


def _tiny_plan(profile, q0, joint=2, amp=0.05, dt=0.025):
    names = [j["jointName"] for j in profile["joints"]]
    t, qs = [0.0], [q0.copy()]
    for k in range(1, 9):
        q = q0.copy()
        q[joint] = q0[joint] + amp * min(k, 8 - k) / 4
        t.append(k * dt)
        qs.append(q)
    lim = np.c_[q0 - 0.5, q0 + 0.5]
    return {"t": np.array(t), "q": np.array(qs), "limits": lim, "joint_names": names,
            "segments": [{"joint": names[joint], "segment": "excite", "t_start": 0.0, "t_end": t[-1]}]}


def test_refuses_an_old_bridge():
    with pytest.raises(cap.BridgeError, match="protocol"):
        cap.BridgeClient("ws://unused", "tok", transport=FakeBridge(protocol=2))


def test_touches_keep_torque_off_and_log_still_readings(profile, tmp_path):
    fb = FakeBridge()
    c = cap.BridgeClient("ws://unused", "tok", transport=fb)
    ids = [j["servoId"] for j in profile["joints"]]
    c.connect_bus("fake", 1_000_000, ids, None)
    answers = iter(["", "s", ""])
    out = tmp_path / "touches.jsonl"
    n = cap.run_touches(c, profile, ["P1", "P2", "P3"], out, arm="left", sheet="grid", tool="t",
                        ask=lambda _: next(answers), sleep=lambda _: None)
    assert n == 2
    assert not any(m["op"] == "write_targets" or (m["op"] == "set_torque" and m.get("enable")) for m in fb.sent)
    d = cap.load_touches(out)
    assert set(d["q"]) == {"P1", "P3"} and d["q"]["P1"].shape == (6,)
    assert "tok" not in out.read_text()  # the pairing code is never logged


def test_touch_while_moving_is_not_accepted(profile, tmp_path):
    fb = FakeBridge(wobble=5)
    c = cap.BridgeClient("ws://unused", "tok", transport=fb)
    c.connect_bus("fake", 1_000_000, [j["servoId"] for j in profile["joints"]], None)
    answers = iter(["", "q"])
    n = cap.run_touches(c, profile, ["P1"], tmp_path / "t.jsonl", arm="left", sheet="grid", tool="t",
                        ask=lambda _: next(answers), sleep=lambda _: None)
    assert n == 0
    assert cap.load_touches(tmp_path / "t.jsonl")["q"] == {}


def test_plan_seeds_goals_before_torque_caps_speed_and_logs(profile, tmp_path):
    q0 = np.array([0.0, -0.4, 0.7, 1.1, 0.0, -1.5, 0.3])
    fb = FakeBridge(start_ticks=_present_ticks(profile, q0))
    c = cap.BridgeClient("ws://unused", "tok", transport=fb)
    c.connect_bus("fake", 1_000_000, [j["servoId"] for j in profile["joints"]], None)
    plan = _tiny_plan(profile, q0)
    clk = FakeClock()
    path = tmp_path / "servo.jsonl"
    with sl.ServoLogWriter(path, arm="left", profile=profile, bridge=c.bridge, created="x") as w:
        counts = cap.run_plan(c, profile, plan, w, clock=clk, sleep=clk.sleep, wait_enter=lambda _: True)
    ops = [m["op"] for m in fb.sent]
    first_torque = ops.index("set_torque")
    assert "write_targets" in ops[:first_torque]  # goals = present pose before torque comes on
    assert fb.sent[first_torque]["enable"] is True and not fb.torque  # and torque is off at the end
    writes = [m["targets"] for m in fb.sent if m["op"] == "write_targets"]
    tpr = min(j["ticksPerRadian"] for j in profile["joints"])
    step = max(max(abs(a["ticks"] - b["ticks"]) for a, b in zip(w1, w2)) for w1, w2 in zip(writes, writes[1:]))
    assert step <= cap.MAX_SPEED_RAD_S * cap.SEND_INTERVAL_S * max(j["ticksPerRadian"] for j in profile["joints"]) + 1
    log = sl.load(path)
    assert counts["writes"] > 0 and len(log.read_t) >= counts["reads"]
    assert [s["joint"] for s in log.segments] == [plan["segments"][0]["joint"]]
    assert {e["event"] for e in log.events} == {"torque_on", "torque_off"}
    assert tpr > 0 and step > 0


def test_safety_estop_stops_the_plan_and_is_logged(profile, tmp_path):
    q0 = np.array([0.0, -0.4, 0.7, 1.1, 0.0, -1.5, 0.3])
    fb = FakeBridge(start_ticks=_present_ticks(profile, q0), estop_after_writes=5)
    c = cap.BridgeClient("ws://unused", "tok", transport=fb)
    c.connect_bus("fake", 1_000_000, [j["servoId"] for j in profile["joints"]], None)
    clk = FakeClock()
    path = tmp_path / "servo.jsonl"
    with sl.ServoLogWriter(path, arm="left", profile=profile, bridge=c.bridge, created="x") as w:
        with pytest.raises(cap.SafetyStop):
            cap.run_plan(c, profile, _tiny_plan(profile, q0), w, clock=clk, sleep=clk.sleep, wait_enter=lambda _: True)
    assert fb.writes == 6  # nothing is sent after the trip
    assert any(e["event"] == "safety_estop" for e in sl.load(path).events)


def test_refuses_a_fast_plan_or_one_outside_limits(profile):
    q0 = np.zeros(7)
    plan = _tiny_plan(profile, q0, amp=0.5)  # 0.125 rad per 25 ms = 5 rad/s
    with pytest.raises(ValueError, match="rad/s"):
        cap.check_plan(plan, 2.0)
    plan = _tiny_plan(profile, q0)
    plan["limits"] = np.c_[q0 + 0.01, q0 + 0.5]
    with pytest.raises(ValueError, match="limits"):
        cap.check_plan(plan, 2.0)


def test_servo_command_needs_the_hardware_session_flag(tmp_path):
    with pytest.raises(SystemExit):
        cap.main(["servo", "--arm", "left", "--port", "x", "--out", str(tmp_path / "o.jsonl"), "--plan", "p.json"])


# ---------------------------------------------------------------------------
# Against robot-sim's bridge in --mock mode (its own Python; skipped when absent)
# ---------------------------------------------------------------------------

_BRIDGE_SCRIPT = textwrap.dedent('''
    import asyncio, json, sys, threading, time
    sys.path[:0] = [sys.argv[1], sys.argv[2]]
    import numpy as np
    from bridge.server import BridgeServer
    from real.calibration import capture as cap, servo_log as sl
    port, out = int(sys.argv[3]), sys.argv[4]
    srv = BridgeServer(mock=True, pairing_token="calib-test-token")
    loop = asyncio.new_event_loop()
    ready = threading.Event()
    async def run():
        async with srv.listen("127.0.0.1", port):
            ready.set()
            await asyncio.Future()
    threading.Thread(target=lambda: loop.run_until_complete(run()), daemon=True).start()
    ready.wait(10)
    prof = json.load(open(sys.argv[5]))
    ids = [j["servoId"] for j in prof["joints"]]
    try:
        cap.BridgeClient(f"ws://127.0.0.1:{port}", "wrong")
        print("ACCEPTED_BAD_TOKEN"); sys.exit(1)
    except Exception:
        pass
    c = cap.BridgeClient(f"ws://127.0.0.1:{port}", "calib-test-token")
    c.connect_bus("mock", 1000000, ids, None)
    m = sl.mapping_from_profile(prof)
    q0 = np.array([float(sl.ticks_to_rad(2048, mm)) for mm in m])
    names = [mm["jointName"] for mm in m]
    t = np.arange(0, 41) * 0.025
    q = np.repeat(q0[None], len(t), 0)
    q[:, 2] = q0[2] + 0.04 * np.sin(np.pi * t / t[-1])
    plan = {"t": t, "q": q, "limits": np.c_[q0 - 0.3, q0 + 0.3], "joint_names": names,
            "segments": [{"joint": names[2], "segment": "excite", "t_start": 0.0, "t_end": float(t[-1])}]}
    with sl.ServoLogWriter(out, arm="left", profile=prof, bridge=c.bridge, created="x") as w:
        counts = cap.run_plan(c, prof, plan, w, wait_enter=lambda _: True)
    c.close()
    print(json.dumps(counts), flush=True)
''')


def _free_port(lo: int = 5390, hi: int = 5400) -> int:
    """A free local port >= 5300 (the project's rule for servers started by agents and tests)."""
    import socket

    for port in range(lo, hi):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    pytest.skip("no free port in 5390-5399")


def _robot_sim_python(robot_sim_dir: Path):
    py = os.environ.get("ROBOT_SIM_PYTHON") or str(robot_sim_dir / "training" / ".venv" / "bin" / "python")
    return py if Path(py).exists() else None


def test_against_robot_sims_mock_bridge(robot_sim_dir, profile, tmp_path):
    py = _robot_sim_python(robot_sim_dir)
    bridge_pkg = robot_sim_dir / "packages" / "robot-sim-bridge"
    if py is None or not (bridge_pkg / "bridge" / "server.py").exists():
        pytest.skip("robot-sim's bridge or its Python is not on this machine")
    ok = subprocess.run([py, "-c", "import websockets, numpy"], capture_output=True)
    if ok.returncode:
        pytest.skip("robot-sim's Python lacks websockets or numpy")
    script = tmp_path / "run_bridge.py"
    script.write_text(_BRIDGE_SCRIPT)
    out = tmp_path / "mock-servo.jsonl"
    r = subprocess.run([py, str(script), str(bridge_pkg), str(REPO), str(_free_port()), str(out), str(profile_path("left"))],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    counts = json.loads([ln for ln in r.stdout.splitlines() if ln.startswith("{")][-1])  # the bridge prints too
    log = sl.load(out)
    assert counts["writes"] >= 20 and len(log.read_t) >= 20  # the plan runs on the wall clock: ~1 s of 25 ms steps
    assert log.segments and log.segments[0]["joint"] == "left_elbow_flex"
    assert {"torque_on", "torque_off"} <= {e["event"] for e in log.events}


def test_refuses_to_start_away_from_the_plans_start(profile, tmp_path):
    q0 = np.array([0.0, -0.4, 0.7, 1.1, 0.0, -1.5, 0.3])
    fb = FakeBridge(start_ticks=_present_ticks(profile, q0 + np.r_[0, 0, 0.3, 0, 0, 0, 0]))
    c = cap.BridgeClient("ws://unused", "tok", transport=fb)
    c.connect_bus("fake", 1_000_000, [j["servoId"] for j in profile["joints"]], None)
    clk = FakeClock()
    with sl.ServoLogWriter(tmp_path / "s.jsonl", arm="left", profile=profile, bridge=c.bridge, created="x") as w:
        with pytest.raises(ValueError, match="park pose"):
            cap.run_plan(c, profile, _tiny_plan(profile, q0), w, clock=clk, sleep=clk.sleep, wait_enter=lambda _: True)
    assert not any(m["op"] == "set_torque" and m.get("enable") for m in fb.sent)


def test_nothing_moves_until_enter_after_torque_on(profile, tmp_path):
    q0 = np.array([0.0, -0.4, 0.7, 1.1, 0.0, -1.5, 0.3])
    fb = FakeBridge(start_ticks=_present_ticks(profile, q0))
    c = cap.BridgeClient("ws://unused", "tok", transport=fb)
    c.connect_bus("fake", 1_000_000, [j["servoId"] for j in profile["joints"]], None)
    clk = FakeClock()
    calls = []

    def wait(_):
        calls.append([m for m in fb.sent if m["op"] in ("write_targets", "set_torque")])
        return len(calls) > 3  # Connor waits three heartbeats before pressing Enter

    present = sorted(_present_ticks(profile, q0).items())
    with sl.ServoLogWriter(tmp_path / "s.jsonl", arm="left", profile=profile, bridge=c.bridge, created="x") as w:
        cap.run_plan(c, profile, _tiny_plan(profile, q0, amp=0.04), w, clock=clk, sleep=clk.sleep, wait_enter=wait, say=lambda m: None)
    first = calls[3]  # just before Enter
    assert any(m["op"] == "set_torque" and m["enable"] for m in first)
    assert all(sorted((t["id"], t["ticks"]) for t in m["targets"]) == present for m in first if m["op"] == "write_targets")
    later = [m for m in fb.sent if m["op"] == "write_targets"][len([m for m in first if m["op"] == "write_targets"]):]
    assert any(sorted((t["id"], t["ticks"]) for t in m["targets"]) != present for m in later)  # the plan moved after Enter


# ---------------------------------------------------------------------------
# The servo command on a real bus (review of PR #22: required change 3 and the plan checks)
# ---------------------------------------------------------------------------


class DriverBridge(FakeBridge):
    """FakeBridge whose connect reply names a driver, as robot-sim's bridge does (`bridge.driver`: 'mock' under --mock)."""

    def __init__(self, driver, **kw):
        super().__init__(**kw)
        self.driver = driver

    def send(self, text):
        msg = json.loads(text)
        if msg["op"] == "connect":
            for i in msg["servoIds"]:
                self.ticks.setdefault(i, 2048)
            self.sent.append(msg)
            self.out.append(json.dumps({"reqId": msg["reqId"], "ok": True, "servos": [{"id": i} for i in msg["servoIds"]],
                                        "bridge": {"version": "fake", "driver": self.driver, "protocolVersion": 3}}))
            return
        super().send(text)


Q0 = np.array([0.0, -0.4, 0.7, 1.1, 0.0, -1.5, 0.3])


def _plan_file(profile, path, *, edit=None, limits=None):
    """A plan as servo_fit.hardware_plan writes it (format, arm, checksum), from _tiny_plan."""
    p = _tiny_plan(profile, Q0, amp=0.04)
    d = {"format": cap.PLAN_FORMAT, "arm": "left", "joint_names": p["joint_names"], "t": p["t"].round(6).tolist(),
         "q": p["q"].round(6).tolist(), "segments": p["segments"],
         "limits": (p["limits"] if limits is None else limits).tolist(), "config": {}, "collision": {}}
    d["checksum"] = cap.plan_checksum(d)
    if edit is not None:
        edit(d)
    Path(path).write_text(json.dumps(d))
    return path


def _main_with(monkeypatch, fb, argv):
    monkeypatch.setattr(cap, "_token", lambda: "tok")
    real = cap.BridgeClient
    monkeypatch.setattr(cap, "BridgeClient", lambda url, tok: real(url, tok, transport=fb))
    return cap.main(argv)


def _servo_argv(plan, out, *extra):
    return ["servo", "--arm", "left", "--port", "x", "--plan", str(plan), "--out", str(out), "--hardware-session", *extra]


def test_no_hold_is_refused_on_a_real_bus(profile, tmp_path, monkeypatch):
    """--no-hold would start the plan without Enter and drop torque unsupported: only a mock bus may skip the holds."""
    fb = DriverBridge("feetech-sts", start_ticks=_present_ticks(profile, Q0))
    plan = _plan_file(profile, tmp_path / "plan.json")
    with pytest.raises(SystemExit, match="mock"):
        _main_with(monkeypatch, fb, _servo_argv(plan, tmp_path / "s.jsonl", "--no-hold"))
    assert not any(m["op"] == "write_targets" or (m["op"] == "set_torque" and m.get("enable")) for m in fb.sent)


def test_no_hold_runs_on_a_mock_bus(profile, tmp_path, monkeypatch):
    fb = DriverBridge("mock", start_ticks=_present_ticks(profile, Q0))
    plan = _plan_file(profile, tmp_path / "plan.json")
    assert _main_with(monkeypatch, fb, _servo_argv(plan, tmp_path / "s.jsonl", "--no-hold")) == 0
    assert any(m["op"] == "set_torque" and m["enable"] for m in fb.sent) and not fb.torque


@pytest.mark.parametrize("what", ["edited", "other_arm", "beyond_joint_limits", "old_format"])
def test_servo_command_refuses_a_plan_it_cannot_trust(profile, tmp_path, monkeypatch, what):
    """Before connecting: the plan's checksum, arm and format, and its path against models/joint-limits.json
    (not only against the limits the plan file carries)."""
    lim = np.c_[Q0 - 0.5, Q0 + 0.5]
    if what == "edited":
        plan = _plan_file(profile, tmp_path / "p.json", edit=lambda d: d["q"][3].__setitem__(2, d["q"][3][2] + 0.01))
    elif what == "other_arm":
        plan = _plan_file(profile, tmp_path / "p.json", edit=lambda d: d.update(arm="right", checksum=cap.plan_checksum({**d, "arm": "right"})))
    elif what == "old_format":
        plan = _plan_file(profile, tmp_path / "p.json", edit=lambda d: d.pop("format"))
    else:  # elbow_flex's planning range starts at 0.093 rad: a plan file that widens its own limits is still refused
        q_low = Q0.copy()
        q_low[2] = 0.05
        lim = np.c_[q_low - 0.5, q_low + 0.5]
        p = _tiny_plan(profile, q_low, amp=0.02)

        def low(d):
            d["q"] = p["q"].round(6).tolist()
            d["checksum"] = cap.plan_checksum(d)
        plan = _plan_file(profile, tmp_path / "p.json", edit=low, limits=lim)
    called = []
    monkeypatch.setattr(cap, "_token", lambda: called.append("token") or "tok")
    monkeypatch.setattr(cap, "BridgeClient", lambda *a, **k: called.append("connect"))
    with pytest.raises(SystemExit):
        cap.main(_servo_argv(plan, tmp_path / "s.jsonl"))
    assert called == []  # refused before asking for the pairing code or connecting


def test_touch_labels_for_each_step():
    from real.calibration import charuco as ch

    assert cap.touch_labels("grid") == [f"P{k}" for k in range(1, 10)]
    assert cap.touch_labels("board") == list(ch.TOUCH_LABELS + ch.CHECK_LABELS)
    assert cap.touch_labels("board", "R3") == list(ch.far_labels(3))
    assert cap.touch_labels("board", None, "C2,R1C4") == ["C2", "R1C4"]
    assert cap.FAR_CHECK_CORNERS == ch.FAR_CHECK_CORNERS
    with pytest.raises(SystemExit):
        cap.touch_labels("grid", "R1")


def test_ctrl_c_during_touches_sends_estop(profile, tmp_path, monkeypatch):
    fb = DriverBridge("feetech-sts")

    def interrupted(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(cap, "run_touches", interrupted)
    with pytest.raises(KeyboardInterrupt):
        _main_with(monkeypatch, fb, ["touches", "--arm", "left", "--sheet", "grid", "--port", "x", "--out", str(tmp_path / "t.jsonl")])
    assert any(m["op"] == "estop" for m in fb.sent)
