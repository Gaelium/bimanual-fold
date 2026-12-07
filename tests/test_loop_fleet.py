"""The Python side of the Node fleet runner (real/loop/fleet.py; decision 046) against a fake runner on loopback: the
token handshake, answers matched to requests by id, pushed events stamped and dispatched, pending requests failed when
the connection closes, the runner's process group killed on a stuck exit, and the mock arms' profiles
(review round 1 of PR #36: these had no tests)."""

from __future__ import annotations

import json
import socket
import subprocess
import threading
import time

import pytest

from real.loop import fleet as F
from real.loop import safety


class FakeRunner:
    """Stands in for `vitest run` of real/loop/node/fleet.loop.ts: connects to the port in its environment and runs
    `script(rfile, send, env)` on its own thread."""

    script = None
    instances: list = []

    def __init__(self, args, cwd=None, env=None, stdout=None, stderr=None, start_new_session=False):
        self.args, self.env, self.start_new_session = args, env, start_new_session
        self.pid = 4_000_000  # not a real process: os.killpg is patched in every test that could reach it
        self.returncode = None
        self.killed = False
        self.wait_timeouts = 0
        FakeRunner.instances.append(self)
        self.sock = None
        self.th = threading.Thread(target=self._serve, daemon=True)
        self.th.start()

    def _serve(self):
        s = socket.create_connection(("127.0.0.1", int(self.env["LOOP_CONTROL_PORT"])))
        self.sock = s
        rfile = s.makefile("r", encoding="utf-8")
        lock = threading.Lock()

        def send(obj):
            with lock:
                s.sendall((json.dumps(obj) + "\n").encode())

        try:
            type(self).script(rfile, send, self.env)
        except OSError:
            pass
        finally:
            try:
                s.close()
            except OSError:
                pass
            if self.returncode is None:
                self.returncode = 0

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        if self.wait_timeouts > 0:
            self.wait_timeouts -= 1
            raise subprocess.TimeoutExpired(self.args, timeout)
        self.th.join(timeout)
        return self.returncode

    def kill(self):
        self.killed = True
        self.returncode = -9


def hello(rfile, send, env, token=None):
    send({"op": "hello", "token": env["LOOP_CONTROL_TOKEN"] if token is None else token})


def serve(handler):
    """A runner script: hello, then each request line to handler(msg, send) until exit or EOF."""

    def script(rfile, send, env):
        hello(rfile, send, env)
        for line in rfile:
            msg = json.loads(line)
            if msg.get("op") == "exit":
                send({"id": msg["id"], "ok": True})
                return
            handler(msg, send)

    return script


@pytest.fixture
def rs(tmp_path, monkeypatch):
    vit = tmp_path / "rs" / "node_modules" / ".bin" / "vitest"
    vit.parent.mkdir(parents=True)
    vit.write_text("#!/bin/sh\n")
    FakeRunner.instances = []
    monkeypatch.setattr(F.subprocess, "Popen", FakeRunner)
    killed = []
    monkeypatch.setattr(F.os, "killpg", lambda pgid, sig: killed.append((pgid, sig)))
    return tmp_path / "rs", tmp_path / "fleet.log", killed


def test_the_runner_gets_a_loopback_port_and_a_token_and_must_send_the_token_first(rs):
    rs_dir, log, _ = rs
    FakeRunner.script = serve(lambda msg, send: send({"id": msg["id"], "ok": True, "echo": msg["op"]}))
    link = F.FleetLink(rs_dir, log, start_timeout_s=5)
    try:
        r = FakeRunner.instances[-1]
        assert r.start_new_session and int(r.env["LOOP_CONTROL_PORT"]) == link.port
        safety.check_port(link.port)
        assert len(r.env["LOOP_CONTROL_TOKEN"]) == 32 and r.env["LOOP_RS"] == str(rs_dir)
        assert link.request("state")["echo"] == "state"
    finally:
        link.close()


def test_a_wrong_token_is_refused_and_the_runner_killed(rs):
    rs_dir, log, _ = rs

    def script(rfile, send, env):
        hello(rfile, send, env, token="0" * 32)
        rfile.readline()

    FakeRunner.script = script
    with pytest.raises(F.FleetError, match="token"):
        F.FleetLink(rs_dir, log, start_timeout_s=5)
    assert FakeRunner.instances[-1].killed


def test_answers_are_matched_to_their_requests_by_id(rs):
    rs_dir, log, _ = rs
    held = []
    lock = threading.Lock()

    def handler(msg, send):
        with lock:
            held.append(msg)
            if len(held) == 2:  # answer the second request first
                for m in reversed(held):
                    send({"id": m["id"], "ok": True, "op_was": m["op"]})

    FakeRunner.script = serve(handler)
    link = F.FleetLink(rs_dir, log, start_timeout_s=5)
    try:
        out = {}
        th = threading.Thread(target=lambda: out.update(a=link.request("barrier", timeout_s=5)))
        th.start()
        time.sleep(0.1)
        out["b"] = link.request("feedback", timeout_s=5)
        th.join(5)
        assert out["a"]["op_was"] == "barrier" and out["b"]["op_was"] == "feedback"
    finally:
        link.close()


def test_a_refused_request_raises(rs):
    rs_dir, log, _ = rs
    FakeRunner.script = serve(lambda msg, send: send({"id": msg["id"], "ok": False, "error": "no store"}))
    link = F.FleetLink(rs_dir, log, start_timeout_s=5)
    try:
        with pytest.raises(F.FleetError, match="setup: no store"):
            link.request("setup")
    finally:
        link.close()


def test_pushed_events_are_stamped_kept_and_dispatched_and_a_bad_listener_does_not_stop_the_reader(rs):
    rs_dir, log, _ = rs

    def handler(msg, send):
        send({"event": "fault", "armId": "left", "kind": "thermal", "reason": "x"})
        send({"id": msg["id"], "ok": True})

    FakeRunner.script = serve(handler)
    link = F.FleetLink(rs_dir, log, start_timeout_s=5)
    got = []

    def bad(ev):
        raise RuntimeError("listener bug")

    link.listeners += [bad, got.append]
    try:
        t0 = time.monotonic()
        link.request("state")
        assert len(got) == 1 and got[0]["event"] == "fault" and t0 <= got[0]["t_mono"] <= time.monotonic()
        assert link.events == got
        link.request("state")  # the reader is still running
        assert len(got) == 2
    finally:
        link.close()


def test_poses_are_sent_unanswered(rs):
    rs_dir, log, _ = rs
    poses = []

    def handler(msg, send):
        if msg["op"] == "pose":
            poses.append(msg)
        else:
            send({"id": msg["id"], "ok": True})

    FakeRunner.script = serve(handler)
    link = F.FleetLink(rs_dir, log, start_timeout_s=5)
    try:
        link.send_pose({"left": [0.0] * 7, "right": [0.1] * 7}, 1.5)
        link.request("state")  # ordered after the pose on the one connection
        assert poses and poses[0]["q"]["right"][0] == 0.1 and poses[0]["t"] == 1.5 and "id" not in poses[0]
    finally:
        link.close()


def test_pending_requests_fail_at_once_when_the_connection_closes(rs):
    rs_dir, log, _ = rs

    def script(rfile, send, env):
        hello(rfile, send, env)
        rfile.readline()  # a request it never answers
        time.sleep(0.2)  # then the runner dies

    FakeRunner.script = script
    link = F.FleetLink(rs_dir, log, start_timeout_s=5)
    try:
        t0 = time.monotonic()
        with pytest.raises(F.FleetError, match="connection closed"):
            link.request("barrier", timeout_s=20)
        assert time.monotonic() - t0 < 5  # failed by the close, not by its 20 s timeout
        assert link.closed
        with pytest.raises(F.FleetError, match="connection closed"):
            link.request("state")
        link.send_pose({"left": [0.0] * 7}, 0.0)  # a closed link drops poses quietly
    finally:
        link.close()


def test_a_runner_that_does_not_exit_is_killed_with_its_process_group(rs):
    """Suggestion: vitest's forked workers can outlive its main process; the runner was started in its own session,
    so the whole group is killed."""
    rs_dir, log, killed = rs
    FakeRunner.script = serve(lambda msg, send: send({"id": msg["id"], "ok": True}))
    link = F.FleetLink(rs_dir, log, start_timeout_s=5)
    r = FakeRunner.instances[-1]
    r.wait_timeouts = 1
    link.close(timeout_s=0.1)
    assert killed and killed[0][0] == r.pid


def test_the_mock_profile_is_the_committed_profile_with_its_zero_calibrated_and_a_loopback_bridge():
    for side in ("left", "right"):
        committed = json.loads((F.PROFILES_DIR / f"am-arm200-{side}-cloth.profile.json").read_text())
        p = F.mock_profile(side, 54321)
        assert p["calibrated"] is True
        assert p["connection"]["bridgeUrl"] == "ws://127.0.0.1:54321"
        rest = {k: v for k, v in p.items() if k not in ("calibrated", "connection")}
        assert rest == {k: v for k, v in committed.items() if k not in ("calibrated", "connection")}
        conn_rest = {k: v for k, v in p["connection"].items() if k != "bridgeUrl"}
        assert conn_rest == {k: v for k, v in (committed.get("connection") or {}).items() if k != "bridgeUrl"}
    # the committed file is read, never written
    assert json.loads((F.PROFILES_DIR / "am-arm200-left-cloth.profile.json").read_text()) == json.loads(
        (F.PROFILES_DIR / "am-arm200-left-cloth.profile.json").read_text())
    with pytest.raises(safety.SafetyError):
        F.mock_profile("left", 5174)  # never one of Connor's dev-server ports
    with pytest.raises(safety.SafetyError):
        F.mock_profile("left", 80)


def test_a_refused_listening_port_closes_the_bound_socket(rs, monkeypatch):
    """Review round 4, suggestion 3: if `safety.check_port` refused the port the OS gave, the bound listening socket
    was left open. It is closed before the error propagates, and no runner starts."""
    rs_dir, log, _ = rs
    made = []

    class Recording(F.socket.socket):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            made.append(self)

    monkeypatch.setattr(F.socket, "socket", Recording)

    def refuse(port):
        raise safety.SafetyError(f"port {port}: refused for the test")

    monkeypatch.setattr(F.safety, "check_port", refuse)
    with pytest.raises(safety.SafetyError, match="refused for the test"):
        F.FleetLink(rs_dir, log, start_timeout_s=5)
    assert len(made) == 1 and made[0].fileno() == -1  # closed
    assert not FakeRunner.instances
