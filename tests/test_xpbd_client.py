"""xpbd-serve client (decision 030): encoding, refusals, timeouts, a dead server; a stand-in server, no robot-sim needed."""

import sys
import textwrap

import numpy as np
import pytest

from training.cloth import xpbd_client as xc

FAKE = textwrap.dedent('''
    import json, sys, time
    mode = sys.argv[1]
    for line in sys.stdin:
        req = json.loads(line)
        rid, cmd = req["id"], req["cmd"]
        if cmd == "hello":
            v = 2 if mode == "badversion" else 1
            out = {"v": 1, "id": rid, "ok": True, "protocol": "xpbd-serve", "version": v, "wallMs": 0.5}
        elif cmd == "close":
            print(json.dumps({"v": 1, "id": rid, "ok": True, "shutdown": True}), flush=True)
            break
        elif mode == "toolarge":
            out = {"v": 1, "id": None, "ok": False, "error": {"code": "too_large", "message": "request line over the cap"}}
        elif mode == "refuse":
            out = {"v": 1, "id": rid, "ok": False, "error": {"code": "invalid", "message": "bad envs", "path": "envs[0].seed"}}
        elif mode == "wrongid":
            out = {"v": 1, "id": rid + 7, "ok": True}
        elif mode == "slow":
            time.sleep(5)
            out = {"v": 1, "id": rid, "ok": True}
        elif mode == "die":
            sys.exit(3)
        else:
            out = {"v": 1, "id": rid, "ok": True, "echo": req, "wallMs": 2.0}
        print(json.dumps(out), flush=True)
''')


def start(tmp_path, mode, timeout_s=10.0):
    script = tmp_path / "fake_server.py"
    script.write_text(FAKE)
    return xc.XpbdServer.start(robot_sim_dir=tmp_path, command=[sys.executable, str(script), mode], timeout_s=timeout_s,
                               stderr_path=tmp_path / "err.log")


def test_positions_round_trip_and_checks():
    x = np.arange(12, dtype=float).reshape(4, 3) / 7
    s = xc.encode_positions(x)
    assert np.allclose(xc.decode_positions(s), x.astype(np.float32))
    assert np.allclose(xc.positions({"positions": s, "vertexCount": 4}), x.astype(np.float32))
    with pytest.raises(xc.XpbdServeError):
        xc.positions({"positions": s, "vertexCount": 5})
    with pytest.raises(xc.XpbdServeError):
        xc.decode_positions(s, max_vertices=2)


def test_server_command_caps():
    cmd = xc.server_command(xc.Path("."), "gpu", 8)
    assert cmd[cmd.index("--max-envs") + 1] == "8"
    with pytest.raises(ValueError):
        xc.server_command(xc.Path("."), "gpu", xc.MAX_ENVS + 1)
    with pytest.raises(ValueError):
        xc.server_command(xc.Path("."), "cpu", 1)


def test_round_trip_and_wall_accounting(tmp_path):
    with start(tmp_path, "echo") as srv:
        r = srv.step([{"env": 0, "duration": 0.5}])
        assert r["echo"]["cmd"] == "step" and r["echo"]["envs"] == [{"env": 0, "duration": 0.5}]
        assert srv.wall_in_server_s == pytest.approx(0.0025)
    assert srv.proc.poll() is not None


def test_refusal_carries_code_and_path(tmp_path):
    with start(tmp_path, "refuse") as srv:
        with pytest.raises(xc.XpbdServeError) as e:
            srv.reset([{"env": 0}])
        assert e.value.code == "invalid" and e.value.path == "envs[0].seed"


def test_wrong_reply_id_is_an_error(tmp_path):
    with start(tmp_path, "wrongid") as srv:
        with pytest.raises(xc.XpbdServeError, match="does not match"):
            srv.step([])


def test_timeout_stops_the_server(tmp_path):
    srv = start(tmp_path, "slow", timeout_s=0.5)
    with pytest.raises(xc.XpbdServeError) as e:
        srv.step([])
    assert e.value.code == "timeout" and srv.proc.poll() is not None


def test_dead_server_is_reported(tmp_path):
    srv = start(tmp_path, "die")
    with pytest.raises(xc.XpbdServeError, match="closed its output"):
        srv.step([])
    srv.kill()


def test_wrong_protocol_version_is_refused(tmp_path):
    with pytest.raises(xc.XpbdServeError, match="not xpbd-serve v1"):
        start(tmp_path, "badversion")


def test_refusal_without_an_id_carries_the_servers_code(tmp_path):
    # the server drops an over-long line unread and answers too_large without an id (XPBD-SERVE.md)
    with start(tmp_path, "toolarge") as srv:
        with pytest.raises(xc.XpbdServeError) as e:
            srv.step([])
        assert e.value.code == "too_large"


def test_request_cap_is_sized_for_a_full_batch_of_fold_steps():
    # 2 grippers x 256 keyframes per env; a keyframe of the fold driver is about 170 bytes of JSON
    cmd = xc.server_command(xc.Path("."), "gpu", 50)
    cap = int(cmd[cmd.index("--max-request-bytes") + 1])
    assert cap == xc.request_cap(50) and cap >= 50 * 2 * 256 * 200 and cap <= 64 << 20


def test_client_refuses_a_request_over_the_cap_before_sending(tmp_path):
    with start(tmp_path, "echo") as srv:
        srv.max_request_bytes = 2048
        with pytest.raises(xc.XpbdServeError) as e:
            srv.step([{"env": 0, "pad": "x" * 4096}])
        assert e.value.code == "too_large"
        assert srv.step([])["echo"]["envs"] == []  # the server is still in step


def test_stderr_log_in_a_new_directory(tmp_path):
    # 20261204-001519/-001520-B-xpbd-throughput stopped here: each process's log went to runs/<id>/p<k>/, not yet made
    script = tmp_path / "fake_server.py"
    script.write_text(FAKE)
    log = tmp_path / "p0" / "server.err"
    with xc.XpbdServer.start(robot_sim_dir=tmp_path, command=[sys.executable, str(script), "echo"], stderr_path=log) as srv:
        assert srv.info["protocol"] == "xpbd-serve"
    assert log.is_file()
