"""The camera service's wire rules (real/camera/service.py, PROTOCOL.md): loopback-only bind, Origin allowlist, pairing,
protocol version, observations, typed errors, subscriptions, replay determinism and the recorder.

The server runs on an ephemeral loopback port over a synthetic WVGA recording or a fake UVC device; no hardware.
The Origin and pairing cases mirror robot-sim's bridge tests (packages/robot-sim-bridge/bridge/tests/test_pairing.py).
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import time

import numpy as np
import pytest
import websockets
from websockets.exceptions import ConnectionClosed, InvalidHandshake

from real.camera import service as svc
from real.camera import synthetic as sy
from real.camera import wire
from real.camera.client import CameraClient, OutdatedService, ServiceError
from real.camera.masks import BackgroundSubtraction, RecordedMask
from real.camera.processor import Processor
from real.camera.recording import Recording
from real.camera.sources import ReplaySource, UVCSource
from test_camera_sources import FakeDevice, wait_for

APP_ORIGIN = "https://simulo.dev"
TOKEN = "test-pairing-token-0123456789abcdef"
BOX = sy.Box(0.0, 0.0, 0.1, 0.08, 0.02)


@pytest.fixture(scope="module")
def rec_dir(tmp_path_factory):
    return sy.write_recording(tmp_path_factory.mktemp("rec") / "wvga", "WVGA", [None, BOX, sy.Box(0.05, 0.02, 0.12, 0.1, 0.03)])


@pytest.fixture(scope="module")
def rec_nomask(tmp_path_factory):
    return sy.write_recording(tmp_path_factory.mktemp("rec") / "nomask", "WVGA", [None, BOX], with_masks=False)


def make_service(rec_path, *, pose=True, masker=None, logs=None, **kw) -> svc.CameraService:
    rec = Recording(rec_path)
    proc = Processor(rec.calibration(), rec.pose() if pose else None, masker or RecordedMask())
    kw.setdefault("pairing_token", TOKEN)
    return svc.CameraService(ReplaySource(rec, loop=kw.pop("loop", False)), proc, calibration_text=rec.calibration_text,
                             calibration_meta=rec.meta["calibration"],
                             log=(logs.append if logs is not None else (lambda s: None)), **kw)


def run(coro):
    return asyncio.run(coro)


@contextlib.asynccontextmanager
async def running(service):
    async with service.listen("127.0.0.1", 0) as server:
        service.check_bound(server)
        yield f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    service.close()


async def call(ws, op, req_id=1, **fields):
    await ws.send(json.dumps({"reqId": req_id, "op": op, **fields}))
    while True:
        msg = await asyncio.wait_for(ws.recv(), 5)
        if isinstance(msg, bytes):
            header, _ = wire.unpack(msg)
            if header.get("reqId") == req_id:
                return header
            continue
        resp = json.loads(msg)
        if resp.get("reqId") == req_id:
            return resp


async def close_code(ws) -> int:
    with pytest.raises(ConnectionClosed) as excinfo:
        while True:
            await asyncio.wait_for(ws.recv(), 5)
    return excinfo.value.rcvd.code


def handshake_status(exc: InvalidHandshake) -> int:
    response = getattr(exc, "response", None)
    return response.status_code if response is not None else exc.status_code


# -- loopback-only bind -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "", None, "192.168.1.10", "10.0.0.2", "example.com", "127.0.0.1.nip.io"])
def test_only_loopback_addresses_are_bound(rec_dir, host) -> None:
    service = make_service(rec_dir)

    async def scenario():
        with pytest.raises(ValueError, match="loopback"):
            service.listen(host, 0)

    run(scenario())
    service.close()


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "localhost"])
def test_loopback_hosts_bind_and_every_bound_socket_is_loopback(rec_dir, host) -> None:
    assert svc.is_loopback_host(host)
    service = make_service(rec_dir)

    async def scenario():
        try:
            async with service.listen(host, 0) as server:
                bound = service.check_bound(server)
                assert bound and all(a[0] in ("127.0.0.1", "::1") for a in bound)
        except OSError as e:  # a machine without IPv6 loopback
            pytest.skip(f"cannot bind {host}: {e}")

    run(scenario())
    service.close()


@pytest.mark.parametrize("port", svc.RESERVED_PORTS)
def test_the_reserved_dev_server_ports_are_never_bound(rec_dir, port) -> None:
    service = make_service(rec_dir)

    async def scenario():
        with pytest.raises(ValueError, match="reserved"):
            service.listen("127.0.0.1", port)

    run(scenario())
    service.close()
    assert svc.DEFAULT_PORT >= 5300 and svc.DEFAULT_PORT not in svc.RESERVED_PORTS


# -- Origin allowlist ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("origin", ["https://evil.example", "null", "http://simulo.dev", "https://www.simulo.dev",
                                    "https://simulo.dev.evil.example", "http://localhost:5173", "http://127.0.0.1:5173"])
def test_foreign_origin_is_rejected_at_the_handshake(rec_dir, origin) -> None:
    service = make_service(rec_dir)

    async def scenario():
        async with running(service) as url:
            with pytest.raises(InvalidHandshake) as excinfo:
                async with websockets.connect(url, origin=origin) as ws:
                    await call(ws, "auth", token=TOKEN)
            assert handshake_status(excinfo.value) == 403
            assert not service._clients

    run(scenario())


def test_a_refused_origin_is_one_console_line_not_a_traceback(rec_dir, capsys) -> None:
    logs: list[str] = []
    service = make_service(rec_dir, logs=logs)

    async def scenario():
        async with running(service) as url:
            with pytest.raises(InvalidHandshake):
                async with websockets.connect(url, origin="https://evil.example"):
                    pass

    run(scenario())
    captured = capsys.readouterr()
    assert "Traceback" not in captured.err and "Traceback" not in captured.out
    assert any("refused a browser page from origin 'https://evil.example'" in s for s in logs)


def test_added_and_dev_origins_are_accepted_only_when_asked_for(rec_dir) -> None:
    origins = svc.resolve_origins(dev=True, extra=["https://preview.example/"])
    assert origins == [APP_ORIGIN, "http://localhost:5173", "http://127.0.0.1:5173", "https://preview.example"]
    assert svc.resolve_origins(dev=False, extra=[]) == [APP_ORIGIN]
    with pytest.raises(ValueError):
        svc.parse_origin("https://example.com/path")
    service = make_service(rec_dir, allowed_origins=origins)

    async def scenario():
        async with running(service) as url:
            async with websockets.connect(url, origin="http://localhost:5173") as ws:
                assert (await call(ws, "auth", token=TOKEN))["ok"] is True

    run(scenario())


# -- pairing and version ------------------------------------------------------------------------------------------------


def test_right_origin_and_token_pair_and_the_reply_carries_the_version(rec_dir) -> None:
    service = make_service(rec_dir)

    async def scenario():
        async with running(service) as url:
            async with websockets.connect(url, origin=APP_ORIGIN) as ws:
                paired = await call(ws, "auth", token=TOKEN)
                assert paired["ok"] is True
                assert paired["service"] == {"name": "bimanual-fold-camera", "version": svc.SERVICE_VERSION,
                                             "protocolVersion": svc.PROTOCOL_VERSION}
                obs = await call(ws, "observe", req_id=2, include=["grid"])
                assert obs["protocolVersion"] == svc.PROTOCOL_VERSION and obs["type"] == "observation"

    run(scenario())


def test_a_first_frame_that_is_not_auth_is_refused_and_closed(rec_dir) -> None:
    service = make_service(rec_dir)

    async def scenario():
        async with running(service) as url:
            async with websockets.connect(url, origin=APP_ORIGIN) as ws:
                resp = await call(ws, "observe", req_id=7, include=["grid"])
                assert resp == {"reqId": 7, "ok": False, "code": "pairing_failed", "error": svc._PAIRING_REQUIRED_ERROR}
                assert await close_code(ws) == svc.CLOSE_PAIRING_FAILED
            assert service.source.status()["served"] == 0  # nothing was processed

    run(scenario())


@pytest.mark.parametrize("token", ["wrong", "", None, 12345, TOKEN + "x", TOKEN[:-1], TOKEN.upper(), "né", [TOKEN]])
def test_a_wrong_token_is_refused(rec_dir, token) -> None:
    service = make_service(rec_dir)

    async def scenario():
        async with running(service) as url:
            async with websockets.connect(url, origin=APP_ORIGIN) as ws:
                resp = await call(ws, "auth", token=token)
                assert resp["ok"] is False and resp["code"] == "pairing_failed" and "service" not in resp
                assert await close_code(ws) == svc.CLOSE_PAIRING_FAILED

    run(scenario())


def test_not_json_and_silence_are_refused(rec_dir) -> None:
    service = make_service(rec_dir, auth_timeout_s=0.1)

    async def scenario():
        async with running(service) as url:
            async with websockets.connect(url, origin=APP_ORIGIN) as ws:
                await ws.send("not json")
                resp = json.loads(await asyncio.wait_for(ws.recv(), 2))
                assert resp["ok"] is False and resp["code"] == "pairing_failed"
                assert await close_code(ws) == svc.CLOSE_PAIRING_FAILED
            async with websockets.connect(url, origin=APP_ORIGIN) as ws:
                assert await close_code(ws) == svc.CLOSE_PAIRING_FAILED  # never paired within the timeout

    run(scenario())


def test_a_client_without_an_origin_still_needs_the_token(rec_dir) -> None:
    service = make_service(rec_dir)

    async def scenario():
        async with running(service) as url:
            async with websockets.connect(url) as ws:
                resp = await call(ws, "info")
                assert resp["code"] == "pairing_failed"
                assert await close_code(ws) == svc.CLOSE_PAIRING_FAILED
            async with websockets.connect(url) as ws:
                assert (await call(ws, "auth", token=TOKEN))["ok"] is True
                assert (await call(ws, "info", req_id=2))["ok"] is True

    run(scenario())


def test_each_service_generates_its_own_code(rec_dir) -> None:
    a, b = make_service(rec_dir, pairing_token=None), make_service(rec_dir, pairing_token=None)
    assert a.pairing_token != b.pairing_token
    assert len(a.pairing_token) == 32 and int(a.pairing_token, 16) >= 0
    a.close()
    b.close()


def test_the_code_is_printed_at_start_but_never_sent_in_info(rec_dir) -> None:
    service = make_service(rec_dir)
    with svc.ServiceThread(service) as st, CameraClient(st.url, TOKEN) as cam:
        info = cam.request("info")
        assert TOKEN not in json.dumps(info)


class _OldService(svc.CameraService):
    @staticmethod
    def identity() -> dict:
        return {"name": "bimanual-fold-camera", "version": "0.9", "protocolVersion": 0}


def test_the_client_refuses_an_older_service(rec_dir) -> None:
    rec = Recording(rec_dir)
    old = _OldService(ReplaySource(rec), Processor(rec.calibration(), rec.pose(), RecordedMask()),
                      calibration_text=rec.calibration_text, pairing_token=TOKEN, log=lambda s: None)
    with svc.ServiceThread(old) as st:
        with pytest.raises(OutdatedService):
            CameraClient(st.url, TOKEN)


def test_the_client_reports_a_wrong_code_as_pairing_failed(rec_dir) -> None:
    with svc.ServiceThread(make_service(rec_dir)) as st:
        with pytest.raises(ServiceError) as ei:
            CameraClient(st.url, "nope")
        assert ei.value.code == "pairing_failed"


# -- observations ----------------------------------------------------------------------------------------------------------


def test_observe_serves_the_grid_heights_and_images(rec_dir) -> None:
    with svc.ServiceThread(make_service(rec_dir)) as st, CameraClient(st.url, TOKEN, origin=APP_ORIGIN) as cam:
        info = cam.request("info")
        assert info["source"]["kind"] == "replay" and info["camera"]["mode"] == "WVGA"
        assert info["camera"]["grid"]["shape"] == [136, 168] and info["camera"]["sgbm_digest"]
        empty = cam.observe(["grid"])
        assert empty.arrays["grid"].shape == (2, 136, 168) and empty.arrays["grid"].dtype == np.float32
        assert empty.arrays["grid"][0].sum() == 0
        h = empty.header
        assert h["frame"]["index"] == 0 and h["frame"]["source"] == "replay" and h["grid"]["channels"] == ["mask", "height"]
        assert {"grab", "match", "grid", "encode"} <= set(h["timings_s"])
        box = cam.observe(["grid", "grid_aux", "height_map", "depth", "disparity", "left", "right", "raw", "mask"])
        g = box.arrays["grid"]
        on = g[0] > 0
        assert on.sum() > 1000
        assert abs(float(np.median(g[1][on])) - BOX.height) < 0.003
        u0, v0, u1, v1 = box.header["roi"]
        for k in ("height_map", "depth", "disparity"):
            assert box.arrays[k].shape == (v1 - v0, u1 - u0) and box.arrays[k].dtype == np.float32
        assert box.arrays["raw"].shape == (376, 1344, 3) and box.arrays["left"].shape == (376, 672, 3)
        assert box.arrays["mask"].shape == (376, 672) and box.arrays["mask"].max() == 1
        assert box.arrays["n_valid"].dtype == np.int32 and box.arrays["filled"].dtype == np.uint8
        cam.request("replay_seek", index=1)
        small = cam.observe(["left", "mask"], scale=4, image_encoding="jpeg")
        assert small.arrays["left"].shape == (94, 168, 3) and small.arrays["mask"].shape == (94, 168)
        assert {e["encoding"] for e in small.header["blobs"]} == {"jpeg", "png"}


def test_typed_errors_reach_the_client(rec_dir, rec_nomask) -> None:
    with svc.ServiceThread(make_service(rec_dir)) as st, CameraClient(st.url, TOKEN) as cam:
        for _ in range(3):
            cam.observe(["raw"])
        with pytest.raises(ServiceError) as ei:
            cam.observe(["grid"])
        assert ei.value.code == "replay_end"
        with pytest.raises(ServiceError) as ei:
            cam.observe(["nonsense"])
        assert ei.value.code == "bad_request"
        with pytest.raises(ServiceError) as ei:
            cam.request("explode")
        assert ei.value.code == "bad_request"
        with pytest.raises(ServiceError) as ei:
            cam.request("replay_seek", index=99)
        assert ei.value.code == "bad_request"
        with pytest.raises(ServiceError) as ei:
            cam.request("set_background")
        assert ei.value.code == "bad_request"  # the mask source is the recorded one
        cam.ws.send(b"\x00binary")
        assert json.loads(cam.ws.recv(timeout=5))["code"] == "bad_request"
    with svc.ServiceThread(make_service(rec_dir, pose=False)) as st, CameraClient(st.url, TOKEN) as cam:
        assert cam.observe(["raw", "left"]).arrays["raw"].shape == (376, 1344, 3)  # frames need no pose
        with pytest.raises(ServiceError) as ei:
            cam.observe(["grid"])
        assert ei.value.code == "pose_missing"
    with svc.ServiceThread(make_service(rec_nomask)) as st, CameraClient(st.url, TOKEN) as cam:
        with pytest.raises(ServiceError) as ei:
            cam.observe(["grid"])
        assert ei.value.code == "mask_unavailable"
    with svc.ServiceThread(make_service(rec_nomask, masker=BackgroundSubtraction())) as st, CameraClient(st.url, TOKEN) as cam:
        with pytest.raises(ServiceError) as ei:
            cam.observe(["grid"])
        assert ei.value.code == "mask_unavailable"  # no empty-table reference yet
        assert cam.request("set_background", frames=1)["mask"]["reference_frames"] == 1  # frame 0: the empty table
        g = cam.observe(["grid"]).arrays["grid"]  # frame 1: the box
        assert g[0].sum() > 1000 and abs(float(np.median(g[1][g[0] > 0])) - BOX.height) < 0.003


def test_frames_of_another_mode_than_the_calibration_are_refused(rec_dir) -> None:
    rec = Recording(rec_dir)
    hd = sy.mode_calibration("HD720")
    proc = Processor(hd, rec.pose(), RecordedMask())
    service = svc.CameraService(ReplaySource(rec), proc, calibration_text="", pairing_token=TOKEN, log=lambda s: None)
    with svc.ServiceThread(service) as st, CameraClient(st.url, TOKEN) as cam:
        with pytest.raises(ServiceError) as ei:
            cam.observe(["grid"])
        assert ei.value.code == "calibration"


def test_a_missing_or_unplugged_camera_is_typed_on_the_wire(rec_dir) -> None:
    rec = Recording(rec_dir)
    dev = FakeDevice(present=False)
    src = UVCSource(2, "WVGA", 15, capture_factory=dev.factory, read_timeout_s=0.3, reopen_interval_s=0.05)
    proc = Processor(rec.calibration(), rec.pose(), BackgroundSubtraction())
    service = svc.CameraService(src, proc, calibration_text=rec.calibration_text, pairing_token=TOKEN,
                                observe_timeout_s=0.3, log=lambda s: None)
    with svc.ServiceThread(service) as st, CameraClient(st.url, TOKEN) as cam:
        wait_for(lambda: src.status()["error"] is not None)
        with pytest.raises(ServiceError) as ei:
            cam.observe(["raw"])
        assert ei.value.code == "camera_not_found"
        assert cam.request("info")["source"]["error"]["code"] == "camera_not_found"
        dev.present = True
        wait_for(lambda: src.status()["error"] is None)
        assert cam.observe(["raw"]).arrays["raw"].shape == (376, 1344, 3)
        dev.present = False  # unplugged while streaming: every paired client is told
        ev = cam.next_pushed(timeout_s=5)
        while ev.get("event") != "camera_error":
            ev = cam.next_pushed(timeout_s=5)
        assert ev["code"] == "camera_unplugged"
        with pytest.raises(ServiceError) as ei:
            cam.observe(["raw"])
        assert ei.value.code in ("camera_unplugged", "camera_not_found")


def test_a_subscription_pushes_frames_then_reports_the_end(rec_dir) -> None:
    with svc.ServiceThread(make_service(rec_dir)) as st, CameraClient(st.url, TOKEN) as cam:
        cam.request("subscribe", include=["grid"], maxFps=15)
        got = []
        while True:
            m = cam.next_pushed(timeout_s=10)
            if isinstance(m, dict):
                assert m == {"event": "subscription_error", "code": "replay_end", "error": m["error"]}
                break
            assert m.header["subscription"] is True and m.header["reqId"] is None
            got.append(m.header["frame"]["index"])
        assert got == [0, 1, 2]
        with pytest.raises(ServiceError):
            cam.request("subscribe", include=["grid"], maxFps=100)


def _digests(url: str, n: int) -> list[str]:
    out = []
    with CameraClient(url, TOKEN) as cam:
        for _ in range(n):
            o = cam.observe(["raw", "grid", "depth"])
            h = hashlib.sha256()
            for k in ("raw", "grid", "depth"):
                h.update(np.ascontiguousarray(o.arrays[k]).tobytes())
            out.append(h.hexdigest())
    return out


def test_replay_is_deterministic_across_services_and_after_a_seek(rec_dir) -> None:
    with svc.ServiceThread(make_service(rec_dir)) as st:
        first = _digests(st.url, 3)
        with CameraClient(st.url, TOKEN) as cam:
            cam.request("replay_seek", index=0)
        again = _digests(st.url, 3)
    with svc.ServiceThread(make_service(rec_dir)) as st:
        other = _digests(st.url, 3)
    assert first == again == other
    assert len(set(first)) == 3


# -- recorder --------------------------------------------------------------------------------------------------------


def test_record_a_trial_and_replay_it(rec_dir, tmp_path) -> None:
    root = tmp_path / "trials"
    with svc.ServiceThread(make_service(rec_dir, record_root=root)) as st, CameraClient(st.url, TOKEN) as cam:
        for bad in ("../escape", "a/b", "", ".hidden", "x" * 65, None):
            with pytest.raises(ServiceError) as ei:
                cam.request("record_start", trial=bad)
            assert ei.value.code == "recording"
        with pytest.raises(ServiceError) as ei:
            cam.request("record_start", trial="t1", rawFps=5)
        assert ei.value.code == "bad_request"  # a step replay has no stream to record
        r = cam.request("record_start", trial="trial-001")
        assert r["recording"]["trial"] == "trial-001"
        with pytest.raises(ServiceError):
            cam.request("record_start", trial="trial-002")
        served = [cam.observe(["grid", "raw"]) for _ in range(3)]
        assert cam.request("info")["recording"]["trial"] == "trial-001"
        done = cam.request("record_stop")["recording"]
        assert done["frames"] == 3 and done["dropped"] == 0
        with pytest.raises(ServiceError):
            cam.request("record_stop")
    out = Recording(root / "trial-001")
    assert len(out) == 3 and out.mode == "WVGA" and out.meta["closed"] is True
    assert out.pose() is not None and out.calibration().size == (672, 376)
    assert TOKEN not in (root / "trial-001" / "recording.json").read_text()
    src = ReplaySource(out)
    for k, o in enumerate(served):
        f = src.grab()
        np.testing.assert_array_equal(f.sbs, o.arrays["raw"])  # lossless raw frames
        g = out.grid(k)
        np.testing.assert_array_equal(np.stack([g["mask"], g["height"]]).astype(np.float32), o.arrays["grid"])


def test_record_without_a_root_is_refused(rec_dir) -> None:
    with svc.ServiceThread(make_service(rec_dir)) as st, CameraClient(st.url, TOKEN) as cam:
        with pytest.raises(ServiceError) as ei:
            cam.request("record_start", trial="t")
        assert ei.value.code == "recording" and "record root" in str(ei.value)


def test_the_recorder_stops_at_its_frame_bound_and_tells_the_clients(rec_dir, tmp_path) -> None:
    root = tmp_path / "trials"
    service = make_service(rec_dir, record_root=root, record_max_frames=2, loop=True)
    with svc.ServiceThread(service) as st, CameraClient(st.url, TOKEN) as cam:
        cam.request("record_start", trial="bounded")
        for _ in range(3):
            cam.observe(["grid"])
        t = time.monotonic()
        while not any(e.get("event") == "recording_stopped" for e in cam.events):
            if time.monotonic() - t > 5:
                break
            try:
                cam.events.append(cam.next_pushed(timeout_s=1))
            except TimeoutError:
                pass
        ev = [e for e in cam.events if e.get("event") == "recording_stopped"]
        assert ev and "max_frames 2" in ev[0]["reason"] and ev[0]["frames"] == 2
        assert cam.request("info")["recording"] is None
    assert len(Recording(root / "bounded")) == 2


def test_realtime_replay_records_a_raw_stream(rec_dir, tmp_path) -> None:
    """A live-like source (realtime replay) records raw frames at the recorder's own rate besides observations."""
    rec = Recording(rec_dir)
    service = svc.CameraService(ReplaySource(rec, clock="realtime", loop=True, speed=1.0),
                                Processor(rec.calibration(), rec.pose(), RecordedMask()),
                                calibration_text=rec.calibration_text, pairing_token=TOKEN, record_root=tmp_path,
                                log=lambda s: None)
    with svc.ServiceThread(service) as st, CameraClient(st.url, TOKEN) as cam:
        cam.request("record_start", trial="stream", rawFps=10)
        cam.observe(["grid"])
        time.sleep(0.5)
        cam.request("record_stop")
    out = Recording(tmp_path / "stream")
    kinds = [e.kind for e in out.entries]
    assert kinds.count("observation") == 1 and kinds.count("stream") >= 2
