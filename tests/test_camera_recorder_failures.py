"""A recorder whose writes fail (a full disk): PROTOCOL.md's `recording_stopped` event for "a write failed".

Whichever path finds the writer's failure (the next observation's put, the raw stream's put, or the client's
record_stop), the recorder is closed, every paired client gets `recording_stopped` carrying the error, and an
observation whose frame was already processed is still answered (a step replay's frame is never lost to the recorder).
The failure is made by an encoder that raises OSError(28) from its n-th call on; no disk is filled.
"""

from __future__ import annotations

import time

import pytest

from real.camera import recording
from real.camera import service as svc
from real.camera import synthetic as sy
from real.camera.client import CameraClient, ServiceError
from real.camera.masks import RecordedMask
from real.camera.processor import Processor
from real.camera.recording import Recording
from real.camera.sources import ReplaySource
from test_camera_sources import wait_for

TOKEN = "test-pairing-token-recorder-fails"
BOX = sy.Box(0.0, 0.0, 0.1, 0.08, 0.02)


@pytest.fixture(scope="module")
def rec_dir(tmp_path_factory):
    return sy.write_recording(tmp_path_factory.mktemp("rec") / "wvga", "WVGA", [None, BOX, sy.Box(0.05, 0.02, 0.12, 0.1, 0.03)])


class FailingEncoder:
    """encode_png_rgb that works `ok_calls` times, then raises what a full disk raises."""

    def __init__(self, ok_calls: int):
        self.ok_calls = ok_calls
        self.calls = 0
        self.real = recording.encode_png_rgb

    def __call__(self, rgb):
        self.calls += 1
        if self.calls > self.ok_calls:
            raise OSError(28, "No space left on device")
        return self.real(rgb)


def make_service(rec_dir, root, *, clock: str = "step", logs=None) -> svc.CameraService:
    rec = Recording(rec_dir)
    return svc.CameraService(ReplaySource(rec, clock=clock, loop=True), Processor(rec.calibration(), rec.pose(), RecordedMask()),
                             calibration_text=rec.calibration_text, calibration_meta=rec.meta["calibration"],
                             pairing_token=TOKEN, record_root=root,
                             log=(logs.append if logs is not None else (lambda s: None)))


def wait_event(cam: CameraClient, name: str, timeout_s: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while True:
        for e in cam.events:
            if e.get("event") == name:
                return e
        left = deadline - time.monotonic()
        if left <= 0:
            raise AssertionError(f"no {name!r} event within {timeout_s} s (events: {cam.events})")
        try:
            m = cam.next_pushed(timeout_s=min(left, 1.0))
        except TimeoutError:
            continue
        if isinstance(m, dict):
            cam.events.append(m)


def _check_stopped_event(ev: dict, trial: str, frames: int) -> None:
    assert ev["event"] == "recording_stopped" and ev["trial"] == trial
    assert "OSError" in ev["error"] and "No space left on device" in ev["error"]
    assert ev["frames"] == frames


def test_a_failed_write_found_by_an_observe_is_pushed_and_the_observe_is_still_answered(rec_dir, tmp_path, monkeypatch) -> None:
    """The reviewer's case: frame 1's PNG write fails on the writer thread; the next observe finds it."""
    monkeypatch.setattr(recording, "encode_png_rgb", FailingEncoder(ok_calls=1))
    logs: list[str] = []
    service = make_service(rec_dir, tmp_path, logs=logs)
    with svc.ServiceThread(service) as st, CameraClient(st.url, TOKEN) as cam, CameraClient(st.url, TOKEN) as other:
        cam.request("record_start", trial="full-disk")
        served = [cam.observe(["grid"]).header["frame"]["index"] for _ in range(2)]
        wait_for(lambda: service._recorder is not None and service._recorder.error is not None)
        served += [cam.observe(["grid"]).header["frame"]["index"] for _ in range(2)]  # the first of these finds it
        assert served == [0, 1, 2, 0]  # every observe answered, no replay frame lost
        _check_stopped_event(wait_event(cam, "recording_stopped"), "full-disk", 1)
        _check_stopped_event(wait_event(other, "recording_stopped"), "full-disk", 1)  # every paired client
        assert cam.request("info")["recording"] is None
    assert any("full-disk" in s and "OSError" in s for s in logs)  # and the operator's console
    rec = Recording(tmp_path / "full-disk")  # what was written before the failure stays readable
    assert len(rec) == 1 and rec.meta["closed"] is True and "OSError" in rec.meta["error"]


def test_a_failed_write_found_by_record_stop_is_refused_pushed_and_stops_the_recorder(rec_dir, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(recording, "encode_png_rgb", FailingEncoder(ok_calls=0))
    service = make_service(rec_dir, tmp_path)
    with svc.ServiceThread(service) as st, CameraClient(st.url, TOKEN) as cam:
        cam.request("record_start", trial="t-fail")
        cam.observe(["grid"])
        wait_for(lambda: service._recorder is not None and service._recorder.error is not None)
        with pytest.raises(ServiceError) as ei:
            cam.request("record_stop")
        assert ei.value.code == "recording" and "OSError" in str(ei.value)
        _check_stopped_event(wait_event(cam, "recording_stopped"), "t-fail", 0)
        assert cam.request("info")["recording"] is None
        monkeypatch.undo()  # the disk has room again: the next trial records
        cam.request("record_start", trial="t-next")
        cam.observe(["grid"])
        assert cam.request("record_stop")["recording"]["frames"] == 1


def test_a_failed_write_found_by_the_raw_stream_is_pushed(rec_dir, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(recording, "encode_png_rgb", FailingEncoder(ok_calls=1))
    service = make_service(rec_dir, tmp_path, clock="realtime")
    with svc.ServiceThread(service) as st, CameraClient(st.url, TOKEN) as cam:
        cam.request("record_start", trial="stream-fail", rawFps=10)
        ev = wait_event(cam, "recording_stopped")
        assert ev["trial"] == "stream-fail" and "OSError" in ev["error"]
        assert cam.request("info")["recording"] is None
        assert cam.observe(["grid"]).header["ok"] is True  # the service goes on
