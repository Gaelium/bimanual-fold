"""Frame sources (real/camera/sources.py): the UVC path against a fake device, and the replay.

No camera is connected in the design phase and no test opens a real device: every UVCSource here gets a fake
`capture_factory` with cv2.VideoCapture's interface (isOpened, set, read, release).
"""

from __future__ import annotations

import hashlib
import threading
import time

import cv2
import numpy as np
import pytest

from real.camera import synthetic as sy
from real.camera.errors import BadRequest, CameraModeError, CameraNotFound, CameraUnplugged, ReplayEnded
from real.camera.frames import mode_of_sbs, sbs_size
from real.camera.sources import ReplaySource, UVCSource, avfoundation_capture


class FakeCapture:
    """cv2.VideoCapture's surface. `script` is a callable read() -> (ok, frame) driven by the test."""

    def __init__(self, opened: bool, read):
        self.opened = opened
        self._read = read
        self.props: dict[int, float] = {}
        self.released = False

    def isOpened(self) -> bool:  # noqa: N802 - OpenCV's name
        return self.opened

    def set(self, prop: int, value: float) -> bool:
        self.props[prop] = value
        return True

    def read(self):
        time.sleep(0.002)
        return self._read()

    def release(self) -> None:
        self.released = True


class FakeDevice:
    """A device that can be plugged, unplugged and asked for frames of a given size (BGR, like OpenCV)."""

    def __init__(self, size=(1344, 376), present: bool = True):
        self.size = size
        self.present = present
        self.streaming = True
        self.opens = 0
        self.captures: list[FakeCapture] = []
        self.n = 0

    def frame(self) -> np.ndarray:
        w, h = self.size
        img = np.zeros((h, w, 3), np.uint8)
        img[..., 0] = 200  # blue in BGR
        img[..., 2] = 10
        img[0, 0, 1] = self.n % 256
        self.n += 1
        return img

    def read(self):
        if not (self.present and self.streaming):
            return False, None
        return True, self.frame()

    def factory(self, index: int):
        self.opens += 1
        cap = FakeCapture(self.present, self.read)
        self.captures.append(cap)
        return cap


def wait_for(cond, timeout=5.0) -> None:
    t = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > t:
            raise AssertionError("condition not met in time")
        time.sleep(0.01)


def test_the_real_capture_factory_is_never_called_in_tests() -> None:
    # The default factory opens AVFoundation devices; the CLI is its only caller. This test only checks its identity.
    assert avfoundation_capture.__name__ == "avfoundation_capture"
    with pytest.raises(ValueError, match="device"):
        UVCSource(-1, "WVGA", 15, capture_factory=FakeDevice().factory)


def test_side_by_side_sizes_follow_the_modes() -> None:
    assert sbs_size("HD2K") == (4416, 1242)
    assert sbs_size("WVGA") == (1344, 376)
    assert mode_of_sbs(4416, 1242) == "HD2K" and mode_of_sbs(1920, 1080) is None


def test_fps_must_be_one_the_mode_streams_at() -> None:
    with pytest.raises(ValueError, match="15"):
        UVCSource(1, "HD2K", 30, capture_factory=FakeDevice().factory)


def test_streaming_frames_are_rgb_and_the_requested_mode_is_set() -> None:
    dev = FakeDevice()
    src = UVCSource(1, "WVGA", 15, capture_factory=dev.factory)
    src.start()
    try:
        f = src.grab(timeout_s=2)
        assert f.sbs.shape == (376, 1344, 3)
        assert f.sbs[5, 5].tolist() == [10, 0, 200]  # BGR (200, 0, 10) became RGB
        cap = dev.captures[0]
        assert cap.props[cv2.CAP_PROP_FRAME_WIDTH] == 1344 and cap.props[cv2.CAP_PROP_FRAME_HEIGHT] == 376
        assert cap.props[cv2.CAP_PROP_FPS] == 15
        g = src.grab(fresh=True, timeout_s=2)
        assert g.index > f.index and g.t_mono >= f.t_mono
    finally:
        src.close()


def test_a_missing_camera_is_a_typed_error_and_is_retried() -> None:
    dev = FakeDevice(present=False)
    events: list[dict] = []
    src = UVCSource(3, "WVGA", 15, capture_factory=dev.factory, reopen_interval_s=0.05)
    src.on_status = events.append
    src.start()
    try:
        with pytest.raises(CameraNotFound) as ei:
            src.grab(timeout_s=0.3)
        assert ei.value.code == "camera_not_found"
        assert src.status()["error"]["code"] == "camera_not_found"
        assert events and events[0]["event"] == "camera_error" and events[0]["code"] == "camera_not_found"
        wait_for(lambda: dev.opens >= 3)  # it keeps trying to open the device
        dev.present = True  # plugged in later: the source recovers on its own; until then grab raises at once
        wait_for(lambda: src.status()["error"] is None)
        f = src.grab(timeout_s=3)
        assert f.sbs.shape == (376, 1344, 3)
        assert events[-1] == {"event": "camera_ok"}
        assert all(c.released for c in dev.captures[:-1])
    finally:
        src.close()


def test_another_camera_with_another_frame_size_is_refused() -> None:
    dev = FakeDevice(size=(1280, 720))  # a built-in webcam, say
    src = UVCSource(0, "WVGA", 15, capture_factory=dev.factory, reopen_interval_s=0.05)
    src.start()
    try:
        with pytest.raises(CameraModeError) as ei:
            src.grab(timeout_s=0.5)
        assert ei.value.code == "camera_mode" and "1280x720" in str(ei.value)
    finally:
        src.close()


def test_an_unplugged_camera_is_reported_and_recovers_when_plugged_back() -> None:
    dev = FakeDevice()
    events: list[dict] = []
    src = UVCSource(1, "WVGA", 15, capture_factory=dev.factory, read_timeout_s=0.2, reopen_interval_s=0.05)
    src.on_status = events.append
    src.start()
    try:
        src.grab(timeout_s=2)
        dev.present = False  # cable pulled: reads fail, the device cannot be reopened
        wait_for(lambda: src.status()["error"] is not None)
        with pytest.raises((CameraUnplugged, CameraNotFound)) as ei:
            src.grab(timeout_s=0.3)
        assert ei.value.code in ("camera_unplugged", "camera_not_found")
        assert events[0]["code"] == "camera_unplugged"
        dev.present = True
        wait_for(lambda: src.status()["error"] is None)
        f = src.grab(timeout_s=3)
        assert f.sbs.shape == (376, 1344, 3) and events[-1] == {"event": "camera_ok"}
    finally:
        src.close()


def test_a_read_that_stops_delivering_is_caught_by_grab_too() -> None:
    """If a read blocks or keeps failing quietly, grab's own timeout reports the camera as unplugged."""
    dev = FakeDevice()
    src = UVCSource(1, "WVGA", 15, capture_factory=dev.factory, read_timeout_s=30.0)
    src.start()
    try:
        src.grab(timeout_s=2)
        dev.streaming = False  # reads fail, but the thread's own timeout (30 s) has not run out
        with pytest.raises(CameraUnplugged) as ei:
            src.grab(fresh=True, timeout_s=0.2)
        assert ei.value.code == "camera_unplugged"
        assert src.status()["error"]["code"] == "camera_unplugged"
        dev.streaming = True
        wait_for(lambda: src.status()["error"] is None)  # the next frame clears it
        assert src.grab(timeout_s=2) is not None
    finally:
        src.close()


def test_the_live_camera_cannot_seek() -> None:
    src = UVCSource(1, "WVGA", 15, capture_factory=FakeDevice().factory)
    with pytest.raises(BadRequest):
        src.seek(0)


@pytest.fixture(scope="module")
def wvga_recording(tmp_path_factory):
    out = tmp_path_factory.mktemp("rec") / "wvga"
    return sy.write_recording(out, "WVGA", [None, sy.Box(0.0, 0.0, 0.1, 0.08, 0.02), sy.Box(0.05, 0.02, 0.12, 0.1, 0.03)])


def _digest(f) -> str:
    return hashlib.sha256(f.sbs.tobytes() + (f.mask.tobytes() if f.mask is not None else b"")).hexdigest()


def test_step_replay_is_deterministic_and_ends(wvga_recording) -> None:
    a = ReplaySource(wvga_recording)
    b = ReplaySource(wvga_recording)
    da = [_digest(a.grab()) for _ in range(3)]
    db = [_digest(b.grab()) for _ in range(3)]
    assert da == db and len(set(da)) == 3
    with pytest.raises(ReplayEnded) as ei:
        a.grab()
    assert ei.value.code == "replay_end"
    a.seek(0)
    assert [_digest(a.grab()) for _ in range(3)] == da
    with pytest.raises(BadRequest):
        a.seek(3)


def test_a_looping_replay_starts_over(wvga_recording) -> None:
    src = ReplaySource(wvga_recording, loop=True)
    idx = [src.grab().index for _ in range(7)]
    assert idx == [0, 1, 2, 0, 1, 2, 0]


def test_realtime_replay_follows_the_recorded_times(wvga_recording) -> None:
    src = ReplaySource(wvga_recording, clock="realtime", speed=4.0)  # frames 0.2 s apart -> 0.05 s at 4x
    src.start()
    t0 = time.monotonic()
    idx = [src.grab(fresh=True).index for _ in range(3)]
    assert idx == [0, 1, 2]
    assert time.monotonic() - t0 >= 0.09  # frames 1 and 2 were waited for
    with pytest.raises(ReplayEnded):
        src.grab(fresh=True, timeout_s=1.0)


def test_concurrent_step_grabs_never_serve_a_frame_twice(wvga_recording) -> None:
    src = ReplaySource(wvga_recording, loop=False)
    got: list[int] = []
    lock = threading.Lock()

    def worker():
        try:
            f = src.grab()
            with lock:
                got.append(f.index)
        except ReplayEnded:
            pass

    ts = [threading.Thread(target=worker) for _ in range(5)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert sorted(got) == [0, 1, 2]
