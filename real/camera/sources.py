"""Frame sources: the live ZED Mini over UVC (OpenCV), and the replay of a recording.

Live capture (spec 9 E1: "Capture the raw side-by-side stereo stream over UVC on the Mac with zed-open-capture or
OpenCV"). OpenCV, not zed-open-capture: zed-open-capture's README lists Linux as a prerequisite (with libusb, hidapi and
a udev rule), while Stereolabs' own OpenCV capture sample, zed-opencv-native, lists Windows, Linux and macOS and reads the
camera with `cv2.VideoCapture`, asking for twice the eye's width and splitting each frame in halves, left first. The
modes and frame rates are zed-open-capture's (`videocapture_def.hpp`): HD2K 2208 x 1242 at 15 fps; HD1080 at 15 or 30;
HD720 at 15, 30 or 60; VGA 672 x 376 at 15, 30, 60 or 100. On the Mac the backend is AVFoundation. Whether AVFoundation
gives the ZED Mini's 4416 x 1242 side-by-side mode at 15 fps, which device index the camera gets beside the built-in one,
and how a read behaves when the cable is pulled are UNVERIFIED until the hardware phase; the source therefore checks the
size of every frame (a built-in webcam delivers another size and is refused with CameraModeError), never assumes an index
(the CLI has no default device), and treats a stream that stops for longer than its read timeout as unplugged, both in
the capture thread and in `grab`, in case a read blocks. No camera is connected in the design phase: tests drive the
same code through `capture_factory` with a fake device.

Replay. A recording (recording.py) as a camera. clock "step": each grab returns the next frame in file order
(deterministic, the readiness gate's replayed stream); clock "realtime": frames follow their recorded times `t_s` like a
camera, and a grab returns the newest frame due. Realtime goes in `t_s` order, not file order: a trial log writes an
observation after its pipeline, so raw stream frames captured meanwhile come first in frames.jsonl and `t_s` goes back
there (frames with equal `t_s` keep their file order, and the later one is the one due). A frame's `index` is its line in
frames.jsonl in both modes. At the end a replay raises ReplayEnded unless it loops.
"""

from __future__ import annotations

import bisect
import threading
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from real.camera.errors import (BadRequest, CameraModeError, CameraNotFound, CameraServiceError, CameraUnplugged,
                                ReplayEnded)
from real.camera.frames import StereoFrame, sbs_size
from real.camera.recording import Recording

FETCHED = "2026-12-04"
SOURCES = {
    "zed_opencv_native_readme": {
        "url": "https://raw.githubusercontent.com/stereolabs/zed-opencv-native/master/README.md",
        "sha256": "2c7fa805250791c08bdccea024ca3e6e850b78be063a79d05e105c527e763cfe",
        "used_for": "Stereolabs' sample captures 'rectified images with the ZED or ZED-M Camera and OpenCV, without the "
                    "ZED SDK'; OS: Windows, Linux, MacOS",
    },
    "zed_opencv_native_python": {
        "url": "https://raw.githubusercontent.com/stereolabs/zed-opencv-native/master/python/zed_opencv_native.py",
        "sha256": "160098330afa02f158cf72a2bc516aac378afe2d221a34c87c1e03fb21365101",
        "used_for": "cv2.VideoCapture(0); CAP_PROP_FRAME_WIDTH = 2 x the eye's width, CAP_PROP_FRAME_HEIGHT = its height; "
                    "np.split(frame, 2, axis=1), left first; remap with maps from the factory .conf",
    },
    "zed_open_capture_readme": {
        "url": "https://raw.githubusercontent.com/stereolabs/zed-open-capture/master/README.md",
        "sha256": "24d3a52579ec255433aac67ff4ad2af2e4875717fe00652492dbf273aa80b190",
        "used_for": "prerequisites: Linux OS, GCC, CMake, libusb and hidapi, a udev rule; raw YUV 4:2:2 video",
    },
    "zed_open_capture_video_defs": {
        "url": "https://raw.githubusercontent.com/stereolabs/zed-open-capture/master/include/videocapture_def.hpp",
        "sha256": "794bf5d493c4c550a68087917ea3b908067479fbb66b04614ab2bcb087b8e1db",
        "used_for": "HD2K 2208x1242 at 15 fps; HD1080 1920x1080 at 15, 30; HD720 1280x720 at 15, 30, 60; VGA 672x376 at "
                    "15, 30, 60, 100",
    },
}
FPS_BY_MODE = {"HD2K": (15,), "HD1080": (15, 30), "HD720": (15, 30, 60), "WVGA": (15, 30, 60, 100)}

StatusCallback = Callable[[dict], None]


def avfoundation_capture(device: int):
    """The real device on the Mac. Only the CLI passes it; tests always inject a fake."""
    return cv2.VideoCapture(int(device), cv2.CAP_AVFOUNDATION)


class UVCSource:
    """The ZED Mini's side-by-side stream over UVC. A capture thread keeps the newest frame (one frame of memory, sized
    by the mode); `grab` waits for a frame captured after the call (fresh) or returns the newest one."""

    kind = "uvc"

    def __init__(self, device: int, mode: str = "HD2K", fps: int = 15, *, capture_factory=avfoundation_capture,
                 read_timeout_s: float = 2.0, reopen_interval_s: float = 1.0, open_timeout_s: float = 3.0):
        if mode not in FPS_BY_MODE:
            raise ValueError(f"unknown mode {mode!r}")
        if fps not in FPS_BY_MODE[mode]:
            raise ValueError(f"{mode} streams at {FPS_BY_MODE[mode]} fps, not {fps}")
        if device is None or int(device) < 0:
            raise ValueError("name the video device index explicitly")
        self.device = int(device)
        self.mode = mode
        self.fps = int(fps)
        self.size = sbs_size(mode)
        self._factory = capture_factory
        self.read_timeout_s = float(read_timeout_s)
        self.reopen_interval_s = float(reopen_interval_s)
        self.open_timeout_s = float(open_timeout_s)
        self._cond = threading.Condition()
        self._latest: StereoFrame | None = None
        self._count = 0
        self._error: CameraServiceError | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.on_status: StatusCallback | None = None

    # -- device ----------------------------------------------------------------------------------------------------

    def _open(self):
        cap = self._factory(self.device)
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            raise CameraNotFound(f"no video device at index {self.device} (is the ZED Mini plugged in, and does this "
                                 "terminal have camera access?)")
        w, h = self.size
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        deadline = time.monotonic() + self.open_timeout_s
        while True:
            ok, img = cap.read()
            if ok and img is not None:
                break
            if time.monotonic() > deadline or self._stop.is_set():
                cap.release()
                raise CameraNotFound(f"video device {self.device} opened but delivered no frame within "
                                     f"{self.open_timeout_s:g} s")
            self._stop.wait(0.01)
        self._check_shape(img, cap)
        return cap, img

    def _check_shape(self, img: np.ndarray, cap) -> None:
        w, h = self.size
        if img.ndim != 3 or img.shape[2] != 3 or img.shape[:2] != (h, w):
            cap.release()
            raise CameraModeError(f"video device {self.device} delivers {img.shape[1]}x{img.shape[0]}, not the ZED "
                                  f"Mini's side-by-side {w}x{h} ({self.mode}): another camera, or a mode it does not give")

    # -- state -----------------------------------------------------------------------------------------------------

    def _emit(self, event: dict) -> None:
        cb = self.on_status
        if cb is not None:
            try:
                cb(event)
            except Exception:  # noqa: BLE001 - a status listener must never stop the capture
                pass

    def _set_error(self, err: CameraServiceError) -> None:
        with self._cond:
            changed = self._error is None or type(self._error) is not type(err)
            self._error = err
            self._cond.notify_all()
        if changed:
            self._emit({"event": "camera_error", "code": err.code, "error": str(err)})

    def _publish(self, bgr: np.ndarray) -> None:
        t_mono, t_wall = time.monotonic(), time.time()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        with self._cond:
            recovered = self._error is not None
            self._latest = StereoFrame(self._count, t_mono, t_wall, rgb)
            self._count += 1
            self._error = None
            self._cond.notify_all()
        if recovered:
            self._emit({"event": "camera_ok"})

    # -- thread ----------------------------------------------------------------------------------------------------

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name=f"uvc-{self.device}", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        cap = None
        last_ok = time.monotonic()
        try:
            while not self._stop.is_set():
                if cap is None:
                    try:
                        cap, img = self._open()
                    except CameraServiceError as e:
                        self._set_error(e)
                        self._stop.wait(self.reopen_interval_s)
                        continue
                    self._publish(img)
                    last_ok = time.monotonic()
                    continue
                ok, img = cap.read()
                if ok and img is not None:
                    try:
                        self._check_shape(img, cap)
                    except CameraModeError as e:
                        cap = None
                        self._set_error(e)
                        self._stop.wait(self.reopen_interval_s)
                        continue
                    self._publish(img)
                    last_ok = time.monotonic()
                elif time.monotonic() - last_ok > self.read_timeout_s:
                    cap.release()
                    cap = None
                    self._set_error(CameraUnplugged(f"video device {self.device}: no frame for {self.read_timeout_s:g} s "
                                                    "(unplugged?)"))
                    self._stop.wait(self.reopen_interval_s)
                else:
                    self._stop.wait(0.005)
        finally:
            if cap is not None:
                cap.release()

    # -- API -------------------------------------------------------------------------------------------------------

    def grab(self, *, fresh: bool = True, timeout_s: float | None = None) -> StereoFrame:
        """The newest frame; with fresh, the first one captured after this call. Raises the source's error, or
        CameraUnplugged (CameraNotFound before any frame) if none comes within the timeout."""
        timeout = self.read_timeout_s if timeout_s is None else float(timeout_s)
        t_req = time.monotonic()
        deadline = t_req + timeout
        with self._cond:
            while True:
                if self._error is not None:
                    # a fresh instance each time: re-raising one object would grow its traceback on every call
                    raise type(self._error)(str(self._error))
                f = self._latest
                if f is not None and (not fresh or f.t_mono >= t_req):
                    return f
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                self._cond.wait(left)
            had_frames = self._count > 0
        err: CameraServiceError
        if had_frames:
            err = CameraUnplugged(f"video device {self.device}: no new frame within {timeout:g} s (unplugged?)")
        else:
            err = CameraNotFound(f"video device {self.device}: no frame yet")
        self._set_error(err)
        raise err

    def peek(self) -> StereoFrame | None:
        with self._cond:
            return self._latest

    def seek(self, index: int) -> None:
        raise BadRequest("the live camera cannot seek")

    def status(self) -> dict:
        with self._cond:
            err = self._error
            return {"kind": self.kind, "device": self.device, "mode": self.mode, "fps": self.fps, "frames": self._count,
                    "error": None if err is None else {"code": err.code, "error": str(err)}}

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None


class ReplaySource:
    """A recording replayed as a camera (module docstring). The cursor is the source's, shared by every client."""

    kind = "replay"

    def __init__(self, recording: Recording | str | Path, *, clock: str = "step", loop: bool = False,
                 speed: float = 1.0, verify: bool = True):
        if clock not in ("step", "realtime"):
            raise ValueError("clock is 'step' or 'realtime'")
        if not speed > 0:
            raise ValueError("speed must be positive")
        self.recording = recording if isinstance(recording, Recording) else Recording(recording)
        self.mode = self.recording.mode
        self.clock = clock
        self.loop = bool(loop)
        self.speed = float(speed)
        self.verify = bool(verify)
        # realtime plays in t_s order (module docstring): _order[j] is the line of the j-th frame in time, _times[j] its
        # time from the earliest frame (sorted; a frame written before the first line's frame was captured has t_s < 0)
        t = [e.t_s for e in self.recording.entries]
        self._order = sorted(range(len(t)), key=lambda k: t[k])
        self._t_min = t[self._order[0]]
        self._times = [t[k] - self._t_min for k in self._order]
        self._lock = threading.Lock()
        self._cursor = 0
        self._t_start: float | None = None
        self._last_served = -1
        self._served = 0
        self._peeked: tuple[int, StereoFrame] | None = None
        self.on_status: StatusCallback | None = None

    def start(self) -> None:
        with self._lock:
            if self._t_start is None:
                self._t_start = time.monotonic()

    def _due(self, now: float) -> tuple[int, int, int]:
        """(loop count, position in time order, line in frames.jsonl) of the newest frame due at `now` in realtime."""
        n = len(self._times)
        elapsed = (now - (self._t_start if self._t_start is not None else now)) * self.speed
        span = self._times[-1] + (self._times[-1] - self._times[-2] if n > 1 else 1.0)
        laps = 0
        if self.loop and elapsed >= span:
            laps = int(elapsed // span)
            elapsed -= laps * span
        j = max(bisect.bisect_right(self._times, elapsed) - 1, 0)
        return laps, j, self._order[j]

    def grab(self, *, fresh: bool = True, timeout_s: float | None = None) -> StereoFrame:
        if self.clock == "step":
            with self._lock:
                k = self._cursor
                if k >= len(self.recording):
                    if not self.loop:
                        raise ReplayEnded(f"replay of {self.recording.root.name} ended after {len(self.recording)} frames")
                    k = 0
                self._cursor = k + 1
                self._served += 1
        else:
            self.start()
            deadline = time.monotonic() + (5.0 if timeout_s is None else float(timeout_s))
            while True:
                now = time.monotonic()
                laps, j, k = self._due(now)
                elapsed = (now - self._t_start) * self.speed
                key = laps * len(self._times) + k
                if not self.loop and elapsed > self._times[-1] and j == len(self._times) - 1 and self._last_served == key:
                    raise ReplayEnded(f"replay of {self.recording.root.name} ended after {len(self.recording)} frames")
                if not fresh or key != self._last_served:
                    self._last_served = key
                    break
                if now > deadline:
                    raise CameraUnplugged("replay: no new frame within the timeout")
                time.sleep(0.002)
            with self._lock:
                self._served += 1
        sbs, mask, e = self.recording.frame(k, verify=self.verify)
        return StereoFrame(k, time.monotonic(), time.time(), sbs, mask, source_t_s=e.t_s)

    def next_has_mask(self) -> bool | None:
        """step: whether the frame the next grab returns carries a recorded mask (None at the end of a replay that does
        not loop: that grab raises ReplayEnded); realtime: None (a grab consumes nothing there)."""
        if self.clock != "step":
            return None
        with self._lock:
            k = self._cursor
        if k >= len(self.recording):
            if not self.loop:
                return None
            k = 0
        return bool(self.recording.entries[k].mask)

    def peek(self) -> StereoFrame | None:
        """realtime: the frame due now, without consuming it (the recorder's raw stream); step: None."""
        if self.clock != "realtime" or self._t_start is None:
            return None
        laps, _, k = self._due(time.monotonic())
        key = laps * len(self._times) + k
        cached = self._peeked
        if cached is not None and cached[0] == key:
            return cached[1]
        sbs, mask, e = self.recording.frame(k, verify=self.verify)
        f = StereoFrame(key, time.monotonic(), time.time(), sbs, mask, source_t_s=e.t_s)
        self._peeked = (key, f)
        return f

    def seek(self, index: int) -> None:
        if not 0 <= int(index) < len(self.recording):
            raise BadRequest(f"seek index {index} outside 0..{len(self.recording) - 1}")
        with self._lock:
            self._cursor = int(index)
            self._last_served = -1
            self._t_start = time.monotonic() - (self.recording.entries[int(index)].t_s - self._t_min) / self.speed

    def status(self) -> dict:
        with self._lock:
            return {"kind": self.kind, "recording": self.recording.root.name, "mode": self.mode,
                    "frames": len(self.recording), "cursor": self._cursor if self.clock == "step" else None,
                    "served": self._served, "clock": self.clock, "loop": self.loop, "speed": self.speed, "error": None}

    def close(self) -> None:
        pass
