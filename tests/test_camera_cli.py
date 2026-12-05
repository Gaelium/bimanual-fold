"""The command line's service (real/camera/__main__.py build): the hardware-phase path `serve --source uvc ...
--record-root` records trial logs that read back, and replay, in the recording format.

No camera is opened: build()'s UVCSource gets a fake device (test_camera_sources.FakeCapture) that shows a synthetic
WVGA scene of the rig's table.
"""

from __future__ import annotations

import functools
import json

import cv2
import numpy as np
import pytest

from real.camera import __main__ as cli
from real.camera import service as svc
from real.camera import synthetic as sy
from real.camera.client import CameraClient
from real.camera.masks import BackgroundSubtraction
from real.camera.recording import Recording
from real.camera.sources import ReplaySource, UVCSource
from real.depth.calibration import to_conf_text
from real.depth.geometry import nominal_left_pose
from test_camera_sources import FakeCapture

BOX = sy.Box(0.0, 0.0, 0.1, 0.08, 0.02)


class SceneDevice:
    """A fake ZED Mini that shows one synthetic side-by-side image (BGR, as OpenCV reads it) until told otherwise."""

    def __init__(self, sbs_rgb: np.ndarray):
        self.show(sbs_rgb)

    def show(self, sbs_rgb: np.ndarray) -> None:
        self.img = cv2.cvtColor(sbs_rgb, cv2.COLOR_RGB2BGR)

    def factory(self, index: int):
        return FakeCapture(True, lambda: (True, self.img.copy()))


@pytest.fixture(scope="module")
def scene():
    s = sy.Scene(seed=5)
    empty, calib, pose = sy.stereo_frame(s, "WVGA", None)
    box, _, _ = sy.stereo_frame(s, "WVGA", BOX, index=1)
    return empty, box, calib, pose


def _factory_files(tmp_path, calib, pose, *, passed: bool = True):
    conf = tmp_path / "SN12345.conf"  # a factory file's name; its zero distortion is marked synthetic so it parses
    conf.write_text(to_conf_text([calib], synthetic_ideal=True))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = pose.R, pose.t
    cam = tmp_path / "camera.json"
    cam.write_text(json.dumps({"step": "camera", "T_W_C": T.tolist(), "verdict": "PASS" if passed else "FAIL",
                               "pass": passed}))
    return conf, cam


def _uvc_args(conf, cam, root, *extra):
    return cli.make_parser().parse_args(["serve", "--source", "uvc", "--device", "1", "--mode", "WVGA", "--fps", "15",
                                         "--calibration", str(conf), "--camera-json", str(cam), "--record-root",
                                         str(root), *extra])


def test_a_live_trial_log_from_the_cli_reads_back_and_replays(tmp_path, scene, monkeypatch) -> None:
    """`serve --source uvc --calibration SN<serial>.conf --record-root ...`: the trial log names the .conf it saved
    (calibration.conf), keeps the factory file's name beside it, and Recording / ReplaySource / `serve --source replay`
    read it back with the frames, grids, calibration and pose the service used."""
    empty, box, calib, pose = scene
    dev = SceneDevice(empty.sbs)
    monkeypatch.setattr(cli, "UVCSource", functools.partial(UVCSource, capture_factory=dev.factory))
    conf, cam = _factory_files(tmp_path, calib, pose)
    root = tmp_path / "trials"
    service = cli.build(_uvc_args(conf, cam, root))
    token = service.pairing_token
    with svc.ServiceThread(service) as st, CameraClient(st.url, token) as c:
        assert c.request("set_background", frames=1)["mask"]["reference_frames"] == 1  # the empty table
        dev.show(box.sbs)
        c.request("record_start", trial="R1-01")
        served = [c.observe(["grid", "raw"]) for _ in range(2)]
        assert c.request("record_stop")["recording"]["frames"] == 2
    g = served[0].arrays["grid"]
    assert g[0].sum() > 1000 and abs(float(np.median(g[1][g[0] > 0])) - BOX.height) < 0.003  # the live path works

    trial = root / "R1-01"
    meta = json.loads((trial / "recording.json").read_text())
    assert meta["calibration"]["file"] == "calibration.conf"
    assert meta["calibration"]["source_file"] == "SN12345.conf" and meta["calibration"]["serial"] == "12345"
    rec = Recording(trial)
    assert rec.calibration_text == conf.read_text()
    back = rec.calibration()
    assert back.size == (672, 376) and back.serial == "12345"
    assert np.array_equal(rec.pose().R, pose.R) and np.array_equal(rec.pose().t, pose.t)
    src = ReplaySource(rec)
    for k, o in enumerate(served):
        np.testing.assert_array_equal(src.grab().sbs, o.arrays["raw"])
        gk = rec.grid(k)
        np.testing.assert_array_equal(np.stack([gk["mask"], gk["height"]]).astype(np.float32), o.arrays["grid"])

    # the trial log is a replay source for the CLI too
    replay = cli.build(cli.make_parser().parse_args(["serve", "--source", "replay", "--recording", str(trial)]))
    assert isinstance(replay.processor.masker, BackgroundSubtraction)  # live frames carry no mask
    assert replay.calibration_meta["file"] == "calibration.conf"
    with svc.ServiceThread(replay) as st, CameraClient(st.url, replay.pairing_token) as c:
        for o in served:
            np.testing.assert_array_equal(c.observe(["raw"]).arrays["raw"], o.arrays["raw"])
