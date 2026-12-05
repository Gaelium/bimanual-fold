"""Review round 2's smaller trial-log and request rules.

- `fresh` is a JSON boolean: the string "false" (truthy in Python) and other non-booleans are a `bad_request`, refused
  before a step replay's frame is used up.
- The recorder's byte bound is exact: a frame is written only if all of it (side-by-side PNG, mask, grid) fits, and
  nothing queued is written once the recorder has stopped.
- A trial log keeps the empty-table reference background subtraction used (`background.png`, the rectified left
  per-pixel median), so `serve --source replay --recording <trial>` rebuilds the trial's masks and grids without a
  separate empty-table recording. `set_background` is refused while recording: a trial log has one reference.

No hardware: synthetic WVGA scenes, a fake UVC device (test_camera_cli.SceneDevice) and an ephemeral loopback port.
"""

from __future__ import annotations

import functools
import json
import threading

import numpy as np
import pytest

from real.camera import __main__ as cli
from real.camera import recording
from real.camera import service as svc
from real.camera import synthetic as sy
from real.camera.client import CameraClient, ServiceError
from real.camera.frames import StereoFrame, sbs_size
from real.camera.masks import BackgroundSubtraction, RecordedMask
from real.camera.processor import Processor
from real.camera.recording import Recording, RecordingWriter, encode_png_rgb
from real.camera.sources import ReplaySource, UVCSource
from real.depth.calibration import to_conf_text
from test_camera_cli import SceneDevice, _factory_files, _uvc_args

TOKEN = "test-pairing-token-trial-details-0"
BOX = sy.Box(0.0, 0.0, 0.1, 0.08, 0.02)


@pytest.fixture(scope="module")
def rec_dir(tmp_path_factory):
    return sy.write_recording(tmp_path_factory.mktemp("rec") / "wvga", "WVGA", [None, BOX, sy.Box(0.05, 0.02, 0.12, 0.1, 0.03)])


@pytest.fixture(scope="module")
def scene():
    s = sy.Scene(seed=5)
    empty, calib, pose = sy.stereo_frame(s, "WVGA", None)
    box, _, _ = sy.stereo_frame(s, "WVGA", BOX, index=1)
    return empty, box, calib, pose


def _writer(path, **kw) -> RecordingWriter:
    calib = sy.mode_calibration("WVGA")
    return RecordingWriter(path, mode="WVGA", calibration_text=to_conf_text([calib], synthetic_ideal=True),
                           calibration_meta={"serial": None, "synthetic_ideal": True, "lens_model": "auto"}, pose=None,
                           pose_source="", source={"kind": "test"}, **kw)


# -- fresh is a JSON boolean ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("fresh", ["false", "true", 0, 1, None, [True]])
def test_a_non_boolean_fresh_is_a_bad_request_and_uses_up_no_frame(rec_dir, fresh) -> None:
    rec = Recording(rec_dir)
    service = svc.CameraService(ReplaySource(rec), Processor(rec.calibration(), rec.pose(), RecordedMask()),
                                calibration_text=rec.calibration_text, pairing_token=TOKEN, log=lambda s: None)
    with svc.ServiceThread(service) as st, CameraClient(st.url, TOKEN) as cam:
        for op in ("observe", "subscribe"):
            with pytest.raises(ServiceError) as ei:
                cam.request(op, include=["raw"], fresh=fresh)
            assert ei.value.code == "bad_request" and "fresh" in str(ei.value)
        assert cam.observe(["raw"], fresh=False).header["frame"]["index"] == 0
        assert cam.observe(["raw"], fresh=True).header["frame"]["index"] == 1


# -- the byte bound is exact ---------------------------------------------------------------------------------------


def test_a_frame_is_written_only_if_all_of_it_fits_the_byte_bound(tmp_path, scene) -> None:
    """Its side-by-side PNG alone fits; with its mask and grid it does not. Nothing of it is written."""
    _, box, _, _ = scene
    grid = {"mask": np.ones((136, 168), np.float32), "height": np.random.default_rng(0).random((136, 168), np.float32)}
    png = len(encode_png_rgb(box.sbs))
    w = _writer(tmp_path / "r", max_bytes=png + 10)
    w.put(box, grid=grid)
    s = w.close()
    assert s["frames"] == 0 and s["bytes"] == 0 and s["dropped"] == 1 and "max_bytes" in s["stopped_reason"]
    assert [p for d in ("sbs", "mask", "grid") for p in (tmp_path / "r" / d).iterdir()] == []


def test_the_recorded_bytes_are_what_is_on_disk_and_stay_within_the_bound(tmp_path, scene) -> None:
    _, box, _, _ = scene
    grid = {"mask": np.ones((136, 168), np.float32), "height": np.full((136, 168), 0.02, np.float32)}
    w = _writer(tmp_path / "r", max_bytes=10 ** 9)
    w.put(box, grid=grid)
    s = w.close()
    on_disk = sum(p.stat().st_size for d in ("sbs", "mask", "grid") for p in (tmp_path / "r" / d).iterdir())
    assert s["frames"] == 1 and s["bytes"] == on_disk


def test_nothing_queued_is_written_once_the_recorder_has_stopped(tmp_path, monkeypatch) -> None:
    """A large frame stops the recorder at its byte bound; a small frame queued behind it would fit, and is dropped."""
    w2, h = sbs_size("WVGA")
    big = StereoFrame(0, 0.0, 0.0, np.random.default_rng(1).integers(0, 256, (h, w2, 3), np.uint8))
    small = StereoFrame(1, 0.1, 0.0, np.zeros((h, w2, 3), np.uint8))
    gate = threading.Event()
    real = recording.encode_png_rgb

    def held(rgb):
        gate.wait(10)  # the writer waits here on the first frame until both are queued
        return real(rgb)

    monkeypatch.setattr(recording, "encode_png_rgb", held)
    w = _writer(tmp_path / "r", max_bytes=200_000)  # the small frame's PNG is a few kB, the big one's about 1.5 MB
    assert len(real(small.sbs)) < 200_000 < len(real(big.sbs))
    w.put(big, block_s=10.0)
    w.put(small, block_s=10.0)
    gate.set()
    s = w.close()
    assert s["frames"] == 0 and s["dropped"] == 2 and "max_bytes" in s["stopped_reason"]
    assert (tmp_path / "r" / "frames.jsonl").read_text() == ""


# -- a trial log keeps its empty-table reference -------------------------------------------------------------------


def _live_service(tmp_path, scene, monkeypatch):
    empty, box, calib, pose = scene
    dev = SceneDevice(empty.sbs)
    monkeypatch.setattr(cli, "UVCSource", functools.partial(UVCSource, capture_factory=dev.factory))
    conf, cam = _factory_files(tmp_path, calib, pose)
    return cli.build(_uvc_args(conf, cam, tmp_path / "trials")), dev


def test_a_live_trial_log_keeps_its_background_and_its_replay_rebuilds_the_grids(tmp_path, scene, monkeypatch) -> None:
    empty, box, _, _ = scene
    service, dev = _live_service(tmp_path, scene, monkeypatch)
    with svc.ServiceThread(service) as st, CameraClient(st.url, service.pairing_token) as c:
        c.request("set_background", frames=2)
        dev.show(box.sbs)
        c.request("record_start", trial="R1-02")
        served = [c.observe(["grid", "mask"]) for _ in range(2)]
        assert c.request("record_stop")["recording"]["frames"] == 2
    trial = tmp_path / "trials" / "R1-02"
    meta = json.loads((trial / "recording.json").read_text())
    bg = meta["background"]
    assert bg["file"] == "background.png" and bg["frames"] == 2 and bg["mask"]["name"] == "background"
    ref = Recording(trial).background()
    assert ref is not None and ref.shape == (376, 672, 3) and ref.dtype == np.uint8
    assert served[0].arrays["grid"][0].sum() > 1000  # the live mask found the box

    replay = cli.build(cli.make_parser().parse_args(["serve", "--source", "replay", "--recording", str(trial)]))
    masker = replay.processor.masker
    assert isinstance(masker, BackgroundSubtraction) and masker.ready
    assert masker.describe()["reference_frames"] == 2 and "background.png" in masker.describe()["reference_source"]
    with svc.ServiceThread(replay) as st, CameraClient(st.url, replay.pairing_token) as c:
        for o in served:
            r = c.observe(["grid", "mask"])
            np.testing.assert_array_equal(r.arrays["mask"], o.arrays["mask"])
            np.testing.assert_array_equal(r.arrays["grid"], o.arrays["grid"])


def test_set_background_is_refused_while_recording(tmp_path, scene, monkeypatch) -> None:
    service, dev = _live_service(tmp_path, scene, monkeypatch)
    with svc.ServiceThread(service) as st, CameraClient(st.url, service.pairing_token) as c:
        c.request("set_background", frames=1)
        c.request("record_start", trial="R1-03")
        with pytest.raises(ServiceError) as ei:
            c.request("set_background", frames=1)
        assert ei.value.code == "bad_request" and "recording" in str(ei.value)
        c.request("record_stop")
        assert c.request("set_background", frames=1)["mask"]["reference_frames"] == 1


def test_a_trial_log_without_a_reference_has_no_background(tmp_path, scene, monkeypatch) -> None:
    service, dev = _live_service(tmp_path, scene, monkeypatch)
    with svc.ServiceThread(service) as st, CameraClient(st.url, service.pairing_token) as c:
        c.request("record_start", trial="R1-04")
        c.observe(["raw"])
        c.request("record_stop")
    trial = tmp_path / "trials" / "R1-04"
    assert json.loads((trial / "recording.json").read_text())["background"] is None
    assert Recording(trial).background() is None
    replay = cli.build(cli.make_parser().parse_args(["serve", "--source", "replay", "--recording", str(trial)]))
    assert not replay.processor.masker.ready


def test_an_explicit_background_recording_wins_over_the_trial_logs_own(tmp_path, scene, monkeypatch) -> None:
    empty, box, _, _ = scene
    service, dev = _live_service(tmp_path, scene, monkeypatch)
    with svc.ServiceThread(service) as st, CameraClient(st.url, service.pairing_token) as c:
        c.request("set_background", frames=1)
        c.request("record_start", trial="R1-05")
        c.observe(["raw"])
        c.request("record_stop")
        dev.show(box.sbs)  # a "background" recording that is not the empty table
        c.request("record_start", trial="other-bg")
        c.observe(["raw"])
        c.request("record_stop")
    root = tmp_path / "trials"
    replay = cli.build(cli.make_parser().parse_args(["serve", "--source", "replay", "--recording", str(root / "R1-05"),
                                                     "--background-recording", str(root / "other-bg")]))
    d = replay.processor.masker.describe()
    assert "other-bg" in d["reference_source"] and d["reference_frames"] == 1


def test_the_recordings_background_is_stored_losslessly(tmp_path, scene) -> None:
    empty, _, _, _ = scene
    left = np.ascontiguousarray(empty.left)
    w = _writer(tmp_path / "r", background=left, background_meta={"frames": 3, "mask": {"name": "background"}})
    w.put(empty)
    w.close()
    np.testing.assert_array_equal(Recording(tmp_path / "r").background(), left)
