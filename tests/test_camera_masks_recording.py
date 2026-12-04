"""The cloth mask sources (real/camera/masks.py) and the recording format (real/camera/recording.py)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from real.camera import synthetic as sy
from real.camera.errors import MaskUnavailable, RecordingError
from real.camera.frames import StereoFrame
from real.camera.masks import MAX_REFERENCE_FRAMES, BackgroundSubtraction, RecordedMask
from real.camera.processor import Processor
from real.camera.recording import FORMAT, Recording, RecordingWriter, trial_dir
from real.depth.calibration import to_conf_text

BOX = sy.Box(0.03, -0.02, 0.11, 0.09, 0.02)


@pytest.fixture(scope="module")
def scene_frames():
    scene = sy.Scene(seed=3)
    empty, calib, pose = sy.stereo_frame(scene, "WVGA", None)
    box, _, _ = sy.stereo_frame(scene, "WVGA", BOX, index=1)
    return empty, box, calib, pose


def test_background_subtraction_finds_a_contrasting_shirt(scene_frames) -> None:
    empty, box, calib, pose = scene_frames
    proc = Processor(calib, pose, BackgroundSubtraction())
    bs = proc.masker
    assert not bs.ready
    with pytest.raises(MaskUnavailable):
        bs(box, proc.rectified(box)[0])
    bs.set_reference([proc.rectified(empty)[0]])
    m = bs(box, proc.rectified(box)[0], proc.pipeline.grid_roi)
    truth = box.mask
    iou = (m & truth).sum() / (m | truth).sum()
    assert iou > 0.97
    u0, v0, u1, v1 = proc.pipeline.grid_roi
    outside = np.ones_like(m)
    outside[v0:v1, u0:u1] = False
    assert not m[outside].any()  # nothing outside the grid's crop
    assert not bs(empty, proc.rectified(empty)[0]).any()  # the empty table itself is not cloth


def test_background_reference_bounds(scene_frames) -> None:
    empty, box, calib, pose = scene_frames
    bs = BackgroundSubtraction()
    with pytest.raises(ValueError):
        bs.set_reference([])
    with pytest.raises(ValueError):
        bs.set_reference([empty.left.copy()] * (MAX_REFERENCE_FRAMES + 1))
    bs.set_reference([np.ascontiguousarray(empty.left)] * 3)  # the median of identical frames is the frame
    assert bs.reference_frames == 3
    with pytest.raises(MaskUnavailable, match="size"):
        bs(box, np.zeros((10, 10, 3), np.uint8))
    assert "UNVERIFIED" in bs.describe()["status"]


def test_the_recorded_mask_needs_a_frame_that_carries_one(scene_frames) -> None:
    empty, box, _, _ = scene_frames
    assert RecordedMask()(box, box.left).sum() == box.mask.sum()
    with pytest.raises(MaskUnavailable):
        RecordedMask()(StereoFrame(0, 0.0, 0.0, box.sbs), box.left)


def _writer(root, **kw):
    calib = sy.mode_calibration("WVGA")
    return RecordingWriter(root, mode="WVGA", calibration_text=to_conf_text([calib], synthetic_ideal=True),
                           calibration_meta={"serial": None, "synthetic_ideal": True}, pose=None, pose_source="",
                           source={"kind": "test"}, **kw)


def test_a_recording_round_trips_losslessly_and_checks_its_files(tmp_path, scene_frames) -> None:
    empty, box, _, _ = scene_frames
    w = _writer(tmp_path / "r")
    grid = {"mask": np.ones((3, 4), np.float32), "height": np.full((3, 4), 0.01, np.float32)}
    w.put(empty, kind="observation")
    w.put(box, grid=grid, kind="observation")
    assert w.close() == {"frames": 2, "bytes": w.bytes, "dropped": 0, "stopped_reason": None}
    rec = Recording(tmp_path / "r")
    assert rec.meta["format"] == FORMAT and rec.meta["eye_width"] == 672 and rec.meta["closed"]
    sbs, mask, e = rec.frame(1)
    np.testing.assert_array_equal(sbs, box.sbs)
    np.testing.assert_array_equal(mask, box.mask)
    assert rec.frame(0)[1] is not None and rec.grid(0) is None
    np.testing.assert_array_equal(rec.grid(1)["height"], grid["height"])
    assert rec.calibration().size == (672, 376) and rec.pose() is None
    # a frame file changed after recording is refused
    p = tmp_path / "r" / e.sbs
    p.write_bytes(p.read_bytes()[:-1] + b"\x00")
    with pytest.raises(RecordingError, match="sha256"):
        rec.frame(1)


def test_the_writer_refuses_past_its_frame_bound_and_a_non_empty_directory(tmp_path, scene_frames) -> None:
    empty, _, _, _ = scene_frames
    w = _writer(tmp_path / "r", max_frames=2)
    w.put(empty)
    w.put(empty)
    with pytest.raises(RecordingError, match="max_frames"):
        w.put(empty)
    s = w.close()
    assert s["frames"] == 2 and "max_frames" in s["stopped_reason"]
    with pytest.raises(RecordingError, match="not empty"):
        _writer(tmp_path / "r")


def test_the_writer_stops_at_its_byte_bound(tmp_path, scene_frames) -> None:
    empty, _, _, _ = scene_frames
    w = _writer(tmp_path / "r", max_bytes=1000)  # less than one frame's PNG
    w.put(empty)
    s = w.close()
    assert s["frames"] == 0 and "max_bytes" in s["stopped_reason"] and s["dropped"] == 1
    assert json.loads((tmp_path / "r" / "recording.json").read_text())["stopped_reason"] == s["stopped_reason"]


def test_a_frame_of_another_mode_is_refused(tmp_path) -> None:
    scene = sy.Scene(seed=1)
    hd, _, _ = sy.stereo_frame(scene, "HD720", None)
    w = _writer(tmp_path / "r")
    with pytest.raises(RecordingError, match="mode"):
        w.put(hd)
    w.close()


@pytest.mark.parametrize("name", ["../x", "a/b", "/abs", "", ".dot", "-dash", "x" * 65, "a b", "ü", None, 5])
def test_trial_names_cannot_leave_the_record_root(tmp_path, name) -> None:
    with pytest.raises(RecordingError):
        trial_dir(tmp_path, name)


def test_good_trial_names_stay_under_the_root(tmp_path) -> None:
    for name in ("R1-trial-01", "calib_shirt.03", "a"):
        assert trial_dir(tmp_path, name).parent == tmp_path


def test_not_a_recording_is_refused(tmp_path) -> None:
    with pytest.raises(RecordingError):
        Recording(tmp_path)
    (tmp_path / "recording.json").write_text(json.dumps({"format": "other"}))
    with pytest.raises(RecordingError, match="format"):
        Recording(tmp_path)


def test_the_pose_round_trips_bit_for_bit(tmp_path) -> None:
    """A recording's pose is stored at full precision: rounding it moved replayed heights by up to 1.2e-7 m."""
    from real.depth.geometry import CameraPose
    from real.stereo_render.renderer import nominal_rig

    pose = nominal_rig().perturbed((0.0031, -0.0017, 0.0049), (0.37, -0.21, 0.83)).pose
    calib = sy.mode_calibration("WVGA")
    w = RecordingWriter(tmp_path / "r", mode="WVGA", calibration_text=to_conf_text([calib], synthetic_ideal=True),
                        calibration_meta={}, pose=pose, pose_source="test", source={"kind": "test"})
    w.close()
    back = json.loads((tmp_path / "r" / "recording.json").read_text())["pose"]
    got = CameraPose(np.array(back["R_world_from_camera"]), np.array(back["t_m"]))
    assert np.array_equal(got.R, pose.R) and np.array_equal(got.t, pose.t)
