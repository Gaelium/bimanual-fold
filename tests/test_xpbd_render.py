"""XPBD renders (decision 030): the rig top view from camera.json, frame alignment of the side-by-side."""

import math

import pytest

pytest.importorskip("cv2")
from training.cloth import xpbd_render as xr  # noqa: E402


def test_rig_top_view_is_camera_json():
    v = xr.rig_top_view()
    assert v["lookat"] == (-0.0365, 0.0, 0.0) and v["distance"] == 0.94 and v["elevation"] == -90.0
    assert v["fovy_deg"] == pytest.approx(math.degrees(2 * math.atan(1242 / 2 / 1492)))  # 45.2 deg
    assert v["size"] == (1104, 621)


def test_aligned_holds_the_shorter_clip_on_its_last_frame():
    a = [{"time": 10.0 + i / 50} for i in range(101)]  # 2 s at 50 fps
    b = [{"time": 3.0 + i / 30} for i in range(31)]  # 1 s at 30 fps
    pairs = xr.aligned(a, b, 30.0)
    assert len(pairs) == 61
    assert pairs[0] == (a[0], b[0]) and pairs[-1][1] is b[-1] and pairs[-1][0] is a[-1]
    assert pairs[15][0]["time"] == pytest.approx(10.5) and pairs[15][1]["time"] == pytest.approx(3.5)
