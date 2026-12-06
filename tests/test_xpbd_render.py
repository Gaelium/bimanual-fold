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


def test_first_fold_frames_stop_at_the_second_fold():
    ph = ["start_settle", "left_side:descend", "left_side:carry", "left_side:settle", "right_side:descend", "final_settle"]
    assert [f["phase"] for f in xr.first_fold_frames([{"phase": p} for p in ph], "left_side")] == ph[:4]


def test_comparison_with_the_recorded_run():
    def ep(lays, exploded):
        return {"exploded": exploded, "steps": [{"step": s, **({} if v is None else {"layering": {"fraction": v}})}
                                                for s, v in zip(("left_side", "right_side", "hem_up"), lays)]}

    rec = ep([0.9487, 0.9575, None], True)
    assert xr.compare_with_source(ep([0.9487, 0.9575, None], True), rec)["identical"]
    c = xr.compare_with_source(ep([0.9487, None], True), rec)
    assert not c["identical"] and c["first_fold_identical"] and not c["same_steps"]
    assert (c["exploded_in"], c["source_exploded_in"]) == ("right_side", "hem_up")
    assert c["layering_abs_diff"] == [0.0, None]
    assert xr.compare_with_source(ep([0.9], True), None) is None
