"""real.calibration.charuco: board geometry, the multi-placement camera fit and the touch cross-check (spec 9 E3).

Synthetic corners: the rig camera's prior intrinsics and decision 008's pose (models/rig/rig.json), corners
projected exactly and with 0.2 px Gaussian noise. The rendered end-to-end test is test_calib_render.py.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from real.calibration import charuco as ch
from real.calibration import frames as fr
from real.calibration.render import camera_truth, truth_corners_px

YAWS = (3.0, -7.0, 7.0, -7.0, 7.0)


def _placements():
    return [fr.planar(x + 0.01, y - 0.005, math.radians(yw), 1e-4) for (x, y, _), yw in zip(ch.PLACEMENTS_W, YAWS)]


def _dets(k, t_w_c, sheets, rng=None, px=0.2):
    out = []
    for t in sheets:
        uv = truth_corners_px(k, t_w_c, t)
        if rng is not None:
            uv = uv + rng.normal(0.0, px, uv.shape)
        out.append(ch.Detection(uv, np.arange(len(uv)), 17))
    return out


def test_board_geometry_matches_opencv():
    c = ch.corners_O()
    assert c.shape == (24, 3)
    assert np.allclose(c[1] - c[0], [ch.SQUARE_M, 0, 0]) and np.allclose(c[4] - c[0], [0, ch.SQUARE_M, 0])
    s = ch.corners_S()
    assert np.allclose(s.mean(0), 0.0, atol=1e-8)  # S is centred on the board (OpenCV keeps float32)
    assert s[0, 0] < 0 < s[0, 1]  # id 0 is top-left of the page: x_S left, y_S up
    assert np.linalg.det(ch.T_S_O()[:3, :3]) == pytest.approx(1.0)


def test_check_corners_are_interior_and_distinct_from_touch_points():
    s = ch.corners_S()[list(ch.CHECK_CORNERS)]
    w, h = ch.board_size_m()
    assert np.all(np.abs(s[:, 0]) < w / 2) and np.all(np.abs(s[:, 1]) < h / 2)
    assert len(set(ch.CHECK_CORNERS)) == 4


def test_single_placement_pose_is_exact_without_noise():
    k, t_w_c = camera_truth()
    sheet = _placements()[0]
    t_c_s = ch.pose_single(_dets(k, t_w_c, [sheet])[0], k)
    assert np.allclose(t_c_s, fr.inv(t_w_c) @ sheet, atol=1e-8)


def test_multi_placement_fit_recovers_the_camera():
    k, t_w_c = camera_truth()
    sheets = _placements()
    fit = ch.fit_camera(_dets(k, t_w_c, sheets, np.random.default_rng(1)), k)
    truth = fr.inv(sheets[0]) @ t_w_c
    assert math.degrees(fr.rotation_angle(fit.T_S0_C[:3, :3].T @ truth[:3, :3])) < 0.05
    assert np.linalg.norm(fit.T_S0_C[:3, 3] - truth[:3, 3]) < 2e-3
    assert fit.reproj_rms_px == pytest.approx(0.2, rel=0.3)
    assert fit.plane_max_m < 1e-3
    for t_fit, t_true in zip(fit.placements_S0, sheets):
        assert np.allclose(t_fit[:2, 3], (fr.inv(sheets[0]) @ t_true)[:2, 3], atol=1e-3)


def test_multi_placement_beats_one_placement_far_from_the_board():
    """A tilt error of a one-page fit grows with distance; the five-placement fit keeps the far field in bounds."""
    k, t_w_c = camera_truth()
    sheets = _placements()
    far = np.array([[0.30, 0.25, 0.0], [-0.30, -0.25, 0.0], [0.30, -0.25, 0.0], [-0.30, 0.25, 0.0]])
    rng = np.random.default_rng(2)
    e1, e5 = [], []
    for _ in range(20):
        dets = _dets(k, t_w_c, sheets, rng)
        uv = ch.project(fr.apply(fr.inv(t_w_c), far), k)
        one = sheets[0] @ fr.inv(ch.pose_single(dets[0], k))
        five = sheets[0] @ ch.fit_camera(dets, k).T_S0_C
        e1.append(ch.cross_check(uv, far, k, one).max())
        e5.append(ch.cross_check(uv, far, k, five).max())
    assert np.percentile(e5, 95) < ch.RESIDUAL_BAR_M / 3
    assert np.median(e5) < np.median(e1)


def test_cross_check_passes_on_truth_and_catches_a_shifted_zone_frame():
    k, t_w_c = camera_truth()
    sheets = _placements()
    fit = ch.fit_camera(_dets(k, t_w_c, sheets, np.random.default_rng(3)), k)
    t_w_c_fit = sheets[0] @ fit.T_S0_C
    check_w = fr.apply(sheets[0], ch.corners_S()[list(ch.CHECK_CORNERS)])
    uv = truth_corners_px(k, t_w_c, sheets[0])[list(ch.CHECK_CORNERS)]
    assert ch.cross_check(uv, check_w, k, t_w_c_fit).max() < ch.RESIDUAL_BAR_M
    shifted = fr.planar(0.004, 0.0, 0.0) @ t_w_c_fit  # the arms' W 4 mm off the camera's
    assert ch.cross_check(uv, check_w, k, shifted).max() > ch.RESIDUAL_BAR_M


def test_pixel_to_plane_inverts_projection():
    k, t_w_c = camera_truth()
    p = np.array([[0.1, -0.05, 0.0], [-0.2, 0.15, 0.0]])
    uv = ch.project(fr.apply(fr.inv(t_w_c), p), k)
    assert np.allclose(ch.pixel_to_plane(uv, k, t_w_c), p, atol=1e-12)


def test_fit_refuses_a_board_it_cannot_see():
    k, _ = camera_truth()
    with pytest.raises(ValueError):
        ch.pose_single(ch.Detection(np.zeros((3, 2)), np.arange(3), 1), k)


def test_cross_check_summary_reads_the_residual_as_rms():
    s = ch.cross_check_summary(np.array([0.001, 0.002, 0.0035, 0.001]))
    assert s["rms_mm"] == pytest.approx(math.sqrt((1 + 4 + 12.25 + 1) / 4)) and s["pass"]
    assert s["max_mm"] == pytest.approx(3.5) and s["retouch"] == []
    s = ch.cross_check_summary(np.array([0.001, 0.006]))
    assert s["retouch"] == [1] and not s["pass"]
