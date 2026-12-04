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


# ---------------------------------------------------------------------------
# Check touches away from R0 (review of PR #22, required change 2)
# ---------------------------------------------------------------------------


def _about_r0(t_w_c, sheet0, axis, deg):
    """The camera turned rigidly about the centre of the R0 sheet: R0's corners stay where they were seen."""
    from scipy.spatial.transform import Rotation

    p = sheet0[:3, 3]
    r = Rotation.from_rotvec(np.radians(deg) * np.asarray(axis, float) / np.linalg.norm(axis)).as_matrix()
    about = fr.hom(np.eye(3), p) @ fr.hom(r, np.zeros(3)) @ fr.hom(np.eye(3), -p)
    return about @ t_w_c


def _check_residuals(k, t_w_c_true, t_w_c_used, sheets):
    """Camera-only cross-check residuals (arms exact) at R0's C1..C4 and at the far check touches."""
    dets = _dets(k, t_w_c_true, sheets)
    far_labels = [lab for kk in ch.FAR_CHECK_ARM for lab in ch.far_labels(kk)]
    out = {}
    for part, labels in (("r0", list(ch.CHECK_LABELS)), ("far", far_labels)):
        pts = np.array([fr.apply(sheets[ch.check_label(lab)[0]], ch.corners_S()[ch.check_label(lab)[1]][None])[0] for lab in labels])
        out[part] = ch.cross_check(ch.check_pixels(dets, labels), pts, k, t_w_c_used)
    return out


def test_check_labels_name_a_placement_and_a_corner():
    assert ch.check_label("C2") == (0, ch.CHECK_CORNERS[1])
    assert ch.check_label("R3C4") == (3, ch.CHECK_CORNERS[3])
    assert ch.far_labels(2) == ("R2C1", "R2C4")
    for bad in ("R3C2", "R5C1", "T1", "C9"):
        with pytest.raises(ValueError):
            ch.check_label(bad)
    assert set(ch.FAR_CHECK_ARM) == {1, 2, 3, 4}


def test_far_check_touches_sit_away_from_r0():
    sheets = _placements()
    for kk in ch.FAR_CHECK_ARM:
        for lab in ch.far_labels(kk):
            p = fr.apply(sheets[kk], ch.corners_S()[ch.check_label(lab)[1]][None])[0]
            assert np.linalg.norm(p[:2] - sheets[0][:2, 3]) > 0.2


@pytest.mark.parametrize("axis,deg", [((0, 0, 1), 1.0), ((1, 0, 0), 3.0), ((0, 1, 0), 3.0)])
def test_a_camera_turned_about_r0_passes_at_r0_and_fails_away_from_it(axis, deg):
    """The R0 check cannot see a camera turned about R0 (yaw or tilt); the far check touches can."""
    k, t_w_c = camera_truth()
    sheets = _placements()
    good = _check_residuals(k, t_w_c, t_w_c, sheets)
    assert max(good["r0"].max(), good["far"].max()) < 1e-4  # the sheet lies 0.1 mm (paper) above z = 0
    bad = _check_residuals(k, t_w_c, _about_r0(t_w_c, sheets[0], axis, deg), sheets)
    assert bad["r0"].max() < 1e-3  # R0 still agrees to under 1 mm: the R0 check alone would pass
    v = ch.camera_check(bad["r0"], bad["far"])
    assert v["r0"]["pass"] and not v["far"]["pass_rms"] and not v["pass"]
    assert ch.cross_check_summary(bad["far"])["rms_mm"] > ch.RESIDUAL_BAR_M * 1e3


def test_one_placement_camera_errors_show_in_the_far_check_not_at_r0():
    """With 0.2 px corners, the far check's camera share follows the error at the zone's corners; R0's does not."""
    k, t_w_c = camera_truth()
    sheets = _placements()
    zone = np.array([[0.30, 0.25, 0.0], [-0.30, -0.25, 0.0], [0.30, -0.25, 0.0], [-0.30, 0.25, 0.0]])
    uv_zone = ch.project(fr.apply(fr.inv(t_w_c), zone), k)
    far_labels = [lab for kk in ch.FAR_CHECK_ARM for lab in ch.far_labels(kk)]
    far_pts = np.array([fr.apply(sheets[ch.check_label(lab)[0]], ch.corners_S()[ch.check_label(lab)[1]][None])[0] for lab in far_labels])
    r0_pts = fr.apply(sheets[0], ch.corners_S()[list(ch.CHECK_CORNERS)])
    rng = np.random.default_rng(555)
    zone_err, r0_share, far_share = [], [], []
    for _ in range(60):
        dets = _dets(k, t_w_c, sheets, rng)
        one = sheets[0] @ fr.inv(ch.pose_single(dets[0], k))
        zone_err.append(ch.cross_check(uv_zone, zone, k, one).max())
        r0_share.append(np.sqrt(np.mean(ch.cross_check(ch.check_pixels(dets, ch.CHECK_LABELS), r0_pts, k, one) ** 2)))
        far_share.append(np.sqrt(np.mean(ch.cross_check(ch.check_pixels(dets, far_labels), far_pts, k, one) ** 2)))
    assert np.corrcoef(zone_err, far_share)[0, 1] > 0.8
    assert abs(np.corrcoef(zone_err, r0_share)[0, 1]) < 0.5


def test_camera_check_verdicts():
    ok = np.full(8, 0.0015)
    assert ch.camera_check(ok, ok)["verdict"] == "PASS"
    slipped = ok.copy()
    slipped[3] = 0.006
    v = ch.camera_check(ok, slipped)
    assert v["verdict"] == "RETOUCH" and not v["pass"] and v["far"]["retouch"] == [3]
    assert ch.camera_check(ok, np.full(8, 0.0035))["verdict"] == "FAIL"
    s = ch.cross_check_summary(np.array([0.001, 0.001, 0.001, 0.0055]))
    assert s["pass_rms"] and not s["pass"]  # a slipped touch blocks the pass even when the RMS is under the bar


def test_camera_check_fails_when_a_retouch_cannot_bring_the_rms_under_the_bar():
    """Review round 2 of PR #22: RETOUCH only when re-touching the slipped points could pass the set; a set whose
    other touches are already over 3 mm RMS is a FAIL (a bad camera), not a RETOUCH."""
    ok = np.full(8, 0.0015)
    bad = np.full(8, 0.0035)
    bad[2] = 0.006
    v = ch.camera_check(ok, bad)
    assert v["verdict"] == "FAIL" and not v["pass"]
    assert v["far"]["rms_without_retouch_mm"] == pytest.approx(3.5)
    fine = np.full(8, 0.0025)
    fine[2] = 0.006
    assert ch.camera_check(ok, fine)["verdict"] == "RETOUCH"
    assert ch.camera_check(np.full(8, 0.007), ok)["verdict"] == "FAIL"  # every touch over 5 mm: nothing left to judge


def test_camera_check_fails_a_point_that_is_still_over_after_a_retouch():
    ok = np.full(8, 0.0015)
    slipped = ok.copy()
    slipped[3] = 0.006
    assert ch.camera_check(ok, slipped, retouched_far=[3])["verdict"] == "FAIL"
    assert ch.camera_check(ok, slipped, retouched_far=[2])["verdict"] == "RETOUCH"
    assert ch.camera_check(slipped, ok, retouched_r0=[3])["verdict"] == "FAIL"
