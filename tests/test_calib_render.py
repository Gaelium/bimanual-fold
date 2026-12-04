"""End to end on MuJoCo renders (spec 9 E3, "Camera"): the board at the rig camera's pose with known extrinsics.

The rig scene and decision 008's camera (models/rig), the board as a textured sheet on the table at the five
placements (charuco.PLACEMENTS_W, shifted and turned a little), rendered by real.calibration.render (mono; decision
034's stereo renderer is not on main). Reports the detector's corner error and the pose-recovery error.
Heavy (renders): run under the heavy lock.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from real.calibration import charuco as ch
from real.calibration import frames as fr
from real.calibration import render as rr

YAWS = (3.0, -7.0, 7.0, -7.0, 7.0)


@pytest.fixture(scope="module")
def renders():
    with rr.BoardRenderer() as r:
        sheets = [r.sheet_pose(x + 0.01, y - 0.005, yw) for (x, y, _), yw in zip(ch.PLACEMENTS_W, YAWS)]
        imgs = [r.render(t) for t in sheets]
        assert imgs[0].shape == (r.height, r.width, 3)
        yield r.K, r.T_W_C, sheets, imgs


def test_texture_is_the_board():
    tex = rr.board_texture()
    det = ch.detect(tex)
    assert len(det.ids) == 24 and det.n_markers == 17


def test_detector_finds_every_corner_within_a_quarter_pixel(renders):
    k, t_w_c, sheets, imgs = renders
    for t, img in zip(sheets, imgs):
        d = ch.detect(img)
        assert len(d.ids) == 24
        err = np.linalg.norm(d.corners_px - rr.truth_corners_px(k, t_w_c, t)[d.ids], axis=1)
        assert err.max() < 0.25


def test_pose_recovery_from_renders(renders):
    k, t_w_c, sheets, imgs = renders
    fit = ch.fit_camera([ch.detect(i) for i in imgs], k)
    truth = fr.inv(sheets[0]) @ t_w_c
    assert math.degrees(fr.rotation_angle(fit.T_S0_C[:3, :3].T @ truth[:3, :3])) < 0.05
    assert np.linalg.norm(fit.T_S0_C[:3, 3] - truth[:3, 3]) < 1e-3
    assert fit.plane_max_m < 0.5e-3
    # Table-plane residual of the spec: touch-point truth against the camera's back-projection, every placement.
    t_w_c_fit = sheets[0] @ fit.T_S0_C
    for t, img in zip(sheets, imgs):
        d = ch.detect(img)
        res = ch.cross_check(d.corners_px, fr.apply(t, ch.corners_S()[d.ids]), k, t_w_c_fit)
        assert res.max() < ch.RESIDUAL_BAR_M / 3
