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


def test_session_camera_step_on_renders(renders, tmp_path):
    """The Calibrate session end to end: synthetic touch logs, rendered board images, the three session steps."""
    import json

    import cv2

    from real.calibration import session as se
    from real.calibration.synthetic import make_session

    k, t_w_c, sheets, imgs = renders
    offsets = {"left": np.radians([1.0, 1.5, -2.0, 2.5, -3.0, 2.0]), "right": np.radians([-1.5, -1.0, 1.5, -2.0, 2.5, -1.5])}
    truth = make_session(tmp_path / "raw", offsets=offsets, t_w_s0=sheets[0], rng=np.random.default_rng(5))
    f = truth["files"]
    out = tmp_path / "out"
    paths = []
    for i, im in enumerate(imgs):
        paths.append(tmp_path / f"R{i}.png")
        cv2.imwrite(str(paths[-1]), im[..., ::-1])
    (tmp_path / "K.json").write_text(json.dumps({"fx": k[0, 0], "fy": k[1, 1], "cx": k[0, 2], "cy": k[1, 2]}))
    for s in f:
        assert se.grid_step(s, f[s]["grid"], out, f[s]["profile"])["pass"]
    sh = se.shared_step({s: f[s]["board"] for s in f}, {s: out / f"grid-{s}.json" for s in f}, out)
    cam = se.camera_step(tmp_path / "K.json", paths, out / "shared.json", {s: f[s]["board"] for s in f}, out)
    assert sh["pass"] and cam["pass"]
    assert cam["cross_check"]["rms_mm"] < ch.RESIDUAL_BAR_M * 1e3
    assert cam["camera_height_m"] == pytest.approx(t_w_c[2, 3], abs=0.005)
