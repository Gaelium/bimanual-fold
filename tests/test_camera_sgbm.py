"""OpenCV SGBM on rendered ZED Mini pairs (sgbm_sim.py, decision 008), at the cheapest resolution."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "cgl")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from training.studies.camera import pose as ps  # noqa: E402
from training.studies.camera import sgbm_sim as ss  # noqa: E402
from training.studies.camera import zed  # noqa: E402

BBOX = (-0.30, 0.30, -0.25, 0.25)


def test_texture_is_deterministic_and_spans_the_range():
    a, b = ss.texture(64), ss.texture(64)
    assert np.array_equal(a, b) and a.shape == (64, 64, 3) and a.dtype == np.uint8
    assert a.min() == 40 and a.max() == 215


def test_camera_quaternion_turns_opencv_axes_into_mujoco_axes():
    import mujoco

    R = ps.nadir(0.0, 0.0, 1.0).R
    q = ss._cam_quat(R)
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, q)
    m = m.reshape(3, 3)
    # MuJoCo cameras look along their -z with +y up the image: -z_mj = optical axis, y_mj = -y_cv.
    assert np.allclose(-m[:, 2], R[:, 2]) and np.allclose(m[:, 1], -R[:, 1]) and np.allclose(m[:, 0], R[:, 0])


def test_sgbm_on_a_rendered_wvga_pair_measures_the_table_and_the_step():
    mode = zed.MODES["WVGA"]
    # A height where the table's disparity is a whole number of pixels: SGBM's sub-pixel error is smallest there.
    d = round(mode.focal_px * zed.BASELINE_M / 0.9)
    h = mode.focal_px * zed.BASELINE_M / d
    r = ss.evaluate(ps.nadir(0.0, 0.0, h), mode, mode.focal_px, BBOX)
    assert r["zone_valid_fraction"] > 0.9 and r["table_pixels"] > 10000
    assert r["disparity_error_rms_px"] < 0.1
    assert r["plane_residual_rms_mm"] < 2.0
    # One WVGA pixel of disparity at 0.9 m is about 35 mm of depth: the 10 mm step is measured, if coarsely.
    assert 0.0 < r["step_measured_mm"] < 30.0
    assert r["_left"].shape == (mode.height, mode.width, 3)


def test_disparity_range_rejects_an_empty_depth_range():
    with pytest.raises(ValueError):
        zed.sgbm_disparity_range(1.0, 1.0, 367.0)


def test_sgbm_checks_report_the_worst_row_per_mode(monkeypatch):
    """The study's per-resolution SGBM checks (study.sgbm_checks), cut down to WVGA and two sweep steps."""
    from training.studies.camera import study as st

    monkeypatch.setattr(zed, "MODES", {"WVGA": zed.MODES["WVGA"]})
    monkeypatch.setattr(st, "SGBM_SWEEP_STEPS", 2)
    r = st.sgbm_checks(ps.nadir(0.0, 0.0, 0.9), "WVGA", BBOX)
    assert set(r["per_mode"]) == set(r["disparity_sweep"]) == set(r["tilted"]) == set(r["worst"]) == {"WVGA"}
    rows = r["disparity_sweep"]["WVGA"]
    assert [round(x["table_disparity_px"] % 1.0, 3) for x in rows] == [0.0, 0.5]
    w = r["worst"]["WVGA"]
    allr = [r["per_mode"]["WVGA"], *rows, r["tilted"]["WVGA"]]
    assert w["rows"] == 4 and w["plane_residual_rms_mm"] == max(x["plane_residual_rms_mm"] for x in allr)
    assert w["abs_step_error_mm"] == max(abs(x["step_error_mm"]) for x in allr)
    assert w["meets_e1_on_renders"] == (w["plane_residual_rms_mm"] <= 2.0 and w["abs_step_error_mm"] <= 2.0)
    assert r["tilted"]["WVGA"]["rot_deg_about_x"] == st.TOL_ROT_DEG
