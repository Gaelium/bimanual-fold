"""ZED Mini priors and the stereo error model (decision 008)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from training.studies.camera import zed


def test_modes_match_the_cited_tables():
    # Stereolabs' focal-length article (zed.SOURCES["focal_fov"]): typical rectified focal (px) and FOV (H x V), ZED Mini 3.06 mm.
    expect = {"HD2K": (2208, 1242, 1492, (73, 46)), "HD1080": (1920, 1080, 1478, (66, 40)),
              "HD720": (1280, 720, 736, (82, 52)), "WVGA": (672, 376, 367, (85, 54))}
    assert set(zed.MODES) == set(expect)
    for name, (w, h, f, fov) in expect.items():
        m = zed.MODES[name]
        assert (m.width, m.height, m.focal_px, m.fov_deg) == (w, h, f, fov)
        # The article's FOV table should follow from its focal lengths (its own formula, rounded to 1 deg). It does to
        # 0.5 deg everywhere except HD2K's vertical FOV: 2 atan(621 / 1492) = 45.2 deg against the table's 46. The study
        # uses the focal length, i.e. the narrower 45.2 deg (decision 008).
        fh, fv = m.fov_from_focal()
        assert abs(fh - fov[0]) <= 0.5, name
        assert abs(fv - fov[1]) <= (0.85 if name == "HD2K" else 0.5), name
    assert zed.MODES["HD2K"].fov_from_focal()[1] == pytest.approx(45.196, abs=1e-3)
    assert zed.MODES["HD2K"].fps == (15,) and max(zed.MODES["WVGA"].fps) == 100
    assert zed.MODES["HD720"].pixel_um == 4.0 and zed.MODES["HD2K"].pixel_um == 2.0


def test_rev1_focal_is_derived_from_the_2019_datasheet():
    # 2.8 mm lens / pixel pitch: 1400 px at HD2K (2 um), 700 at HD720 (4 um), 350 at WVGA (8 um).
    assert zed.MODES["HD2K"].focal_px_rev1 == pytest.approx(1400.0)
    assert zed.MODES["HD720"].focal_px_rev1 == pytest.approx(700.0)
    assert zed.MODES["WVGA"].focal_px_rev1 == pytest.approx(350.0)


def test_body_and_baseline_match_the_spec():
    assert zed.BASELINE_M == 0.063 and zed.MIN_DEPTH_M == 0.1 and zed.MASS_KG == 0.0629
    assert zed.BODY_M == (0.1245, 0.0305, 0.0265)
    for s in zed.SOURCES.values():
        assert s["url"]
        if "sha256" in s:
            assert len(s["sha256"]) == 64


def test_depth_error_model():
    # sigma_z = z^2 sigma_d / (f B): 1 m, 0.1 px, f = 1000 px, B = 0.1 m -> 1 mm.
    assert zed.sigma_depth(1.0, 1000.0, 0.1, 0.1) == pytest.approx(0.001)
    z = np.array([0.5, 1.0, 2.0])
    s = zed.sigma_depth(z, 736.0, 0.2)
    assert s[1] / s[0] == pytest.approx(4.0) and s[2] / s[1] == pytest.approx(4.0)
    assert zed.disparity_px(0.94, 1492.0) == pytest.approx(1492 * 0.063 / 0.94)


def test_sgbm_range_is_a_multiple_of_16_and_covers_the_depths():
    f = 1492.0
    mind, num = zed.sgbm_disparity_range(0.83, 0.97, f)
    assert num % 16 == 0 and num > 0
    assert mind <= zed.disparity_px(0.97, f) and mind + num - 1 >= zed.disparity_px(0.83, f)
    with pytest.raises(ValueError):
        zed.sgbm_disparity_range(1.0, 0.5, f)


def test_valid_roi_is_opencvs():
    x, y, w, h = zed.valid_disparity_roi(zed.MODES["HD2K"], 96, 32, 5)
    # OpenCV leaves minDisparity + numDisparities - 1 columns plus half a block on the left, half a block elsewhere.
    assert (x, y) == (96 + 32 - 1 + 2, 2) and x + w == 2208 - 2 and y + h == 1242 - 2
    assert math.isclose(w, 2208 - 2 - x)
