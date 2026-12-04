"""ZED .conf parsing and rectification (real/depth/calibration.py; decision 034), on synthetic files only."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from real.depth import calibration as cal

# A synthetic factory file in Stereolabs' documented layout (values invented for the test, ZED-Mini-like magnitudes).
SYNTH = """
[LEFT_CAM_2K]
fx=1400.5
fy=1401.25
cx=1110.3
cy=615.9
k1=-0.17
k2=0.025
p1=0.0004
p2=-0.0002
k3=0.001

[RIGHT_CAM_2K]
fx=1398.0
fy=1399.5
cx=1098.7
cy=626.2
k1=-0.165
k2=0.022
p1=-0.0003
p2=0.0001
k3=0.0008

[LEFT_CAM_HD]
fx=700.2
fy=700.6
cx=640.1
cy=355.0
k1=-0.17
k2=0.025
p1=0.0004
p2=-0.0002
k3=0.001

[RIGHT_CAM_HD]
fx=699.0
fy=699.7
cx=634.3
cy=360.1
k1=-0.165
k2=0.022
p1=-0.0003
p2=0.0001
k3=0.0008

[STEREO]
Baseline=62.94
TY=0.35
TZ=-0.42
CV_2K=0.0031
CV_HD=0.0031
RX_2K=0.0042
RX_HD=0.0042
RZ_2K=-0.0012
RZ_HD=-0.0012

[MISC]
Sensor_ID=1
"""


def test_parse_reads_the_documented_sections_and_units() -> None:
    c = cal.load_calibration(SYNTH, "HD2K")
    assert (c.width, c.height) == (2208, 1242)
    assert c.left.fx == 1400.5 and c.right.cy == 626.2
    assert c.left.model == "radtan5" and c.left.dist == (-0.17, 0.025, 0.0004, -0.0002, 0.001)
    assert c.baseline_m == pytest.approx(0.06294)
    assert (c.ty_m, c.tz_m) == (pytest.approx(0.00035), pytest.approx(-0.00042))
    assert c.rvec == (0.0042, 0.0031, -0.0012)  # (RX, CV, RZ), zed-open-capture's Rodrigues order
    np.testing.assert_allclose(c.T(), [-0.06294, -0.00035, 0.00042])
    h = cal.load_calibration(SYNTH, "HD720")
    assert (h.width, h.height, h.left.fx) == (1280, 720, 700.2)


def test_per_resolution_translation_and_ry_alias() -> None:
    text = SYNTH.replace("TY=0.35", "TY=0.35\nTY_2K=0.5").replace("CV_2K=0.0031", "RY_2K=0.0077")
    c = cal.load_calibration(text, "HD2K")
    assert c.ty_m == pytest.approx(0.0005)
    assert c.rvec[1] == 0.0077


def test_parse_rejects_a_decimal_comma_and_missing_sections() -> None:
    with pytest.raises(ValueError, match="decimal comma"):
        cal.load_calibration(SYNTH.replace("fx=1400.5", "fx=1400,5"), "HD2K")
    with pytest.raises(ValueError, match="no section"):
        cal.load_calibration(SYNTH, "HD1080")
    with pytest.raises(ValueError, match="misread"):
        cal.load_calibration(SYNTH.replace("k1=-0.17", "k1=0").replace("k1=-0.165", "k1=0").replace("k2=0.025", "k2=0")
                             .replace("k2=0.022", "k2=0"), "HD2K")


def test_disto_sections_select_the_full_model_or_ask() -> None:
    rad = SYNTH + "\n[LEFT_DISTO]\nk1=-0.1\nk2=0.01\nk3=0.0\nk4=0.0\nk5=0.0\nk6=0.0\np1=0.0001\np2=0.0\n" \
                  "[RIGHT_DISTO]\nk1=-0.11\nk2=0.012\nk3=0.0\nk4=0.0\nk5=0.0\nk6=0.0\np1=0.0\np2=0.0002\n"
    c = cal.load_calibration(rad, "HD2K")
    assert c.left.model == "radtan8" and c.left.dist == (-0.1, 0.01, 0.0001, 0.0, 0.0, 0.0, 0.0, 0.0)
    fish = SYNTH + "\n[LEFT_DISTO]\nk1=0.01\nk2=0.002\nk3=0.0\nk4=0.0\n[RIGHT_DISTO]\nk1=0.011\nk2=0.002\nk3=0.0\nk4=0.0\n"
    with pytest.raises(ValueError, match="fisheye"):
        cal.load_calibration(fish, "HD2K")
    f = cal.load_calibration(fish, "HD2K", lens_model="fisheye4")
    assert f.left.model == "fisheye4" and len(f.left.dist) == 4
    r = cal.make_rectifier(f)
    assert r.maps[0].shape == (1242, 2208)


def test_conf_writer_round_trips() -> None:
    c = cal.load_calibration(SYNTH, "HD2K")
    back = cal.load_calibration(cal.to_conf_text([c]), "HD2K")
    assert back.left == c.left and back.right == c.right
    assert back.baseline_m == pytest.approx(c.baseline_m) and back.rvec == pytest.approx(c.rvec)
    assert (back.ty_m, back.tz_m) == (pytest.approx(c.ty_m), pytest.approx(c.tz_m))


def test_file_name_gives_the_serial(tmp_path) -> None:
    p = tmp_path / "SN12345678.conf"
    p.write_text(SYNTH)
    assert cal.load_calibration(p, "HD2K").serial == "12345678"


def test_ideal_calibration_rectifies_to_the_identity() -> None:
    ideal = cal.ideal_calibration("HD2K", 1492.0, 1492.0, 1103.5, 620.5, 0.063)
    r = cal.make_rectifier(ideal)
    assert r.identity_error_px() < 1e-3
    np.testing.assert_allclose(r.K, [[1492.0, 0, 1103.5], [0, 1492.0, 620.5], [0, 0, 1]], atol=1e-9)
    assert r.baseline_m == pytest.approx(0.063)
    text = cal.to_conf_text([ideal], synthetic_ideal=True)
    assert cal.load_calibration(text, "HD2K").left == ideal.left


def test_negated_translation_matches_zed_open_capture() -> None:
    """Passing -T (OpenCV's sign) gives zed-open-capture's rectifying rotations and P1; only P2's sign flips."""
    c = cal.load_calibration(SYNTH, "HD2K")
    ours = cal.make_rectifier(c)
    zoc_T = np.array([c.baseline_m, c.ty_m, c.tz_m]).reshape(3, 1)  # zed-open-capture: (baseline, ty, tz)
    R1, R2, P1, P2, *_ = cv2.stereoRectify(c.left.K(), c.left.D(), c.right.K(), c.right.D(), c.size, c.R(), zoc_T,
                                           flags=cv2.CALIB_ZERO_DISPARITY, alpha=0, newImageSize=c.size)
    np.testing.assert_allclose(ours.R1, R1, atol=1e-12)
    np.testing.assert_allclose(ours.R2, R2, atol=1e-12)
    np.testing.assert_allclose(ours.P1, P1, atol=1e-9)
    assert ours.P2[0, 3] < 0 < P2[0, 3]
    assert ours.P2[0, 3] == pytest.approx(-P2[0, 3])
    assert ours.baseline_m == pytest.approx(np.linalg.norm(c.T()), rel=1e-9)


def _bilinear(m: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return cv2.remap(m, u.astype(np.float32).reshape(1, -1), v.astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR).ravel()


def test_rectified_pair_puts_a_world_point_on_one_row_at_the_predicted_disparity() -> None:
    """Geometry of the whole chain under this module's reading of the file: a point seen at rectified left pixel (u, v)
    and rectified depth Z is seen in the raw right image exactly where the right map sends (u - f B / Z, v)."""
    c = cal.load_calibration(SYNTH, "HD2K")
    r = cal.make_rectifier(c)
    K = r.K
    rng = np.random.default_rng(3)
    u = rng.uniform(300, 1900, 200)
    v = rng.uniform(150, 1100, 200)
    Z = rng.uniform(0.7, 1.0, 200)
    x_rect = np.stack([(u - K[0, 2]) / K[0, 0] * Z, (v - K[1, 2]) / K[1, 1] * Z, Z], axis=1)
    X_left = x_rect @ r.R1  # raw left frame: x_rect = R1 x_left
    pl, _ = cv2.projectPoints(X_left, np.zeros(3), np.zeros(3), c.left.K(), c.left.D())
    rv, _ = cv2.Rodrigues(c.R())
    pr, _ = cv2.projectPoints(X_left, rv, c.T(), c.right.K(), c.right.D())
    lx, ly, rx, ry = r.maps
    np.testing.assert_allclose(np.stack([_bilinear(lx, u, v), _bilinear(ly, u, v)], 1), pl.reshape(-1, 2), atol=0.02)
    d = K[0, 0] * r.baseline_m / Z
    np.testing.assert_allclose(np.stack([_bilinear(rx, u - d, v), _bilinear(ry, u - d, v)], 1), pr.reshape(-1, 2), atol=0.02)


def test_row_error_is_small_on_a_rectified_pair_and_large_on_a_shifted_one() -> None:
    rng = np.random.default_rng(1)
    img = cv2.resize(rng.integers(0, 255, (120, 160), dtype=np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST)
    img = cv2.GaussianBlur(img, (0, 0), 1.0)
    M = np.float32([[1, 0, -12.0], [0, 1, 0]])
    right = cv2.warpAffine(img, M, (640, 480))
    good = cal.rectification_row_error(img, right)
    assert good["matches"] > 50 and good["median_abs_dy_px"] < 0.5
    M2 = np.float32([[1, 0, -12.0], [0, 1, 3.0]])
    bad = cal.rectification_row_error(img, cv2.warpAffine(img, M2, (640, 480)))
    assert bad["median_abs_dy_px"] > 2.0
