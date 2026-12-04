"""real.calibration.frames: homogeneous transforms and Kabsch/Umeyama (decision 035)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from real.calibration import frames as fr


def _random_pose(rng) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return fr.hom(Rotation.from_rotvec(rng.normal(0, 0.7, 3)).as_matrix(), rng.normal(0, 0.5, 3))


def test_inverse_and_apply_round_trip():
    rng = np.random.default_rng(1)
    t = _random_pose(rng)
    p = rng.normal(size=(5, 3))
    assert np.allclose(fr.apply(fr.inv(t), fr.apply(t, p)), p)
    assert np.allclose(t @ fr.inv(t), np.eye(4))


def test_planar_yaw_and_tilt():
    t = fr.planar(0.1, -0.2, math.radians(30), 0.01)
    assert fr.yaw_of(t[:3, :3]) == pytest.approx(math.radians(30))
    assert fr.tilt_of(t[:3, :3]) == pytest.approx(0.0, abs=1e-12)
    assert fr.rotation_angle(fr.rot_z(0.4)[:3, :3]) == pytest.approx(0.4)


def test_kabsch_recovers_a_known_transform_exactly():
    rng = np.random.default_rng(2)
    t = _random_pose(rng)
    a = rng.normal(size=(4, 3))
    reg = fr.kabsch(a, fr.apply(t, a))
    assert np.allclose(reg.transform, t, atol=1e-12)
    assert reg.rms < 1e-12 and reg.scale == 1.0


def test_kabsch_with_scale_recovers_a_print_scale():
    rng = np.random.default_rng(3)
    t = _random_pose(rng)
    a = rng.normal(size=(6, 3))
    reg = fr.kabsch(a, fr.apply(t, 1.012 * a), with_scale=True)
    assert reg.scale == pytest.approx(1.012, abs=1e-12)
    assert np.allclose(reg.transform[:3, :3], t[:3, :3], atol=1e-12)


def test_kabsch_never_returns_a_reflection():
    rng = np.random.default_rng(4)
    a = rng.normal(size=(5, 3))
    b = a * np.array([1.0, 1.0, -1.0])  # a mirror image: the best proper rotation has det +1
    assert np.linalg.det(fr.kabsch(a, b).transform[:3, :3]) == pytest.approx(1.0)


@pytest.mark.parametrize("pts", [np.zeros((2, 3)), np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0.0]])])
def test_kabsch_refuses_too_few_or_collinear_points(pts):
    with pytest.raises(ValueError):
        fr.kabsch(pts, pts)
