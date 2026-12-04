"""real.calibration.shared: base-to-base from 4 shared touches and the zone frame from both arms (spec 9 E3)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from real.calibration import charuco, shared
from real.calibration import frames as fr
from real.calibration.arm import nominal_base_poses

NOISE = 1.0e-3  # PRIOR per axis (grid.TOUCH_NOISE_PRIOR_M, in-plane)


def _touches(t_w_bases: dict, t_w_s0: np.ndarray, rng=None, noise=NOISE):
    """Each arm's touch points (its own base frame) on the board's shared corners at T_W_S0."""
    pts_w = fr.apply(t_w_s0, charuco.touch_points_S())
    out = {}
    for side, t in t_w_bases.items():
        p = fr.apply(fr.inv(t), pts_w)
        if rng is not None:
            p = p + rng.normal(0.0, noise, p.shape) * np.array([1, 1, 0.3])
        out[side] = p
    return out


def _perturbed(dx_mm=(0.0, 0.0), dyaw_deg=0.0, side="right"):
    poses = {k: v.copy() for k, v in nominal_base_poses().items()}
    poses[side] = poses[side] @ fr.planar(dx_mm[0] * 1e-3, dx_mm[1] * 1e-3, math.radians(dyaw_deg))
    return poses


def test_touch_points_surround_the_board():
    c = charuco.touch_points_S()
    span = c.max(0) - c.min(0)
    assert span[0] == pytest.approx(0.160) and span[1] == pytest.approx(0.200)
    w, h = charuco.board_size_m()
    assert np.all(np.abs(c[:, 0]) > w / 2) or np.all(np.abs(c[:, 1]) > h / 2)  # outside the squares


def test_noise_free_base_to_base_is_exact():
    poses = _perturbed((3.0, -2.0), 0.7)
    p = _touches(poses, fr.planar(0.01, -0.02, 0.1))
    reg = shared.base_to_base(p["left"], p["right"])
    assert np.allclose(reg.transform, fr.inv(poses["left"]) @ poses["right"], atol=1e-12)


def test_nominal_rig_passes_and_a_moved_base_fails():
    rng = np.random.default_rng(3)
    ok = _touches(nominal_base_poses(), np.eye(4), rng)
    res = shared.check(shared.base_to_base(ok["left"], ok["right"]))
    assert res["pass"], res
    nom = nominal_base_poses()
    u = (nom["right"][:2, 3] - nom["left"][:2, 3]) / np.linalg.norm(nom["right"][:2, 3] - nom["left"][:2, 3])
    moved = {k: v.copy() for k, v in nom.items()}
    moved["right"][:2, 3] += 0.008 * u  # 8 mm further apart
    bad = _touches(moved, np.eye(4), rng)
    res = shared.check(shared.base_to_base(bad["left"], bad["right"]))
    assert not res["pass_separation"] and res["separation_error_mm"] == pytest.approx(8.0, abs=1.5)


def test_monte_carlo_residual_and_yaw_spread_under_the_prior():
    """4 points 160 x 200 mm apart pin the relative yaw to about 0.3 deg (1 sigma) under the 1 mm prior."""
    rng = np.random.default_rng(4)
    yaws, rms = [], []
    for _ in range(200):
        p = _touches(nominal_base_poses(), np.eye(4), rng)
        r = shared.check(shared.base_to_base(p["left"], p["right"]))
        yaws.append(r["relative_yaw_deg"])
        rms.append(r["rms_mm"])
    assert np.std(yaws) < 0.4
    assert np.percentile(rms, 95) < shared.TOUCH_RMS_BAR_M * 1e3


def test_zone_frame_recovers_base_errors():
    poses = _perturbed((4.0, 0.0), 0.0, side="right")
    t_w_s0 = fr.planar(0.003, -0.004, math.radians(1.0))  # the board is not exactly on the template's origin
    p = _touches(poses, t_w_s0)
    t_s0 = {s: shared.arm_to_sheet(p[s]).transform for s in ("left", "right")}
    assert np.allclose(t_s0["left"], fr.inv(t_w_s0) @ poses["left"], atol=1e-12)
    z = shared.zone_frame(t_s0["left"], t_s0["right"])
    # Two base origins fix W: one base's error along the base line is shared, half on each base; across the line
    # it turns W, so it shows as the same small yaw on both arms.
    nom = nominal_base_poses()
    u = (nom["right"][:2, 3] - nom["left"][:2, 3]) / np.linalg.norm(nom["right"][:2, 3] - nom["left"][:2, 3])
    shift = poses["right"][:2, 3] - nom["right"][:2, 3]
    along, across = float(shift @ u), float(u[0] * shift[1] - u[1] * shift[0])
    dl, dr = (z["arms"][s]["deviation"] for s in ("left", "right"))
    assert math.hypot(*dl["xy_mm"]) == pytest.approx(abs(along) * 1e3 / 2, abs=0.02)
    assert math.hypot(*dr["xy_mm"]) == pytest.approx(abs(along) * 1e3 / 2, abs=0.02)
    yaw = -math.degrees(across / np.linalg.norm(nom["right"][:2, 3] - nom["left"][:2, 3]))
    assert dl["yaw_deg"] == pytest.approx(yaw, abs=0.01) and dr["yaw_deg"] == pytest.approx(yaw, abs=0.01)
    res = shared.check(shared.base_to_base(p["left"], p["right"]), z)
    assert res["left_in_W"]["pass"] and res["right_in_W"]["pass"]  # 1.4 mm each, 0.2 deg of pan
    nom = nominal_base_poses()
    expect = np.linalg.norm(poses["right"][:2, 3] - poses["left"][:2, 3]) - np.linalg.norm(nom["right"][:2, 3] - nom["left"][:2, 3])
    assert res["separation_error_mm"] == pytest.approx(expect * 1e3, abs=1e-6)


def test_a_turned_base_becomes_a_pan_correction():
    poses = _perturbed((0.0, 0.0), 1.5, side="left")
    p = _touches(poses, np.eye(4))
    t_s0 = {s: shared.arm_to_sheet(p[s]).transform for s in ("left", "right")}
    z = shared.zone_frame(t_s0["left"], t_s0["right"])
    res = shared.check(shared.base_to_base(p["left"], p["right"]), z)
    assert res["pass"]
    corr = shared.pan_corrections(z)
    assert abs(math.degrees(corr["left"])) == pytest.approx(1.5, abs=0.01) and abs(math.degrees(corr["right"])) < 0.01
    # Applying it: FK from the nominal base with the pan offset added is FK from the measured base.
    from real.calibration.arm import ArmKinematics

    arm = ArmKinematics("left")
    q = np.array([0.3, -0.5, 1.2, 0.6, 0.2, -0.4])
    via_nominal = fr.apply(nominal_base_poses()["left"], arm.point(q + np.r_[corr["left"], np.zeros(5)]))
    via_measured = fr.apply(z["arms"]["left"]["T_W_base"], arm.point(q))
    assert np.allclose(via_nominal, via_measured, atol=1e-9)


def test_a_badly_turned_base_must_be_replaced():
    poses = _perturbed((0.0, 0.0), 6.0, side="right")
    p = _touches(poses, np.eye(4))
    t_s0 = {s: shared.arm_to_sheet(p[s]).transform for s in ("left", "right")}
    res = shared.check(shared.base_to_base(p["left"], p["right"]), shared.zone_frame(t_s0["left"], t_s0["right"]))
    assert not res["pass"] and not res["right_in_W"]["pass_pan_correction"]
