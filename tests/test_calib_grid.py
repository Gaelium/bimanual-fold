"""real.calibration.grid: the 9-point grid fit of joint offsets and its identifiability (spec 9 E3, decision 035).

Synthetic touches: the arm's FK (models/am-arm200-*, decision 006 IK) puts the touch point on each printed
cross; the readings are the true joints minus known offsets, rounded to encoder ticks, with the labelled
touch-noise PRIOR (grid.TOUCH_NOISE_PRIOR_M) where a test says so.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from real.calibration import frames as fr
from real.calibration import grid as g
from real.calibration.arm import ArmKinematics, nominal_base_poses, offsets_to_zero_ticks
from tools.arm_model import JOINTS

OFFSETS = np.radians([2.0, 1.5, -2.0, 2.5, -3.0, 2.0])  # a plausible bad zeroing: 1.5-3 deg per joint


@pytest.fixture(scope="module", params=["left", "right"])
def setup(request):
    arm = ArmKinematics(request.param)
    return arm, g.recommended_placement(request.param)


def test_grid_is_80_by_85_mm_and_row_major():
    p = g.grid_points_S()
    assert p.shape == (9, 3)
    assert np.allclose(p[4], 0.0)
    assert p[1, 0] - p[0, 0] == pytest.approx(0.080) and p[0, 1] - p[3, 1] == pytest.approx(0.085)
    assert p[0, 0] < 0 < p[0, 1]  # P1 top-left of the page


def test_noise_prior_is_labelled():
    import inspect

    src = inspect.getsource(g)
    assert "PRIOR" in src and "UNVERIFIED" in src and g.TOUCH_NOISE_PRIOR_M == (1.0e-3, 1.0e-3, 0.3e-3)


def test_recommended_placement_faces_the_zone(setup):
    arm, rp = setup
    t_bs = rp["T_base_S"]
    c = t_bs[:3, 3]
    assert math.hypot(c[0], c[1]) == pytest.approx(g.PLACEMENT_RADIUS_M)
    # page-up (y_S) points away from the pan axis
    up = t_bs[:3, 1]
    assert np.dot(up[:2], c[:2]) > 0.99 * np.linalg.norm(c[:2])
    steps = np.degrees(rp["headings_S"]) / g.HEADING_ROUND_DEG
    assert np.allclose(steps, np.round(steps), atol=1e-9)  # printed headings are whole 5 deg steps


def test_exact_touches_recover_the_offsets_exactly(setup):
    """Readings not rounded and the crosses where the true joints put the tip: the solver must be exact."""
    arm, rp = setup
    q = g.synthetic_touches(arm, rp["T_base_S"], rp["headings_S"], rp["tilts"], OFFSETS, ticks_per_rad=None)
    pts_S = fr.apply(fr.inv(rp["T_base_S"]), arm.points(q + OFFSETS))
    fit = g.fit_grid(arm, q, points_S=pts_S, sheet_z=float(np.mean(pts_S[:, 2])) + rp["T_base_S"][2, 3],
                     fit_z=True)
    assert np.allclose(fit.offsets_rad[1:], OFFSETS[1:], atol=1e-7)
    assert fit.max_error_m < 1e-8


def test_noise_free_touches_recover_the_offsets(setup):
    arm, rp = setup
    q = g.synthetic_touches(arm, rp["T_base_S"], rp["headings_S"], rp["tilts"], OFFSETS)
    as_zeroed = g.fit_grid(arm, q, fit_joints=())
    assert as_zeroed.max_error_m > g.ERROR_BAR_M and g.needs_offsets(as_zeroed)
    fit = g.fit_grid(arm, q)
    assert fit.offsets_rad[0] == 0.0  # pan is never fitted here
    # Encoder ticks (0.088 deg) and the IK's 0.5 mm tolerance are the only errors left.
    assert np.max(np.abs(np.degrees(fit.offsets_rad[1:] - OFFSETS[1:]))) < 0.2
    assert fit.max_error_m < 0.5e-3
    # The shoulder-pan offset went into the sheet's yaw.
    assert fr.yaw_of(fit.T_base_S[:3, :3]) == pytest.approx(fr.yaw_of(rp["T_base_S"][:3, :3]) + OFFSETS[0], abs=math.radians(0.1))


def test_good_zeroing_does_not_trigger_the_fit(setup):
    arm, rp = setup
    q = g.synthetic_touches(arm, rp["T_base_S"], rp["headings_S"], rp["tilts"], np.radians([0.3, 0.2, -0.2, 0.2, 0.3, -0.3]),
                            rng=np.random.default_rng(5))
    assert not g.needs_offsets(g.fit_grid(arm, q, fit_joints=()))


def test_noisy_touches_are_within_the_reported_uncertainty(setup):
    arm, rp = setup
    rng = np.random.default_rng(11)
    z = []
    for _ in range(8):
        q = g.synthetic_touches(arm, rp["T_base_S"], rp["headings_S"], rp["tilts"], OFFSETS, rng=rng)
        fit = g.fit_grid(arm, q)
        assert fit.max_error_m < 3e-3
        z.append((fit.offsets_rad[1:] - OFFSETS[1:]) / fit.offsets_std_rad[1:])
    z = np.array(z)
    assert np.all(np.abs(z) < 4.0)
    assert 0.5 < np.sqrt(np.mean(z**2)) < 1.6  # the standard errors are honest under the prior


def test_shoulder_pan_cannot_be_fitted(setup):
    arm, rp = setup
    q = g.synthetic_touches(arm, rp["T_base_S"], rp["headings_S"], rp["tilts"], np.zeros(6))
    with pytest.raises(ValueError, match="shoulder_pan"):
        g.fit_grid(arm, q, fit_joints=("shoulder_pan", "elbow_flex"))


def test_identifiability_report(setup):
    arm, rp = setup
    q = g.synthetic_touches(arm, rp["T_base_S"], rp["headings_S"], rp["tilts"], np.zeros(6))
    rep = g.identifiability(arm, q, rp["T_base_S"])
    assert len(rep["null_directions"]) == 1
    null = rep["null_directions"][0]
    assert abs(null["shoulder_pan"]) == pytest.approx(abs(null["sheet_yaw"]), rel=1e-3)  # pan == sheet yaw
    assert rep["parameters"]["shoulder_pan"]["class"] == "not determined"
    for j in ("shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw_joint", "wrist_roll"):
        assert rep["parameters"][j]["class"] in ("determined", "weak")
        assert rep["parameters"][j]["tip_uncertainty_mm"] < 3.0
    assert rep["condition_number_without_pan"] < 1e3


def test_identifiability_flags_a_single_heading_as_blind_to_wrist_yaw(setup):
    """With every cross touched at the same heading and tilt, wrist yaw and roll lose leverage."""
    arm, rp = setup
    yaw_s = fr.yaw_of(rp["T_base_S"][:3, :3])
    pts = fr.apply(rp["T_base_S"], g.grid_points_S())
    same = np.full(9, math.atan2(pts[4, 1], pts[4, 0]) - yaw_s)
    q = g.synthetic_touches(arm, rp["T_base_S"], same, np.full(9, math.radians(45)), np.zeros(6))
    rich = g.identifiability(arm, g.synthetic_touches(arm, rp["T_base_S"], rp["headings_S"], rp["tilts"], np.zeros(6)),
                             rp["T_base_S"])
    poor = g.identifiability(arm, q, rp["T_base_S"])
    assert poor["condition_number_without_pan"] > 3 * rich["condition_number_without_pan"]


def test_offsets_become_zero_ticks():
    import json

    from tools.arm_model import profile_path

    prof = json.loads(profile_path("left").read_text())
    before = {j["jointName"]: j for j in prof["joints"]}
    delta = np.zeros(6)
    delta[2] = 0.01
    out = offsets_to_zero_ticks(prof, [f"left_{n}" for n in JOINTS[:6]], delta)
    j = before["left_elbow_flex"]
    # rad = (ticks - zero) / (sign * tpr): adding delta to every reading moves zero by -sign * delta * tpr
    assert out["left_elbow_flex"] == round(j["zeroOffsetTicks"] - j["sign"] * 0.01 * j["ticksPerRadian"])
    assert out["left_shoulder_lift"] == before["left_shoulder_lift"]["zeroOffsetTicks"]


def test_nominal_base_poses_are_placement_json():
    import json

    from real.calibration.arm import PLACEMENT_PATH

    poses = nominal_base_poses()
    d = json.loads(PLACEMENT_PATH.read_text())["arms"]
    for side in ("left", "right"):
        assert np.allclose(poses[side][:2, 3], d[side]["base_xy"])
        assert math.degrees(fr.yaw_of(poses[side][:3, :3])) == pytest.approx(d[side]["base_yaw_deg"])
        assert poses[side][2, 3] == 0.0
