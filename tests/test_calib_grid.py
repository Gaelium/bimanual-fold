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


def test_identifiability_flags_a_single_heading_as_blind_to_wrist_roll_and_the_sheet_position(setup):
    """With every cross touched at the same heading and tilt, wrist roll and the sheet's x and y lose leverage."""
    arm, rp = setup
    yaw_s = fr.yaw_of(rp["T_base_S"][:3, :3])
    pts = fr.apply(rp["T_base_S"], g.grid_points_S())
    same = np.full(9, math.atan2(pts[4, 1], pts[4, 0]) - yaw_s)
    q = g.synthetic_touches(arm, rp["T_base_S"], same, np.full(9, math.radians(45)), np.zeros(6))
    rich = g.identifiability(arm, g.synthetic_touches(arm, rp["T_base_S"], rp["headings_S"], rp["tilts"], np.zeros(6)),
                             rp["T_base_S"])
    poor = g.identifiability(arm, q, rp["T_base_S"])
    assert poor["condition_number_without_pan"] > 3 * rich["condition_number_without_pan"]
    for name in ("wrist_roll", "sheet_x", "sheet_y"):
        assert poor["parameters"][name]["class"] == "not determined"
    assert poor["parameters"]["wrist_yaw_joint"]["class"] == "determined"


def test_identifiability_with_the_sheet_height_free(setup):
    """Why the fit fixes the sheet height (base origin at table level, as models/rig has it): left free, the height
    trades against the elbow offset, which the 9 touches then no longer determine (decision 035)."""
    arm, rp = setup
    q = g.synthetic_touches(arm, rp["T_base_S"], rp["headings_S"], rp["tilts"], np.zeros(6))
    fixed = g.identifiability(arm, q, rp["T_base_S"])
    free = g.identifiability(arm, q, rp["T_base_S"], fit_z=True)
    assert fixed["parameters"]["elbow_flex"]["class"] == "determined"
    assert free["parameters"]["elbow_flex"]["class"] == "not determined"
    assert free["condition_number_without_pan"] > 2 * fixed["condition_number_without_pan"]


def test_a_base_height_error_hides_in_the_offsets(setup):
    """A base standing 3 mm above the table: the fit absorbs it into elbow and wrist-flex offsets with a small
    residual, so the grid step cannot flag it; the procedure checks the bases stand on the template instead."""
    arm, rp = setup
    t = rp["T_base_S"].copy()
    t[2, 3] = g.SHEET_Z_M - 0.003
    q = g.synthetic_touches(arm, t, rp["headings_S"], rp["tilts"], np.zeros(6), ticks_per_rad=None)
    f = g.fit_grid(arm, q)
    assert f.max_error_m < 1e-3  # passes the grid step's bars
    assert np.degrees(np.abs(f.offsets_rad[2])) > 0.5  # yet the elbow offset is spurious


# ---------------------------------------------------------------------------
# The offset rule, shared by the session and the study (review round 2 of PR #22, required change 1)
# ---------------------------------------------------------------------------

UNDER_BAR_OFFSETS = np.radians([0.0, 0.0, 0.0, 0.0, 2.69, -2.61])  # the reviewer's seed-777123 left arm: wrist yaw and roll


def _zone_error(arm, side, d, offsets):
    """Worst tip error over the zone (study._eval_configs points), true joints q, readings q - d (pan excluded)."""
    from real.calibration import study as st

    dp = np.r_[0.0, d[1:]]
    return max(np.linalg.norm(arm.point(qe) - arm.point(qe - dp + offsets)) for qe in st._eval_configs(arm, side))


def test_the_offset_rule_always_applies_the_fit():
    """Decision 035 reads spec E3's "fit joint offsets if any error exceeds 5 mm" as: always fit and apply them."""
    assert g.OFFSET_RULE == "always"
    assert set(g.OFFSET_RULES) == {"always", "over_bar"}


def test_a_grid_under_the_bar_can_leave_the_zone_far_off(setup):
    """Wrist yaw and roll errors of about 2.7 deg look like a shift of the sheet at the crosses: the worst cross is under
    5 mm as zeroed, yet the tip is about 9 mm off over the zone. Applying the fit brings it under 3 mm."""
    arm, rp = setup
    q = g.synthetic_touches(arm, rp["T_base_S"], rp["headings_S"], rp["tilts"], UNDER_BAR_OFFSETS, rng=np.random.default_rng(3))
    always = g.grid_outcome(arm, q)
    over_bar = g.grid_outcome(arm, q, "over_bar")
    for o in (always, over_bar):
        assert not o.needs_offsets and o.passed
        assert o.zeroed.max_error_m < g.ERROR_BAR_M
    assert always.rule == "always" and always.applied
    assert np.allclose(always.offsets_rad, always.fit.offsets_rad)
    assert always.max_error_m == pytest.approx(always.fit.max_error_m)
    assert not over_bar.applied and np.all(over_bar.offsets_rad == 0.0)
    assert over_bar.max_error_m == pytest.approx(over_bar.zeroed.max_error_m)
    assert _zone_error(arm, arm.side, UNDER_BAR_OFFSETS, over_bar.offsets_rad) > 5e-3
    assert _zone_error(arm, arm.side, UNDER_BAR_OFFSETS, always.offsets_rad) < 3e-3


def test_grid_outcome_bars_the_error_with_the_applied_offsets(setup):
    arm, rp = setup
    q = g.synthetic_touches(arm, rp["T_base_S"], rp["headings_S"], rp["tilts"], OFFSETS, rng=np.random.default_rng(4))
    q[4, 2] += 0.03  # a misread elbow at P5: about 1.7 deg
    for rule in g.OFFSET_RULES:
        o = g.grid_outcome(arm, q, rule)
        assert o.needs_offsets and o.applied and not o.passed and o.max_error_m > g.ERROR_BAR_M
    with pytest.raises(ValueError, match="rule"):
        g.grid_outcome(arm, q, "sometimes")
