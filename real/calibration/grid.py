"""Per-arm grid touches: the 9-point grid, the joint-offset fit and its identifiability report (decision 035).

Spec 9 E3, "Each arm": after the existing zero calibration (Simulo's wizard),
measure the gripper-tip error at 9 points of a printed grid and fit joint
offsets if any error exceeds 5 mm.

The grid sheet (hardware/calibration/grid-sheet-<paper>.pdf, sheets.py) carries
9 crosses P1..P9 on a 3 x 3 lattice, 80 mm across and 85 mm up the page, and
beside each cross the heading to approach it from. Sheet frame S: origin at the
centre cross P5, x to the page's right, y up the page, z up out of the table.

The sheet's pose on the table is NOT assumed. The fit solves for it (x, y, yaw
in the arm's base frame) together with the joint offsets, so the sheet only
needs to lie flat inside the arm's reach, roughly where recommended_placement()
puts it. The price: a rotation of the whole arm about its pan axis looks exactly
like a rotation of the sheet, so the grid cannot measure the shoulder-pan
offset. That offset is the arm's yaw on the table, which the shared-point step
(shared.py) measures together with the base placement.

The touch reading of a point is the six arm joints (rad) while the touch point
(arm.TouchTool) sits on the cross. Model: FK(q_read + delta) = T_base_S s_i + e_i,
with e_i the touch error (prior TOUCH_NOISE_PRIOR_M).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from real.calibration import frames as fr
from real.calibration.arm import ArmKinematics, nominal_base_poses
from training.kinematics.ik import ARM_JOINTS

GRID_PITCH_M = (0.080, 0.085)  # across the page (x_S), up the page (y_S): 160 x 170 mm fits Letter and A4 with the text
GRID_LABELS = tuple(f"P{k}" for k in range(1, 10))  # row-major from the top-left of the page
ERROR_BAR_M = 0.005  # spec 9 E3: fit offsets if any tip error exceeds 5 mm
# Approach heading of each cross, as a deviation from the radial direction (pan axis -> cross) at the recommended
# placement, in degrees, row-major from the top row. A Latin square: every row and every column holds -30, 0, +30.
# Touched all at one heading and tilt, the crosses leave wrist_roll and the sheet's x and y undetermined (wrist yaw
# stays determined; identifiability report, decision 035).
HEADING_DEVIATION_DEG = ((-30.0, 0.0, 30.0), (0.0, 30.0, -30.0), (30.0, -30.0, 0.0))
TILT_BY_ROW_DEG = (35.0, 45.0, 55.0)  # top (far) row flatter, bottom (near) row steeper; any 20-70 deg is fine
HEADING_ROUND_DEG = 5.0
PLACEMENT_RADIUS_M = 0.30  # sheet centre P5 from the shoulder-pan axis, along the base -> zone origin line
SHEET_Z_M = 1.0e-4  # PRIOR: one sheet of 80 g/m2 office paper is about 0.1 mm (on the template sheet the base also stands on)
# PRIOR touch error (one standard deviation, per axis). In the table plane: aiming a ~1 mm tip edge at the centre of
# a cross of 0.25 mm lines by eye, plus one encoder step (2 pi / 4096 rad, models/servos.json) at up to 0.45 m (0.7 mm
# worst case; 0.2 mm standard deviation for uniform rounding). Vertical: the tip rests on the paper; paper and table
# flatness. Both UNVERIFIED until the hardware phase measures the scatter of repeated touches.
TOUCH_NOISE_PRIOR_M = (1.0e-3, 1.0e-3, 0.3e-3)
# Identifiability classes, by the tip-position uncertainty a parameter's standard error causes at the touches.
DETERMINED_TIP_M = 1.0e-3
WEAK_TIP_M = 3.0e-3


def grid_points_S() -> np.ndarray:
    """(9, 3) cross positions in the sheet frame S (z = 0), P1..P9."""
    px, py = GRID_PITCH_M
    return np.array([[c * px, r * py, 0.0] for r in (1, 0, -1) for c in (-1, 0, 1)])


def recommended_placement(side: str) -> dict:
    """Where the sheet goes for one arm: T_base_S, T_W_S (zone frame) and each cross's printed heading.

    The centre cross P5 sits PLACEMENT_RADIUS_M from the arm's pan axis on the line from the base toward the
    zone origin, the page's up direction pointing away from the base. Headings are the radial direction there
    plus HEADING_DEVIATION_DEG, rounded to HEADING_ROUND_DEG, expressed in the sheet frame (rad, from +x_S).
    """
    t_wb = nominal_base_poses()[side]
    origin_b = fr.apply(fr.inv(t_wb), np.zeros(3))
    d = origin_b[:2] / np.linalg.norm(origin_b[:2])
    centre = PLACEMENT_RADIUS_M * d
    up = math.atan2(d[1], d[0])  # page-up direction in the base frame
    t_bs = fr.planar(centre[0], centre[1], up - math.pi / 2, SHEET_Z_M)
    pts_b = fr.apply(t_bs, grid_points_S())
    headings_S = []
    for i, p in enumerate(pts_b):
        radial_b = math.atan2(p[1], p[0])
        dev = math.radians(HEADING_DEVIATION_DEG[i // 3][i % 3])
        h_S = radial_b + dev - (up - math.pi / 2)
        step = math.radians(HEADING_ROUND_DEG)
        headings_S.append(round(h_S / step) * step)
    return {"T_base_S": t_bs, "T_W_S": t_wb @ t_bs, "headings_S": np.array(headings_S),
            "tilts": np.radians([TILT_BY_ROW_DEG[i // 3] for i in range(9)])}


# ---------------------------------------------------------------------------
# Synthetic touches (tests and the identifiability study)
# ---------------------------------------------------------------------------


def synthetic_touches(arm: ArmKinematics, t_bs: np.ndarray, headings_S: np.ndarray, tilts: np.ndarray,
                      delta_true: np.ndarray, rng: np.random.Generator | None = None,
                      noise_m=TOUCH_NOISE_PRIOR_M, ticks_per_rad: float | None = 651.9,
                      points_S: np.ndarray | None = None) -> np.ndarray:
    """Joint readings (N, 6) of touches on the sheet at T_base_S by an arm whose joints are off by delta_true.

    The tip lands on the cross plus Gaussian noise (noise_m per axis, base frame); IK (decision 006) gives the
    true joints at the printed heading (from +x_S) and tilt, trying +-10 and +-20 degrees of heading and
    +-10 degrees of tilt if the printed ones are out of reach. Readings are q_true - delta_true, rounded to
    encoder ticks (ticks_per_rad; None = no rounding).
    """
    pts_S = grid_points_S() if points_S is None else np.asarray(points_S, float)
    pts = fr.apply(t_bs, pts_S)
    yaw_s = fr.yaw_of(t_bs[:3, :3])
    ik = arm.ik()
    out = []
    for i, p in enumerate(pts):
        e = np.zeros(3) if rng is None else rng.normal(0.0, 1.0, 3) * np.asarray(noise_m)
        h0 = headings_S[i] + yaw_s
        hs = [h0 + math.radians(d) for d in (0, 10, -10, 20, -20)]
        ts = [tilts[i] + math.radians(d) for d in (0, 10, -10)]
        sol = arm.solve_touch(p + e, hs, ts, ik)
        if sol is None:
            raise ValueError(f"{GRID_LABELS[i] if len(pts) == 9 else i}: no IK solution at {p} (heading {math.degrees(h0):.0f} deg)")
        q_read = sol[0] - np.asarray(delta_true, float)
        if ticks_per_rad:
            q_read = np.round(q_read * ticks_per_rad) / ticks_per_rad
        out.append(q_read)
    return np.array(out)


# ---------------------------------------------------------------------------
# The fit
# ---------------------------------------------------------------------------


@dataclass
class GridFit:
    joint_names: tuple[str, ...]
    fitted_joints: tuple[str, ...]
    offsets_rad: np.ndarray  # (6,) in ARM_JOINTS order; unfitted joints stay 0
    offsets_std_rad: np.ndarray  # (6,) standard errors under the noise prior (nan where not fitted)
    T_base_S: np.ndarray
    errors_m: np.ndarray  # (N,) 3-D tip error per touch after the fit
    errors_xyz_m: np.ndarray  # (N, 3)
    cost_weighted: float
    extra: dict = field(default_factory=dict)

    @property
    def max_error_m(self) -> float:
        return float(np.max(self.errors_m))

    @property
    def rms_error_m(self) -> float:
        return float(np.sqrt(np.mean(self.errors_m**2)))


def _initial_sheet_pose(p_b: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Planar Procrustes of the touched points (xy) onto the sheet points: (x, y, yaw, z)."""
    a = s[:, :2] - s[:, :2].mean(0)
    b = p_b[:, :2] - p_b[:, :2].mean(0)
    h = a.T @ b
    yaw = math.atan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
    r = fr.rot_z(yaw)[:2, :2]
    t = p_b[:, :2].mean(0) - r @ s[:, :2].mean(0)
    return np.array([t[0], t[1], yaw, float(np.mean(p_b[:, 2] - s[:, 2]))])


def fit_grid(arm: ArmKinematics, q_read: np.ndarray, *, fit_joints=ARM_JOINTS[1:], fit_z: bool = False,
             points_S: np.ndarray | None = None, noise_m=TOUCH_NOISE_PRIOR_M, sheet_z: float = SHEET_Z_M) -> GridFit:
    """Fit joint offsets (the joints in fit_joints) and the sheet pose to the touches.

    fit_joints=() fits the sheet pose alone: the "as zeroed" error of spec E3. shoulder_pan cannot be fitted
    here (it is the sheet's yaw); asking for it raises. Residuals are weighted by 1/noise_m per axis.
    """
    q_read = np.atleast_2d(np.asarray(q_read, float))
    s = grid_points_S() if points_S is None else np.asarray(points_S, float)
    if len(s) != len(q_read):
        raise ValueError(f"{len(q_read)} touches for {len(s)} points")
    if "shoulder_pan" in fit_joints:
        raise ValueError("shoulder_pan is not identifiable from a free sheet (it equals the sheet's yaw); see shared.py")
    idx = [ARM_JOINTS.index(j) for j in fit_joints]
    w = 1.0 / np.asarray(noise_m, float)
    n_j = len(idx)

    def unpack(x):
        delta = np.zeros(6)
        delta[idx] = x[:n_j]
        sx, sy, syaw = x[n_j:n_j + 3]
        sz = x[n_j + 3] if fit_z else sheet_z
        return delta, fr.planar(sx, sy, syaw, sz)

    def residual(x):
        delta, t = unpack(x)
        p = arm.points(q_read + delta)
        return ((p - fr.apply(t, s)) * w).ravel()

    def jac(x):
        delta, t = unpack(x)
        rows = []
        for q, sp in zip(q_read, s):
            jq = arm.jacobian(q + delta)[:, idx]
            ps = t[:3, :3] @ sp
            cols = [jq, -np.eye(3)[:, :2], -np.cross([0.0, 0.0, 1.0], ps)[:, None]]
            if fit_z:
                cols.append(-np.eye(3)[:, 2:3])
            rows.append(np.hstack(cols) * w[:, None])
        return np.vstack(rows)

    p0 = arm.points(q_read)
    init = _initial_sheet_pose(p0, s)
    x0 = np.concatenate([np.zeros(n_j), init[:3], init[3:] if fit_z else []])
    sol = least_squares(residual, x0, jac=jac, method="lm", xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=200)
    delta, t = unpack(sol.x)
    p = arm.points(q_read + delta)
    exyz = p - fr.apply(t, s)
    std = np.full(6, np.nan)
    jm = jac(sol.x)
    cov = np.linalg.pinv(jm.T @ jm)  # residuals are in units of the noise prior: cov is the parameter covariance
    std[idx] = np.sqrt(np.clip(np.diag(cov)[:n_j], 0.0, None))
    return GridFit(ARM_JOINTS, tuple(fit_joints), delta, std, t, np.linalg.norm(exyz, axis=1), exyz,
                   float(2 * sol.cost), {"nfev": int(sol.nfev), "status": int(sol.status)})


def needs_offsets(as_zeroed: GridFit, bar_m: float = ERROR_BAR_M) -> bool:
    """Spec E3: fit joint offsets if any touch's tip error (sheet pose fitted, offsets zero) exceeds the bar."""
    return bool(np.any(as_zeroed.errors_m > bar_m))


# Which fitted offsets the grid step applies (decision 035). "always": the fit's, whatever the as-zeroed error; the
# session's rule. "over_bar": spec E3 read literally, only when an as-zeroed error exceeds ERROR_BAR_M. The as-zeroed
# error is measured with the sheet pose fitted, which absorbs much of a wrist error at the crosses: wrist yaw and
# roll errors of 2.7 deg leave every cross within 4 mm and the tip 9 mm off over the zone (tests/test_calib_grid.py).
OFFSET_RULES = ("always", "over_bar")
OFFSET_RULE = "always"


@dataclass
class GridOutcome:
    """The grid step's result under an offset rule; session.grid_step and the study both take it from grid_outcome."""

    rule: str
    zeroed: GridFit  # offsets 0, sheet pose fitted
    fit: GridFit  # the five offsets after the pan and the sheet pose fitted
    needs_offsets: bool  # spec E3's bar tripped as zeroed
    applied: bool
    offsets_rad: np.ndarray  # (6,) the offsets applied: the fit's, or zeros
    max_error_m: float  # the worst cross with the applied offsets
    passed: bool  # every cross within ERROR_BAR_M with the applied offsets


def grid_outcome(arm: ArmKinematics, q_read: np.ndarray, rule: str = OFFSET_RULE) -> GridOutcome:
    if rule not in OFFSET_RULES:
        raise ValueError(f"unknown offset rule {rule!r}: one of {OFFSET_RULES}")
    zeroed = fit_grid(arm, q_read, fit_joints=())
    fit = fit_grid(arm, q_read)
    need = needs_offsets(zeroed)
    applied = rule == "always" or need
    worst = fit.max_error_m if applied else zeroed.max_error_m
    return GridOutcome(rule, zeroed, fit, need, applied, fit.offsets_rad.copy() if applied else np.zeros(len(ARM_JOINTS)),
                       worst, worst <= ERROR_BAR_M)


# ---------------------------------------------------------------------------
# Identifiability
# ---------------------------------------------------------------------------

PARAM_NAMES = (*ARM_JOINTS, "sheet_x", "sheet_y", "sheet_yaw", "sheet_z")


def identifiability(arm: ArmKinematics, q: np.ndarray, t_bs: np.ndarray, *,
                    noise_m=TOUCH_NOISE_PRIOR_M, fit_z: bool = False, null_tol: float = 1e-6) -> dict:
    """What 9 touches can and cannot determine, at the touch configurations q (N, 6).

    Linearises the weighted residual (units of the noise prior) in all six joint offsets and the sheet pose.
    Reports the singular values, the null directions (combinations of parameters the touches cannot see:
    singular value below null_tol times the largest), and, with shoulder_pan held fixed, each remaining
    parameter's standard error and the tip-position uncertainty it causes at the touches (the largest
    |d tip / d param| times the standard error). Classes: determined (tip <= DETERMINED_TIP_M), weak
    (<= WEAK_TIP_M), not determined (larger, or in a null direction).
    """
    q = np.atleast_2d(np.asarray(q, float))
    # Linearise where the residual is zero: the sheet points as the configurations q actually touch them (IK
    # converges to 0.5 mm, decision 006; off-zero, the pan direction is only nearly null).
    s = fr.apply(fr.inv(t_bs), arm.points(q))
    w = 1.0 / np.asarray(noise_m, float)
    names = list(PARAM_NAMES if fit_z else PARAM_NAMES[:-1])
    rows, lever = [], []
    for qi, sp in zip(q, s):
        jq = arm.jacobian(qi)
        ps = t_bs[:3, :3] @ sp
        cols = [jq, -np.eye(3)[:, :2], -np.cross([0.0, 0.0, 1.0], ps)[:, None]]
        if fit_z:
            cols.append(-np.eye(3)[:, 2:3])
        j = np.hstack(cols)
        lever.append(np.linalg.norm(j, axis=0))
        rows.append(j * w[:, None])
    jm = np.vstack(rows)
    lever = np.max(np.array(lever), axis=0)  # m per rad (joints, yaw) or m per m
    u, sv, vt = np.linalg.svd(jm, full_matrices=False)
    null = [dict(zip(names, np.round(v / np.max(np.abs(v)), 4).tolist())) for v, x in zip(vt, sv) if x < null_tol * sv[0]]
    keep = [k for k, n in enumerate(names) if n != "shoulder_pan"]
    cov = np.linalg.pinv(jm[:, keep].T @ jm[:, keep])
    std = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    sv_keep = np.linalg.svd(jm[:, keep], compute_uv=False)
    params = {}
    for k, sd in zip(keep, std):
        tip = float(lever[k] * sd)
        cls = "determined" if tip <= DETERMINED_TIP_M else ("weak" if tip <= WEAK_TIP_M else "not determined")
        is_angle = names[k] in ARM_JOINTS or names[k] == "sheet_yaw"
        params[names[k]] = {"std": float(sd), "std_deg" if is_angle else "std_mm": float(math.degrees(sd) if is_angle else sd * 1e3),
                            "lever_m_per_unit": float(lever[k]), "tip_uncertainty_mm": tip * 1e3, "class": cls}
    params["shoulder_pan"] = {"class": "not determined", "why": "a turn about the pan axis equals a turn of the free sheet (null direction)"}
    return {"parameters": params, "singular_values": sv.tolist(), "null_directions": null,
            "condition_number_without_pan": float(sv_keep[0] / sv_keep[-1]), "noise_prior_m": list(noise_m),
            "n_touches": int(len(q))}
