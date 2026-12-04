"""E3 calibration study (decision 035): every method of real/calibration on synthetic and rendered data.

One registered run (experiments/registry.jsonl, kind "study", phase E):

1. grid: per arm, the identifiability report at the recommended sheet placement (and with every cross touched
   at one heading, the alternative decision 035 rejects); N_GRID trials with random zeroing errors (PRIOR:
   uniform +-ZERO_ERR_DEG per joint) and the touch-noise PRIOR: the as-zeroed tip error, how often it trips
   the 5 mm bar, the offsets recovered, and the tip error left over the zone afterwards, under each offset rule
   (grid.OFFSET_RULES), with the trials that do not trip the bar on their own; and N_GRID trials of a perfect
   zeroing (touch noise only): what applying the fit costs when no offset is needed.
2. shared: N_SHARED trials of the 4 shared touches under the noise PRIOR, the printed crosses (160 x 200 mm)
   against the board's outermost corners (81 x 135 mm): residual, separation, relative yaw, false alarms.
3. camera: N_CAM trials of projected corners with PIXEL_NOISE_PX (PRIOR) noise, one placement against five,
   the error at the zone's corners; and the rendered board (render.py) at the five placements: detector error
   and pose recovery.
4. pipeline: N_PIPE trials of the whole chain on synthetic arms (random zeroing errors including the pan,
   bases off nominal by up to BASE_ERR_MM and BASE_ERR_DEG) and the rendered camera: grid fit (the session's
   own rule, grid.grid_outcome with grid.OFFSET_RULE; the other rule on the same draws as well), shared touches,
   zone frame and pan corrections, camera extrinsics, then the cross-check of spec E3 (<= 3 mm RMS) at R0's
   C1..C4 and at the far check touches on R1..R4; the separation the shared step measures against the truth
   (false re-seats); and deliberately bad cameras (BAD_CAMERAS) against the same touches. The camera step runs
   only after a passing shared step (session.py): the verdicts are also given over those trials alone.
5. servo: both arms, all seven joints, random true gains, speed caps and deadbands (PRIOR ranges), recovered
   from simulated logs written and read in the log format; again with the servo's own acceleration ramp,
   which the model lacks.

Usage (heavy: renders and many fits; run under the heavy lock):
    python -m real.calibration.study            # writes ../bimanual-fold-raw/runs/<run_id>/study.json, a registry line
    python -m real.calibration.study --quick    # small N, no registry line (smoke test)

The study runs no robot-sim code; its registry line records the robot-sim checkout tools.robot_sim finds, so
run it with ROBOT_SIM_DIR set to a clean checkout at robot_sim.lock.json's commit.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import time
from pathlib import Path

import numpy as np

from real.calibration import charuco as ch
from real.calibration import frames as fr
from real.calibration import grid as g
from real.calibration import render as rr
from real.calibration import servo_fit as sf
from real.calibration import servo_log as sl
from real.calibration import shared
from real.calibration.arm import ArmKinematics, nominal_base_poses
from tools import robot_sim
from tools.arm_model import JOINTS, profile_path
from training.cloth.sweep import power_state
from training.studies.gate_a.common import append_registry, config_hash, raw_rel, raw_root

SEED0 = 35_000  # training range (experiments/heldout_seeds.json); each section adds its own offset
N_GRID, N_SHARED, N_CAM, N_PIPE = 100, 2000, 200, 100
ZERO_ERR_DEG = 3.0  # PRIOR: zeroing error per joint after the wizard, uniform +-3 deg (UNVERIFIED until the hardware phase)
PIXEL_NOISE_PX = 0.2  # PRIOR: corner noise on a real image; the renders measure 0.06-0.08 px RMS (synthetic texture)
BASE_ERR_MM, BASE_ERR_DEG = 3.0, 1.0  # PRIOR: base placement error on the template, uniform per axis
BASE_HEIGHT_ERR_MM = (1.0, 3.0, 5.0)  # base origin above the table, which the grid fit assumes is 0 (noise-free probe)
CAM_YAWS_DEG = (3.0, -7.0, 7.0, -7.0, 7.0)
CAM_SHIFT_M = (0.01, -0.005)
ZONE_CORNERS_W = np.array([[0.30, 0.25, 0.0], [-0.30, -0.25, 0.0], [0.30, -0.25, 0.0], [-0.30, 0.25, 0.0]])
EVAL_XY = [(x, y) for x in (-0.15, 0.0, 0.15) for y in (-0.15, 0.0, 0.15)]  # zone points for the leftover tip error
SERVO_KP_SCALE = (0.5, 1.5)  # PRIOR ranges of the true servo, relative to / around Simulo's model
SERVO_SPEED_CAP = (0.8, 1.9)
SERVO_DEADBAND = (0.001, 0.006)


def _ptile(a, q) -> float:
    return float(np.percentile(np.asarray(a, float), q))


def _stats(a) -> dict:
    a = np.asarray(a, float)
    return {"mean": float(a.mean()), "std": float(a.std()), "p50": _ptile(a, 50), "p95": _ptile(a, 95), "max": float(a.max())}


# ---------------------------------------------------------------------------
# 1. Grid
# ---------------------------------------------------------------------------


def _eval_configs(arm: ArmKinematics, side: str) -> np.ndarray:
    """Joint configurations touching the zone at EVAL_XY (tilt 45 deg, heading away from the base)."""
    t_bw = fr.inv(nominal_base_poses()[side])
    ik = arm.ik()
    out = []
    for x, y in EVAL_XY:
        p = fr.apply(t_bw, np.array([x, y, 0.02]))
        h = math.atan2(p[1], p[0])
        sol = arm.solve_touch(p, [h, h + 0.3, h - 0.3], [math.radians(45), math.radians(35), math.radians(55)], ik)
        if sol is not None:
            out.append(sol[0])
    return np.array(out)


def grid_section(n: int, rng: np.random.Generator) -> dict:
    out = {}
    for side in ("left", "right"):
        arm = ArmKinematics(side)
        rp = g.recommended_placement(side)
        q0 = g.synthetic_touches(arm, rp["T_base_S"], rp["headings_S"], rp["tilts"], np.zeros(6))
        rich = g.identifiability(arm, q0, rp["T_base_S"])
        rich_z = g.identifiability(arm, q0, rp["T_base_S"], fit_z=True)  # the sheet's height free (base origin not at table level)
        yaw_s = fr.yaw_of(rp["T_base_S"][:3, :3])
        pts = fr.apply(rp["T_base_S"], g.grid_points_S())
        one = np.full(9, math.atan2(pts[4, 1], pts[4, 0]) - yaw_s)
        q1 = g.synthetic_touches(arm, rp["T_base_S"], one, np.full(9, math.radians(45)), np.zeros(6))
        poor = g.identifiability(arm, q1, rp["T_base_S"])
        evalq = _eval_configs(arm, side)
        as_zeroed, trips, fitted, off_err, zs, zone_before, zone_after, applied_ok = [], [], [], [], [], [], [], []
        for _ in range(n):
            d = np.radians(rng.uniform(-ZERO_ERR_DEG, ZERO_ERR_DEG, 6))
            q = g.synthetic_touches(arm, rp["T_base_S"], rp["headings_S"], rp["tilts"], d, rng=rng)
            o = g.grid_outcome(arm, q)  # the session's rule (always: the fit is applied)
            z, f = o.zeroed, o.fit
            as_zeroed.append(z.max_error_m)
            trips.append(o.needs_offsets)
            fitted.append(f.max_error_m)
            applied_ok.append(o.passed)
            off_err.append(np.degrees(f.offsets_rad[1:] - d[1:]))
            zs.append((f.offsets_rad[1:] - d[1:]) / f.offsets_std_rad[1:])
            # Leftover tip error over the zone (pan excluded: the shared step measures it): true joints q + d,
            # readings q; corrected readings q + fitted offsets.
            dp = np.r_[0.0, d[1:]]
            before = [np.linalg.norm(arm.point(qe) - arm.point(qe - dp)) for qe in evalq]
            after = [np.linalg.norm(arm.point(qe) - arm.point(qe - dp + f.offsets_rad)) for qe in evalq]
            zone_before.append(max(before))
            zone_after.append(max(after))
        off_err = np.array(off_err)
        trips_a, zb, za = np.array(trips), np.array(zone_before) * 1e3, np.array(zone_after) * 1e3
        under = ~trips_a
        # Spec E3 read literally (over_bar): the trials under the bar keep their as-zeroed error over the zone.
        rules = {"always": za, "over_bar": np.where(trips_a, za, zb)}
        # The fit fixes the sheet height (base origin at table level). A base standing higher, noise-free:
        height = {}
        for h_mm in BASE_HEIGHT_ERR_MM:
            t_h = rp["T_base_S"].copy()
            t_h[2, 3] = g.SHEET_Z_M - h_mm * 1e-3
            fh = g.fit_grid(arm, g.synthetic_touches(arm, t_h, rp["headings_S"], rp["tilts"], np.zeros(6), ticks_per_rad=None))
            height[f"{h_mm:g}mm"] = {"fit_max_mm": fh.max_error_m * 1e3, "offsets_deg": dict(zip(JOINTS[:6], np.degrees(fh.offsets_rad).tolist())),
                                     "zone_tip_error_max_mm": max(np.linalg.norm(arm.point(qe + fh.offsets_rad) - arm.point(qe)) for qe in evalq) * 1e3}
        out[side] = {
            "base_height_error": height,
            "identifiability": rich,
            "identifiability_fit_z": {"condition_number_without_pan": rich_z["condition_number_without_pan"],
                                      "classes": {k: v["class"] for k, v in rich_z["parameters"].items()},
                                      "tip_uncertainty_mm": {k: v.get("tip_uncertainty_mm") for k, v in rich_z["parameters"].items()},
                                      "sheet_z_std_mm": rich_z["parameters"]["sheet_z"]["std_mm"]},
            "identifiability_one_heading": {"condition_number_without_pan": poor["condition_number_without_pan"],
                                            "classes": {k: v["class"] for k, v in poor["parameters"].items()},
                                            "tip_uncertainty_mm": {k: v.get("tip_uncertainty_mm") for k, v in poor["parameters"].items()}},
            "trials": n,
            "as_zeroed_max_mm": _stats(np.array(as_zeroed) * 1e3),
            "fraction_over_5mm": float(np.mean(trips)),
            "fitted_max_mm": _stats(np.array(fitted) * 1e3),
            "offset_error_deg_rms": dict(zip(JOINTS[1:6], np.sqrt(np.mean(off_err**2, axis=0)).tolist())),
            "offset_z_rms": dict(zip(JOINTS[1:6], np.sqrt(np.mean(np.array(zs) ** 2, axis=0)).tolist())),
            "zone_tip_error_max_mm": {"before": _stats(zb), "after": _stats(za), "n_points": int(len(evalq))},
            "offset_rule": g.OFFSET_RULE, "pass_rate": float(np.mean(applied_ok)),
            "zone_tip_error_max_mm_by_rule": {r: _stats(v) for r, v in rules.items()},
            "under_bar": {"n": int(under.sum()), "as_zeroed_max_mm": _stats(np.array(as_zeroed)[under] * 1e3) if under.any() else None,
                          "zone_tip_error_max_mm": {"no_offsets": _stats(zb[under]), "fit_applied": _stats(za[under]),
                                                    "worse_with_fit": int(np.sum(za[under] > zb[under]))} if under.any() else None},
        }
    return out


def grid_zero_offsets(n: int, rng: np.random.Generator) -> dict:
    """A perfect zeroing (touch noise only): the tip error over the zone that applying the fit leaves (the price of
    the "always" rule when no offset is needed; the "over_bar" rule applies nothing unless a cross trips the bar)."""
    out = {}
    for side in ("left", "right"):
        arm = ArmKinematics(side)
        rp = g.recommended_placement(side)
        evalq = _eval_configs(arm, side)
        zone, trips = [], []
        for _ in range(n):
            q = g.synthetic_touches(arm, rp["T_base_S"], rp["headings_S"], rp["tilts"], np.zeros(6), rng=rng)
            o = g.grid_outcome(arm, q)
            zone.append(max(np.linalg.norm(arm.point(qe + o.offsets_rad) - arm.point(qe)) for qe in evalq) * 1e3)
            trips.append(o.needs_offsets)
        out[side] = {"trials": n, "zone_tip_error_max_mm_fit_applied": _stats(zone), "fraction_over_5mm": float(np.mean(trips))}
    return out


# ---------------------------------------------------------------------------
# 2. Shared touches
# ---------------------------------------------------------------------------


def shared_section(n: int, rng: np.random.Generator) -> dict:
    nom = nominal_base_poses()
    noise = np.asarray(g.TOUCH_NOISE_PRIOR_M)
    layouts = {"printed_crosses_160x200mm": ch.touch_points_S(),
               "board_corners_81x135mm": ch.corners_S()[[0, 3, 20, 23]]}
    out = {}
    for name, pts_S in layouts.items():
        yaw, rms, sep, ok, arm_xy, arm_yaw = [], [], [], [], [], []
        for _ in range(n):
            p = {s: fr.apply(fr.inv(nom[s]), pts_S) + rng.normal(0, 1, (4, 3)) * noise for s in ("left", "right")}
            reg = shared.base_to_base(p["left"], p["right"])
            t0 = {s: shared.arm_to_sheet(p[s], pts_S).transform for s in ("left", "right")}
            z = shared.zone_frame(t0["left"], t0["right"])
            c = shared.check(reg, z)
            yaw.append(c["relative_yaw_deg"])
            rms.append(c["rms_mm"])
            sep.append(c["separation_error_mm"])
            ok.append(c["pass"])
            arm_xy.append(max(math.hypot(*z["arms"][s]["deviation"]["xy_mm"]) for s in ("left", "right")))
            arm_yaw.append(max(abs(z["arms"][s]["deviation"]["yaw_deg"]) for s in ("left", "right")))
        out[name] = {"trials": n, "relative_yaw_deg_std": float(np.std(yaw)), "rms_mm": _stats(rms),
                     "separation_error_mm_std": float(np.std(sep)), "false_alarm_rate_on_nominal": 1.0 - float(np.mean(ok)),
                     "per_arm_position_in_W_mm": _stats(arm_xy), "per_arm_yaw_in_W_deg": _stats(arm_yaw)}
    return out


# ---------------------------------------------------------------------------
# 3. Camera
# ---------------------------------------------------------------------------


def _sheets() -> list[np.ndarray]:
    return [fr.planar(x + CAM_SHIFT_M[0], y + CAM_SHIFT_M[1], math.radians(yw), rr.SHEET_Z_M)
            for (x, y, _), yw in zip(ch.PLACEMENTS_W, CAM_YAWS_DEG)]


FAR_LABELS = [lab for k_ in ch.FAR_CHECK_ARM for lab in ch.far_labels(k_)]


def _check_points_W(sheets, labels) -> np.ndarray:
    """True positions in W of the check corners named by labels (each on its own placement's sheet)."""
    return np.array([fr.apply(sheets[ch.check_label(lab)[0]], ch.corners_S()[ch.check_label(lab)[1]][None])[0] for lab in labels])


def _camera_shares(dets, k, t_w_c_used, sheets) -> dict:
    """The camera's own share of each part of the cross-check (arms exact): RMS (m) at R0's C1..C4 and at the far touches."""
    out = {}
    for part, labels in (("r0", list(ch.CHECK_LABELS)), ("far", FAR_LABELS)):
        r = ch.cross_check(ch.check_pixels(dets, labels), _check_points_W(sheets, labels), k, t_w_c_used)
        out[part] = float(np.sqrt(np.mean(r**2)))
    return out


def camera_synthetic(n: int, rng: np.random.Generator) -> dict:
    k, t_w_c = rr.camera_truth()
    sheets = _sheets()
    uv_far = ch.project(fr.apply(fr.inv(t_w_c), ZONE_CORNERS_W), k)
    e1, e5, rot1, rot5 = [], [], [], []
    share = {"one_placement": {"r0": [], "far": []}, "five_placements": {"r0": [], "far": []}}
    for _ in range(n):
        dets = []
        for t in sheets:
            uv = rr.truth_corners_px(k, t_w_c, t) + rng.normal(0, PIXEL_NOISE_PX, (24, 2))
            dets.append(ch.Detection(uv, np.arange(24), 17))
        one = sheets[0] @ fr.inv(ch.pose_single(dets[0], k))
        five = sheets[0] @ ch.fit_camera(dets, k).T_S0_C
        e1.append(ch.cross_check(uv_far, ZONE_CORNERS_W, k, one).max())
        e5.append(ch.cross_check(uv_far, ZONE_CORNERS_W, k, five).max())
        rot1.append(math.degrees(fr.rotation_angle(one[:3, :3].T @ t_w_c[:3, :3])))
        rot5.append(math.degrees(fr.rotation_angle(five[:3, :3].T @ t_w_c[:3, :3])))
        for name, cam in (("one_placement", one), ("five_placements", five)):
            sh_ = _camera_shares(dets, k, cam, sheets)
            share[name]["r0"].append(sh_["r0"])
            share[name]["far"].append(sh_["far"])
    shares = {}
    for name, e in (("one_placement", e1), ("five_placements", e5)):
        shares[name] = {part: {**_stats(np.array(v) * 1e3), "corr_with_zone_corner_error": float(np.corrcoef(e, v)[0, 1])}
                        for part, v in share[name].items()}
    return {"trials": n, "pixel_noise_px_prior": PIXEL_NOISE_PX,
            "zone_corner_error_max_mm": {"one_placement": _stats(np.array(e1) * 1e3), "five_placements": _stats(np.array(e5) * 1e3)},
            "rotation_error_deg": {"one_placement": _stats(rot1), "five_placements": _stats(rot5)},
            "cross_check_camera_share_rms_mm": shares}


def turned_about_r0(t_w_c: np.ndarray, centre_w: np.ndarray, rotvec: np.ndarray) -> np.ndarray:
    """A camera turned rigidly about a point on the table (R0's centre): R0's corners stay where they are seen."""
    from scipy.spatial.transform import Rotation

    r = Rotation.from_rotvec(np.asarray(rotvec, float)).as_matrix()
    return fr.hom(np.eye(3), centre_w) @ fr.hom(r, np.zeros(3)) @ fr.hom(np.eye(3), -np.asarray(centre_w, float)) @ t_w_c


def camera_rendered(images_dir: Path | None = None) -> tuple[dict, list, np.ndarray, np.ndarray, list]:
    sheets = _sheets()
    with rr.BoardRenderer() as r:
        k, t_w_c = r.K, r.T_W_C
        imgs = [r.render(t) for t in sheets]
        size = (r.width, r.height)
    if images_dir is not None:
        import cv2

        images_dir.mkdir(parents=True, exist_ok=True)
        for i, im in enumerate(imgs):
            cv2.imwrite(str(images_dir / f"board-R{i}.png"), im[..., ::-1])
    dets = [ch.detect(i) for i in imgs]
    det_err = [np.linalg.norm(d.corners_px - rr.truth_corners_px(k, t_w_c, t)[d.ids], axis=1) for d, t in zip(dets, sheets)]
    fit = ch.fit_camera(dets, k)
    truth = fr.inv(sheets[0]) @ t_w_c
    t_w_c_fit = sheets[0] @ fit.T_S0_C
    plane = [ch.cross_check(d.corners_px, fr.apply(t, ch.corners_S()[d.ids]), k, t_w_c_fit) for d, t in zip(dets, sheets)]
    uv_far = ch.project(fr.apply(fr.inv(t_w_c), ZONE_CORNERS_W), k)
    one = sheets[0] @ fr.inv(ch.pose_single(dets[0], k))
    res = {"image_px": list(size), "corners_found": [int(len(d.ids)) for d in dets], "markers_found": [d.n_markers for d in dets],
           "detector_error_px": {"rms": float(np.sqrt(np.mean(np.concatenate(det_err) ** 2))), "max": float(np.concatenate(det_err).max())},
           "pose_recovery": {"rotation_deg": math.degrees(fr.rotation_angle(fit.T_S0_C[:3, :3].T @ truth[:3, :3])),
                             "centre_mm": float(np.linalg.norm(fit.T_S0_C[:3, 3] - truth[:3, 3]) * 1e3),
                             "reprojection_rms_px": fit.reproj_rms_px},
           "table_plane_residual_mm": {"rms": float(np.sqrt(np.mean(np.concatenate(plane) ** 2)) * 1e3),
                                       "max": float(np.concatenate(plane).max() * 1e3)},
           "zone_corner_error_max_mm": {"five_placements": float(ch.cross_check(uv_far, ZONE_CORNERS_W, k, t_w_c_fit).max() * 1e3),
                                        "one_placement": float(ch.cross_check(uv_far, ZONE_CORNERS_W, k, one).max() * 1e3)},
           "cross_check_camera_share_rms_mm": {name: {p_: v * 1e3 for p_, v in _camera_shares(dets, k, cam, sheets).items()}
                                               for name, cam in (("five_placements", t_w_c_fit), ("one_placement", one))},
           "sheet_poses_W": [[float(t[0, 3]), float(t[1, 3]), math.degrees(fr.yaw_of(t[:3, :3]))] for t in sheets]}
    return res, dets, k, t_w_c, sheets


# ---------------------------------------------------------------------------
# 4. The whole chain
# ---------------------------------------------------------------------------


from real.calibration.synthetic import solve_touch_any  # noqa: E402


def _touch(arm: ArmKinematics, ik, p_base: np.ndarray, rng, noise) -> np.ndarray:
    e = rng.normal(0, 1, 3) * noise
    sol = solve_touch_any(arm, ik, p_base + e, heading_from=p_base)
    if sol is None:
        raise RuntimeError(f"{arm.side}: no touch at {p_base}")
    return sol[0]


BAD_CAMERAS = ("one_placement_0p2px", "tilted_3deg_about_R0", "yawed_1deg_about_R0")


def pipeline_section(n: int, rng: np.random.Generator, dets, k, t_w_c_true, sheets) -> dict:
    nom = nominal_base_poses()
    noise = np.asarray(g.TOUCH_NOISE_PRIOR_M)
    arms = {s: ArmKinematics(s) for s in ("left", "right")}
    iks = {s: arms[s].ik() for s in arms}
    fit = ch.fit_camera(dets, k)
    t_w_s0_true = sheets[0]
    check_S = ch.corners_S()[list(ch.CHECK_CORNERS)]
    uv_r0 = ch.check_pixels(dets, ch.CHECK_LABELS)
    uv_far = ch.check_pixels(dets, FAR_LABELS)
    far_true_w = _check_points_W(sheets, FAR_LABELS)
    far_arm = [ch.FAR_CHECK_ARM[ch.check_label(lab)[0]] for lab in FAR_LABELS]
    sep_nom = float(np.linalg.norm(shared.nominal_T_L_R()[:2, 3]))
    tpr = 651.9
    evalq = {s: _eval_configs(arms[s], s) for s in arms}
    rules = (g.OFFSET_RULE, *[r for r in g.OFFSET_RULES if r != g.OFFSET_RULE])  # the session's rule first
    rows: dict[str, list] = {r: [] for r in rules}
    for _ in range(n):
        d = {s: np.radians(rng.uniform(-ZERO_ERR_DEG, ZERO_ERR_DEG, 6)) for s in arms}
        bases = {s: nom[s] @ fr.planar(*(rng.uniform(-BASE_ERR_MM, BASE_ERR_MM, 2) * 1e-3), math.radians(rng.uniform(-BASE_ERR_DEG, BASE_ERR_DEG)))
                 for s in arms}
        q_grid = {}
        for s, arm in arms.items():
            rp = g.recommended_placement(s)
            q_grid[s] = g.synthetic_touches(arm, rp["T_base_S"], rp["headings_S"], rp["tilts"], d[s], rng=rng)
        # Every rule runs the rest of the chain on the same draws; the session's rule leaves the generator where
        # the next trial starts, so its rows are those of a study run with that rule alone.
        start, after = rng.bit_generator.state, None
        for rule in rules:
            rng.bit_generator.state = start
            out = {s: g.grid_outcome(arms[s], q_grid[s], rule) for s in arms}  # the session's grid_step makes this call
            grids = {s: {"rule": rule, "needs_offsets": o.needs_offsets, "applied": o.applied, "passed": o.passed,
                         "as_zeroed_max_mm": o.zeroed.max_error_m * 1e3, "after_max_mm": o.max_error_m * 1e3,
                         "zone_error_max_mm": _zone_error(arms[s], evalq[s], d[s], o.offsets_rad) * 1e3,
                         "zone_error_no_offsets_mm": _zone_error(arms[s], evalq[s], d[s], np.zeros(6)) * 1e3}
                     for s, o in out.items()}
            row = _chain_trial(arms, iks, d, bases, {s: out[s].offsets_rad for s in arms}, rng, noise, tpr, nom, fit, k, dets,
                               t_w_c_true, t_w_s0_true, check_S, uv_r0, uv_far, far_true_w, far_arm, sep_nom)
            row["grids"] = grids
            rows[rule].append(row)
            after = rng.bit_generator.state if after is None else after
        rng.bit_generator.state = after
    res = _pipeline_summary(rows[g.OFFSET_RULE])
    res["offset_rule"] = g.OFFSET_RULE
    res["by_offset_rule"] = {r: _pipeline_summary(rows[r]) for r in rules[1:]}
    return res


def _zone_error(arm: ArmKinematics, evalq: np.ndarray, d: np.ndarray, offsets: np.ndarray) -> float:
    """Worst tip error (m) over the zone points: true joints q, readings q - d, corrected q - d + offsets (pan excluded:
    the shared step measures it)."""
    dp = np.r_[0.0, d[1:]]
    return max(np.linalg.norm(arm.point(qe) - arm.point(qe - dp + offsets)) for qe in evalq)


def _chain_trial(arms, iks, d, bases, corr, rng, noise, tpr, nom, fit, k, dets, t_w_c_true, t_w_s0_true, check_S,
                 uv_r0, uv_far, far_true_w, far_arm, sep_nom) -> dict:
    """One trial of the chain after the grid step, with the grid offsets `corr` (see pipeline_section)."""

    def read(s, q_true):
        return np.round((q_true - d[s]) * tpr) / tpr

    # Shared touches on the board sheet at R0 (true pose), each arm in its true base frame.
    pts_w = fr.apply(t_w_s0_true, ch.touch_points_S())
    p = {}
    for s, arm in arms.items():
        qs = [_touch(arm, iks[s], fr.apply(fr.inv(bases[s]), x), rng, noise) for x in pts_w]
        p[s] = arm.points(np.array([read(s, qt) for qt in qs]) + corr[s])
    reg = shared.base_to_base(p["left"], p["right"])
    t0 = {s: shared.arm_to_sheet(p[s]).transform for s in arms}
    zone = shared.zone_frame(t0["left"], t0["right"])
    chk = shared.check(reg, zone)
    pan = shared.pan_corrections(zone)
    t_w_c = zone["T_W_S0"] @ fit.T_S0_C
    # Cross-check (spec E3) at R0: both arms touch C1..C4; the camera finds them in the R0 image.
    r0_w, nom_r0_w = [], []
    for s, arm in arms.items():
        qs = [_touch(arm, iks[s], fr.apply(fr.inv(bases[s]), x), rng, noise) for x in fr.apply(t_w_s0_true, check_S)]
        qc = np.array([read(s, qt) for qt in qs]) + corr[s]
        r0_w.append(fr.apply(zone["arms"][s]["T_W_base"], arm.points(qc)))  # the measured base, as calibrated
        nom_r0_w.append(fr.apply(nom[s], arm.points(qc + np.r_[pan[s], np.zeros(5)])))  # nominal base + pan zero folded in
    r0_w, nom_r0_w = np.concatenate(r0_w), np.concatenate(nom_r0_w)
    uv_r0_both = np.concatenate([uv_r0, uv_r0])
    # ... and away from R0: the nearer arm touches C1 and C4 of the sheet at R1..R4 (true poses).
    far_w = np.zeros((len(FAR_LABELS), 3))
    for i, (s, x) in enumerate(zip(far_arm, far_true_w)):
        qt = _touch(arms[s], iks[s], fr.apply(fr.inv(bases[s]), x), rng, noise)
        far_w[i] = fr.apply(zone["arms"][s]["T_W_base"], arms[s].point(read(s, qt) + corr[s]))
    # The fitted camera, and deliberately bad ones the check must catch (the arms' touches are the same):
    noisy0 = ch.Detection(dets[0].corners_px + rng.normal(0, PIXEL_NOISE_PX, dets[0].corners_px.shape), dets[0].ids, dets[0].n_markers)
    axis = rng.normal(0, 1, 2)
    axis = np.r_[axis / np.linalg.norm(axis), 0.0]
    centre = zone["T_W_S0"][:3, 3]
    cams = {"five_placements": t_w_c,
            "one_placement_0p2px": zone["T_W_S0"] @ fr.inv(ch.pose_single(noisy0, k)),
            "tilted_3deg_about_R0": turned_about_r0(t_w_c, centre, math.radians(3.0) * axis),
            "yawed_1deg_about_R0": turned_about_r0(t_w_c, centre, np.array([0.0, 0.0, math.radians(1.0) * rng.choice([-1, 1])]))}
    # A camera's own error at the zone's corners, in the W the arms realised: the true camera seen from that W
    # (it sees the sheet at R0 where it truly is) against each camera, so the frame realisation is not counted.
    t_real_true = zone["T_W_S0"] @ fr.inv(t_w_s0_true)
    uv_zone = ch.project(fr.apply(fr.inv(t_real_true @ t_w_c_true), ZONE_CORNERS_W), k)
    cam_rows = {}
    for name, cam in cams.items():
        v = ch.camera_check(ch.cross_check(uv_r0_both, r0_w, k, cam), ch.cross_check(uv_far, far_w, k, cam))
        cam_rows[name] = {"check": v, "zone_corner_error_max_mm": float(ch.cross_check(uv_zone, ZONE_CORNERS_W, k, cam).max() * 1e3)}
    sm = cam_rows["five_placements"]["check"]
    sn = ch.cross_check_summary(ch.cross_check(uv_r0_both, nom_r0_w, k, t_w_c))
    t_lr_true = fr.inv(bases["left"]) @ bases["right"]
    sep_true = (float(np.linalg.norm(t_lr_true[:2, 3])) - sep_nom) * 1e3
    return {"cross_check": sm, "cross_check_nominal_base_r0": sn, "cameras": cam_rows,
            "b2b_rms_mm": chk["rms_mm"], "pass_shared": chk["pass"], "shared_failed": chk["failed"],
            "separation_error_mm": chk["separation_error_mm"], "separation_true_mm": sep_true,
            "base_in_W": {s: {"z_mm": chk[f"{s}_in_W"]["z_mm"], "tilt_deg": chk[f"{s}_in_W"]["tilt_deg"],
                              "translation_mm": chk[f"{s}_in_W"]["translation_mm"]} for s in arms},
            # Expected pan correction: the pan zero error plus the base's turn (pan axis sign applied).
            "pan_expected_deg": {s: math.degrees(d[s][0] + arms[s].pan_axis_sign() * fr.yaw_of((fr.inv(nom[s]) @ bases[s])[:3, :3]))
                                 for s in arms},
            "pan_found_deg": {s: math.degrees(pan[s]) for s in arms},
            "base_true": {s: shared.deviation(bases[s], nom[s]) for s in arms},
            "camera_position_err_in_W_mm": float(np.linalg.norm(t_w_c[:3, 3] - t_w_c_true[:3, 3])) * 1e3}


def _pipeline_summary(rows: list[dict]) -> dict:
    cc = [r["cross_check"] for r in rows]
    sep_err = np.array([r["separation_error_mm"] - r["separation_true_mm"] for r in rows])
    truly_out = np.array([abs(r["separation_true_mm"]) > shared.NOMINAL_TRANSLATION_BAR_M * 1e3 for r in rows])
    failed = np.array([not r["pass_shared"] for r in rows])
    z = [r["base_in_W"][s]["z_mm"] for r in rows for s in r["base_in_W"]]
    tilt = [r["base_in_W"][s]["tilt_deg"] for r in rows for s in r["base_in_W"]]
    cams = {}
    for name in rows[0]["cameras"]:
        c = [r["cameras"][name] for r in rows]
        cams[name] = {"zone_corner_error_max_mm": _stats([x["zone_corner_error_max_mm"] for x in c]),
                      "r0_rms_mm": _stats([x["check"]["r0"]["rms_mm"] for x in c]),
                      "far_rms_mm": _stats([x["check"]["far"]["rms_mm"] for x in c]),
                      "r0_alone_pass_rate": float(np.mean([x["check"]["r0"]["pass"] for x in c])),
                      "pass_rate": float(np.mean([x["check"]["pass"] for x in c])),
                      "verdicts": {v: int(sum(x["check"]["verdict"] == v for x in c)) for v in ("PASS", "RETOUCH", "FAIL")},
                      # Trials whose camera is off by more than the 3 mm bar at a zone corner: how many the check stops.
                      "zone_over_3mm": {"n": int(sum(x["zone_corner_error_max_mm"] > ch.RESIDUAL_BAR_M * 1e3 for x in c)),
                                        "stopped_by_r0_alone": int(sum(x["zone_corner_error_max_mm"] > ch.RESIDUAL_BAR_M * 1e3
                                                                       and not x["check"]["r0"]["pass"] for x in c)),
                                        "stopped": int(sum(x["zone_corner_error_max_mm"] > ch.RESIDUAL_BAR_M * 1e3
                                                           and not x["check"]["pass"] for x in c))}}
    # The camera step runs only on a passing shared step (and that only on passing grids): what Connor would see.
    ok = [r for r in rows if r["pass_shared"] and all(x["passed"] for x in r.get("grids", {}).values())]
    after = {"trials": len(ok), "pass_rate": float(np.mean([r["cross_check"]["pass"] for r in ok])) if ok else None,
             "verdicts": {v: int(sum(r["cross_check"]["verdict"] == v for r in ok)) for v in ("PASS", "RETOUCH", "FAIL")},
             "cross_check_far_rms_mm": _stats([r["cross_check"]["far"]["rms_mm"] for r in ok]) if ok else None}
    return {"trials": len(rows),
            "grids": _grids_summary(rows) if rows and "grids" in rows[0] else None,
            "verdicts": {v: int(sum(x["verdict"] == v for x in cc)) for v in ("PASS", "RETOUCH", "FAIL")},
            "after_passing_steps": after,
            "cross_check_r0_rms_mm": _stats([x["r0"]["rms_mm"] for x in cc]),
            "cross_check_far_rms_mm": _stats([x["far"]["rms_mm"] for x in cc]),
            "cross_check_max_mm": _stats([max(x["r0"]["max_mm"], x["far"]["max_mm"]) for x in cc]),
            "cross_check_nominal_base_r0_rms_mm": _stats([r["cross_check_nominal_base_r0"]["rms_mm"] for r in rows]),
            "pass_rate": float(np.mean([x["pass"] for x in cc])),
            "pass_rate_rms": float(np.mean([x["r0"]["pass_rms"] and x["far"]["pass_rms"] for x in cc])),
            "retouch_rate": float(np.mean([x["verdict"] == "RETOUCH" for x in cc])),
            "pass_rate_nominal_base_r0": float(np.mean([r["cross_check_nominal_base_r0"]["pass"] for r in rows])),
            "cameras": cams,
            "camera_position_err_in_W_mm": _stats([r["camera_position_err_in_W_mm"] for r in rows]),
            "shared_check_pass_rate": float(np.mean([r["pass_shared"] for r in rows])),
            "shared_check_failures": {k: int(sum(k in r["shared_failed"] for r in rows))
                                      for k in sorted({f for r in rows for f in r["shared_failed"]})},
            "separation": {"measured_minus_true_mm": {**_stats(np.abs(sep_err)), "rms": float(np.sqrt(np.mean(sep_err**2))),
                                                      "bias": float(np.mean(sep_err))},
                           "true_abs_mm": _stats([abs(r["separation_true_mm"]) for r in rows]),
                           "truly_over_bar": int(truly_out.sum()), "flagged": int(failed.sum()),
                           "false_reseat": int((failed & ~truly_out).sum()), "missed": int((~failed & truly_out).sum())},
            "base_in_W": {"z_abs_mm": _stats(np.abs(z)), "tilt_deg": _stats(tilt)},
            "rows": rows}


def _grids_summary(rows: list[dict]) -> dict:
    """The chain's grid steps: how many trip spec E3's bar as zeroed, how many applied offsets, and the leftover tip
    error over the zone of those under the bar (with the offsets the rule applied, and with none)."""
    gs = [r["grids"][s] for r in rows for s in ("left", "right")]
    under = [x for x in gs if not x["needs_offsets"]]
    return {"n": len(gs), "under_bar": len(under), "applied": int(sum(x["applied"] for x in gs)),
            "failed": int(sum(not x["passed"] for x in gs)),
            "zone_error_max_mm": {"all": _stats([x["zone_error_max_mm"] for x in gs]),
                                  "under_bar": _stats([x["zone_error_max_mm"] for x in under]) if under else None,
                                  "under_bar_no_offsets": _stats([x["zone_error_no_offsets_mm"] for x in under]) if under else None}}


# ---------------------------------------------------------------------------
# 5. Servos
# ---------------------------------------------------------------------------


def servo_section(rng: np.random.Generator, work: Path) -> dict:
    out = {}
    for side in ("left", "right"):
        model = sf.ActuatorModel(side)
        prof = json.loads(profile_path(side).read_text())
        base = sf.excitation_pose(side)
        plan = sf.excitation_plan(base, list(range(len(JOINTS))), model.names)
        truth = model.prior.copy()
        truth.kp = model.prior.kp * rng.uniform(*SERVO_KP_SCALE, len(JOINTS))
        truth.speed_cap = rng.uniform(*SERVO_SPEED_CAP, len(JOINTS))
        truth.deadband = rng.uniform(*SERVO_DEADBAND, len(JOINTS))
        res = {"truth": truth.as_dict(), "plan_s": float(plan["t"][-1])}
        for variant, acc in (("model_servo", None), ("servo_with_accel_ramp", sf.BRIDGE_ACCEL_RAD_S2)):
            log = sf.synthetic_log(model, truth, plan, rng=rng, accel_cap=acc)
            path = sl.write_log(work / f"{side}-{variant}.jsonl", log, prof, arm=side, created="synthetic")
            back = sl.load(path)
            t0 = time.time()
            params, fits = sf.fit_all(model, back)
            rows = {}
            for f in fits:
                j = model.names.index(f.joint)
                rows[f.joint] = {"kp_rel_err": f.params["kp"] / truth.kp[j] - 1.0,
                                 "speed_cap_rel_err": f.params["speed_cap"] / truth.speed_cap[j] - 1.0,
                                 "deadband_err_mrad": (f.params["deadband"] - truth.deadband[j]) * 1e3,
                                 "match_prior": f.match_prior, "match_fit": f.match_fit, "passes": f.passes,
                                 "speed_cap_binding": f.speed_cap_binding, "err_real_mrad": f.err_real * 1e3}
            res[variant] = {"joints": rows, "all_pass": all(r["passes"] for r in rows.values()),
                            "max_match_fit": max(r["match_fit"] for r in rows.values()),
                            "max_match_prior": max(r["match_prior"] for r in rows.values()),
                            "fit_s": time.time() - t0, "log_lines": sum(1 for _ in path.open())}
        out[side] = res
    return out


# ---------------------------------------------------------------------------


def config(quick: bool) -> dict:
    n = (5, 100, 10, 2) if quick else (N_GRID, N_SHARED, N_CAM, N_PIPE)
    return {"study": "E3 calibration (decision 035)", "seed0": SEED0, "n_grid": n[0], "n_shared": n[1], "n_cam": n[2], "n_pipe": n[3],
            "zero_err_deg_prior": ZERO_ERR_DEG, "offset_rule": g.OFFSET_RULE, "offset_rules": list(g.OFFSET_RULES), "touch_noise_prior_m": list(g.TOUCH_NOISE_PRIOR_M), "pixel_noise_px_prior": PIXEL_NOISE_PX,
            "base_err_prior": {"mm": BASE_ERR_MM, "deg": BASE_ERR_DEG}, "base_height_err_mm": list(BASE_HEIGHT_ERR_MM),
            "grid": {"pitch_m": list(g.GRID_PITCH_M), "placement_radius_m": g.PLACEMENT_RADIUS_M,
                     "heading_dev_deg": [list(r) for r in g.HEADING_DEVIATION_DEG], "tilts_deg": list(g.TILT_BY_ROW_DEG)},
            "board": {"squares": list(ch.SQUARES), "square_m": ch.SQUARE_M, "marker_m": ch.MARKER_M, "touch_points_S": [list(x) for x in ch.TOUCH_POINTS_S],
                      "check_corners": list(ch.CHECK_CORNERS), "placements_W": [list(x) for x in ch.PLACEMENTS_W],
                      "far_check": {"corners": list(ch.FAR_CHECK_CORNERS), "arm": {str(k_): v for k_, v in ch.FAR_CHECK_ARM.items()}},
                      "retouch_m": ch.RETOUCH_M, "bad_cameras": list(BAD_CAMERAS),
                      "cam_yaws_deg": list(CAM_YAWS_DEG), "cam_shift_m": list(CAM_SHIFT_M)},
            "render": {"camera": rr.CAMERA, "tex_px_per_m": rr.TEX_PX_PER_M, "supersample": 2, "rig_cameras_hash": rr.manifest_hash()},
            "servo": {"kp_scale": list(SERVO_KP_SCALE), "speed_cap": list(SERVO_SPEED_CAP), "deadband": list(SERVO_DEADBAND),
                      "accel_rad_s2": sf.BRIDGE_ACCEL_RAD_S2, "match_bar": sf.MATCH_BAR},
            "bars": {"grid_m": g.ERROR_BAR_M, "camera_plane_m": ch.RESIDUAL_BAR_M, "touch_rms_m": shared.TOUCH_RMS_BAR_M,
                     "base_position_m": shared.NOMINAL_TRANSLATION_BAR_M, "base_tilt_deg": shared.BASE_TILT_BAR_DEG,
                     "pan_correction_max_deg": shared.PAN_CORRECTION_MAX_DEG}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--supersedes", help="run_id of the earlier run this one corrects (experiments/README.md)")
    a = ap.parse_args(argv)
    now = dt.datetime.now()
    run = now.strftime("%Y%m%d-%H%M%S") + "-E-calib-study" + ("-quick" if a.quick else "")
    out_dir = raw_root() / "runs" / run
    out_dir.mkdir(parents=True, exist_ok=False)
    conf = config(a.quick)
    rec = robot_sim.run_record_fields()
    power_start = power_state()
    t0 = time.time()
    seeds = [SEED0 + k for k in range(6)]
    timing = {}
    res = {}
    s = time.time(); res["grid"] = grid_section(conf["n_grid"], np.random.default_rng(seeds[0])); timing["grid_s"] = time.time() - s
    s = time.time(); res["grid_zero_offsets"] = grid_zero_offsets(conf["n_grid"], np.random.default_rng(seeds[5])); timing["grid_zero_offsets_s"] = time.time() - s
    s = time.time(); res["shared"] = shared_section(conf["n_shared"], np.random.default_rng(seeds[1])); timing["shared_s"] = time.time() - s
    s = time.time(); res["camera_synthetic"] = camera_synthetic(conf["n_cam"], np.random.default_rng(seeds[2])); timing["camera_synthetic_s"] = time.time() - s
    s = time.time()
    res["camera_rendered"], dets, k, t_w_c, sheets = camera_rendered(out_dir / "renders")
    timing["camera_rendered_s"] = time.time() - s
    s = time.time(); res["pipeline"] = pipeline_section(conf["n_pipe"], np.random.default_rng(seeds[3]), dets, k, t_w_c, sheets); timing["pipeline_s"] = time.time() - s
    s = time.time(); res["servo"] = servo_section(np.random.default_rng(seeds[4]), out_dir / "servo-logs"); timing["servo_s"] = time.time() - s
    wall = time.time() - t0
    after = robot_sim.run_record_fields()
    rec = {**rec, "dirty": bool(rec["dirty"] or after["dirty"] or after["bimanual_fold_commit"] != rec["bimanual_fold_commit"])}
    power = {"start": power_start, "end": power_state()}
    doc = {"run_id": run, "config": conf, "record": rec, "power": power, "timing_s": timing, "results": res}
    (out_dir / "study.json").write_text(json.dumps(doc, indent=1, default=float) + "\n")
    gr, sh_, cr, pp, sv = res["grid"], res["shared"], res["camera_rendered"], res["pipeline"], res["servo"]
    metrics = {
        "grid_as_zeroed_max_mm_p50": {s_: gr[s_]["as_zeroed_max_mm"]["p50"] for s_ in gr},
        "grid_fraction_over_5mm": {s_: gr[s_]["fraction_over_5mm"] for s_ in gr},
        "grid_fitted_max_mm_p95": {s_: gr[s_]["fitted_max_mm"]["p95"] for s_ in gr},
        "grid_zone_tip_error_after_mm_p95": {s_: gr[s_]["zone_tip_error_max_mm"]["after"]["p95"] for s_ in gr},
        "grid_offset_rule": g.OFFSET_RULE,
        "grid_zone_tip_error_mm_p95_by_rule": {s_: {r_: v["p95"] for r_, v in gr[s_]["zone_tip_error_max_mm_by_rule"].items()} for s_ in gr},
        "grid_under_bar": {s_: {"n": gr[s_]["under_bar"]["n"],
                                "zone_error_max_mm_no_offsets": (gr[s_]["under_bar"]["zone_tip_error_max_mm"] or {}).get("no_offsets", {}).get("max"),
                                "zone_error_max_mm_fit_applied": (gr[s_]["under_bar"]["zone_tip_error_max_mm"] or {}).get("fit_applied", {}).get("max")}
                           for s_ in gr},
        "grid_zero_offsets_zone_error_mm_p95": {s_: v["zone_tip_error_max_mm_fit_applied"]["p95"] for s_, v in res["grid_zero_offsets"].items()},
        "grid_condition_number": {s_: gr[s_]["identifiability"]["condition_number_without_pan"] for s_ in gr},
        "grid_condition_number_one_heading": {s_: gr[s_]["identifiability_one_heading"]["condition_number_without_pan"] for s_ in gr},
        "grid_condition_number_fit_z": {s_: gr[s_]["identifiability_fit_z"]["condition_number_without_pan"] for s_ in gr},
        "grid_base_height_3mm_zone_error_mm": {s_: gr[s_]["base_height_error"]["3mm"]["zone_tip_error_max_mm"] for s_ in gr},
        "shared_relative_yaw_std_deg": {k_: v["relative_yaw_deg_std"] for k_, v in sh_.items()},
        "shared_false_alarm_rate": {k_: v["false_alarm_rate_on_nominal"] for k_, v in sh_.items()},
        "camera_zone_corner_error_p95_mm": {k_: v["p95"] for k_, v in res["camera_synthetic"]["zone_corner_error_max_mm"].items()},
        "render_detector_error_px_rms": cr["detector_error_px"]["rms"],
        "render_pose_rotation_deg": cr["pose_recovery"]["rotation_deg"], "render_pose_centre_mm": cr["pose_recovery"]["centre_mm"],
        "render_plane_residual_max_mm": cr["table_plane_residual_mm"]["max"],
        "camera_share_corr_with_zone_error_one_placement": {p_: v["corr_with_zone_corner_error"] for p_, v in
                                                            res["camera_synthetic"]["cross_check_camera_share_rms_mm"]["one_placement"].items()},
        "pipeline_cross_check_r0_rms_mm_p95": pp["cross_check_r0_rms_mm"]["p95"],
        "pipeline_cross_check_far_rms_mm_p95": pp["cross_check_far_rms_mm"]["p95"],
        "pipeline_cross_check_max_mm_p95": pp["cross_check_max_mm"]["p95"],
        "pipeline_pass_rate": pp["pass_rate"],
        "pipeline_retouch_rate": pp["retouch_rate"],
        "pipeline_offset_rule": pp["offset_rule"],
        "pipeline_verdicts": pp["verdicts"],
        "pipeline_after_passing_steps": {"trials": pp["after_passing_steps"]["trials"], "verdicts": pp["after_passing_steps"]["verdicts"]},
        "pipeline_grids": {k_: pp["grids"][k_] for k_ in ("n", "under_bar", "applied", "failed")},
        "pipeline_bad_camera_verdicts": {name: pp["cameras"][name]["verdicts"] for name in BAD_CAMERAS},
        "pipeline_by_offset_rule": {r_: {"pass_rate": v["pass_rate"], "verdicts": v["verdicts"],
                                         "cross_check_far_rms_mm_p95": v["cross_check_far_rms_mm"]["p95"],
                                         "shared_check_pass_rate": v["shared_check_pass_rate"],
                                         "separation_error_vs_truth_mm": {"rms": v["separation"]["measured_minus_true_mm"]["rms"],
                                                                          "max": v["separation"]["measured_minus_true_mm"]["max"]},
                                         "reseat": {k_: v["separation"][k_] for k_ in ("truly_over_bar", "flagged", "false_reseat", "missed")},
                                         "grids_under_bar": v["grids"]["under_bar"], "grids_applied": v["grids"]["applied"]}
                                    for r_, v in pp["by_offset_rule"].items()},
        "pipeline_bad_camera_pass_rate": {name: {"r0_alone": pp["cameras"][name]["r0_alone_pass_rate"], "with_far": pp["cameras"][name]["pass_rate"]}
                                          for name in BAD_CAMERAS},
        "pipeline_cross_check_nominal_base_r0_rms_mm_p95": pp["cross_check_nominal_base_r0_rms_mm"]["p95"],
        "pipeline_camera_position_err_in_W_mm_p95": pp["camera_position_err_in_W_mm"]["p95"],
        "pipeline_shared_check_pass_rate": pp["shared_check_pass_rate"],
        "pipeline_separation_error_vs_truth_mm": {"rms": pp["separation"]["measured_minus_true_mm"]["rms"],
                                                  "max": pp["separation"]["measured_minus_true_mm"]["max"]},
        "pipeline_reseat": {k_: pp["separation"][k_] for k_ in ("truly_over_bar", "flagged", "false_reseat", "missed")},
        "pipeline_base_tilt_deg_p95": pp["base_in_W"]["tilt_deg"]["p95"],
        "pipeline_base_z_abs_mm_p95": pp["base_in_W"]["z_abs_mm"]["p95"],
        "servo_all_pass": {s_: {v: sv[s_][v]["all_pass"] for v in ("model_servo", "servo_with_accel_ramp")} for s_ in sv},
        "servo_max_match_fit": {s_: {v: sv[s_][v]["max_match_fit"] for v in ("model_servo", "servo_with_accel_ramp")} for s_ in sv},
        "servo_max_match_prior": {s_: sv[s_]["model_servo"]["max_match_prior"] for s_ in sv},
    }
    print(json.dumps({"run_id": run, "wall_s": round(wall, 1), "metrics": metrics}, indent=1, default=float))
    if a.quick:
        return 0
    line = {"run_id": run, "date": now.isoformat(timespec="seconds"), "kind": "study", "phase": "E", "gate": None, **rec,
            "config_hash": config_hash(conf), "config": conf, "seeds": seeds, "wall_time_s": round(wall, 1),
            "metrics": metrics, "logs": [raw_rel(run, "study.json"), raw_rel(run, "renders"), raw_rel(run, "servo-logs")],
            "media": [], "notes": "E3 calibration study (decision 035): grid offsets, shared touches, ChArUco extrinsics on "
                                  "renders, whole-chain cross-check, servo-response fit; synthetic and rendered data only.",
            "power": power}
    if a.supersedes:
        line["supersedes"] = a.supersedes
    append_registry(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
