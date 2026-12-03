"""Camera study (spec 5.5; Gate A camera coverage; decision 008).

Pipeline (one registry run):
1. Arm envelopes (platform.arm_envelope): guaranteed bounds on the height and
   the radius from the pan axis that any part of an arm can reach.
2. Regions on the 5 mm table grid (coverage.py): ZONE (Gate A's placement
   zone: every point a Tier-1 shirt can cover, sizes x0.9-1.1) and REGION
   (ZONE + 20 mm, which holds every pick and place point of the three folds).
3. Camera sweep: every resolution (zed.MODES), optical-centre height
   SWEEP_H, and a nadir or pitched view (PITCHES_DEG). Per candidate:
   - clearance: the camera keep-out box's bottom at least PLATFORM_MARGIN_M
     above the arms' height bound, so no arm motion can reach it;
   - coverage: every REGION cell depth-covered (coverage.py) by the camera
     at its nominal pose AND at the 64 corners of the mounting tolerance
     (+-TOL_POS_M, +-TOL_ROT_DEG; pose.tolerance_poses), geometry only
     (arm occlusion is handled by the park poses, step 5);
   - accuracy: the largest height error over REGION, sigma_height =
     z^2 sigma_d / (f B) times the ray's vertical part (zed.py), at the
     PESSIMISTIC disparity prior (0.2 px), at most E1's 2 mm.
   The pick: among feasible candidates, the smallest worst-case height error
   at the NOMINAL prior (0.1 px); ties go to the lower camera.
4. Platform: a table footprint on the +y (collar) side, FOOTPRINT_HALF_X_M
   wide either side of x = 0 and FOOTPRINT_DEPTH_M deep, starting where it
   clears both arms' radius bound by PLATFORM_MARGIN_M; a post in it and a
   boom above the arms' height bound out to the camera (platform.keepout_boxes).
5. Park poses (park.py) for both arms, out of view of REGION grown by 10 mm
   from both optical centres at the nominal pose and the 8 position corners
   of the tolerance; table, gravity (rated torque), self-collision and a
   native hold test.
6. Verification with the parks: ray-cast coverage on the CAD meshes plus the
   platform at the nominal pose (ZONE: Gate A's camera-coverage check;
   REGION), on the box colliders at all 65 tolerance poses (REGION), and the
   placement study's park poses for comparison.
7. Fold motions (motions.py): every verified from_above pick-and-place pair
   of the three folds and the two-arm hem fold, from the new park through
   approach waypoints and back, against the platform keep-out, the table and
   the other arm; self-collision on the park segments of a subset of samples.
8. Depth accuracy per resolution: the error prior at the chosen pose, and
   OpenCV SGBM on rendered pairs (sgbm_sim.py; noise-free renders) for every
   resolution at the chosen pose, over a sweep of camera heights spanning one
   pixel of table disparity (SGBM's sub-pixel error depends on the fractional
   disparity), and with the camera turned by the mounting tolerance.
9. A gripper-mounted camera, briefly: how high an arm can hold a camera
   that looks down over the region (forward kinematics of Halton joint
   vectors, collision checked) and the coverage it would get there.
10. runs/<run_id>/ (result.json, coverage.npz), models/rig/camera.json,
    models/rig/park_poses.json and one experiments/registry.jsonl line.

Usage:
    MUJOCO_GL=cgl python -m training.studies.camera.study [--workers N] [--no-record]
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "cgl")

import numpy as np  # noqa: E402

from tools import robot_sim  # noqa: E402
from tools.arm_model import REPO_ROOT  # noqa: E402
from tools.robot_sim import _main_checkout_root  # noqa: E402
from training.studies.camera import coverage as cv  # noqa: E402
from training.studies.camera import motions as mo  # noqa: E402
from training.studies.camera import park as pk  # noqa: E402
from training.studies.camera import platform as pf  # noqa: E402
from training.studies.camera import pose as ps  # noqa: E402
from training.studies.camera import zed  # noqa: E402

PLACEMENT_PATH = REPO_ROOT / "models" / "rig" / "placement.json"
CAMERA_PATH = REPO_ROOT / "models" / "rig" / "camera.json"
PARK_PATH = REPO_ROOT / "models" / "rig" / "park_poses.json"
RAW_ROOT = (_main_checkout_root(REPO_ROOT) or REPO_ROOT).parent / "bimanual-fold-raw"

PLATFORM_MARGIN_M = 0.03  # keep-out to the arms' guaranteed envelope (a choice made in Connor's place)
TOL_POS_M = 0.01  # mounting tolerance of the camera: +-10 mm on x, y, z (a design tolerance, made in Connor's place)
TOL_ROT_DEG = 1.0  # and +-1 deg about x, y, z
E1_PLANE_RMS_M = 0.002  # spec 9 E1: empty-table plane residual <= 2 mm RMS
E1_STEP_TOL_M = 0.002  # spec 9 E1: a 10 mm step measured within +-2 mm
SWEEP_H = tuple(round(0.70 + 0.01 * k, 2) for k in range(51))  # 0.70 ... 1.20 m
PITCHES_DEG = (0.0, 10.0, 20.0, 30.0)
FOOTPRINT_HALF_X_M = 0.15
FOOTPRINT_DEPTH_M = 0.30
POST_INSET_M = 0.05  # the post stands this far inside the footprint's arm-side edge
SGBM_SWEEP_STEPS = 8
GRIPPER_MOUNT_SAMPLES = 20000
GRIPPER_MOUNT_TILTS_DEG = (10.0, 30.0, 45.0, 60.0)
MAX_WORKERS = 8  # the fold-motion pool plus this process stays under the 10-process limit (memory rule, 2 Dec 2026)
# Every arm model here is the stock URDF's, gripper jaws included; spec 2 and 7 replace the jaws in Phase C.
STOCK_JAWS = ("computed with the stock AM-ARM200 gripper jaws (the URDF's Fixed_Jaw and Moving_Jaw box colliders); Phase C's "
              "new jaws re-run the arm envelope, the footprint and the park search (decision 008)")
# The +-10 mm / +-1 deg box is a design choice of decision 008, not a measured or cited error.
MOUNTING_TOLERANCE_STATUS = ("DESIGN TOLERANCE, not a prior: chosen by decision 008 (made in the owner's place, neither cited "
                             "nor measured) for a printed clamp that is re-mounted (spec 7). Spec 8's camera-pose-error "
                             "randomization takes cited priors until the hardware phase, then twice the calibration "
                             "residual; this box is neither.")


def placement() -> dict:
    return json.loads(PLACEMENT_PATH.read_text())


def placement_run_dir(run_id: str) -> Path:
    for d in (REPO_ROOT / "runs" / run_id, RAW_ROOT / "runs" / run_id):
        if (d / "verify_raw.json").exists():
            return d
    raise SystemExit(f"runs/{run_id}/verify_raw.json not found in the checkout or in {RAW_ROOT}/runs")


def region_bbox(pts: np.ndarray) -> tuple[float, float, float, float]:
    return float(pts[:, 0].min()), float(pts[:, 0].max()), float(pts[:, 1].min()), float(pts[:, 1].max())


def candidate_pose(bbox: tuple[float, float, float, float], h: float, pitch_deg: float) -> ps.StereoPose:
    """Optical axis through the region's bounding-box centre; a pitched camera stands on the +y side."""
    cx, cy = (bbox[0] + bbox[1]) / 2, (bbox[2] + bbox[3]) / 2
    return ps.nadir(cx, cy + h * math.tan(math.radians(pitch_deg)), h, pitch_deg=pitch_deg)


def camera_box_bottom(pose: ps.StereoPose) -> float:
    boxes = pf.keepout_boxes(pose.centre, pose.R, (float(pose.centre[0]), float(pose.centre[1]) + 0.5), 0.0,
                             np.array([[0.0, 0.0], [0.01, 0.0], [0.01, 0.01], [0.0, 0.01]]))
    return boxes[0].zmin


def sweep(region_pts: np.ndarray, bbox, env: pf.Envelope) -> list[dict]:
    rows = []
    z_need = env.height_bound_m + PLATFORM_MARGIN_M
    for name, mode in zed.MODES.items():
        for pitch in PITCHES_DEG:
            for h in SWEEP_H:
                pose = candidate_pose(bbox, h, pitch)
                m = cv.matcher_setup(pose, mode, region_pts, mode.focal_px, z_pad=TOL_POS_M * 2)
                c = cv.coverage(pose, mode, region_pts, None, matcher=m)
                s = cv.summarize(c)
                row = {
                    "mode": name, "pitch_deg": pitch, "h_m": h, "centre_m": [round(float(v), 4) for v in pose.centre],
                    "camera_box_bottom_m": round(camera_box_bottom(pose), 4),
                    "clears_envelope": camera_box_bottom(pose) >= z_need,
                    "depth_fraction_nominal": s["depth_fraction"],
                    "sigma_height_max_mm": {k: s[f"sigma_height_{k}_max_mm"] for k in zed.SIGMA_D_PRIORS},
                    "sigma_height_rms_mm": {k: s[f"sigma_height_{k}_rms_mm"] for k in zed.SIGMA_D_PRIORS},
                    "max_mm_per_px": s["max_mm_per_px"],
                    "min_roi_margin_px": s["min_roi_margin_px"],
                    "matcher": {"min_disparity": m.min_disparity, "num_disparities": m.num_disparities},
                }
                row["accuracy_ok"] = row["sigma_height_max_mm"]["pessimistic"] <= E1_PLANE_RMS_M * 1000
                row["tolerance_depth_fraction_min"] = None
                if row["clears_envelope"] and row["accuracy_ok"] and s["depth_fraction"] == 1.0:
                    worst = 1.0
                    for tp in ps.tolerance_poses(pose, TOL_POS_M, TOL_ROT_DEG)[1:]:
                        worst = min(worst, float(cv.coverage(tp, mode, region_pts, None, matcher=m)["depth_ok"].mean()))
                        if worst < 1.0:
                            break
                    row["tolerance_depth_fraction_min"] = round(worst, 6)
                row["feasible"] = bool(row["clears_envelope"] and row["accuracy_ok"] and row["tolerance_depth_fraction_min"] == 1.0)
                rows.append(row)
    return rows


def choose(rows: list[dict]) -> dict:
    ok = [r for r in rows if r["feasible"]]
    if not ok:
        raise SystemExit("no camera pose meets coverage, clearance and the E1 accuracy prior: stop and ask (decision 008)")
    return min(ok, key=lambda r: (r["sigma_height_max_mm"]["nominal"], r["h_m"], r["pitch_deg"]))


def first_feasible(rows: list[dict]) -> dict:
    """Per (mode, pitch): the lowest height that covers REGION under the tolerance and clears the envelope, ignoring
    the accuracy prior (so every resolution has a row), with its accuracy."""
    out = {}
    for r in rows:
        k = f"{r['mode']}|{r['pitch_deg']:g}"
        cov_ok = r["clears_envelope"] and r["depth_fraction_nominal"] == 1.0
        if k in out or not cov_ok:
            continue
        out[k] = r
    return out


def tolerance_check(rows: list[dict], region_pts: np.ndarray, bbox) -> dict:
    """For the rows first_feasible() returns without a tolerance check, run it (no accuracy filter)."""
    res = {}
    for k, r in first_feasible(rows).items():
        mode = zed.MODES[r["mode"]]
        h = r["h_m"]
        while h <= SWEEP_H[-1] + 1e-9:
            pose = candidate_pose(bbox, h, r["pitch_deg"])
            m = cv.matcher_setup(pose, mode, region_pts, mode.focal_px, z_pad=TOL_POS_M * 2)
            if all(cv.coverage(tp, mode, region_pts, None, matcher=m)["depth_ok"].all()
                   for tp in ps.tolerance_poses(pose, TOL_POS_M, TOL_ROT_DEG)):
                row = next(x for x in rows if x["mode"] == r["mode"] and x["pitch_deg"] == r["pitch_deg"] and x["h_m"] == round(h, 2))
                res[k] = {"h_m": round(h, 2), "sigma_height_max_mm": row["sigma_height_max_mm"],
                          "max_mm_per_px": row["max_mm_per_px"], "centre_m": row["centre_m"]}
                break
            h = round(h + 0.01, 2)
        else:
            res[k] = None
    return res


def gripper_mount(pl: dict, region_pts: np.ndarray, bbox, parks: dict[str, np.ndarray]) -> dict:
    """A camera carried by a gripper, briefly (step 9): how high an arm can hold a camera that looks down.

    Forward kinematics of GRIPPER_MOUNT_SAMPLES Halton joint vectors inside the planning limits (one arm at its base
    pose, the other parked; kept only with table clearance and arm-arm clearance per decision 006, CAD self-collision
    checked on the winners), the camera taken to sit at the TCP looking along the gripper's approach axis, which must
    meet the table inside the region's bounding box. Per tilt limit (the axis within T of straight down): the highest
    TCP, and the HD2K depth coverage of the region from there (no occluders, so an upper bound: the arm holding the
    camera is not counted).
    """
    from training.kinematics.collision import CollisionChecker
    from training.kinematics.ik import ArmIK, halton_starts
    from training.kinematics.rig import ArmPlacement, compose_rig
    from training.studies.placement import reach_map as rm

    arms = [ArmPlacement(s, (a["base_xy"][0], a["base_xy"][1], 0.0), math.radians(a["base_yaw_deg"])) for s, a in pl["arms"].items()]
    rig = compose_rig(arms, "box")
    cc = CollisionChecker(rig)
    sc = rm.SelfCollision("left")
    mode = zed.MODES["HD2K"]
    out: dict = {}
    for side in pl["arms"]:
        p, o = f"{side}_", ("right_" if side == "left" else "left_")
        ik = ArmIK(rig.model, p)
        rows = []
        for q in halton_starts(ik.lo, ik.hi, GRIPPER_MOUNT_SAMPLES):
            tcp, R = ik.fk(q)
            tilt = math.degrees(math.acos(float(np.clip(-R[2, 2], -1.0, 1.0))))
            if tilt > max(GRIPPER_MOUNT_TILTS_DEG) or tcp[2] <= 0:
                continue
            hit = tcp + R[:, 2] * (-tcp[2] / R[2, 2])  # where the optical axis meets the table
            if bbox[0] <= hit[0] <= bbox[1] and bbox[2] <= hit[1] <= bbox[3]:
                rows.append((float(tcp[2]), tilt, tcp.copy(), R[:, 2].copy(), q.copy()))
        rows.sort(key=lambda t: -t[0])
        entry = {}
        for T in GRIPPER_MOUNT_TILTS_DEG:
            hit = None
            for z, tilt, tcp, axis, q in rows:
                if tilt > T:
                    continue
                cc.set_config({p: q, o: parks[o[:-1]]})
                if cc.arm_table_now().ok and cc.arm_arm_now().ok and sc.free(q):
                    hit = (z, tilt, tcp, axis)
                    break
            if hit is None:
                entry[f"tilt_le_{T:g}deg"] = {"max_tcp_height_m": None}
                continue
            z, tilt, tcp, axis = hit
            xc = np.cross([0.0, 0.0, 1.0], axis)
            xc = xc / np.linalg.norm(xc) if np.linalg.norm(xc) > 1e-6 else np.array([1.0, 0.0, 0.0])
            R = np.column_stack([xc, np.cross(axis, xc), axis])
            try:
                cov = cv.coverage(ps.StereoPose(tcp, R), mode, region_pts, None)
                depth_f, mask_f = float(cov["depth_ok"].mean()), float(cov["mask_ok"].mean())
            except ValueError:  # the left image shows no region point
                depth_f = mask_f = 0.0
            entry[f"tilt_le_{T:g}deg"] = {"max_tcp_height_m": round(z, 4), "tilt_deg": round(tilt, 1),
                                          "tcp_m": [round(float(v), 4) for v in tcp],
                                          "hd2k_depth_fraction_upper_bound": round(depth_f, 4),
                                          "hd2k_mask_fraction_upper_bound": round(mask_f, 4)}
        out[side] = entry
    out["note"] = " ".join(gripper_mount.__doc__.split("\n\n", 1)[1].split())
    return out


def sgbm_checks(pose: ps.StereoPose, chosen_mode: str, bbox) -> dict:
    """OpenCV SGBM on rendered pairs (sgbm_sim.py) for every resolution at the chosen camera's working distance.

    Per mode: the chosen pose itself; a sweep of SGBM_SWEEP_STEPS camera heights within one pixel of table disparity
    (a nadir camera sees the whole table at one disparity, and SGBM's sub-pixel error depends on its fractional part,
    so a single height can be lucky or unlucky); and the chosen pose turned by the mounting tolerance (TOL_ROT_DEG about
    world x), which spreads the table over several disparities, as a real mount will. The worst row per mode is the one
    compared with E1's bars.
    """
    from training.studies.camera import sgbm_sim as ss

    keys = ("plane_residual_rms_mm", "step_error_mm", "disparity_error_mean_px", "disparity_error_rms_px", "zone_valid_fraction")
    out: dict = {"per_mode": {}, "disparity_sweep": {}, "tilted": {}, "worst": {}}
    h0 = float(pose.centre[2])
    tilted = pose.perturbed(np.zeros(3), np.array([TOL_ROT_DEG, 0.0, 0.0]))
    for name, mode in zed.MODES.items():
        r = ss.evaluate(pose, mode, mode.focal_px, bbox)
        out["per_mode"][name] = {k: v for k, v in r.items() if not k.startswith("_")}
        d0 = mode.focal_px * pose.baseline / h0
        rows = []
        for k in range(SGBM_SWEEP_STEPS):
            d = math.floor(d0) + k / SGBM_SWEEP_STEPS  # table disparity with fractional part k / steps
            h = mode.focal_px * pose.baseline / d
            p = ps.StereoPose(np.array([pose.centre[0], pose.centre[1], h]), pose.R, pose.baseline)
            rr = ss.evaluate(p, mode, mode.focal_px, bbox)
            rows.append({"h_m": round(h, 5), "table_disparity_px": round(d, 4), **{k2: rr[k2] for k2 in keys}})
        out["disparity_sweep"][name] = rows
        rt = ss.evaluate(tilted, mode, mode.focal_px, bbox)
        out["tilted"][name] = {"rot_deg_about_x": TOL_ROT_DEG, **{k2: rt[k2] for k2 in keys}}
        allr = [out["per_mode"][name], *rows, out["tilted"][name]]
        worst_plane = max(x["plane_residual_rms_mm"] for x in allr)
        worst_step = max(abs(x["step_error_mm"]) for x in allr)
        out["worst"][name] = {
            "plane_residual_rms_mm": worst_plane,
            "abs_step_error_mm": worst_step,
            "disparity_bias_range_px": [min(x["disparity_error_mean_px"] for x in allr), max(x["disparity_error_mean_px"] for x in allr)],
            "meets_e1_on_renders": bool(worst_plane <= E1_PLANE_RMS_M * 1000 and worst_step <= E1_STEP_TOL_M * 1000),
            "rows": len(allr),
        }
    out["chosen_mode"] = chosen_mode
    return out


def run(workers: int) -> tuple[dict, dict, dict, dict]:
    t0 = time.time()
    pl = placement()
    times = {}
    env = pf.arm_envelope()
    times["envelope_s"] = round(time.time() - t0, 1)
    zone = cv.region_raster(pl, 0.0)
    region = cv.region_raster(pl, cv.REGION_MARGIN_M)
    zone_pts, region_pts = cv.raster_points(zone), cv.raster_points(region)
    fold = cv.fold_points(pl)
    fold_in_region = cv.raster_contains(region, fold)
    fold_in_zone = cv.raster_contains(zone, fold)
    bbox = region_bbox(region_pts)

    t = time.time()
    rows = sweep(region_pts, bbox, env)
    pick = choose(rows)
    lowest = tolerance_check(rows, region_pts, bbox)
    times["sweep_s"] = round(time.time() - t, 1)
    mode = zed.MODES[pick["mode"]]
    pose = candidate_pose(bbox, pick["h_m"], pick["pitch_deg"])
    matcher = cv.matcher_setup(pose, mode, region_pts, mode.focal_px, z_pad=TOL_POS_M * 2)

    # Platform: footprint on +y clear of both radius bounds; post near its arm-side edge; boom to the camera.
    bases = [tuple(a["base_xy"]) for a in pl["arms"].values()]
    clear_r = env.radius_bound_m + PLATFORM_MARGIN_M
    y0 = pf.min_footprint_y(bases, FOOTPRINT_HALF_X_M, clear_r)
    y0 = math.ceil(y0 * 100) / 100  # whole cm for the template
    footprint = pf.footprint_rect(FOOTPRINT_HALF_X_M, y0, FOOTPRINT_DEPTH_M)
    post_xy = (0.0, y0 + POST_INSET_M)
    boxes = pf.keepout_boxes(pose.centre, pose.R, post_xy, env.height_bound_m + PLATFORM_MARGIN_M, footprint)
    fp_clear = {s: round(float(min(np.hypot(*(np.array(c) - np.array(a["base_xy"]))) for c in
                                   _rect_points(footprint))), 4) for s, a in pl["arms"].items()}

    # Park poses.
    t = time.time()
    shadow_region = cv.region_raster(pl, cv.REGION_MARGIN_M + pk.SHADOW_MARGIN_M)
    tester = pk.ShadowTester(cv.raster_points(shadow_region)[:, :2], ps.position_corners(pose, TOL_POS_M))
    parks = {}
    for side, a in pl["arms"].items():
        parks[side] = pk.search_park(side, tuple(a["base_xy"]), a["base_yaw_deg"], tester)
    times["park_s"] = round(time.time() - t, 1)
    park_q = {s: r.q for s, r in parks.items()}
    old_park = {s: np.array(a["park_q_rad"]) for s, a in pl["arms"].items()}
    holds_self = {s: pk.hold_test(s, park_q[s], self_contacts=True) for s in parks}
    holds_self_home = pk.hold_test("left", np.zeros(6), self_contacts=True)
    holds_old = {s: pk.hold_test(s, old_park[s]) for s in parks}

    # Arm-arm with both parked, and each park vs the platform.
    from training.kinematics.collision import CollisionChecker
    from training.kinematics.rig import ArmPlacement, compose_rig

    rig = compose_rig([ArmPlacement(s, (a["base_xy"][0], a["base_xy"][1], 0.0), math.radians(a["base_yaw_deg"]))
                       for s, a in pl["arms"].items()], "box")
    cc = CollisionChecker(rig)
    both = cc.arm_arm({f"{s}_": q for s, q in park_q.items()})

    # Verification: coverage with the parks.
    t = time.time()
    occluding = [b for b in boxes if b.name != "camera_and_clamp"]  # the camera's own box holds the optical centres
    occ_mesh = cv.Occluder(pl, "mesh", occluding)
    occ_box = cv.Occluder(pl, "box", occluding)
    occ_mesh.set_arms(park_q)
    occ_box.set_arms(park_q)
    cov_zone = cv.coverage(pose, mode, zone_pts, occ_mesh, matcher=matcher)
    cov_region = cv.coverage(pose, mode, region_pts, occ_mesh, matcher=matcher)
    tol_worst = {"depth_fraction_min": 1.0, "mask_fraction_min": 1.0, "occluded_cells_max": 0, "poses": 0}
    for tp in ps.tolerance_poses(pose, TOL_POS_M, TOL_ROT_DEG):
        c = cv.coverage(tp, mode, region_pts, occ_box, matcher=matcher)
        tol_worst["depth_fraction_min"] = min(tol_worst["depth_fraction_min"], round(float(c["depth_ok"].mean()), 6))
        tol_worst["mask_fraction_min"] = min(tol_worst["mask_fraction_min"], round(float(c["mask_ok"].mean()), 6))
        tol_worst["occluded_cells_max"] = max(tol_worst["occluded_cells_max"], int((c["occluded_left"] | c["occluded_right"]).sum()))
        tol_worst["poses"] += 1
    occ_mesh.set_arms(old_park)
    cov_region_old = cv.coverage(pose, mode, region_pts, occ_mesh, matcher=matcher)
    cov_zone_old = cv.coverage(pose, mode, zone_pts, occ_mesh, matcher=matcher)
    occ_mesh.set_arms(park_q)
    times["verify_s"] = round(time.time() - t, 1)

    # Fold motions against the platform, table and the other arm.
    t = time.time()
    motions = mo.run(placement_run_dir(pl["run_id"]), pl, park_q, boxes, workers)
    times["motions_s"] = round(time.time() - t, 1)

    # The depth-error prior per resolution at the chosen pose (same working distance for every mode).
    accuracy_prior = {}
    for name, md in zed.MODES.items():
        sm = cv.summarize(cv.coverage(pose, md, region_pts, None))
        accuracy_prior[name] = {
            "region_depth_fraction": sm["depth_fraction"],
            "sigma_height_max_mm": {k: sm[f"sigma_height_{k}_max_mm"] for k in zed.SIGMA_D_PRIORS},
            "max_mm_per_px": sm["max_mm_per_px"],
            "min_px_per_6mm_cell": sm["min_px_per_6mm_cell"],
            "meets_e1_prior_pessimistic": sm["sigma_height_pessimistic_max_mm"] <= E1_PLANE_RMS_M * 1000,
            "meets_e1_prior_nominal": sm["sigma_height_nominal_max_mm"] <= E1_PLANE_RMS_M * 1000,
        }

    # SGBM on rendered pairs, and the gripper-mounted camera.
    t = time.time()
    sgbm = sgbm_checks(pose, pick["mode"], (bbox[0], bbox[1], bbox[2], bbox[3]))
    times["sgbm_s"] = round(time.time() - t, 1)
    t = time.time()
    grip = gripper_mount(pl, region_pts, bbox, park_q)
    times["gripper_mount_s"] = round(time.time() - t, 1)

    gate = {
        "wording": "the camera covering the placement zone with both arms parked (spec 5, Gate A)",
        "reading": ("placement zone = every table point a Tier-1 shirt can cover (sizes x0.9-1.1, +-2 cm, +-7.5 deg; decision "
                    "020), on 5 mm cells; covered = inside the left image and SGBM's valid disparity region and the right "
                    "image, and in clear view of both optical centres past the parked arms (CAD meshes) and the platform; "
                    "camera at its nominal pose"),
        "cells": int(len(zone_pts)),
        "depth_fraction": round(float(cov_zone["depth_ok"].mean()), 6),
        "mask_fraction": round(float(cov_zone["mask_ok"].mean()), 6),
        "verdict": "PASS" if bool(cov_zone["depth_ok"].all()) else "FAIL",
    }
    camera = {
        "mode": pick["mode"],
        "pose": pose.to_dict(),
        "h_m": pick["h_m"],
        "pitch_deg": pick["pitch_deg"],
        "matcher": {"min_disparity": matcher.min_disparity, "num_disparities": matcher.num_disparities,
                    "block": matcher.block, "valid_roi_xywh": list(matcher.roi)},
        "boxes": [b.to_dict() for b in boxes],
        "footprint": [[round(float(x), 4), round(float(y), 4)] for x, y in footprint],
        "post_xy": [round(v, 4) for v in post_xy],
        "footprint_clearance_to_pan_axes_m": fp_clear,
        "overhang_m": round(float(post_xy[1] - pose.centre[1]), 4),
        "boom_top_z_m": round(boxes[1].centre[2] + boxes[1].half[2], 4),
    }
    out = {
        "envelope": env.to_dict(),
        "platform_margin_m": PLATFORM_MARGIN_M,
        "tolerance": {"pos_m": TOL_POS_M, "rot_deg": TOL_ROT_DEG, "poses": 65},
        "regions": {
            "zone_cells": int(zone.sum()), "region_cells": int(region.sum()), "cell_m": cv.GRID.h,
            "region_margin_m": cv.REGION_MARGIN_M,
            "region_bbox_m": [round(v, 4) for v in bbox],
            "fold_points": int(len(fold)), "fold_points_in_region": int(fold_in_region.sum()),
            "fold_points_in_zone": int(fold_in_zone.sum()),
        },
        "sweep": rows,
        "chosen": pick,
        "lowest_covering_height": lowest,
        "camera": camera,
        "parks": {s: r.to_dict() for s, r in parks.items()},
        "park_arm_arm_min_m": round(float(both.min_distance), 4),
        "park_hold_with_box_self_contacts": {**{s: _hold_brief(h) for s, h in holds_self.items()}, "q0_left": _hold_brief(holds_self_home)},
        "old_park_hold": {s: _hold_brief(h) for s, h in holds_old.items()},
        "coverage": {
            "zone_nominal_mesh": cv.summarize(cov_zone),
            "region_nominal_mesh": cv.summarize(cov_region),
            "region_tolerance_box": tol_worst,
            "region_nominal_mesh_old_park": cv.summarize(cov_region_old),
            "zone_nominal_mesh_old_park": cv.summarize(cov_zone_old),
        },
        "gate_a_camera_coverage": gate,
        "motions": mo.summarize(motions),
        "accuracy_prior": accuracy_prior,
        "sgbm_sim": sgbm,
        "gripper_mount": grip,
        "times_s": times,
    }
    arrays = {
        "zone_pts": zone_pts, "region_pts": region_pts,
        "region_depth_ok": cov_region["depth_ok"], "region_mask_ok": cov_region["mask_ok"],
        "region_occluded_left": cov_region["occluded_left"], "region_occluded_right": cov_region["occluded_right"],
        "region_occluded_left_old": cov_region_old["occluded_left"], "region_occluded_right_old": cov_region_old["occluded_right"],
        "region_sigma_nominal": cov_region["sigma_height_nominal"], "region_px_per_mm": cov_region["px_per_mm"],
        "zone_depth_ok": cov_zone["depth_ok"], "fold_points": fold,
    }
    return out, arrays, {s: r for s, r in parks.items()}, {"pose": pose, "mode": mode, "boxes": boxes}


def _plain(o):
    """JSON for numpy scalars and arrays (json.dumps default)."""
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


def _hold_brief(h: dict) -> dict:
    return {k: h[k] for k in ("contacts", "holds", "saturated", "max_final_offset_rad", "max_speed_last_s_rad_s",
                              "max_force_to_stall", "box_self_contacts_at_end_m")}


def _rect_points(rect: np.ndarray, n: int = 50) -> list[np.ndarray]:
    pts = []
    for i in range(len(rect)):
        a, b = rect[i], rect[(i + 1) % len(rect)]
        for t in np.linspace(0, 1, n):
            pts.append(a + t * (b - a))
    return pts


def camera_json(out: dict, run_id: str | None) -> dict:
    c = out["camera"]
    mode = zed.MODES[c["mode"]]
    K = zed.intrinsics(mode)
    return {
        "schema_version": 1,
        "status": "Accepted (decision 008): fixed platform, nominal pose below; intrinsics are PRIORS (typical rectified "
                  "values), replaced by the unit's factory calibration in the hardware phase (spec 9, E1 and E3).",
        "run_id": run_id,
        "generated_by": "python -m training.studies.camera.study",
        "decision": "docs/decisions/008-camera-placement-and-park-poses.md",
        "report": "docs/studies/camera.md",
        "frame": "placement.json's zone frame: origin at the nominal shirt centre on the table, +x from the left base to the "
                 "right base, +y toward the collar, z up (m)",
        "camera_model": "ZED Mini (stereo, rectified pinhole pair)",
        "pose": {
            **c["pose"],
            "convention": "R_world_from_camera columns are the camera axes in the zone frame, OpenCV convention (x right in "
                          "the image, y down, z along the optical axis). The left camera is the reference; the right "
                          "optical centre is baseline_m along camera +x from it. Optical centres' heights are above the table.",
            "view": f"{'straight down' if c['pitch_deg'] == 0 else f'pitched {c['pitch_deg']:g} deg toward -y'}; image x along "
                    "table +x, image y along table -y (the image reads like the top view, collar up)",
            "mounting_tolerance": {"pos_m": out["tolerance"]["pos_m"], "rot_deg": out["tolerance"]["rot_deg"],
                                   "meaning": "coverage of the region holds at every corner of this box (checked)",
                                   "status": MOUNTING_TOLERANCE_STATUS},
        },
        "capture": {
            "resolution": c["mode"], "width": mode.width, "height": mode.height, "fps": max(mode.fps),
            "fps_options": list(mode.fps), "readout": mode.readout,
        },
        "intrinsics_prior": {
            "status": "PRIOR: typical rectified focal length for the ZED Mini rev2 (3.06 mm) lens; principal point at the "
                      "image centre (assumed). Factory calibration replaces it.",
            "fx": K[0, 0], "fy": K[1, 1], "cx": K[0, 2], "cy": K[1, 2],
            "fov_deg_typical": list(mode.fov_deg),
            "focal_px_rev1_derived": mode.focal_px_rev1,
            "per_mode": {n: {"width": m.width, "height": m.height, "focal_px": m.focal_px, "fov_deg": list(m.fov_deg),
                             "fps": list(m.fps), "pixel_um": m.pixel_um, "focal_px_rev1_derived": m.focal_px_rev1}
                         for n, m in zed.MODES.items()},
        },
        "stereo": {"baseline_m": zed.BASELINE_M, "min_depth_m": zed.MIN_DEPTH_M, "max_depth_m": zed.MAX_DEPTH_M,
                   "sgbm": c["matcher"], "sigma_d_priors_px": zed.SIGMA_D_PRIORS,
                   "depth_error_model": "sigma_z = z^2 sigma_d / (f B) (Intel RealSense tuning guide); sigma_d priors "
                                        "UNVERIFIED for OpenCV SGBM"},
        "body": {"size_m": list(zed.BODY_M), "mass_kg": zed.MASS_KG, "focus_distance_m": zed.FOCUS_DISTANCE_M,
                 "lens_focal_mm": zed.LENS_FOCAL_MM, "mounting": zed.MOUNTING},
        "platform_keepout": {
            "status": "Reserved volume for the camera platform (decision 008; Phase C designs the stand inside it, spec 7). "
                      f"The arm envelope it keeps clear of, and so the footprint's clearance, was {STOCK_JAWS}.",
            "boxes": c["boxes"],
            "table_footprint": c["footprint"],
            "post_xy_m": c["post_xy"],
            "overhang_m": c["overhang_m"],
            "boom_top_z_m": c["boom_top_z_m"],
            "footprint_clearance_to_pan_axes_m": c["footprint_clearance_to_pan_axes_m"],
            "arm_envelope": out["envelope"],
            "margin_m": out["platform_margin_m"],
        },
        "gate_a_camera_coverage": out["gate_a_camera_coverage"],
        "park_poses": "models/rig/park_poses.json",
        "citations": zed.SOURCES,
        "fetched": zed.FETCHED,
    }


def park_status(out: dict) -> str:
    """park_poses.json's status: what it supersedes, the stock jaws, and whether the parks hold with box self-contacts."""
    s = ("Accepted (decision 008). Supersedes the park_q_rad entries of models/rig/placement.json, which put the "
         "arms in the camera's view of the region (the placement study chose them before the camera existed). "
         f"The search and its checks were {STOCK_JAWS}.")
    sc = out.get("park_hold_with_box_self_contacts", {})
    fails = [side for side in out["parks"] if side in sc and not sc[side]["holds"]]
    if fails:
        offsets = ", ".join(f"{sc[side]['max_final_offset_rad']:.2f} rad ({side})" for side in fails)
        s += (" The hold test leaves out contacts between an arm's own boxes. With them on, as MuJoCo's default contact "
              f"filter (and so, UNVERIFIED, Simulo's composed scene) would collide them, the wrist saturates and the "
              f"{' and '.join(fails)} park{'s do' if len(fails) > 1 else ' does'} not hold (largest offset after 3 s: "
              f"{offsets}): the rig model (spec 5.3) must exclude those self-contact pairs, or shrink the overlapping "
              "wrist boxes, before Simulo holds these poses (study section 4.4).")
    return s


def park_json(out: dict, run_id: str | None, pl: dict) -> dict:
    return {
        "schema_version": 1,
        "status": park_status(out),
        "run_id": run_id,
        "generated_by": "python -m training.studies.camera.study",
        "decision": "docs/decisions/008-camera-placement-and-park-poses.md",
        "supersedes": {"file": "models/rig/placement.json", "keys": ["arms.left.park_q_rad", "arms.right.park_q_rad"],
                       "placement_run_id": pl["run_id"],
                       "old": {s: a["park_q_rad"] for s, a in pl["arms"].items()}},
        "joints": ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw_joint", "wrist_roll"],
        "units": "rad",
        "arms": {s: {"q_rad": p["q_rad"], "gripper_rad": 0.0, **{k: p[k] for k in p if k not in ("q_rad", "joints", "gripper_rad")}}
                 for s, p in out["parks"].items()},
        "both_parked_arm_arm_min_m": out["park_arm_arm_min_m"],
        "criteria": "out of view of the region (fold area + 20 mm) grown by 10 mm from both optical centres at the nominal "
                    "camera pose and the 8 corners of its +-10 mm position tolerance; table >= 5 mm; gravity torque <= rated "
                    "torque; no CAD self-collision; holds still in native MuJoCo with decision 003's actuators "
                    "(training/studies/camera/park.py)",
    }


def run_seeds() -> list[int]:
    """Every seed the study draws from: the envelope's random configurations (0) and the SGBM table and step textures
    (7, 8). The park search is Halton (no seed). Run 20261202-161451-A-camera-placement used all three but listed [0, 7]."""
    from training.studies.camera import sgbm_sim as ss

    return [0, ss.TEXTURE_SEED, ss.STEP_TEXTURE_SEED]


def record(run_id: str, now: dt.datetime, rec: dict, cfg: dict, wall: float, out: dict, supersedes: str | None = None) -> None:
    metrics = {
        "gate_a_camera_coverage": out["gate_a_camera_coverage"],
        "chosen": {k: out["chosen"][k] for k in ("mode", "pitch_deg", "h_m", "centre_m", "sigma_height_max_mm", "max_mm_per_px",
                                                  "min_roi_margin_px", "tolerance_depth_fraction_min")},
        "lowest_covering_height": out["lowest_covering_height"],
        "coverage": {k: {kk: v.get(kk) for kk in ("cells", "depth_fraction", "mask_fraction", "occluded_cells_left",
                                                   "occluded_cells_right", "depth_fraction_min", "occluded_cells_max")
                         if kk in v} for k, v in out["coverage"].items()},
        "envelope": {k: out["envelope"][k] for k in ("height_bound_m", "radius_bound_m", "sampled_height_m", "sampled_radius_m")},
        "platform": {k: out["camera"][k] for k in ("footprint", "post_xy", "overhang_m", "boom_top_z_m", "footprint_clearance_to_pan_axes_m")},
        "parks": {s: {k: p[k] for k in ("q_rad", "max_torque_to_rated", "horizontal_reach_m", "top_z_m", "table_clearance_m")}
                  | {"holds": p["hold"]["holds"], "max_final_offset_rad": p["hold"]["max_final_offset_rad"]}
                  for s, p in out["parks"].items()},
        "park_arm_arm_min_m": out["park_arm_arm_min_m"],
        "motions": {k: out["motions"][k] for k in ("motions", "clear", "clear_fraction", "min_platform_clearance_m",
                                                     "platform_violations", "first_failure_by_kind", "first_failure_by_segment",
                                                     "approach_lifts_used", "self_collision_park_segments", "by_item")},
        "sgbm_sim": {"per_mode": {n: {k: v[k] for k in ("plane_residual_rms_mm", "step_error_mm", "disparity_error_rms_px",
                                                       "sgbm_time_s")} for n, v in out["sgbm_sim"]["per_mode"].items()},
                     "worst": out["sgbm_sim"]["worst"]},
        "accuracy_prior_at_chosen_pose": out["accuracy_prior"],
        "gripper_mount": {s: v for s, v in out["gripper_mount"].items() if s != "note"},
    }
    line = {
        "run_id": run_id,
        "date": now.isoformat(timespec="seconds"),
        "kind": "study",
        "phase": "A",
        "gate": None if rec.get("dirty") else "A-camera-coverage",
        **rec,
        "config_hash": hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "config": cfg,
        "seeds": run_seeds(),
        "wall_time_s": round(wall, 1),
        "metrics": metrics,
        "logs": [f"runs/{run_id}/result.json", f"runs/{run_id}/coverage.npz"],
        "media": [],
        "notes": "Camera study (spec 5.5): ZED Mini pose, capture resolution, platform keep-out and park poses; Gate A camera "
                 "coverage by ray casting on the CAD meshes with both arms parked (decision 008).",
    }
    if supersedes:
        line["supersedes"] = supersedes
    with (REPO_ROOT / "experiments" / "registry.jsonl").open("a") as f:
        f.write(json.dumps(line, separators=(",", ":"), default=_plain) + "\n")


def config() -> dict:
    from training.studies.camera import sgbm_sim as ss

    return {
        "placement": "models/rig/placement.json",
        "region_margin_m": cv.REGION_MARGIN_M,
        "cell_m": cv.GRID.h,
        "platform_margin_m": PLATFORM_MARGIN_M,
        "tolerance": {"pos_m": TOL_POS_M, "rot_deg": TOL_ROT_DEG},
        "e1": {"plane_rms_m": E1_PLANE_RMS_M, "step_tol_m": E1_STEP_TOL_M},
        "sweep": {"h_m": [SWEEP_H[0], SWEEP_H[-1], 0.01], "pitch_deg": list(PITCHES_DEG), "modes": list(zed.MODES)},
        "matcher": {"block": cv.MATCH_BLOCK, "z_above_table_m": cv.MATCH_Z_ABOVE_TABLE_M, "z_pad_m": 2 * TOL_POS_M},
        "sigma_d_priors_px": zed.SIGMA_D_PRIORS,
        "footprint": {"half_x_m": FOOTPRINT_HALF_X_M, "depth_m": FOOTPRINT_DEPTH_M, "post_inset_m": POST_INSET_M,
                      "reserved": {"camera_clamp_m": pf.CAMERA_CLAMP_M, "camera_side_pad_m": pf.CAMERA_SIDE_PAD_M,
                                   "lens_protrusion_m": pf.LENS_PROTRUSION_M, "boom_section_m": pf.BOOM_SECTION_M}},
        "park": {"candidates": pk.N_CANDIDATES, "shadow_margin_m": pk.SHADOW_MARGIN_M, "hold_s": pk.HOLD_S,
                 "hold_speed_rad_s": pk.HOLD_SPEED_RAD_S},
        "motions": {"policy": mo.POLICY, "approach_lifts_m": list(mo.APPROACH_LIFTS_M), "above_ik_restarts": mo.ABOVE_IK_RESTARTS,
                    "platform_clearance_m": mo.PLATFORM_CLEARANCE_M, "self_collision_stride": mo.SELF_COLLISION_STRIDE},
        "sgbm_sim": {"texel_m": ss.TEXEL_M, "texture_seed": ss.TEXTURE_SEED, "supersample": ss.SUPERSAMPLE, "block": ss.SGBM_BLOCK,
                     "sweep_steps": SGBM_SWEEP_STEPS, "tilt_deg": TOL_ROT_DEG},
        "gripper_mount": {"samples": GRIPPER_MOUNT_SAMPLES, "tilts_deg": list(GRIPPER_MOUNT_TILTS_DEG)},
        "envelope": {"samples": 4000, "polish": 12, "seed": 0},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=MAX_WORKERS,
                    help=f"fold-motion worker processes, at most {MAX_WORKERS} (memory rule: <= 10 processes in all)")
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--out", help="with --no-record: write result.json, camera.json and park_poses.json here")
    ap.add_argument("--supersedes", metavar="RUN_ID", help="the earlier run this recorded run corrects (experiments/README.md)")
    args = ap.parse_args(argv)
    if not 1 <= args.workers <= MAX_WORKERS:
        ap.error(f"--workers must be 1..{MAX_WORKERS}")
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + "-A-camera-placement"
    record_it = not args.no_record
    rec = robot_sim.run_record_fields(REPO_ROOT) if record_it else {}
    print(f"camera study {run_id if record_it else '(not recorded)'}: {json.dumps(rec)}", flush=True)
    t0 = time.time()
    out, arrays, _, _ = run(args.workers)
    wall = time.time() - t0
    pl = placement()
    cam = camera_json(out, run_id if record_it else None)
    parkj = park_json(out, run_id if record_it else None, pl)
    print(json.dumps({k: out[k] for k in ("gate_a_camera_coverage", "chosen", "lowest_covering_height", "coverage", "motions")},
                     indent=1, default=_plain))
    if not record_it:
        if args.out:
            d = Path(args.out)
            d.mkdir(parents=True, exist_ok=True)
            (d / "result.json").write_text(json.dumps(out, indent=1, default=_plain) + "\n")
            np.savez_compressed(d / "coverage.npz", **arrays)
            (d / "camera.json").write_text(json.dumps(cam, indent=1) + "\n")
            (d / "park_poses.json").write_text(json.dumps(parkj, indent=1) + "\n")
        return 0
    log_dir = REPO_ROOT / "runs" / run_id
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "result.json").write_text(json.dumps(out, indent=1, default=_plain) + "\n")
    np.savez_compressed(log_dir / "coverage.npz", **arrays)
    CAMERA_PATH.write_text(json.dumps(cam, indent=1) + "\n")
    PARK_PATH.write_text(json.dumps(parkj, indent=1) + "\n")
    record(run_id, now, rec, config(), wall, out, args.supersedes)
    raw = RAW_ROOT / "runs" / run_id
    if raw.resolve() != log_dir.resolve():
        shutil.copytree(log_dir, raw, dirs_exist_ok=True)
    print(f"wrote runs/{run_id}/ (copied to {raw}), models/rig/camera.json, models/rig/park_poses.json, registry line {run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
