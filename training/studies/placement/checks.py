"""Post-hoc checks of the placement study (decision 007; review of PR `studies/placement`).

Three checks on run 20261201-233049-A-arm-placement, each answering a review
finding. None of them changes the study's search, maps or verdict.

1. The hem-fold lens. One arm doing one corner of the hem fold must pick the
   corner at the hem (y = -L/2) and place it on the collar line (y = +L/2):
   its base stands in the lens where the two reach discs overlap. What closes
   that lens: reach, the shirt the base must stay off, the Tier-1 sweep of
   that shirt, or the other sizes? For each zone (one pose, +-2 cm/+-5 deg,
   +-4 cm/+-10 deg, spec 1's original +-8 cm/+-20 deg, which decision 020
   replaced by +-2 cm/+-7.5 deg), each grasp policy and each
   keep-out variant, the best single legal base pose (1 cm x 5 deg grid,
   base hull clear of the keep-out) and the number of zone samples on which
   it picks the corner and reaches its place point, on the full and the
   eroded reach maps. Keep-out variants (all + 2 cm, the study's clearance):
   - nominal_own: only the sample's own size, at the nominal pose (no sweep);
   - swept_own:   only the sample's own size, swept over the zone;
   - study:       every size x0.9-1.1 swept over the zone (the study's rule).
   Plus exact IK (decision 006's IK and collision checks, the other arm
   parked far away) at one base pose beside a x0.9 shirt at the nominal pose.
2. The published poses. placement.json and result.json store the base poses
   rounded (0.1 mm, 0.001 deg); the study verified the unrounded ones. The
   chosen policy is re-verified at the published (rounded) poses and every
   item whose count changed is listed.
3. The two Tier-1 squares. The search builds its keep-out with the Tier-1
   position square along the shirt's axes (nominal yaw 0); the verification,
   placement.json and the template put it along the canonical axes. The
   clearance from each base hull to the swept shirt is measured exactly
   (polygons; only the yaw is sampled) for both squares.

4. (--hem2-bound, its own run) The hem fold with both arms, bounded: for each
   zone and policy, the best PAIR of legal base poses for hem2 alone (one arm
   per bottom corner, either assignment) on the maps, ignoring every other
   item. Check 1 bounds one corner; this bounds both at once. The search
   ranks the keypoints first, so its placements need not come near it.
   A coverage row may pair with itself when two legal poses at least
   search.min_base_distance apart share it (rows are deduplicated).

The placement checked (checks 2 and 3) must be the checked run's: its run_id has to match the run of
--study, or the check refuses. models/rig/placement.json is now decision 020's final placement, so to repeat
these checks on run 20261201-233049-A-arm-placement pass that run's placement.json, as published on main. A
re-check that only repeats the recorded run needs no registry line (--no-record):
    git show 85f6354:models/rig/placement.json > DIR/placement-233049.json
    python -m training.studies.placement.checks --no-record --out DIR --placement DIR/placement-233049.json
A recorded run names a placement outside the repo by its file name and sha256 (config reverify.poses and
reverify.poses_sha256), never by an absolute path.

Usage:
    python -m training.studies.placement.checks                 # recorded run (registry line, runs/<run_id>/)
    python -m training.studies.placement.checks --no-record --out DIR [--skip-reverify]
    python -m training.studies.placement.checks --hem2-bound [--supersedes RUN_ID]   # recorded run of check 4 only
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from tools import robot_sim
from tools.arm_model import REPO_ROOT
from training.garment import flat_shirt as fs
from training.garment.tier1 import Tier1Config, shirt_to_zone
from training.studies.placement import geometry as geo
from training.studies.placement import reach_map as rm
from training.studies.placement import search as se
from training.studies.placement import study as st
from training.studies.placement import verify as ve

STUDY_RUN_ID = "20261201-233049-A-arm-placement"
SIZE = "gildan_5000B_youth_XS"
RUN_SLUG = "A-placement-checks"
HEM2_RUN_SLUG = "A-placement-hem2-bound"
LENS_ZONES = ((0.0, 0.0), (0.02, 5.0), (0.04, 10.0), (0.08, 20.0))  # (m, deg); (0.08, 20.0) is spec 1's original zone
LENS_POLICIES = ("top_down", "from_above", "with_scoop")
LENS_STEP_M = 0.01
LENS_YAW_STEP_DEG = 5.0
LENS_RADIUS_M = 0.75  # base positions searched within this distance of the corner's mean mid-length point
KEEPOUT_VARIANTS = ("nominal_own", "swept_own", "study")
CORNERS = geo.RELAY_CORNERS
# Exact-IK example: the right bottom corner of a x0.9 shirt at the nominal pose, base pan axis beside the body.
EXAMPLE_SCALE = 0.9
EXAMPLE_POSE = (0.30, 0.0, -160.0)  # x, y (m), yaw (deg) in the shirt frame
EXAMPLE_FAR_ARM = (-1.5, 0.0, 0.0)  # the other arm, parked far away
FRAME_YAW_STEPS = 401


# ---------------------------------------------------------------------------
# 1. The hem-fold lens
# ---------------------------------------------------------------------------


def lens_keepout(params: fs.ShirtParams, config: Tier1Config, variant: str, scale: float | None,
                 grid: geo.Grid = geo.Grid()) -> np.ndarray:
    """The keep-out raster of one variant (scale: the sample size counted, for the *_own variants)."""
    if variant == "study":
        return geo.shirt_keepout(params, config, se.SHIRT_CLEARANCE_M, grid)
    if variant == "swept_own":
        return geo.shirt_keepout(params, config, se.SHIRT_CLEARANCE_M, grid, scales=(scale,))
    if variant == "nominal_own":
        fixed = Tier1Config(config.nominal_x, config.nominal_y, config.nominal_yaw, 0.0, 0.0)
        return geo.shirt_keepout(params, fixed, se.SHIRT_CLEARANCE_M, grid, scales=(scale,))
    raise ValueError(variant)


def corner_coverage(targets: np.ndarray, keep: np.ndarray, tables: dict[str, np.ndarray],
                    footprint: geo.BaseFootprint, counted: np.ndarray, grid: geo.Grid = geo.Grid(),
                    step: float = LENS_STEP_M, yaw_step_deg: float = LENS_YAW_STEP_DEG,
                    corners: tuple[str, ...] = CORNERS) -> dict:
    """Best single legal base pose per corner and per table: {corner: {table: {count, pose}}}.

    targets: (S, T, 2) zone-frame targets; counted: bool [S], the samples that count. A pose is legal when
    the base hull clears `keep` (geo.forbidden_base_cells, as the search). `tables`: name -> (pick, place)
    any-yaw tables stacked as a (2, nr, nphi) array. A sample is covered when the arm picks the corner and
    reaches its place point (the study's pair:hem_up:<corner> item).
    """
    names = geo.target_names()
    P = {c: targets[counted, names.index(f"hem_up:{c}")] for c in corners}
    Q = {c: targets[counted, names.index(f"hem_up:{c}@place")] for c in corners}
    xs = np.arange(-se.SEARCH_HALF_WIDTH_M, se.SEARCH_HALF_WIDTH_M + 1e-9, step)
    gx, gy = np.meshgrid(xs, xs)
    allpts = np.column_stack([gx.ravel(), gy.ravel()])
    best = {c: {t: {"count": 0, "pose": None} for t in tables} for c in corners}
    near = {}
    for c in corners:
        mid = (P[c].mean(axis=0) + Q[c].mean(axis=0)) / 2
        near[c] = allpts[np.linalg.norm(allpts - mid, axis=1) <= LENS_RADIUS_M]
    for yaw_deg in np.arange(-180.0, 180.0, yaw_step_deg):
        yaw = math.radians(float(yaw_deg))
        forb = geo.forbidden_base_cells(keep, footprint.plan_hull, yaw, grid)
        cs, sn = math.cos(yaw), math.sin(yaw)
        R = np.array([[cs, -sn], [sn, cs]])
        for c in corners:
            pts = near[c]
            i, j = grid.index(pts)
            L = pts[~forb[i, j]]
            if not len(L):
                continue
            ip, jp, inp = rm.polar_index((P[c][None] - L[:, None]) @ R)
            iq, jq, inq = rm.polar_index((Q[c][None] - L[:, None]) @ R)
            for t, tab in tables.items():
                cov = tab[0][ip, jp] & inp & tab[1][iq, jq] & inq
                cnt = cov.sum(axis=1)
                k = int(cnt.argmax())
                if cnt[k] > best[c][t]["count"]:
                    best[c][t] = {"count": int(cnt[k]),
                                  "pose": [round(float(L[k, 0]), 3), round(float(L[k, 1]), 3), float(yaw_deg)]}
    return best


def coverage_rows(targets: np.ndarray, keep: np.ndarray, tables: dict[str, np.ndarray], footprint: geo.BaseFootprint,
                  grid: geo.Grid = geo.Grid(), step: float = LENS_STEP_M, yaw_step_deg: float = LENS_YAW_STEP_DEG,
                  corners: tuple[str, ...] = CORNERS, self_distance: float | None = None) -> dict[str, tuple]:
    """Per table: (unique nonzero rows, one pose per row) over every legal base pose near either corner's lens.

    A row is the packed per-sample coverage of the left corner's pair item followed by the right corner's
    (all S samples), as in corner_coverage; poses are (x, y, yaw_deg).

    With self_distance, each value is (rows, poses, far): far maps a row index to two poses (the farthest
    apart) that share that row and whose pan axes are at least self_distance apart. Only rows that cover
    both corners on some sample are checked; for any other row the pair with itself adds nothing.
    """
    names = geo.target_names()
    P = [targets[:, names.index(f"hem_up:{c}")] for c in corners]
    Q = [targets[:, names.index(f"hem_up:{c}@place")] for c in corners]
    xs = np.arange(-se.SEARCH_HALF_WIDTH_M, se.SEARCH_HALF_WIDTH_M + 1e-9, step)
    gx, gy = np.meshgrid(xs, xs)
    allpts = np.column_stack([gx.ravel(), gy.ravel()])
    mids = [(p.mean(axis=0) + q.mean(axis=0)) / 2 for p, q in zip(P, Q)]
    near = allpts[np.min([np.linalg.norm(allpts - m, axis=1) for m in mids], axis=0) <= LENS_RADIUS_M]
    rows: dict[str, list] = {t: [] for t in tables}
    poses: dict[str, list] = {t: [] for t in tables}
    for yaw_deg in np.arange(-180.0, 180.0, yaw_step_deg):
        yaw = math.radians(float(yaw_deg))
        forb = geo.forbidden_base_cells(keep, footprint.plan_hull, yaw, grid)
        cs, sn = math.cos(yaw), math.sin(yaw)
        R = np.array([[cs, -sn], [sn, cs]])
        i, j = grid.index(near)
        L = near[~forb[i, j]]
        if not len(L):
            continue
        idx = [(rm.polar_index((p[None] - L[:, None]) @ R), rm.polar_index((q[None] - L[:, None]) @ R)) for p, q in zip(P, Q)]
        for t, tab in tables.items():
            b = np.concatenate([np.packbits(tab[0][ip, jp] & inp & tab[1][iq, jq] & inq, axis=1)
                                for (ip, jp, inp), (iq, jq, inq) in idx], axis=1)
            nz = b.any(axis=1)
            rows[t].append(b[nz])
            poses[t].append(np.column_stack([L[nz], np.full(int(nz.sum()), float(yaw_deg))]))
    out = {}
    for t in tables:
        B = np.vstack(rows[t]) if rows[t] else np.zeros((0, 2 * ((targets.shape[0] + 7) // 8)), np.uint8)
        X = np.vstack(poses[t]) if poses[t] else np.zeros((0, 3))
        U, first, inv = np.unique(B, axis=0, return_index=True, return_inverse=True)
        if self_distance is None:
            out[t] = (U, X[first])
            continue
        nb = U.shape[1] // 2
        far = {}
        for k in np.flatnonzero(_POP8[U[:, :nb] & U[:, nb:]].sum(axis=1) > 0):
            shared = X[inv.ravel() == k]  # every legal pose with row k
            i, j, d = farthest_pair(shared[:, :2])
            if d >= self_distance:
                far[int(k)] = (shared[i], shared[j])
        out[t] = (U, X[first], far)
    return out


def farthest_pair(pts: np.ndarray) -> tuple[int, int, float]:
    """Indices and distance of the two points farthest apart (exact: they are hull vertices, or the
    extremes in x or y when the points are collinear)."""
    if len(pts) < 2:
        return 0, 0, 0.0
    try:
        cand = ConvexHull(pts).vertices
    except QhullError:
        cand = np.unique([pts[:, 0].argmin(), pts[:, 0].argmax(), pts[:, 1].argmin(), pts[:, 1].argmax()])
    D = np.linalg.norm(pts[cand][:, None] - pts[cand][None], axis=2)
    a, b = np.unravel_index(int(D.argmax()), D.shape)
    return int(cand[a]), int(cand[b]), float(D[a, b])


_POP8 = np.array([bin(i).count("1") for i in range(256)], np.int32)


def best_hem2_pair(rows: np.ndarray, chunk: int = 128, self_ok: np.ndarray | None = None) -> tuple[int, int, int]:
    """max over pairs of rows (a, b) of popcount((L_a & R_b) | (R_a & L_b)): (count, a, b); (0, -1, -1) if none.

    rows: (K, 2 nb) packed [left corner | right corner] coverage, as coverage_rows returns. This is the hem2 item
    (one arm per bottom corner, either assignment) of the pair of base poses behind the two rows, on the maps.
    Distinct rows always pair. A row pairs with itself (count popcount(L_a & R_a)) only where self_ok[a] is true:
    rows are unique, so two base poses far enough apart can share one (coverage_rows' `far`). Ties go to two
    distinct rows.
    """
    K = rows.shape[0]
    nb = rows.shape[1] // 2
    Lr, Rr = rows[:, :nb], rows[:, nb:]
    best = (0, -1, -1)
    for a0 in range(0, K, chunk):
        La, Ra = Lr[a0:a0 + chunk, None], Rr[a0:a0 + chunk, None]
        v = _POP8[(La & Rr[None]) | (Ra & Lr[None])].sum(axis=2)
        for k in range(v.shape[0]):
            v[k, a0 + k] = -1  # handled below
        a, b = np.unravel_index(int(v.argmax()), v.shape)
        if v[a, b] > best[0]:
            best = (int(v[a, b]), int(a0 + a), int(b))
    if self_ok is not None and K and np.any(self_ok):
        diag = np.where(self_ok, _POP8[Lr & Rr].sum(axis=1), -1)
        k = int(diag.argmax())
        if diag[k] > best[0]:
            best = (int(diag[k]), k, k)
    return best


def _hem2_task(zone: tuple[float, float]) -> dict:
    d, th = zone
    params = fs.size_candidates()[SIZE].params
    config = Tier1Config(pos_range=d, yaw_range=math.radians(th))
    samples = geo.zone_samples(d, th)
    targets = geo.targets_zone(params, samples, config)
    keep = lens_keepout(params, config, "study", None)
    fp = geo.base_footprint("left")
    out = {"zone": [d, th], "n": len(samples), "tables": {}}
    dmin = se.min_base_distance(fp)
    for t, (U, X, far) in coverage_rows(targets, keep, _L["tables"], fp, self_distance=dmin).items():
        ok = np.zeros(U.shape[0], bool)
        ok[list(far)] = True
        c, a, b = best_hem2_pair(U, self_ok=ok)
        e = {"bound": c, "unique_rows": int(U.shape[0]), "self_pair_rows": len(far), "self_pair": bool(c > 0 and a == b)}
        if c > 0:
            pa, pb = far[a] if a == b else (X[a], X[b])
            e["poses"] = [[round(float(v), 3) for v in pa], [round(float(v), 3) for v in pb]]
            e["base_distance_m"] = round(float(math.hypot(pa[0] - pb[0], pa[1] - pb[1])), 3)
            e["base_distance_ok"] = bool(e["base_distance_m"] >= se.min_base_distance(fp))
        out["tables"][t] = e
    return out


_L: dict = {}


def _lens_init(tables: dict) -> None:
    _L["tables"] = tables


def _lens_task(task: tuple) -> dict:
    (d, th), variant, scale = task
    params = fs.size_candidates()[SIZE].params
    config = Tier1Config(pos_range=d, yaw_range=math.radians(th))
    samples = geo.zone_samples(d, th)
    targets = geo.targets_zone(params, samples, config)
    keep = lens_keepout(params, config, variant, scale)
    sc = np.array([s.scale for s in samples])
    fp = geo.base_footprint("left")
    out = {"zone": [d, th], "variant": variant, "by_scale": {}}
    for s in geo.SCALE_STEPS:
        if scale is not None and abs(s - scale) > 1e-12:
            continue
        counted = np.abs(sc - s) < 1e-12
        best = corner_coverage(targets, keep, _L["tables"], fp, counted)
        out["by_scale"][f"{s:g}"] = {"n": int(counted.sum()), "corners": best}
    return out


def lens_tasks() -> list[tuple]:
    tasks = []
    for z in LENS_ZONES:
        for v in KEEPOUT_VARIANTS:
            if v == "study":
                tasks.append((z, v, None))
            else:
                tasks += [(z, v, s) for s in geo.SCALE_STEPS]
    return tasks


def lens_tables(maps: dict[str, rm.ReachMap]) -> dict[str, np.ndarray]:
    out = {}
    for p in LENS_POLICIES:
        for er in (False, True):
            pick, place = se.policy_tables(maps, p, er)
            out[f"{p}|{'eroded' if er else 'full'}"] = np.stack([pick, place])
    return out


def lens_table(results: list[dict]) -> dict:
    """{policy|maps: {zone label: {variant: {scale: {count (min over the two corners), n, per_corner}}}}}."""
    out: dict = {}
    for r in results:
        zl = f"+-{r['zone'][0] * 100:g} cm, +-{r['zone'][1]:g} deg"
        for s, e in r["by_scale"].items():
            for c, per in e["corners"].items():
                for t, b in per.items():
                    cell = out.setdefault(t, {}).setdefault(zl, {}).setdefault(r["variant"], {}).setdefault(
                        s, {"n": e["n"], "per_corner": {}})
                    cell["per_corner"][c] = b
    for t in out.values():
        for z in t.values():
            for v in z.values():
                for cell in v.values():
                    cell["count_both_corners_bound"] = min(b["count"] for b in cell["per_corner"].values())
    return out


def exact_example(maps: dict[str, rm.ReachMap], park: np.ndarray, pose=EXAMPLE_POSE, scale: float = EXAMPLE_SCALE,
                  policy: str = "top_down") -> dict:
    """Exact IK for one arm at one base pose: the right hem-fold corner's pick and its place on the collar line.

    The shirt (youth XS x scale) lies at the nominal pose (shirt frame = zone frame); the other arm is parked far
    away. Also reports whether the pose is legal under each keep-out (one pose) and its clearance to the shirt.
    """
    params = fs.size_candidates()[SIZE].params
    p = params.scaled(scale)
    names = geo.target_names()
    T = geo.targets_shirt_frame(p)
    pick, place = T[names.index("hem_up:bottom_right_corner")], T[names.index("hem_up:bottom_right_corner@place")]
    base = se.Pose(pose[0], pose[1], math.radians(pose[2]))
    pl = ve.Placement(se.Pose(EXAMPLE_FAR_ARM[0], EXAMPLE_FAR_ARM[1], math.radians(EXAMPLE_FAR_ARM[2])), base)
    ve._init(pl, park, {n: m.ok for n, m in maps.items()}, {n: m.sigma_min for n, m in maps.items()})
    fams = se.policy_families(policy)
    a = ve.solve_target("right_", pick, fams["pick"])
    b = ve.solve_target("right_", place, fams["place"])
    fp = geo.base_footprint("left")
    hull = geo.transform(fp.plan_hull, *pose[:2], math.radians(pose[2]))
    fixed = Tier1Config(pos_range=0.0, yaw_range=0.0)
    legal = {}
    for name, scales in (("x0.9 shirt alone", (scale,)), ("x0.9-1.1 (the study's sizes)", geo.SCALE_STEPS)):
        keep = geo.shirt_keepout(params, fixed, se.SHIRT_CLEARANCE_M, scales=scales)
        off = geo.footprint_cells(fp.plan_hull, base.yaw, geo.Grid())
        i, j = geo.Grid().index(np.array(pose[:2]))
        legal[name] = bool(not keep[i + off[:, 0], j + off[:, 1]].any())

    def short(r):
        keys = ("ok", "family", "r_base", "pos_err", "rot_err", "table_min", "arm_arm_min", "joint_margin", "sigma_min")
        return {k: (round(r[k], 6) if isinstance(r.get(k), float) else r.get(k)) for k in keys if k in r}

    return {
        "shirt": f"{SIZE} x{scale:g}, nominal pose (shirt frame)", "policy": policy,
        "base_pose": {"x_m": pose[0], "y_m": pose[1], "yaw_deg": pose[2]},
        "pick_xy_m": [round(float(v), 4) for v in pick], "place_xy_m": [round(float(v), 4) for v in place],
        "pick": short(a), "place": short(b),
        "base_hull_to_shirt_m": round(polygon_distance_exact(hull, fs.outline(p)), 4),
        "legal_one_pose": legal,
    }


# ---------------------------------------------------------------------------
# 2. The published (rounded) poses
# ---------------------------------------------------------------------------


def reverify_published(maps: dict[str, rm.ReachMap], result: dict, placement: dict, workers: int) -> tuple[dict, list]:
    """The chosen policy re-verified at placement.json's poses and shirt yaw; items whose count changed."""
    pol = placement["chosen_by"]["policy"]
    params = fs.size_candidates()[SIZE].params
    L, R = placement["arms"]["left"], placement["arms"]["right"]
    pl = ve.Placement(se.Pose(*L["base_xy"], math.radians(L["base_yaw_deg"])),
                      se.Pose(*R["base_xy"], math.radians(R["base_yaw_deg"])))
    yaw = published_shirt_yaw_deg(placement)
    pr, yr = placement_zone(placement)
    config = Tier1Config(nominal_yaw=math.radians(yaw), pos_range=pr, yaw_range=yr)
    samples = geo.zone_samples(pr, math.degrees(yr))
    targets = geo.targets_zone(params, samples, config)
    park = np.array(result["park_q_rad"])
    raw = ve.verify(pl, park, maps, targets, pol, workers)
    summ = ve.summarize(raw, pl, maps, targets, pol, samples)
    ref = result["verified"][pol]["summary"]
    changed = {n: {"study_unrounded": ref["items"][n]["covered"], "published": e["covered"], "n": e["n"]}
               for n, e in summ["items"].items() if e["covered"] != ref["items"][n]["covered"]}
    keys = ("gate_a_worst_item", "gate_a_worst_fraction", "keypoints_worst_item", "keypoints_worst_fraction",
            "core_side_pairs_worst_fraction", "gate_a_relay_worst_fraction")
    return {
        "policy": pol,
        "published_poses": {"left": [*L["base_xy"], L["base_yaw_deg"]], "right": [*R["base_xy"], R["base_yaw_deg"]],
                            "shirt_yaw_deg": yaw},
        "summary_published": {k: summ[k] for k in keys},
        "summary_study": {k: ref[k] for k in keys},
        "items_changed": changed,
        "pos_err_mm": summ["pos_err_mm"], "rot_err_mrad": summ["rot_err_mrad"],
        "map_skipped_but_reachable": summ["map_skipped_but_reachable"],
    }, raw


def published_shirt_yaw_deg(placement: dict) -> float:
    return float(placement["shirt"]["nominal_pose"]["yaw_deg"])


# ---------------------------------------------------------------------------
# 3. The two Tier-1 squares
# ---------------------------------------------------------------------------


# The exact clearance helpers live in geometry.py (the study uses them for placement.json); names kept here.
segment_point_distance = geo.segment_point_distance
_segments_cross = geo._segments_cross
polygon_distance_exact = geo.polygon_distance_exact
swept_clearance = geo.swept_clearance


def placement_zone(placement: dict) -> tuple[float, float]:
    """(position range m, yaw range rad) of the Tier-1 zone a placement.json was made for."""
    z = placement["zone"]
    return float(z["position_range_m"]), math.radians(float(z["yaw_range_deg"]))


def frames_check(placement: dict) -> dict:
    params = fs.size_candidates()[SIZE].params
    fp = geo.base_footprint("left")
    hulls = [geo.transform(fp.plan_hull, *placement["arms"][a]["base_xy"], math.radians(placement["arms"][a]["base_yaw_deg"]))
             for a in ("left", "right")]
    yaw = math.radians(published_shirt_yaw_deg(placement))
    pr, yr = placement_zone(placement)
    canon = swept_clearance(params, yaw, 0.0, hulls, pos_range=pr, yaw_range=yr)
    shirt = swept_clearance(params, yaw, yaw, hulls, pos_range=pr, yaw_range=yr)
    return {
        "method": "exact polygon distance (Minkowski sum of base hull and square), yaw sampled",
        "yaw_steps": FRAME_YAW_STEPS, "shirt_yaw_deg": published_shirt_yaw_deg(placement),
        "clearance_m": {
            "canonical_square": {"left": canon[0], "right": canon[1]},
            "shirt_aligned_square": {"left": shirt[0], "right": shirt[1]},
        },
        "required_m": se.SHIRT_CLEARANCE_M,
    }


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------


def study_verified_best(result: dict) -> dict:
    """Section 3.4 of the report: the best placement per policy, verified (copied from the study's result.json)."""
    out = {}
    for pol, r in result["verified"].items():
        s = r["summary"]
        out[pol] = {
            "placement": r["placement"], "nominal_shirt_yaw_deg": r["nominal_shirt_yaw_deg"], "layout": r["layout"],
            "keypoints_worst_item": s["keypoints_worst_item"], "keypoints_worst_fraction": s["keypoints_worst_fraction"],
            "hem2": s["items"]["hem2"]["fraction"], "hem_relay": s["items"]["hem_relay"]["fraction"],
            "core_side_pairs_worst_fraction": s["core_side_pairs_worst_fraction"],
        }
    return out


def study_run_id(study_path: str | os.PathLike) -> str:
    """The run a study result belongs to: runs/<run_id>/result.json."""
    return Path(study_path).parent.name


def load_placement(path: str | os.PathLike, run_id: str) -> dict:
    """A placement.json, refused unless it is run_id's: checks 2 and 3 compare it with that run's summary and zone."""
    pl = json.loads(Path(path).read_text())
    if pl.get("run_id") != run_id:
        raise SystemExit(f"{path} is the placement of run {pl.get('run_id')!r}, not of the checked run {run_id}. Pass that "
                         f"run's placement with --placement (for {STUDY_RUN_ID}: git show 85f6354:models/rig/placement.json).")
    return pl


def placement_ref(placement_path: str | os.PathLike) -> tuple[str, str]:
    """(name, sha256) of the placement checked: its repo-relative path inside the repo, else only its file name.
    A relative placement_path is relative to the repo root (the default's form); main() passes --placement resolved."""
    p = Path(placement_path)
    p_abs = (p if p.is_absolute() else REPO_ROOT / p).resolve()
    try:
        name = p_abs.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        name = p_abs.name
    return name, hashlib.sha256(p_abs.read_bytes()).hexdigest()


def checks_config(maps_meta: dict, maps_path: str, placement_path: str = "models/rig/placement.json") -> dict:
    poses, poses_sha256 = placement_ref(placement_path)
    return {
        "source_run": STUDY_RUN_ID,
        "reach_maps": {"path": maps_path, "config_hash": maps_meta.get("config_hash")},
        "size": SIZE,
        "lens": {"zones": LENS_ZONES, "policies": LENS_POLICIES, "keepout_variants": KEEPOUT_VARIANTS,
                 "step_m": LENS_STEP_M, "yaw_step_deg": LENS_YAW_STEP_DEG, "radius_m": LENS_RADIUS_M,
                 "shirt_clearance_m": se.SHIRT_CLEARANCE_M, "corners": CORNERS},
        "example": {"scale": EXAMPLE_SCALE, "pose": EXAMPLE_POSE, "far_arm": EXAMPLE_FAR_ARM},
        "reverify": {"poses": poses, "poses_sha256": poses_sha256, "exhaustive_frac": 0.02, "seed": st.ve_seed()},
        "frames": {"method": "exact polygon distance, yaw sampled", "yaw_steps": FRAME_YAW_STEPS},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--maps", default=f"runs/{STUDY_RUN_ID}/reach_maps.npz")
    ap.add_argument("--study", default=f"runs/{STUDY_RUN_ID}/result.json")
    ap.add_argument("--placement", help="the checked run's placement.json (default: models/rig/placement.json; "
                                        "refused unless its run_id is the run of --study)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--skip-reverify", action="store_true")
    ap.add_argument("--out", help="with --no-record: write checks.json here")
    ap.add_argument("--hem2-bound", action="store_true", help="check 4 only (its own run and registry line)")
    ap.add_argument("--supersedes", help="with --hem2-bound: the run_id this registry line corrects")
    args = ap.parse_args(argv)
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + "-" + (HEM2_RUN_SLUG if args.hem2_bound else RUN_SLUG)
    record_run = not args.no_record
    rec = robot_sim.run_record_fields(REPO_ROOT) if record_run else {}
    if rec.get("dirty"):
        print("WARNING: a tree is dirty; the registry line will say dirty: true")
    t0 = time.time()
    maps_abs = REPO_ROOT / args.maps
    maps, meta = rm.load(maps_abs)
    code_hash = hashlib.sha256(json.dumps(rm.config_dict(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if meta.get("config_hash") != code_hash:
        raise SystemExit(f"{args.maps}: reach-map config hash {meta.get('config_hash')} != this code's {code_hash}")
    result = json.loads((REPO_ROOT / args.study).read_text())

    tables = lens_tables(maps)
    ctx = mp.get_context("spawn")
    if args.hem2_bound:
        cfg = hem2_config(meta, args.maps)
        with ctx.Pool(min(args.workers, len(LENS_ZONES)), initializer=_lens_init, initargs=(tables,)) as pool:
            res = pool.map(_hem2_task, list(LENS_ZONES), chunksize=1)
        doc = {"config": cfg, "zones": res, "search_hem2_map": search_hem2(result), "run_id": run_id if record_run else None}
        wall = time.time() - t0
        doc["wall_s"] = round(wall, 1)
        print(json.dumps(doc["zones"], indent=1))
        if not record_run:
            if args.out:
                os.makedirs(args.out, exist_ok=True)
                Path(args.out, "hem2_bound.json").write_text(json.dumps(doc, indent=1, default=float) + "\n")
            return 0
        log_dir = REPO_ROOT / "runs" / run_id
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "hem2_bound.json").write_text(json.dumps(doc, indent=1, default=float) + "\n")
        _record_hem2_line(run_id, now, rec, cfg, wall, doc, args.maps, args.supersedes)
        print(f"wrote runs/{run_id}/ and registry line {run_id}")
        return 0
    placement = load_placement(args.placement or st.PLACEMENT_PATH, study_run_id(args.study))  # check 4 reads none
    cfg = checks_config(meta, args.maps, *([Path(args.placement).resolve()] if args.placement else []))  # as loaded
    doc: dict = {"config": cfg}
    t1 = time.time()
    with ctx.Pool(args.workers, initializer=_lens_init, initargs=(tables,)) as pool:
        lens_raw = pool.map(_lens_task, lens_tasks(), chunksize=1)
    doc["lens"] = lens_table(lens_raw)
    doc["lens_wall_s"] = round(time.time() - t1, 1)
    print("lens done", doc["lens_wall_s"], "s", flush=True)
    park = np.array(result["park_q_rad"])
    doc["example"] = exact_example(maps, park)
    print(json.dumps(doc["example"], indent=1), flush=True)
    doc["frames"] = frames_check(placement)
    print(json.dumps(doc["frames"], indent=1), flush=True)
    raw = None
    if not args.skip_reverify:
        doc["reverify"], raw = reverify_published(maps, result, placement, args.workers)
        print(json.dumps({k: v for k, v in doc["reverify"].items()}, indent=1), flush=True)
    doc["study_verified_best"] = study_verified_best(result)
    wall = time.time() - t0
    doc["wall_s"] = round(wall, 1)
    doc["run_id"] = run_id if record_run else None
    if not record_run:
        if args.out:
            os.makedirs(args.out, exist_ok=True)
            Path(args.out, "checks.json").write_text(json.dumps(doc, indent=1, default=float) + "\n")
        return 0
    log_dir = REPO_ROOT / "runs" / run_id
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "checks.json").write_text(json.dumps(doc, indent=1, default=float) + "\n")
    if raw is not None:
        (log_dir / "verify_raw.json").write_text(json.dumps(raw, default=float) + "\n")
    _record_line(run_id, now, rec, cfg, wall, metrics_of(doc), args.maps)
    print(f"wrote runs/{run_id}/ and registry line {run_id}")
    return 0


def metrics_of(doc: dict) -> dict:
    lens = {}
    for t, zones in doc["lens"].items():
        for z, variants in zones.items():
            for v, scales in variants.items():
                for s, cell in scales.items():
                    lens[f"{t}|{z}|{v}|x{s}"] = {"both_corners_bound": cell["count_both_corners_bound"], "n": cell["n"]}
    m = {"lens_single_arm_hem_corner_samples": lens, "example": doc["example"], "frames": doc["frames"],
         "study_verified_best": doc["study_verified_best"]}
    if "reverify" in doc:
        m["reverify_published"] = {k: doc["reverify"][k] for k in ("policy", "summary_published", "summary_study", "items_changed")}
    return m


def hem2_config(maps_meta: dict, maps_path: str) -> dict:
    return {
        "source_run": STUDY_RUN_ID,
        "reach_maps": {"path": maps_path, "config_hash": maps_meta.get("config_hash")},
        "size": SIZE, "zones": LENS_ZONES, "policies": LENS_POLICIES, "keepout": "study (x0.9-1.1 swept over the zone, + 2 cm)",
        "step_m": LENS_STEP_M, "yaw_step_deg": LENS_YAW_STEP_DEG, "radius_m": LENS_RADIUS_M,
        "item": "hem2 on the maps (one arm per bottom corner, pick and place, either assignment); no arm-arm check; "
                "every other item ignored",
        "pairs": "any two distinct coverage rows; a row with itself when two legal poses whose pan axes are at least "
                 "search.min_base_distance apart share it",
    }


def search_hem2(result: dict) -> dict:
    """hem2 (full maps) at the search's own placement for the youth-XS rows of the zones checked here."""
    out = {}
    for r in result["comparisons"] + result["search"]:
        if r["size"] != SIZE or r.get("default_orientation") or abs(r.get("scale", 1.0) - 1.0) > 1e-12:
            continue
        z = (round(r["pos_range_m"], 6), round(r["yaw_range_deg"], 6))
        if any(abs(z[0] - a) < 1e-9 and abs(z[1] - b) < 1e-9 for a, b in LENS_ZONES):
            out[f"{r['policy']}|+-{z[0] * 100:g} cm, +-{z[1]:g} deg"] = {"hem2_map": r["coverage_map"]["hem2"],
                                                                        "hem2_eroded": r["coverage_eroded"]["hem2"]}
    return out


def _record_hem2_line(run_id: str, now: dt.datetime, rec: dict, cfg: dict, wall: float, doc: dict, maps_path: str,
                      supersedes: str | None = None) -> None:
    m = {}
    for z in doc["zones"]:
        zl = f"+-{z['zone'][0] * 100:g} cm, +-{z['zone'][1]:g} deg"
        for t, e in z["tables"].items():
            m[f"{t}|{zl}"] = {"hem2_bound_samples": e["bound"], "n": z["n"], "fraction": round(e["bound"] / z["n"], 4),
                              "self_pair_rows": e.get("self_pair_rows", 0),
                              **({"poses": e["poses"], "base_distance_ok": e["base_distance_ok"], "self_pair": e.get("self_pair", False)}
                                 if e["bound"] else {})}
    line = {
        "run_id": run_id, "date": now.isoformat(timespec="seconds"), "kind": "study", "phase": "A", "gate": None, **rec,
        **({"supersedes": supersedes} if supersedes else {}),
        "config_hash": hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "config": cfg, "seeds": [], "wall_time_s": round(wall, 1),
        "metrics": {"hem2_bound": m, "search_hem2_map": doc["search_hem2_map"]},
        "logs": [f"runs/{run_id}/hem2_bound.json", maps_path, f"runs/{STUDY_RUN_ID}/result.json"], "media": [],
        "notes": "Upper bound on the hem fold with both arms (hem2) on the reach maps: the best pair of legal base poses for "
                 "hem2 alone, per zone and policy, youth XS (placement study, decision 007).",
    }
    with (REPO_ROOT / "experiments" / "registry.jsonl").open("a") as f:
        f.write(json.dumps(line, separators=(",", ":")) + "\n")


def _record_line(run_id: str, now: dt.datetime, rec: dict, cfg: dict, wall: float, metrics: dict, maps_path: str) -> None:
    line = {
        "run_id": run_id,
        "date": now.isoformat(timespec="seconds"),
        "kind": "study",
        "phase": "A",
        "gate": None,
        **rec,
        "config_hash": hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "config": cfg,
        "seeds": [st.ve_seed()],
        "wall_time_s": round(wall, 1),
        "metrics": metrics,
        "logs": [f"runs/{run_id}/checks.json", f"runs/{run_id}/verify_raw.json", maps_path, f"runs/{STUDY_RUN_ID}/result.json"],
        "media": [],
        "notes": "Post-hoc checks of the placement study (decision 007): what closes the hem-fold lens (keep-out variants, "
                 "exact-IK example), the chosen policy re-verified at the published (rounded) poses, base clearance under "
                 "both Tier-1 squares; also copies the study's per-policy verified best (report 3.4).",
    }
    with (REPO_ROOT / "experiments" / "registry.jsonl").open("a") as f:
        f.write(json.dumps(line, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
