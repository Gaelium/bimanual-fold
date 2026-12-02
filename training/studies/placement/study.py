"""Arm placement study (spec 5.4, Gate A reachability; decision 007).

Pipeline (one registry run):
1. Reach maps of one arm for every grasp family (reach_map.py, all cores).
2. For every size candidate (decision 005, duplicates merged) and grasp
   policy (search.POLICIES): leximin search for two base poses on the
   eroded maps (search.py): a coarse pair search on the 81 corner-and-centre
   zone samples, then a local refinement on all 375 samples.
3. The study's choice of size and placement (choose()), put in the CANONICAL
   frame of decision 005 (origin at the nominal shirt centre, +y from the
   bases' midpoint toward the shirt centre), and checked with exact IK and
   collision checks on all 375 zone samples for each policy (verify.py).
4. runs/<run_id>/ (maps, raw verification, result.json), models/rig/placement.json
   and one experiments/registry.jsonl line.

Usage:
    python -m training.studies.placement.study                    # full run, recorded
    python -m training.studies.placement.study --maps X.npz --no-record   # development: reuse maps, print only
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
from dataclasses import asdict

import numpy as np

from tools import robot_sim
from tools.arm_model import REPO_ROOT
from training.garment import flat_shirt as fs
from training.garment.tier1 import Tier1Config, shirt_to_zone, tier1_zone
from training.kinematics.ik import IKConfig
from training.studies.placement import geometry as geo
from training.studies.placement import reach_map as rm
from training.studies.placement import search as se
from training.studies.placement import verify as ve

PLACEMENT_PATH = REPO_ROOT / "models" / "rig" / "placement.json"
POLICY_ORDER = ("top_down", "from_above", "with_scoop")
CAMERA_KEEPOUT_HALF_M = 0.15  # placeholder footprint 30 x 30 cm (spec 5.5 sets the real one)
CAMERA_KEEPOUT_GAP_M = 0.05


def size_options() -> dict[str, dict]:
    """Size candidates with identical geometry merged (BC3001 S equals Gildan 5000 S, decision 005)."""
    out: dict[str, dict] = {}
    for name, c in fs.size_candidates().items():
        dup = next((k for k, v in out.items() if v["params"] == c.params), None)
        if dup:
            out[dup]["aliases"].append(name)
        else:
            out[name] = {"params": c.params, "aliases": [], "source_url": c.source_url, "row": c.row}
    return out


_S: dict = {}


def _init_search(tables: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    _S["tables"] = tables


def _search_one(job: dict) -> dict:
    """Best pose pair for one size, policy and zone (job keys: size, params, policy, pos_range, yaw_range_deg)."""
    name, params, policy = job["size"], job["params"], job["policy"]
    t0 = time.time()
    config = Tier1Config(pos_range=job.get("pos_range", Tier1Config().pos_range),
                         yaw_range=math.radians(job.get("yaw_range_deg", math.degrees(Tier1Config().yaw_range))))
    samples = geo.zone_samples(config.pos_range, math.degrees(config.yaw_range))
    targets = geo.targets_zone(params, samples, config)
    items = geo.items()
    groups = se.objective_groups(items)
    fp = geo.base_footprint("left")
    pick_e, place_e = _S["tables"][policy]["eroded"]
    pick_f, place_f = _S["tables"][policy]["full"]
    poses = se.candidate_poses(params, config, fp, targets)
    if job.get("default_orientation"):
        # spec 1's default, collar away from the arms: both bases on the hem side of the nominal shirt centre
        poses = [p for p in poses if p.y <= -DEFAULT_SIDE_DEPTH_M]
    cm = coarse_mask_scaled(samples, config)
    bits, names = se.arm_item_bits(pick_e, place_e, poses, targets[cm], items)
    (a, b), counts, trace = se.coordinate_descent(bits, names, poses, fp, groups)
    valid, _ = se.make_validator(params, config, fp)
    pa, pb, key = se.refine(pick_e, place_e, poses[a], poses[b], targets, items, fp, valid)
    ev_e = se.evaluate_pair(pick_e, place_e, pa, pb, targets, items)
    ev_f = se.evaluate_pair(pick_f, place_f, pa, pb, targets, items)
    cov_e = {n: round(float(ev_e[n].mean()), 4) for n in items.names}
    cov_f = {n: round(float(ev_f[n].mean()), 4) for n in items.names}

    def worst(cov, keys):
        return min(cov[n] for n in keys)

    return {
        "size": name,
        "policy": policy,
        "hypothetical": job.get("hypothetical"),
        "default_orientation": bool(job.get("default_orientation")),
        "base_size": job.get("base_size", name),
        "scale": job.get("scale", 1.0),
        "pos_range_m": config.pos_range,
        "yaw_range_deg": round(math.degrees(config.yaw_range), 3),
        "pose_a": pa.as_list(),
        "pose_b": pb.as_list(),
        "n_candidate_poses": len(poses),
        "key_eroded": list(key) if key else None,
        "coverage_eroded": cov_e,
        "coverage_map": cov_f,
        "gate_a_worst_eroded": worst(cov_e, items.gate_a),
        "gate_a_worst_map": worst(cov_f, items.gate_a),
        "gate_a_relay_worst_eroded": worst(cov_e, items.gate_a_relay),
        "gate_a_relay_worst_map": worst(cov_f, items.gate_a_relay),
        "keypoints_worst_map": worst(cov_f, items.kp),
        "core_side_pairs_worst_map": worst(cov_f, items.core_side_pairs),
        "all_worst_map": min(cov_f.values()),
        "descent_trace": trace,
        "wall_s": round(time.time() - t0, 1),
    }


def coarse_mask_scaled(samples: list[geo.ZoneSample], config: Tier1Config) -> np.ndarray:
    """The 81 samples at the zone's corners and centre (positions and yaws at -max, 0, +max; every size)."""
    pr, yr = config.pos_range, math.degrees(config.yaw_range)
    pos = {round(-pr, 6), 0.0, round(pr, 6)}
    yaw = {round(-yr, 6), 0.0, round(yr, 6)}
    return np.array([round(s.dx, 6) in pos and round(s.dy, 6) in pos and round(math.degrees(s.dyaw), 6) in yaw
                     for s in samples])


def tables_for(maps: dict[str, rm.ReachMap]) -> dict:
    return {p: {"eroded": se.policy_tables(maps, p, True), "full": se.policy_tables(maps, p, False)} for p in POLICY_ORDER}


def choose(results: list[dict], sizes: dict[str, dict]) -> dict:
    """The study's size and placement choice (decision 007), from the searches on the frozen zone.

    1. Gate A strict: some size covers every Tier-1 keypoint and the hem fold
       with both arms at once (hem2) on every zone sample, top-down grasps,
       eroded maps -> the largest such size (flat span area), top_down.
    2. Gate A with the hem fold as either hem2 or the two-stage relay
       (hem_any), top-down -> the largest such size, top_down.
    3. The least relaxed policy (from_above, then with_scoop) under which some
       size covers Gate A's keypoints and hem_any everywhere -> the largest such size.
    4. Otherwise: with_scoop and the size with the best ranking key (ties: the
       larger size).
    Rules 2-4 leave Gate A's reachability failing as worded; placement.json is
    then PROVISIONAL and the study stops to ask Connor.
    """
    def area(n):
        w, l = fs.flat_span(sizes[n]["params"])
        return w * l

    frozen = [r for r in results if not r.get("hypothetical")]
    td = [r for r in frozen if r["policy"] == "top_down" and r["gate_a_worst_eroded"] >= 1.0]
    if td:
        return {"rule": 1, "size": max(td, key=lambda r: area(r["size"]))["size"], "policy": "top_down"}
    td = [r for r in frozen if r["policy"] == "top_down" and r["gate_a_relay_worst_eroded"] >= 1.0]
    if td:
        return {"rule": 2, "size": max(td, key=lambda r: area(r["size"]))["size"], "policy": "top_down"}
    for pol in POLICY_ORDER[1:]:
        ok = [r for r in frozen if r["policy"] == pol and r["gate_a_relay_worst_eroded"] >= 1.0]
        if ok:
            return {"rule": 3, "size": max(ok, key=lambda r: area(r["size"]))["size"], "policy": pol}
    cands = [r for r in frozen if r["policy"] == "with_scoop"]
    r = max(cands, key=lambda r: (tuple(r["key_eroded"] or ()), area(r["size"])))
    return {"rule": 4, "size": r["size"], "policy": "with_scoop"}


HYPOTHETICAL_SCALES = (0.5, 0.6, 0.7, 0.8, 0.9)  # x the smallest candidate (youth XS): what flat size would fit
HYPOTHETICAL_ZONES = ((0.04, 10.0), (0.02, 5.0), (0.0, 0.0))  # smaller Tier-1 zones (m, deg) at the smallest size


def hypothetical_jobs(sizes: dict[str, dict]) -> list[dict]:
    """Searches that answer 'what would pass': smaller shirts and smaller zones. Not candidates; map numbers only."""
    small = min(sizes, key=lambda n: np.prod(fs.flat_span(sizes[n]["params"])))
    base = sizes[small]["params"]
    jobs = []
    for k in HYPOTHETICAL_SCALES:
        for pol in POLICY_ORDER:
            jobs.append({"size": f"{small} x{k:g}", "params": base.scaled(k), "policy": pol, "base_size": small, "scale": k,
                         "hypothetical": f"shirt scaled x{k:g} (not a real garment)"})
    for pr, yr in HYPOTHETICAL_ZONES:
        for pol in POLICY_ORDER:
            jobs.append({"size": small, "params": base, "policy": pol, "pos_range": pr, "yaw_range_deg": yr,
                         "hypothetical": f"Tier-1 zone +-{pr * 100:g} cm, +-{yr:g} deg (the frozen zone is +-8 cm, +-20 deg)"})
    return jobs


FLANK_RADIUS_M = 0.15  # bases' midpoint this close to the shirt centre: the arms flank the shirt
DEFAULT_SIDE_DEPTH_M = FLANK_RADIUS_M  # default-orientation comparison: both bases at least this far on the hem side


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def layout_kind(pa: se.Pose, pb: se.Pose) -> str:
    """'one_side' when both bases are on one side of the shirt; 'flanking' when they face each other across it."""
    return "flanking" if math.hypot((pa.x + pb.x) / 2, (pa.y + pb.y) / 2) < FLANK_RADIUS_M else "one_side"


def canonicalize(pa: se.Pose, pb: se.Pose) -> tuple[float, se.Pose, se.Pose]:
    """Rotate the layout about the shirt centre into the canonical frame (decision 005's zone frame).

    one_side: the bases' midpoint goes onto -y, so +y points away from the arms.
    flanking: "away from the arms" is undefined; the base-to-base line goes onto the x axis, turned
    whichever way leaves the collar closer to +y.
    Returns (theta, pa', pb'): the shirt's nominal yaw in the new frame is theta.
    """
    mx, my = (pa.x + pb.x) / 2, (pa.y + pb.y) / 2
    if layout_kind(pa, pb) == "one_side":
        theta = _wrap(-math.pi / 2 - math.atan2(my, mx))
    else:
        phi = math.atan2(pb.y - pa.y, pb.x - pa.x)
        theta = min((_wrap(-phi), _wrap(math.pi - phi)), key=abs)
    c, s = math.cos(theta), math.sin(theta)

    def rot(p: se.Pose) -> se.Pose:
        return se.Pose(c * p.x - s * p.y, s * p.x + c * p.y, _wrap(p.yaw + theta))

    return theta, rot(pa), rot(pb)


def collar_direction(theta: float, layout: str = "one_side") -> str:
    """Where the collar (shirt +y) points, in words, for the canonical frame."""
    deg = math.degrees(theta)
    if layout == "flanking":
        return f"arms flank the shirt (one on each side); collar yaw {deg:+.1f} deg from +y, perpendicular to the base-to-base line"
    if abs(deg) <= 45:
        return f"away from the arms (collar yaw {deg:+.1f} deg from 'away')"
    if abs(deg) >= 135:
        return f"toward the arms (collar yaw {deg:+.1f} deg from 'away')"
    side = "to the arms' left" if deg > 0 else "to the arms' right"
    return f"sideways, {side} (collar yaw {deg:+.1f} deg from 'away')"


def camera_keepout(placement: ve.Placement, keepout: np.ndarray, grid: geo.Grid) -> list[list[float]]:
    """PLACEHOLDER: a 30 x 30 cm square on the far side of the shirt from the arms, clear of the shirt keep-out."""
    gx, gy = grid.centres()
    ymax = float(gy[keepout].max())
    cy = ymax + CAMERA_KEEPOUT_GAP_M + CAMERA_KEEPOUT_HALF_M
    h = CAMERA_KEEPOUT_HALF_M
    return [[-h, cy - h], [h, cy - h], [h, cy + h], [-h, cy + h]]


def run(maps: dict[str, rm.ReachMap], workers: int) -> dict:
    sizes = size_options()
    tables = tables_for(maps)
    jobs = [{"size": n, "params": s["params"], "policy": p} for n, s in sizes.items() for p in POLICY_ORDER]
    jobs += [{"size": n, "params": s["params"], "policy": p, "default_orientation": True,
              "hypothetical": f"default orientation: both bases at y <= -{DEFAULT_SIDE_DEPTH_M:g} m, the hem side (collar away from the arms)"}
             for n, s in sizes.items() for p in POLICY_ORDER]
    jobs += hypothetical_jobs(sizes)
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(min(workers, len(jobs)), initializer=_init_search, initargs=(tables,)) as pool:
        all_results = list(pool.imap(_search_one, jobs))
    search_wall = time.time() - t0
    results = [r for r in all_results if not r["hypothetical"]]
    comparisons = [r for r in all_results if r["hypothetical"]]
    choice = choose(results, sizes)
    name = choice["size"]
    params = sizes[name]["params"]
    park, park_info = ve.park_pose()
    verified = {}
    for pol in POLICY_ORDER:
        r = next(x for x in results if x["size"] == name and x["policy"] == pol)
        verified[pol] = verify_row(r, params, maps, park, workers)
    # Exact verification of the least relaxed hypothetical rows that pass on the maps (the options put to Connor).
    comparisons_verified = []
    for kind in ("scale", "zone"):
        rows = [c for c in comparisons if c["policy"] == "from_above" and not c["default_orientation"]
                and c["gate_a_relay_worst_eroded"] >= 1.0 and (c["scale"] != 1.0 if kind == "scale" else c["scale"] == 1.0)]
        if not rows:
            continue
        best = max(rows, key=lambda c: c["scale"] if kind == "scale" else c["pos_range_m"])
        row = {k: best[k] for k in ("size", "policy", "hypothetical", "scale", "pos_range_m", "yaw_range_deg")}
        try:
            v = verify_row(best, sizes[best["base_size"]]["params"].scaled(best["scale"]), maps, park, workers)
            v.pop("_raw")
            comparisons_verified.append({"row": row, **v})
        except Exception as e:  # a side result: record the failure, keep the run
            comparisons_verified.append({"row": row, "error": f"{type(e).__name__}: {e}"})
    return {"sizes": {k: {kk: vv for kk, vv in v.items() if kk != "params"} | {"params": asdict(v["params"])} for k, v in sizes.items()},
            "search": results, "comparisons": comparisons, "comparisons_verified": comparisons_verified,
            "search_wall_s": round(search_wall, 1), "choice": choice,
            "park_q_rad": [round(float(x), 6) for x in park], "park_info": park_info, "verified": verified}


def verify_row(r: dict, params: fs.ShirtParams, maps: dict[str, rm.ReachMap], park: np.ndarray, workers: int) -> dict:
    """Exact IK verification of one search result (its policy, size and zone) in the canonical frame."""
    pol = r["policy"]
    pa0 = se.Pose(*r["pose_a"][:2], math.radians(r["pose_a"][2]))
    pb0 = se.Pose(*r["pose_b"][:2], math.radians(r["pose_b"][2]))
    layout = layout_kind(pa0, pb0)
    theta, pa, pb = canonicalize(pa0, pb0)
    placement = ve.assign_sides(pa, pb)
    config = Tier1Config(nominal_yaw=theta, pos_range=r["pos_range_m"], yaw_range=math.radians(r["yaw_range_deg"]))
    samples = geo.zone_samples(config.pos_range, math.degrees(config.yaw_range))
    targets = geo.targets_zone(params, samples, config)
    t1 = time.time()
    raw = ve.verify(placement, park, maps, targets, pol, workers)
    summ = ve.summarize(raw, placement, maps, targets, pol, samples)
    return {
        "placement": {"left": placement.left.as_list(), "right": placement.right.as_list()},
        "nominal_shirt_yaw_deg": round(math.degrees(theta), 3),
        "layout": layout,
        "collar": collar_direction(theta, layout),
        "summary": summ,
        "wall_s": round(time.time() - t1, 1),
        "_raw": raw,
    }


def cross_policy(maps: dict[str, rm.ReachMap], out: dict, workers: int) -> tuple[dict, dict]:
    """The chosen placement re-verified under the other policies (same bases, same shirt pose): (summaries, raw)."""
    name = out["choice"]["size"]
    pol0 = out["choice"]["policy"]
    v0 = out["verified"][pol0]
    params = fs.ShirtParams(**out["sizes"][name]["params"])
    L, R = v0["placement"]["left"], v0["placement"]["right"]
    placement = ve.Placement(se.Pose(L[0], L[1], math.radians(L[2])), se.Pose(R[0], R[1], math.radians(R[2])))
    config = Tier1Config(nominal_yaw=math.radians(v0["nominal_shirt_yaw_deg"]))
    samples = geo.zone_samples()
    targets = geo.targets_zone(params, samples, config)
    park = np.array(out["park_q_rad"])
    res, raws = {}, {}
    for pol in POLICY_ORDER:
        if pol == pol0:
            res[pol], raws[pol] = v0["summary"], v0["_raw"]
            continue
        raw = ve.verify(placement, park, maps, targets, pol, workers)
        res[pol], raws[pol] = ve.summarize(raw, placement, maps, targets, pol, samples), raw
    return res, raws


def placement_json(out: dict, run_id: str | None, maps_meta: dict) -> dict:
    name = out["choice"]["size"]
    pol = out["choice"]["policy"]
    v = out["verified"][pol]
    params = fs.ShirtParams(**out["sizes"][name]["params"])
    theta = math.radians(v["nominal_shirt_yaw_deg"])
    config = Tier1Config(nominal_yaw=theta)
    fp = geo.base_footprint("left")
    zone = tier1_zone(params, config)
    keep = geo.shirt_keepout(params, config, se.SHIRT_CLEARANCE_M)
    L, R = v["placement"]["left"], v["placement"]["right"]
    placement = ve.Placement(se.Pose(L[0], L[1], math.radians(L[2])), se.Pose(R[0], R[1], math.radians(R[2])))
    tm = fs.target_metrics(params)
    lo, hi = fs.size_scale_range()
    gate_td = out["cross_policy"]["top_down"]
    verdict = "PASS" if gate_td["gate_a_items_all_covered"] else "FAIL"

    def r4(a):
        return [[round(float(x), 4) for x in p] for p in np.asarray(a)]

    def summary_short(s: dict) -> dict:
        return {
            "gate_a_items_all_covered": s["gate_a_items_all_covered"],
            "gate_a_worst_item": s["gate_a_worst_item"],
            "gate_a_worst_fraction": s["gate_a_worst_fraction"],
            "gate_a_relay_items_all_covered": s["gate_a_relay_items_all_covered"],
            "gate_a_relay_worst_item": s["gate_a_relay_worst_item"],
            "gate_a_relay_worst_fraction": s["gate_a_relay_worst_fraction"],
            "keypoints_worst_item": s["keypoints_worst_item"],
            "keypoints_worst_fraction": s["keypoints_worst_fraction"],
            "core_side_pairs_worst_fraction": s["core_side_pairs_worst_fraction"],
            "all_items_worst": s["all_items_worst"],
            "all_items_worst_fraction": s["all_items_worst_fraction"],
            "item_fraction": {k: e["fraction"] for k, e in s["items"].items()},
            "item_worst_reach_margin_m": {k: e.get("worst_reach_margin_m") for k, e in s["items"].items() if "worst_reach_margin_m" in e},
            "pos_err_mm": s["pos_err_mm"],
            "rot_err_mrad": s["rot_err_mrad"],
            "sigma_min_m_per_rad": s["sigma_min_m_per_rad"],
            "joint_margin_rad": s["joint_margin_rad"],
            "arm_arm_min_mm": s["arm_arm_min_mm"],
            "solutions_by_family": s["solutions_by_family"],
        }

    return {
        "schema_version": 1,
        "status": (
            "PROVISIONAL: Gate A reachability FAILS with top-down grasps for every size candidate and placement "
            "the study found (decision 007). Connor's answer to the stop question decides the final placement; "
            "do not set up the arms on this template before that."
            if verdict == "FAIL" else "Accepted (decision 007)"
        ),
        "run_id": run_id,
        "generated_by": "python -m training.studies.placement.study",
        "decision": "docs/decisions/007-arm-placement.md",
        "report": "docs/studies/placement.md",
        "units": {"length": "m", "angle": "deg"},
        "layout": v["layout"],
        "frame": (
            "Zone frame of decision 005 on the table plane (z = 0): origin at the nominal shirt centre (body centre, "
            "halfway between the HPS line and the hem, on the centre line); z up. "
            + ("+y points from the midpoint of the two arm bases toward the shirt centre ('away from the arms'); "
               "+x to the right seen from the arms."
               if v["layout"] == "one_side" else
               "The arms flank the shirt, so 'away from the arms' is undefined: +x runs from the left base toward the "
               "right base along the line through both pan axes, and +y is perpendicular to it on the side the collar "
               "points to.")
        ),
        "arms": {
            side: {
                "model": f"models/am-arm200-{side}/am-arm200-{side}.urdf",
                "base_xy": p[:2],
                "base_yaw_deg": p[2],
                "base_frame": "URDF base link frame: z = shoulder-pan axis, the arm points along its -y at q = 0",
                "park_q_rad": out["park_q_rad"],
            }
            for side, p in (("left", L), ("right", R))
        },
        "base_separation_m": round(math.hypot(L[0] - R[0], L[1] - R[1]), 4),
        "shirt": {
            "size_candidate": name,
            "same_geometry_as": out["sizes"][name]["aliases"],
            "source_url": out["sizes"][name]["source_url"],
            "source_row": out["sizes"][name]["row"],
            "params_m": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in asdict(params).items()},
            "flat_span_m": [round(tm["flat_span_width_m"], 4), round(tm["flat_span_length_m"], 4)],
            "size_scale_range": [lo, hi],
            "flat_span_m_at_scale": {f"{s:g}": [round(x, 4) for x in fs.flat_span(params.scaled(s))] for s in (lo, 1.0, hi)},
            "nominal_pose": {"x": 0.0, "y": 0.0, "yaw_deg": round(math.degrees(theta), 3)},
            "collar": v["collar"],
            "target_rect_m": [round(tm["target_width_m"], 4), round(tm["target_length_m"], 4)],
            "nominal_outline": r4(shirt_to_zone(fs.outline(params), 0.0, 0.0, theta)),
            "target_rect_polygon": r4(shirt_to_zone(fs.target_rect(params).polygon(), 0.0, 0.0, theta)),
        },
        "zone": {
            "position_range_m": config.pos_range,
            "yaw_range_deg": round(math.degrees(config.yaw_range), 3),
            "footprint_hull": r4(zone["footprint_hull"]),
            "bounds": [round(x, 4) for x in zone["bounds"]],
            "keepout_clearance_m": se.SHIRT_CLEARANCE_M,
            "samples": "dx, dy in {-8,-4,0,4,8} cm x dyaw in {-20,-10,0,10,20} deg x size scale in {0.9,1.0,1.1} (375, the 16 corners included)",
        },
        "base_footprint": {
            "source": "models/am-arm200-left/assets/left_Base.STL (the right base is byte-identical)",
            "contact_outline": r4(fp.contact_outline),
            "plan_hull": r4(fp.plan_hull),
            "mounting_holes": [
                {"centre": [round(h.centre[0], 5), round(h.centre[1], 5)], "diameter": round(h.diameter, 5),
                 "wall_depth": round(h.wall_depth, 5),
                 "top_recess_diameter": None if h.top_recess_diameter is None else round(h.top_recess_diameter, 5)}
                for h in fp.holes
            ],
            "plate_top_z": round(fp.plate_top_z, 5),
            "min_base_centre_distance_m": round(se.min_base_distance(fp), 4),
        },
        "camera_keepout_placeholder": {
            "polygon": camera_keepout(placement, keep, geo.Grid()),
            "note": "PLACEHOLDER only: the camera study (spec 5.5) sets the platform pose and footprint.",
        },
        "reach_maps": {"config_hash": maps_meta.get("config_hash"), "families": list(rm.FAMILIES)},
        "chosen_by": out["choice"],
        "reachability": {pol: summary_short(s) for pol, s in out["cross_policy"].items()},
        "gate_a_reachability": {
            "wording": "every Tier-1 keypoint reachable by at least one arm with a top-down grasp, the hem fold reachable by both arms (spec 5, Gate A)",
            "verdict": verdict,
            "reading": "top-down grasps only; hem fold = both arms at once, one bottom corner each, pick and place (hem2)",
            "worst_item": gate_td["gate_a_worst_item"],
            "worst_fraction": gate_td["gate_a_worst_fraction"],
            "keypoints_worst_item": gate_td["keypoints_worst_item"],
            "keypoints_worst_fraction": gate_td["keypoints_worst_fraction"],
            "relay_reading": {
                "reading": "as above, but the hem fold may also be the two-stage relay (hem_any)",
                "verdict": "PASS" if gate_td["gate_a_relay_items_all_covered"] else "FAIL",
                "worst_item": gate_td["gate_a_relay_worst_item"],
                "worst_fraction": gate_td["gate_a_relay_worst_fraction"],
            },
            "samples": 375,
        },
    }


def _record(run_id: str, now: dt.datetime, rec: dict, cfg: dict, wall: float, metrics: dict, notes: str) -> None:
    line = {
        "run_id": run_id,
        "date": now.isoformat(timespec="seconds"),
        "kind": "study",
        "phase": "A",
        "gate": None,
        **rec,
        "config_hash": hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "config": cfg,
        "seeds": [ve_seed()],
        "wall_time_s": round(wall, 1),
        "metrics": metrics,
        "logs": [f"runs/{run_id}/result.json", f"runs/{run_id}/reach_maps.npz", f"runs/{run_id}/verify_raw.json"],
        "media": [],
        "notes": notes,
    }
    with (REPO_ROOT / "experiments" / "registry.jsonl").open("a") as f:
        f.write(json.dumps(line, separators=(",", ":")) + "\n")


def ve_seed() -> int:
    return 20261202  # verify.verify default: picks which map-skipped targets are solved exhaustively (training range)


def study_config() -> dict:
    return {
        "reach_maps": rm.config_dict(),
        "policies": se.POLICIES,
        "search": {
            "pos_step_m": se.POS_STEP_M, "yaw_step_deg": se.YAW_STEP_DEG, "half_width_m": se.SEARCH_HALF_WIDTH_M,
            "base_clearance_m": se.BASE_CLEARANCE_M, "shirt_clearance_m": se.SHIRT_CLEARANCE_M,
            "coarse_samples": "positions and yaws at -max, 0, +max of the zone, every size scale (81)",
            "objective": "grouped leximin on the eroded maps: Gate A keypoints + hem_any, then core side pairs, then the total (search.py)",
            "seed_spacing_m": se.SEED_SPACING_M,
            "hypothetical_scales": HYPOTHETICAL_SCALES,
            "hypothetical_zones": HYPOTHETICAL_ZONES,
        },
        "zone_samples": {"pos_m": geo.POS_STEPS_M, "yaw_deg": geo.YAW_STEPS_DEG, "scale": geo.SCALE_STEPS},
        "items": geo.items().names,
        "verify": {"exhaustive_frac": 0.02, "seed": ve_seed(), "park_samples": ve.PARK_SAMPLES},
        "ik_config": asdict(IKConfig()),
        "size_candidates": list(size_options()),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--maps", help="reuse an .npz of reach maps (development only; implies --no-record)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--out", help="with --no-record: write result.json here")
    args = ap.parse_args(argv)
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + "-A-arm-placement"
    record = not (args.no_record or args.maps)
    rec = robot_sim.run_record_fields(REPO_ROOT) if record else {}
    t0 = time.time()
    cfg = study_config()
    if args.maps:
        maps, meta = rm.load(args.maps)
    else:
        maps, times = rm.compute_maps(list(rm.FAMILIES), args.workers)
        meta = {"config": cfg["reach_maps"], "families_computed": list(rm.FAMILIES), "wall_time_s": times["total_s"],
                "config_hash": hashlib.sha256(json.dumps(cfg["reach_maps"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()}
    out = run(maps, args.workers)
    out["cross_policy"], raw_chosen = cross_policy(maps, out, args.workers)
    wall = time.time() - t0
    raw = {"policy_best": {pol: v.pop("_raw") for pol, v in out["verified"].items()}, "chosen": raw_chosen}
    out["maps_meta"] = {k: v for k, v in meta.items() if k != "config"}
    out["map_cells_ok"] = {n: int(m.ok.sum()) for n, m in maps.items()}
    out["map_cells_solved"] = {n: int(m.solved.sum()) for n, m in maps.items()}
    out["map_radius_any_yaw_m"] = map_radii(maps)
    pj = placement_json(out, run_id if record else None, meta)
    metrics = {
        "choice": out["choice"],
        "gate_a_reachability": pj["gate_a_reachability"],
        "reachability": {p: {k: s[k] for k in ("gate_a_worst_item", "gate_a_worst_fraction", "gate_a_relay_worst_item",
                                                "gate_a_relay_worst_fraction", "keypoints_worst_item", "keypoints_worst_fraction",
                                                "core_side_pairs_worst_fraction", "all_items_worst", "all_items_worst_fraction")}
                         for p, s in pj["reachability"].items()},
        "search_best_map": {f"{r['size']}|{r['policy']}": {k: r[k] for k in ("gate_a_worst_map", "gate_a_relay_worst_map", "keypoints_worst_map",
                                                                            "core_side_pairs_worst_map")}
                            for r in out["search"]},
        "comparisons_map": {f"{r['hypothetical']}|{r['size']}|{r['policy']}": {k: r[k] for k in ("gate_a_worst_map", "gate_a_relay_worst_map",
                                                                                                "keypoints_worst_map", "core_side_pairs_worst_map")}
                            for r in out["comparisons"]},
        "comparisons_verified": {c["row"]["hypothetical"] + "|" + c["row"]["policy"]: {
            k: c["summary"][k] for k in ("gate_a_worst_item", "gate_a_worst_fraction", "gate_a_relay_worst_fraction",
                                         "keypoints_worst_fraction", "core_side_pairs_worst_fraction")}
            for c in out["comparisons_verified"] if "summary" in c},
        "base_separation_m": pj["base_separation_m"],
        "map_radius_any_yaw_m": out["map_radius_any_yaw_m"],
    }
    print(json.dumps(metrics, indent=1))
    if not record:
        if args.out:
            os.makedirs(args.out, exist_ok=True)
            with open(os.path.join(args.out, "result.json"), "w") as f:
                json.dump(out, f, indent=1, default=float)
            with open(os.path.join(args.out, "verify_raw.json"), "w") as f:
                json.dump(raw, f, default=float)
            with open(os.path.join(args.out, "placement.json"), "w") as f:
                json.dump(pj, f, indent=1)
        return 0
    log_dir = REPO_ROOT / "runs" / run_id
    log_dir.mkdir(parents=True, exist_ok=True)
    rm.save(log_dir / "reach_maps.npz", maps, meta)
    (log_dir / "result.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    (log_dir / "verify_raw.json").write_text(json.dumps(raw, default=float) + "\n")
    PLACEMENT_PATH.parent.mkdir(parents=True, exist_ok=True)
    PLACEMENT_PATH.write_text(json.dumps(pj, indent=1) + "\n")
    _record(run_id, now, rec, cfg, wall, metrics,
            "Arm placement study (spec 5.4): reach maps, leximin base-pose search per size and grasp policy, exact IK verification on 375 Tier-1 samples (decision 007).")
    print(f"wrote runs/{run_id}/, models/rig/placement.json and registry line {run_id}")
    return 0


def map_radii(maps: dict[str, rm.ReachMap]) -> dict:
    """Per family, the radial range (m) where at least one azimuth and yaw is reachable, and the azimuth span (deg) at 0.25 m."""
    out = {}
    for n, m in maps.items():
        a = m.any_yaw
        rows = np.flatnonzero(a.any(axis=1))
        i25 = rm.R_GRID_M.index(0.25)
        out[n] = {
            "r_range_m": [rm.R_GRID_M[rows[0]], rm.R_GRID_M[rows[-1]]] if len(rows) else None,
            "azimuth_cells_ok_at_0.25m": int(a[i25].sum()),
            "azimuth_cells_total": a.shape[1],
        }
    return out


if __name__ == "__main__":
    raise SystemExit(main())
