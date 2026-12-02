"""Arm placement study (spec 5.4, Gate A reachability; decisions 007 and 020).

Decision 020 (Connor, 2 Dec 2026) fixed what the first run (20261201-233049-A-arm-placement,
code e280b21, which searched every size candidate on spec 1's +-8 cm / +-20 deg zone) had to
choose: the shirt is Gildan 5000B youth XS (x0.9-1.1), the Tier-1 zone is +-2 cm / +-7.5 deg,
Gate A's "top-down grasp" is the from_above policy (top-down plus pinches tilted down to
45 deg) and its hem fold is both arms at once (hem2). This module now runs that study:

Pipeline (one registry run):
1. Reach maps of one arm for every grasp family (reach_map.py, all cores).
2. For the target size and each grasp policy (search.POLICIES): leximin
   search for two base poses on the eroded maps (search.py): a coarse pair
   search on the 81 corner-and-centre zone samples, then a local refinement
   on all 375 samples of the Tier-1 zone (tier1.py). Also the same search
   with both bases on the hem side (spec 1's default orientation; maps only).
3. The from_above search placement, put in the CANONICAL frame of decision
   005 (origin at the nominal shirt centre; for arms flanking the shirt, +x
   from the left base to the right one) and rounded to what placement.json
   and the template print, is checked with exact IK and collision checks on
   all 375 zone samples (verify.py). Gate A passes when every fold keypoint
   and hem2 are covered on every sample (exact IK; the eroded-map rule is
   conservative here, decision 007 section 3.8). If it fails, the placement
   that passed exact IK for this zone in run 20261202-015648-A-placement-frontier
   is verified too (FALLBACK), and both are reported. The chosen placement is
   also verified under top_down and with_scoop (information only), and each
   policy's own best placement is verified.
4. runs/<run_id>/ (maps, raw verification, result.json), models/rig/placement.json
   and one experiments/registry.jsonl line.

Runs registered before decision 020 reproduce from their pinned commits (their run/<run_id> tags).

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
TARGET_SIZE = "gildan_5000B_youth_XS"  # decision 020, section 3: the shirt stays youth XS
GATE_A_POLICY = "from_above"  # decision 020, section 2: Gate A's "top-down grasp"
# The placement that passed exact IK for decision 020's zone before this study was re-run (decision 020, Evidence):
# the frontier run's search placement of that cell. Verified only if the search's own placement fails exact IK.
FALLBACK = {"run_id": "20261202-015648-A-placement-frontier", "policy": "from_above", "cell": (0.02, 7.5)}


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
                         yaw_range=math.radians(job["yaw_range_deg"]) if "yaw_range_deg" in job else Tier1Config().yaw_range)
    samples = geo.zone_samples(config.pos_range, math.degrees(config.yaw_range))
    targets = geo.targets_zone(params, samples, config)
    items = geo.items()
    groups = se.objective_groups(items)
    fp = geo.base_footprint("left")
    pick_e, place_e = _S["tables"][policy]["eroded"]
    pick_f, place_f = _S["tables"][policy]["full"]
    hem_side = bool(job.get("default_orientation"))
    poses = se.candidate_poses(params, config, fp, targets)
    if hem_side:
        # spec 1's default, collar away from the arms: both bases on the hem side of the nominal shirt centre
        poses = [p for p in poses if on_hem_side(p)]
    cm = coarse_mask_scaled(samples, config)
    bits, names = se.arm_item_bits(pick_e, place_e, poses, targets[cm], items)
    (a, b), counts, trace = se.coordinate_descent(bits, names, poses, fp, groups)
    valid, _ = se.make_validator(params, config, fp)
    if hem_side:
        # The refinement keeps the rule too. Before PR #11's review it did not, and walked the bases back beside the
        # body (y = -0.08 m in run 20261202-100023-A-arm-placement), so those rows were no default-orientation result.
        clear_of_shirt = valid

        def valid(p: se.Pose) -> bool:
            return clear_of_shirt(p) and on_hem_side(p)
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


def choose(results: list[dict]) -> dict:
    """Decision 020: the target size (youth XS) and Gate A's policy (from_above); no choice is left to the study.

    Returns the rule, size and policy and whether that search row passes Gate A on the eroded maps (the
    study's map rule) and on the full maps. The verdict itself comes from exact IK (run()).
    """
    rows = [r for r in results if not r.get("hypothetical") and r["size"] == TARGET_SIZE and r["policy"] == GATE_A_POLICY]
    if len(rows) != 1:
        raise ValueError(f"expected one {TARGET_SIZE} / {GATE_A_POLICY} search row, got {len(rows)}")
    r = rows[0]
    return {"rule": "decision 020", "size": TARGET_SIZE, "policy": GATE_A_POLICY,
            "map_pass_eroded": bool(r["gate_a_worst_eroded"] >= 1.0), "map_pass_full": bool(r["gate_a_worst_map"] >= 1.0)}


# The stop-question rows of run 20261201-233049-A-arm-placement (section 3.6 of the report) are not searched any
# more: decision 020 answered that question. frontier.STUDY_RUN_ZONES keeps the zones that run searched.


def study_jobs(sizes: dict[str, dict]) -> list[dict]:
    """The searches of the decision 020 run: the target size under each policy on the Tier-1 zone, then the same
    with both bases on the hem side (spec 1's default orientation, collar away from the arms; maps only)."""
    params = sizes[TARGET_SIZE]["params"]
    jobs = [{"size": TARGET_SIZE, "params": params, "policy": p} for p in POLICY_ORDER]
    jobs += [{"size": TARGET_SIZE, "params": params, "policy": p, "default_orientation": True,
              "hypothetical": f"default orientation: both bases at y <= -{DEFAULT_SIDE_DEPTH_M:g} m, the hem side (collar away from the arms)"}
             for p in POLICY_ORDER]
    return jobs


FLANK_RADIUS_M = 0.15  # bases' midpoint this close to the shirt centre: the arms flank the shirt
DEFAULT_SIDE_DEPTH_M = FLANK_RADIUS_M  # default-orientation comparison: both bases at least this far on the hem side


def on_hem_side(p: se.Pose) -> bool:
    """The default-orientation comparison's rule for one base: pan axis at y <= -DEFAULT_SIDE_DEPTH_M (zone frame,
    collar toward +y). Both bases obeying it puts their midpoint at least FLANK_RADIUS_M from the shirt centre, so
    layout_kind() calls the pair 'one_side'."""
    return p.y <= -DEFAULT_SIDE_DEPTH_M + 1e-9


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


def run(maps: dict[str, rm.ReachMap], workers: int, fallback_frontier: str | os.PathLike | None = None) -> dict:
    sizes = size_options()
    tables = tables_for(maps)
    jobs = study_jobs(sizes)
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(min(workers, len(jobs)), initializer=_init_search, initargs=(tables,)) as pool:
        all_results = list(pool.imap(_search_one, jobs))
    search_wall = time.time() - t0
    results = [r for r in all_results if not r["hypothetical"]]
    comparisons = [r for r in all_results if r["hypothetical"]]
    choice = choose(results)
    params = sizes[TARGET_SIZE]["params"]
    park, park_info = ve.park_pose()
    verified = {}
    for pol in POLICY_ORDER:
        r = next(x for x in results if x["size"] == TARGET_SIZE and x["policy"] == pol)
        verified[pol] = verify_row(r, params, maps, park, workers, published=True)
    fallback = None
    if not verified[GATE_A_POLICY]["summary"]["gate_a_items_all_covered"]:
        rec = fallback_record(load_frontier(fallback_frontier))
        row = next(x for x in results if x["policy"] == GATE_A_POLICY)
        if [rec["pose_a"], rec["pose_b"]] == [row["pose_a"], row["pose_b"]]:
            # The same placement: only the rounding to the published poses differs, so re-check it as the frontier did
            # (unrounded). Reported, not chosen: the template could not print what passed.
            fallback = verify_row(rec, params, maps, park, workers, published=False) | {"record": rec, "same_as_search": True}
        else:
            fallback = verify_row(rec, params, maps, park, workers, published=True) | {"record": rec}
    chosen, source = pick_placement(verified[GATE_A_POLICY], fallback)
    choice = choice | {"placement_source": source, "gate_a_pass": bool(chosen["summary"]["gate_a_items_all_covered"])}
    return {"sizes": {k: {kk: vv for kk, vv in v.items() if kk != "params"} | {"params": asdict(v["params"])} for k, v in sizes.items()},
            "search": results, "comparisons": comparisons,
            "search_wall_s": round(search_wall, 1), "choice": choice,
            "park_q_rad": [round(float(x), 6) for x in park], "park_info": park_info, "verified": verified,
            "chosen": chosen, "fallback": fallback}


def pick_placement(search: dict, fallback: dict | None) -> tuple[dict, str]:
    """The search's placement if it passes Gate A (exact IK, published poses); else the fallback if that passes at
    its published poses (a different placement); else the search's, which then fails."""
    if search["summary"]["gate_a_items_all_covered"]:
        return search, "search"
    if fallback and not fallback.get("same_as_search") and fallback["published_poses"] \
            and fallback["summary"]["gate_a_items_all_covered"]:
        return fallback, "fallback"
    return search, "search"


def load_frontier(path: str | os.PathLike | None = None) -> dict:
    """frontier.json of FALLBACK's run: `path`, else runs/<run_id>/frontier.json (copy it from ../bimanual-fold-raw/runs/)."""
    p = path or REPO_ROOT / "runs" / FALLBACK["run_id"] / "frontier.json"
    doc = json.loads(open(p).read())
    if doc.get("run_id") != FALLBACK["run_id"]:
        raise ValueError(f"{p} is run {doc.get('run_id')!r}, not {FALLBACK['run_id']}")
    return doc


def fallback_record(frontier_doc: dict) -> dict:
    """FALLBACK's cell as a search row for verify_row: its recorded search-frame poses (exact IK passed there)."""
    d, t = FALLBACK["cell"]
    cell = next(c for c in frontier_doc["cells"] if c["policy"] == FALLBACK["policy"]
                and abs(c["d_m"] - d) < 1e-9 and abs(c["theta_deg"] - t) < 1e-9)
    ok = [v for v in frontier_doc.get("verified", []) if v["policy"] == FALLBACK["policy"]
          and abs(v["cell"][0] - d) < 1e-9 and abs(v["cell"][1] - t) < 1e-9]
    if not ok or not ok[0]["gate_a_pass"]:
        raise ValueError(f"{FALLBACK['run_id']} did not pass exact IK at {FALLBACK['policy']}:{d}:{t}")
    return {"size": TARGET_SIZE, "policy": FALLBACK["policy"], "pose_a": cell["pose_a"], "pose_b": cell["pose_b"],
            "pos_range_m": d, "yaw_range_deg": t, "source": f"{FALLBACK['run_id']} {FALLBACK['policy']}:{d * 100:g}:{t:g}"}


def verify_row(r: dict, params: fs.ShirtParams, maps: dict[str, rm.ReachMap], park: np.ndarray, workers: int,
               published: bool = False) -> dict:
    """Exact IK verification of one search result (its policy, size and zone) in the canonical frame.

    published: verify the poses exactly as placement.json and the template print them (base x, y to 0.1 mm,
    yaws and the shirt's nominal yaw to 0.001 deg) instead of the unrounded canonical poses.
    """
    pol = r["policy"]
    pa0 = se.Pose(*r["pose_a"][:2], math.radians(r["pose_a"][2]))
    pb0 = se.Pose(*r["pose_b"][:2], math.radians(r["pose_b"][2]))
    layout = layout_kind(pa0, pb0)
    theta, pa, pb = canonicalize(pa0, pb0)
    if published:
        pa, pb = (se.Pose(*p.as_list()[:2], math.radians(p.as_list()[2])) for p in (pa, pb))
        theta = math.radians(round(math.degrees(theta), 3))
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
        "zone": {"position_range_m": r["pos_range_m"], "yaw_range_deg": r["yaw_range_deg"]},
        "published_poses": published,
        "layout": layout,
        "collar": collar_direction(theta, layout),
        "summary": summ,
        "wall_s": round(time.time() - t1, 1),
        "_raw": raw,
    }


def chosen_setup(out: dict) -> tuple[ve.Placement, Tier1Config, fs.ShirtParams]:
    """The chosen placement, its Tier-1 config (canonical frame, its zone) and the shirt."""
    v = out["chosen"]
    L, R = v["placement"]["left"], v["placement"]["right"]
    placement = ve.Placement(se.Pose(L[0], L[1], math.radians(L[2])), se.Pose(R[0], R[1], math.radians(R[2])))
    config = Tier1Config(nominal_yaw=math.radians(v["nominal_shirt_yaw_deg"]), pos_range=v["zone"]["position_range_m"],
                         yaw_range=math.radians(v["zone"]["yaw_range_deg"]))
    params = fs.ShirtParams(**out["sizes"][out["choice"]["size"]]["params"])
    return placement, config, params


def cross_policy(maps: dict[str, rm.ReachMap], out: dict, workers: int) -> tuple[dict, dict]:
    """The chosen placement verified under every policy (same bases, same shirt pose and zone): (summaries, raw)."""
    pol0 = out["choice"]["policy"]
    v0 = out["chosen"]
    placement, config, params = chosen_setup(out)
    samples = geo.zone_samples(config.pos_range, math.degrees(config.yaw_range))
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


def zone_samples_text(pos_range: float, yaw_range_deg: float) -> str:
    """placement.json's description of the 375-sample grid of a zone."""
    def fmt(vals):
        return ",".join(f"{v:g}" for v in vals)

    return (f"dx, dy in {{{fmt(f * pos_range * 100 for f in geo.POS_FRACTIONS)}}} cm x dyaw in "
            f"{{{fmt(f * yaw_range_deg for f in geo.YAW_FRACTIONS)}}} deg x size scale in {{{fmt(geo.SCALE_STEPS)}}} "
            "(375, the 16 corners included)")


GATE_A_WORDING = ("every Tier-1 keypoint reachable by at least one arm with a top-down grasp, the hem fold reachable by "
                  "both arms (spec 5, Gate A)")
GATE_A_READING = ("decision 020: 'top-down grasp' = the from_above policy (a top-down pinch, or a pinch tilted 75, 60 or 45 deg "
                  "below the horizontal, for picks and places; no scoop); 'the hem fold reachable by both arms' = both arms "
                  "at once, one bottom corner each, pick and place, clear of each other (hem2); every fold keypoint and hem2 "
                  "on every sample, exact IK and collision checks (decision 006) at the published poses")


def placement_json(out: dict, run_id: str | None, maps_meta: dict) -> dict:
    name = out["choice"]["size"]
    v = out["chosen"]
    placement, config, params = chosen_setup(out)
    theta = config.nominal_yaw
    fp = geo.base_footprint("left")
    zone = tier1_zone(params, config)
    keep = geo.shirt_keepout(params, config, se.SHIRT_CLEARANCE_M)
    L, R = v["placement"]["left"], v["placement"]["right"]
    tm = fs.target_metrics(params)
    lo, hi = fs.size_scale_range()
    gate = out["cross_policy"][GATE_A_POLICY]
    gate_td = out["cross_policy"]["top_down"]
    verdict = "PASS" if gate["gate_a_items_all_covered"] else "FAIL"
    hulls = [geo.transform(fp.plan_hull, p.x, p.y, p.yaw) for p in (placement.left, placement.right)]
    clear_canon = geo.swept_clearance(params, theta, 0.0, hulls, pos_range=config.pos_range, yaw_range=config.yaw_range)
    clear_shirt = geo.swept_clearance(params, theta, theta, hulls, pos_range=config.pos_range, yaw_range=config.yaw_range)
    yr_deg = round(math.degrees(config.yaw_range), 3)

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
            "side_folds_worst_fraction": s["side_folds_worst_fraction"],
            "all_items_worst": s["all_items_worst"],
            "all_items_worst_fraction": s["all_items_worst_fraction"],
            "item_fraction": {k: e["fraction"] for k, e in s["items"].items()},
            "item_worst_reach_margin_m": {k: e.get("worst_reach_margin_m") for k, e in s["items"].items() if "worst_reach_margin_m" in e},
            "pos_err_mm": s["pos_err_mm"],
            "rot_err_mrad": s["rot_err_mrad"],
            "sigma_min_m_per_rad": s["sigma_min_m_per_rad"],
            "joint_margin_rad": s["joint_margin_rad"],
            "arm_arm_min_mm": s["arm_arm_min_mm"],
            "hem2_arm_arm_min_mm": s["hem2_arm_arm_min_mm"],
            "side2_arm_arm_min_mm": s["side2_arm_arm_min_mm"],
            "table_min_mm": s["table_min_mm"],
            "solutions_by_family": s["solutions_by_family"],
        }

    status = (
        "Accepted (decisions 007 and 020): Gate A's reachability check passes with exact IK on all 375 samples of the "
        f"Tier-1 zone (+-{config.pos_range * 100:g} cm, +-{yr_deg:g} deg). The camera keep-out is a placeholder until the "
        "camera study (spec 5.5)."
        if verdict == "PASS" else
        "PROVISIONAL: Gate A's reachability check FAILS with exact IK on decision 020's Tier-1 zone (from_above grasps, "
        "hem fold with both arms at once). The run stops and asks Connor (decision 020, 'What would reverse it'); "
        "do not set up the arms on this template."
    )
    sides = {side: {"one_arm_per_step": gate["items"][f"side:{side}"]["fraction"],
                    "both_arms_at_once": gate["items"].get(f"side2:{side}", {}).get("fraction"),
                    "pairs": {k: gate["items"][k]["fraction"] for k in gate["items"] if k.startswith(f"pair:{side}_side:")}}
             for side in ("left", "right")}
    return {
        "schema_version": 2,
        "status": status,
        "run_id": run_id,
        "generated_by": "python -m training.studies.placement.study",
        "decision": "docs/decisions/007-arm-placement.md",
        "zone_decision": "docs/decisions/020-connor-answers-gate-a.md",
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
            "params_m": {k: (round(x, 5) if isinstance(x, float) else x) for k, x in asdict(params).items()},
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
            "yaw_range_deg": yr_deg,
            "decision": "docs/decisions/020-connor-answers-gate-a.md",
            "footprint_hull": r4(zone["footprint_hull"]),
            "bounds": [round(x, 4) for x in zone["bounds"]],
            "keepout_clearance_m": se.SHIRT_CLEARANCE_M,
            "samples": zone_samples_text(config.pos_range, yr_deg),
        },
        "base_clearance_to_shirt_m": {
            "method": "exact polygon distance from each base's plan hull to the shirt over the Tier-1 sweep (sizes x0.9-1.1, "
                      "yaw sampled in 401 steps); required: keepout_clearance_m",
            "canonical_square": {"left": clear_canon[0], "right": clear_canon[1]},
            "shirt_aligned_square": {"left": clear_shirt[0], "right": clear_shirt[1]},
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
        "side_folds": {"policy": GATE_A_POLICY, **sides,
                       "both_side_folds": gate["items"]["sides"]["fraction"],
                       "all_three_folds": gate["items"]["three_folds"]["fraction"],
                       "note": "Not a Gate A item. one_arm_per_step: the side's hem-corner and shoulder pairs (pick and "
                               "place) each by some arm; both_arms_at_once: one arm per pair, clear of each other; "
                               "all_three_folds: both side folds one arm per step, and hem2, on the same sample."},
        "gate_a_reachability": {
            "wording": GATE_A_WORDING,
            "reading": GATE_A_READING,
            "policy": GATE_A_POLICY,
            "method": "exact IK",
            "verdict": verdict,
            "worst_item": gate["gate_a_worst_item"],
            "worst_fraction": gate["gate_a_worst_fraction"],
            "keypoints_worst_item": gate["keypoints_worst_item"],
            "keypoints_worst_fraction": gate["keypoints_worst_fraction"],
            "hem2_fraction": gate["items"]["hem2"]["fraction"],
            "placement_source": out["choice"].get("placement_source"),
            "map_rule": {"eroded_maps_pass": out["choice"]["map_pass_eroded"], "full_maps_pass": out["choice"]["map_pass_full"],
                         "note": "the study's search-time rule on the reach maps; conservative here (report 3.8), not the verdict"},
            "relay_reading": {
                "reading": "as above, but the hem fold may also be the two-stage relay (hem_any)",
                "verdict": "PASS" if gate["gate_a_relay_items_all_covered"] else "FAIL",
                "worst_item": gate["gate_a_relay_worst_item"],
                "worst_fraction": gate["gate_a_relay_worst_fraction"],
            },
            "top_down_only": {
                "reading": "spec 5's words taken literally: top-down grasps only (information; decision 020 reads them as from_above)",
                "verdict": "PASS" if gate_td["gate_a_items_all_covered"] else "FAIL",
                "worst_item": gate_td["gate_a_worst_item"],
                "worst_fraction": gate_td["gate_a_worst_fraction"],
            },
            "samples": gate["items"]["hem2"]["n"],
        },
    }


def _record(run_id: str, now: dt.datetime, rec: dict, cfg: dict, wall: float, metrics: dict, notes: str,
            supersedes: str | None = None) -> None:
    line = {
        "run_id": run_id,
        "date": now.isoformat(timespec="seconds"),
        "kind": "study",
        "phase": "A",
        "gate": None if rec.get("dirty") else "A-reachability",  # dirty runs never decide a gate (experiments/README.md)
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
    if supersedes:
        line["supersedes"] = supersedes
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
            "default_orientation_depth_m": DEFAULT_SIDE_DEPTH_M,
            "default_orientation_rule": "both bases at y <= -depth (zone frame), in the candidate grid and in the refinement",
        },
        "tier1_zone": {"position_range_m": Tier1Config().pos_range, "yaw_range_deg": round(math.degrees(Tier1Config().yaw_range), 6),
                       "decision": "020"},
        "zone_samples": {"pos_fraction": list(geo.POS_FRACTIONS), "yaw_fraction": list(geo.YAW_FRACTIONS), "scale": geo.SCALE_STEPS},
        "items": geo.items().names,
        "size": TARGET_SIZE,
        "gate_a": {"policy": GATE_A_POLICY, "items": "every fold keypoint and hem2 on all 375 samples, exact IK at the published poses",
                   "fallback": {"run_id": FALLBACK["run_id"], "policy": FALLBACK["policy"], "cell": list(FALLBACK["cell"])}},
        "verify": {"exhaustive_frac": 0.02, "seed": ve_seed(), "park_samples": ve.PARK_SAMPLES, "published_poses": True,
                   "two_arm_checks": ["hem2", "side2:left", "side2:right"]},
        "ik_config": asdict(IKConfig()),
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--maps", help="reuse an .npz of reach maps (development only; implies --no-record)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--out", help="with --no-record: write result.json here")
    ap.add_argument("--fallback-frontier", help=f"frontier.json of {FALLBACK['run_id']} (default: runs/<that run>/frontier.json); "
                                                "read only if the search's placement fails exact IK")
    ap.add_argument("--supersedes", metavar="RUN_ID", help="the earlier run this recorded run corrects (experiments/README.md)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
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
    out = run(maps, args.workers, args.fallback_frontier)
    out["cross_policy"], raw_chosen = cross_policy(maps, out, args.workers)
    wall = time.time() - t0
    raw = {"policy_best": {pol: v.pop("_raw") for pol, v in out["verified"].items()}, "chosen": raw_chosen}
    if out["fallback"] and "_raw" in out["fallback"]:
        raw["fallback"] = out["fallback"].pop("_raw")
    out["chosen"].pop("_raw", None)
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
        "policy_best_verified": {pol: {"placement": v["placement"], "nominal_shirt_yaw_deg": v["nominal_shirt_yaw_deg"],
                                       **{k: v["summary"][k] for k in ("gate_a_items_all_covered", "gate_a_worst_item", "gate_a_worst_fraction",
                                                                       "keypoints_worst_fraction", "core_side_pairs_worst_fraction",
                                                                       "side_folds_worst_fraction")},
                                       "hem2": v["summary"]["items"]["hem2"]["fraction"]}
                                 for pol, v in out["verified"].items()},
        "fallback": (None if out["fallback"] is None else
                     {"placement": out["fallback"]["placement"], "source": out["fallback"]["record"]["source"],
                      "same_as_search": bool(out["fallback"].get("same_as_search")),
                      "published_poses": out["fallback"]["published_poses"],
                      "gate_a_items_all_covered": out["fallback"]["summary"]["gate_a_items_all_covered"],
                      "gate_a_worst_item": out["fallback"]["summary"]["gate_a_worst_item"],
                      "gate_a_worst_fraction": out["fallback"]["summary"]["gate_a_worst_fraction"]}),
        "side_folds": pj["side_folds"],
        "base_clearance_to_shirt_m": pj["base_clearance_to_shirt_m"],
        "placement": {side: [*a["base_xy"], a["base_yaw_deg"]] for side, a in pj["arms"].items()},
        "nominal_shirt_yaw_deg": pj["shirt"]["nominal_pose"]["yaw_deg"],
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
            "Arm placement study on decision 020's Tier-1 zone (+-2 cm, +-7.5 deg), youth XS x0.9-1.1: reach maps, leximin base-pose "
            "search per grasp policy, Gate A by exact IK (from_above, hem2) on 375 samples at the published poses (decisions 007, 020).",
            supersedes=args.supersedes)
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
