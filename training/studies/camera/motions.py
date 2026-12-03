"""Fold motions from the placement study's verified IK solutions, checked against the camera platform (decision 008).

Source: runs/<placement run>/verify_raw.json, policy `from_above` (decision
020's reading), every zone sample. For each arm and each pick-and-place pair
of the three folds whose pick and place were both solved for that arm, the
motion is the joint-space waypoint sequence

    park -> above pick -> pick -> above pick -> above place -> place -> above place -> park

with the other arm at its park pose; the hem fold with both arms at once
(hem2, when the placement study verified it) moves both arms through the same
sequence together. "Above" is the same grasp orientation lifted straight up
by the first of APPROACH_LIFTS_M that the arm reaches (DLS IK warm-started
from the solution below, with ABOVE_IK_RESTARTS restarts; many from_above
solutions sit at the edge of reach, where a 5 cm lift is out of reach); if
none is reachable, "above" is the grasp itself and the arm moves straight
there in joint space. These lifts are priors for the executor's, which
Phase D sets. Waypoints are joined by straight joint-space
segments, sampled with decision 006's sweep bound (no geom point moves more
than 10 mm between samples), and every sample is checked for:

- platform: the distance from every arm box to every platform keep-out box
  (platform_distance: exact below PLATFORM_EXACT_BELOW_M, a lower bound
  above it); required >= PLATFORM_CLEARANCE_M;
- table and other arm: decision 006's rules (5 mm, 10 mm), the scoop fin
  never allowed (from_above has no scoop).

Self-collision (the placement study's voxelized CAD check, ~7 ms a call)
runs at every sample of the two segments that touch the park pose (park ->
above pick, above place -> park) on a subset of the zone samples: every
SELF_COLLISION_STRIDE-th one (16 is coprime with the 5 yaws and 5 offsets of
geometry.zone_samples, so the subset spans them) plus the nominal pose. The
other segments, and the other samples, are checked for self-collision at
their endpoints only (by the placement study).
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
from pathlib import Path

import numpy as np

from training.kinematics.collision import CollisionChecker
from training.kinematics.ik import ArmIK, IKConfig
from training.kinematics.rig import ArmPlacement, compose_rig
from training.studies.placement import geometry as geo

APPROACH_LIFTS_M = (0.05, 0.03, 0.015)
SELF_COLLISION_STRIDE = 16
PARK_SEGMENTS = (0, 6)  # park -> above pick, above place -> park (indices into SEGMENTS)
ABOVE_IK_RESTARTS = 3
PLATFORM_CLEARANCE_M = 0.03
PLATFORM_EXACT_BELOW_M = 0.05
POLICY = "from_above"


def fold_pairs() -> dict[str, tuple[int, int]]:
    """The three folds' pick-and-place pairs (geometry.items()), by item name."""
    return geo.items().pair


def load_verified(run_dir: Path) -> list[dict]:
    return json.loads((run_dir / "verify_raw.json").read_text())["chosen"][POLICY]


_W: dict = {}


def _init(placement: dict, parks: dict[str, np.ndarray], boxes: list) -> None:
    arms = [ArmPlacement(s, (a["base_xy"][0], a["base_xy"][1], 0.0), math.radians(a["base_yaw_deg"]))
            for s, a in placement["arms"].items()]
    rig = compose_rig(arms, "box")
    _W["rig"] = rig
    _W["cc"] = CollisionChecker(rig)
    _W["ik"] = {f"{s}_": ArmIK(rig.model, f"{s}_", config=IKConfig(n_restarts=ABOVE_IK_RESTARTS)) for s in placement["arms"]}
    _W["park"] = {f"{s}_": np.asarray(q, float) for s, q in parks.items()}
    _W["boxes"] = [(np.array(b.centre), np.array(b.R), np.array(b.half), float(np.linalg.norm(b.half))) for b in boxes]
    cc = _W["cc"]
    _W["geoms"] = np.array([g for p in cc.prefixes for g in cc.arm_geoms[p]])
    _W["self"] = None  # the voxelized self-collision check, built on first use (rm.SelfCollision takes ~2.5 s)


def self_collision_samples(n_samples: int, nominal: int) -> set[int]:
    """Zone samples whose park segments get the self-collision check (module docstring)."""
    return set(range(0, n_samples, SELF_COLLISION_STRIDE)) | {nominal}


def nominal_sample_index(placement: dict) -> int:
    """Index of the nominal pose (no offset, no yaw, scale 1) in geometry.zone_samples' order (verify_raw.json's)."""
    z = placement["zone"]
    samples = geo.zone_samples(z["position_range_m"], z["yaw_range_deg"])
    return next(k for k, s in enumerate(samples) if s.dx == 0 and s.dy == 0 and s.dyaw == 0 and s.scale == 1.0)


def _above(prefix: str, q: np.ndarray) -> tuple[np.ndarray, float]:
    """(joint values, lift) of the first reachable lift of the grasp at q; (q, 0.0) if none is."""
    ik: ArmIK = _W["ik"][prefix]
    p, r = ik.fk(q)
    for lift in APPROACH_LIFTS_M:
        res = ik.solve(p + np.array([0.0, 0.0, lift]), r, q_init=q)
        if res.success:
            return res.q, lift
    return np.asarray(q, float), 0.0


def platform_distance() -> float:
    """Smallest distance from any arm box to any platform box at the checker's current state.

    Per pair, the exact distance from the arm box's bounding-sphere centre to the platform box minus the sphere's
    radius, a lower bound on the box-box distance; the exact box-box distance replaces it where that bound is under
    PLATFORM_EXACT_BELOW_M. So the value is exact when small and a lower bound otherwise.
    """
    from training.kinematics.collision import box_box_distance

    cc: CollisionChecker = _W["cc"]
    m, d = cc.model, cc.data
    g = _W["geoms"]
    best = math.inf
    for c, R, h, _ in _W["boxes"]:
        local = (d.geom_xpos[g] - c) @ R  # centres in the platform box's frame
        outside = np.maximum(np.abs(local) - h, 0.0)
        lb = np.linalg.norm(outside, axis=1) - m.geom_rbound[g]
        for i in np.flatnonzero(lb < PLATFORM_EXACT_BELOW_M):
            gi = int(g[i])
            lb[i] = box_box_distance(d.geom_xpos[gi], d.geom_xmat[gi].reshape(3, 3), m.geom_size[gi], c, R, h)
        best = min(best, float(lb.min()))
    return best


def check_motion(waypoints: list[dict[str, np.ndarray]], self_check: bool = False) -> dict:
    """Sweep-bounded check of one motion (module docstring); self_check adds self-collision on the park segments."""
    cc: CollisionChecker = _W["cc"]
    samples = cc.trajectory_samples(waypoints)
    min_plat, min_aa, min_tb = math.inf, math.inf, math.inf
    first_bad = None
    self_checked = self_hits = 0
    if self_check and _W.get("self") is None:
        from training.studies.placement import reach_map as rm

        _W["self"] = rm.SelfCollision("left")  # both arms are the same build (decision 002)
    for idx, (seg, q) in enumerate(samples):
        cc.set_config(q)
        aa = cc.arm_arm_now()
        tb = cc.arm_table_now()
        pd = platform_distance()
        sc_bad = False
        if self_check and seg in PARK_SEGMENTS:
            for qa in q.values():
                self_checked += 1
                if not _W["self"].free(qa[:6]):
                    sc_bad = True
                    self_hits += 1
        min_plat, min_aa, min_tb = min(min_plat, pd), min(min_aa, aa.min_distance), min(min_tb, tb.min_distance)
        if first_bad is None and (not aa.ok or not tb.ok or pd < PLATFORM_CLEARANCE_M or sc_bad):
            first_bad = {"segment": seg, "arm_arm": not aa.ok, "table": not tb.ok, "platform": pd < PLATFORM_CLEARANCE_M,
                         "self_collision": sc_bad}
    return {"ok": first_bad is None, "samples": len(samples), "min_platform_m": min_plat, "min_arm_arm_m": float(min_aa),
            "min_table_m": float(min_tb), "first_bad": first_bad, "self_checked": self_checked, "self_hits": self_hits}


SEGMENTS = ("park->above pick", "above pick->pick", "pick->above pick", "above pick->above place", "above place->place",
            "place->above place", "above place->park")


def _sequence(prefix: str, q_pick: np.ndarray, q_place: np.ndarray) -> tuple[list[np.ndarray], list[float]]:
    a1, l1 = _above(prefix, q_pick)
    a2, l2 = _above(prefix, q_place)
    park = _W["park"][prefix]
    return [park, a1, q_pick, a1, a2, q_place, a2, park], [l1, l2]


def _motions_of_sample(args: tuple[int, dict, bool]) -> list[dict]:
    k, rec, self_check = args
    out = []
    pairs = fold_pairs()
    for prefix in ("left_", "right_"):
        other = "right_" if prefix == "left_" else "left_"
        sols = rec["arms"][prefix]
        for name, (i_pick, i_place) in pairs.items():
            a, b = sols[i_pick], sols[i_place]
            if not (a.get("ok") and b.get("ok")):
                continue
            seq, lifts = _sequence(prefix, np.array(a["q"]), np.array(b["q"]))
            wps = [{prefix: q, other: _W["park"][other]} for q in seq]
            out.append({"sample": k, "item": name, "arms": [prefix], "lifts_m": lifts, **check_motion(wps, self_check)})
    # The hem fold with both arms at once, as the placement study verified it (left arm on the left corner).
    hem = rec.get("hem2", {}).get("left_BL+right_BR", {})
    if hem.get("ok"):
        (bl, blp), (br, brp) = geo.items().hem2
        L, R = rec["arms"]["left_"], rec["arms"]["right_"]
        if L[bl].get("ok") and L[blp].get("ok") and R[br].get("ok") and R[brp].get("ok"):
            sl, ll = _sequence("left_", np.array(L[bl]["q"]), np.array(L[blp]["q"]))
            sr, lr = _sequence("right_", np.array(R[br]["q"]), np.array(R[brp]["q"]))
            out.append({"sample": k, "item": "hem2", "arms": ["left_", "right_"], "lifts_m": ll + lr,
                        **check_motion([{"left_": a, "right_": b} for a, b in zip(sl, sr)], self_check)})
    return out


def run(run_dir: Path, placement: dict, parks: dict[str, np.ndarray], boxes: list, workers: int) -> list[dict]:
    recs = load_verified(run_dir)
    selfs = self_collision_samples(len(recs), nominal_sample_index(placement))
    if any(r.get("sample", k) != k for k, r in enumerate(recs)):
        raise ValueError("verify_raw.json's records are not in zone-sample order")
    args = [(k, r, k in selfs) for k, r in enumerate(recs)]
    if workers <= 1:
        _init(placement, parks, boxes)
        return [m for a in args for m in _motions_of_sample(a)]
    with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(placement, parks, boxes)) as pool:
        return [m for ms in pool.imap(_motions_of_sample, args, chunksize=4) for m in ms]


def summarize(motions: list[dict]) -> dict:
    bad = [m for m in motions if not m["ok"]]
    by_seg: dict[str, int] = {}
    by_kind = {"arm_arm": 0, "table": 0, "platform": 0, "self_collision": 0}
    for m in bad:
        fb = m["first_bad"]
        by_seg[SEGMENTS[fb["segment"]]] = by_seg.get(SEGMENTS[fb["segment"]], 0) + 1
        for k in by_kind:
            by_kind[k] += int(fb.get(k, False))
    by_item: dict[str, list[int]] = {}
    for m in motions:
        t = by_item.setdefault(m["item"], [0, 0])
        t[0] += 1
        t[1] += int(bool(m["ok"]))
    lifts = [x for m in motions for x in m["lifts_m"]]
    return {
        "motions": len(motions),
        "clear": len(motions) - len(bad),
        "clear_fraction": round((len(motions) - len(bad)) / max(1, len(motions)), 4),
        "samples_checked": int(sum(m["samples"] for m in motions)),
        # platform_distance's minimum: exact below PLATFORM_EXACT_BELOW_M, a lower bound on the closest approach above it
        "min_platform_clearance_m": round(min((m["min_platform_m"] for m in motions), default=math.inf), 4),
        "min_arm_arm_m": round(min((m["min_arm_arm_m"] for m in motions), default=math.inf), 4),
        "min_table_m": round(min((m["min_table_m"] for m in motions), default=math.inf), 4),
        "first_failure_by_segment": by_seg,
        "first_failure_by_kind": by_kind,
        "platform_violations": by_kind["platform"],
        "self_collision_park_segments": {
            "zone_samples": sorted({m["sample"] for m in motions if m.get("self_checked")}),
            "motions": sum(1 for m in motions if m.get("self_checked")),
            "arm_configurations_checked": int(sum(m.get("self_checked", 0) for m in motions)),
            "hits": int(sum(m.get("self_hits", 0) for m in motions)),
        },
        "approach_lifts_used": {f"{lift:g}": lifts.count(lift) for lift in (*APPROACH_LIFTS_M, 0.0)},
        "by_item": {k: {"motions": v[0], "clear": v[1]} for k, v in sorted(by_item.items())},
    }
