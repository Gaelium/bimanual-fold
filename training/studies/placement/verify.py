"""Exact IK verification of one placement (placement study, decision 007).

Both arms stand at their base poses in one native rig with the table
(training.kinematics.rig). For every zone sample, every target and each arm,
the frozen DLS IK (decision 006) solves the grasp in the policy's families,
in order (top-down first, then the 75/60/45 deg tilted pinches, then the
scoop), trying the yaws the reach map marks reachable around the target's
cell (its 3 x 3 neighbourhood) best-first. A solution is accepted only if,
with the OTHER arm at its park pose:

- arm-table passes (box colliders; only the scoop fin may touch, >= -3 mm);
- arm-arm passes (>= 10 mm between any geoms of the two arms, bases included);
- the arm is free of self-collision on its CAD meshes (reach_map.SelfCollision).

A target the map marks unreachable in the whole neighbourhood is not solved
(`map_skip`); a seeded sample of those is solved exhaustively (all 24 yaws,
every family of the policy) to measure how often the map is wrong.

The hem fold (hem2) is checked with both arms at once: one arm at its
left-corner pick solution and the other at its right-corner pick solution
must clear each other (arm-arm), and the same at the two place points; if
the single-arm solutions collide, the second arm is re-solved with the first
held in place.

Each side fold's two core pairs (that side's hem corner and its shoulder,
each picked and laid across the fold line) are checked the same way with
both arms at once (side2:<side>, one arm per pair, either assignment).
summarize() also reports each side fold with one arm per step
(side:<side>: each core pair by some arm), both side folds (sides) and all
three folds (three_folds: both side folds and hem2) on the same start.
"""

from __future__ import annotations

import math
import multiprocessing as mp
from dataclasses import dataclass

import numpy as np

from training.kinematics import grasp
from training.kinematics.collision import CollisionChecker
from training.kinematics.ik import ArmIK
from training.kinematics.rig import ArmPlacement, compose_rig
from training.studies.placement import geometry as geo
from training.studies.placement import reach_map as rm
from training.studies.placement.search import Pose, policy_families

PARK_SAMPLES = 4096


@dataclass(frozen=True)
class Placement:
    left: Pose
    right: Pose

    def arms(self) -> list[ArmPlacement]:
        return [
            ArmPlacement("left", (self.left.x, self.left.y, 0.0), self.left.yaw),
            ArmPlacement("right", (self.right.x, self.right.y, 0.0), self.right.yaw),
        ]


FLANK_RADIUS_M = 0.15  # = study.FLANK_RADIUS_M


def assign_sides(pa: Pose, pb: Pose, centre=(0.0, 0.0)) -> Placement:
    """Name the arms: 'left' is on the left when looking from the bases' midpoint toward the shirt centre.

    When the midpoint is within FLANK_RADIUS_M of the centre (the arms flank the shirt), look along +y
    instead, so 'left' is the base at smaller x in the canonical frame.
    """
    mx, my = (pa.x + pb.x) / 2, (pa.y + pb.y) / 2
    fx, fy = centre[0] - mx, centre[1] - my
    if math.hypot(fx, fy) < FLANK_RADIUS_M:
        fx, fy = 0.0, 1.0
    # cross(forward, a - mid) > 0 means a is on the left of the forward direction
    ca = fx * (pa.y - my) - fy * (pa.x - mx)
    return Placement(pa, pb) if ca > 0 else Placement(pb, pa)


# ---------------------------------------------------------------------------
# Park pose
# ---------------------------------------------------------------------------


def park_pose(self_coll: rm.SelfCollision | None = None) -> tuple[np.ndarray, dict]:
    """A compact, collision-free pose: minimal horizontal reach of the arm's collision boxes from the pan axis.

    Deterministic: Halton points in the planning-limit box (no RNG), pan fixed
    at 0; keeps poses that pass the arm-table check and the mesh self-collision
    check, and returns the one whose farthest box corner is closest to the pan
    axis (ties: lowest top). The arm's base yaw then decides where it leans.
    """
    from training.kinematics.ik import halton_starts

    rig = compose_rig([ArmPlacement("left")], "box")
    ik = ArmIK(rig.model, "left_")
    cc = CollisionChecker(rig)
    sc = self_coll or rm.SelfCollision("left")
    geoms = cc.table_check_geoms["left_"]
    best, best_key = None, None
    for q in halton_starts(ik.lo, ik.hi, PARK_SAMPLES):
        q = q.copy()
        q[0] = 0.0
        tb = cc.arm_table({"left_": q})
        if not tb.ok:
            continue
        d = cc.data
        corners = []
        for g in geoms:
            c = d.geom_xpos[g]
            r = d.geom_xmat[g].reshape(3, 3)
            s = rig.model.geom_size[g]
            signs = np.array([[a, b, e] for a in (-1, 1) for b in (-1, 1) for e in (-1, 1)], float)
            corners.append(c + (signs * s) @ r.T)
        corners = np.vstack(corners)
        reach = float(np.hypot(corners[:, 0], corners[:, 1]).max())
        top = float(corners[:, 2].max())
        key = (round(reach, 4), round(top, 4))
        if best_key is not None and key >= best_key:
            continue
        if not sc.free(q):
            continue
        best, best_key = q, key
    if best is None:
        raise RuntimeError("no collision-free park pose found")
    return best, {"horizontal_reach_m": best_key[0], "top_z_m": best_key[1], "samples": PARK_SAMPLES}


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

_V: dict = {}


def _init(placement: Placement, park: np.ndarray, maps_any: dict[str, np.ndarray], maps_sigma: dict[str, np.ndarray]) -> None:
    rig = compose_rig(placement.arms(), "box")
    _V["rig"] = rig
    _V["placement"] = placement
    _V["park"] = np.asarray(park, float)
    _V["ik"] = {p: ArmIK(rig.model, p) for p in ("left_", "right_")}
    _V["cc"] = CollisionChecker(rig)
    _V["fin"] = {p: grasp.lower_fingertip_geom(rig.model, p) for p in ("left_", "right_")}
    _V["self"] = rm.SelfCollision("left")  # both arms are identical copies (decision 002)
    _V["any"] = maps_any  # family -> ok[r, phi, psi]
    _V["sigma"] = maps_sigma
    _V["tcp_z"] = {n: rm.family_tcp_z(f, rig.model) for n, f in rm.FAMILIES.items()}


def _pose_of(prefix: str) -> Pose:
    pl: Placement = _V["placement"]
    return pl.left if prefix == "left_" else pl.right


def _other(prefix: str) -> str:
    return "right_" if prefix == "left_" else "left_"


def _yaw_order(fam: str, xy_base: np.ndarray, exhaustive: bool) -> list[int]:
    ok = _V["any"][fam]
    if exhaustive:
        return list(range(ok.shape[2]))
    i, j, inside = rm.polar_index(np.atleast_2d(xy_base))
    i, j = int(i[0]), int(j[0])
    nr, nphi = ok.shape[0], ok.shape[1]
    if not inside[0]:
        return []
    score = np.zeros(ok.shape[2])
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            ii, jj = i + di, (j + dj) % nphi
            if 0 <= ii < nr:
                w = 4.0 if (di, dj) == (0, 0) else 1.0
                sig = np.nan_to_num(_V["sigma"][fam][ii, jj], nan=0.0)
                score += w * ok[ii, jj] * (1.0 + sig)
    return [int(k) for k in np.argsort(-score, kind="stable") if score[k] > 0]


def solve_target(prefix: str, xy: np.ndarray, families: tuple[str, ...], exhaustive: bool = False,
                 hold: dict[str, np.ndarray] | None = None) -> dict:
    """Best-first IK for one arm at one table point; the other arm at park (or at `hold`)."""
    pose = _pose_of(prefix)
    xy_base = geo.to_base_frame(np.atleast_2d(xy), pose.x, pose.y, pose.yaw)[0]
    ik: ArmIK = _V["ik"][prefix]
    cc: CollisionChecker = _V["cc"]
    other = _other(prefix)
    other_q = (hold or {}).get(other, _V["park"])
    tried = 0
    for fam in families:
        f = rm.FAMILIES[fam]
        allowed = {prefix: [_V["fin"][prefix]]} if f["allow_fin"] else None
        z = _V["tcp_z"][fam]
        for k in _yaw_order(fam, xy_base, exhaustive):
            psi = math.radians(rm.PSI_GRID_DEG[k]) + pose.yaw
            rot = rm.family_rotation(f, psi)
            tried += 1
            last: dict = {}

            def accept(q: np.ndarray) -> bool:
                cc.set_config({prefix: q, other: other_q})
                tb = cc.arm_table_now(allowed)
                if not tb.ok:
                    return False
                aa = cc.arm_arm_now()
                if not aa.ok:
                    return False
                if not _V["self"].free(q):
                    return False
                last["table"], last["arm_arm"] = tb.min_distance, aa.min_distance
                return True

            res = ik.solve([float(xy[0]), float(xy[1]), z], rot, accept=accept)
            if res.success:
                return {
                    "ok": True, "family": fam, "psi_base_deg": rm.PSI_GRID_DEG[k], "q": res.q.tolist(),
                    "pos_err": res.pos_err, "rot_err": res.rot_err,
                    "sigma_min": rm.weighted_sigma_min(ik, res.q), "joint_margin": rm.joint_margin(ik, res.q),
                    "table_min": last["table"], "arm_arm_min": last["arm_arm"], "tried": tried,
                    "r_base": float(np.hypot(*xy_base)),
                }
    return {"ok": False, "tried": tried, "map_skip": tried == 0, "r_base": float(np.hypot(*xy_base))}


def _verify_sample(args: tuple) -> dict:
    s_idx, targets_s, policy, item_idx, exhaustive_mask = args
    pol = policy_families(policy)
    names = geo.target_names()
    out: dict = {"sample": s_idx, "arms": {}}
    for prefix in ("left_", "right_"):
        res = []
        for t, xy in enumerate(targets_s):
            fams = pol["place"] if names[t].endswith("@place") else pol["pick"]
            r = solve_target(prefix, xy, fams)
            if not r["ok"] and r.get("map_skip") and exhaustive_mask[0 if prefix == "left_" else 1, t]:
                r2 = solve_target(prefix, xy, fams, exhaustive=True)
                r2["exhaustive_after_map_skip"] = True
                r = r2 if r2["ok"] else {**r, "exhaustive_checked": True, "tried_exhaustive": r2["tried"]}
            res.append(r)
        out["arms"][prefix] = res
    # Hem fold with both arms at once.
    out["hem2"] = two_arm(out["arms"], targets_s, pol, item_idx["hem2"], ("BL", "BR"))
    # Each side fold's core pairs (hem corner, shoulder) with both arms at once.
    if "side2" in item_idx:
        out["side2"] = {side: two_arm(out["arms"], targets_s, pol, pairs, ("HEM", "SHOULDER"))
                        for side, pairs in item_idx["side2"].items()}
    return out


def two_arm(arms: dict[str, list[dict]], targets_s: np.ndarray, pol: dict[str, tuple[str, ...]],
            pairs: tuple[tuple[int, int], tuple[int, int]], tags: tuple[str, str]) -> dict[str, dict]:
    """Two pick-and-place pairs done at once, one arm each, for both assignments.

    pairs: ((pick, place) of pair 1, (pick, place) of pair 2), target indices; arms: the single-arm results
    of one sample. An assignment is ok when each arm solved its pair alone and the two arms clear each other
    (arm-arm) with both at their picks and again with both at their places. If the single-arm solutions
    collide, the second arm is re-solved with the first held in place. Keys '<arm a><tag 1>+<arm b><tag 2>'.
    """
    (p1, q1), (p2, q2) = pairs
    res = {}
    for a, b in (("left_", "right_"), ("right_", "left_")):
        ra, rb = arms[a], arms[b]
        ok = all(x["ok"] for x in (ra[p1], ra[q1], rb[p2], rb[q2]))
        detail: dict = {"ok": False}
        if ok:
            stages = {}
            for stage, (ta, tb_) in {"pick": (p1, p2), "place": (q1, q2)}.items():
                qa, qb = np.array(ra[ta]["q"]), np.array(rb[tb_]["q"])
                cc: CollisionChecker = _V["cc"]
                aa = cc.arm_arm({a: qa, b: qb})
                if not aa.ok:
                    fams = pol["place"] if stage == "place" else pol["pick"]
                    r2 = solve_target(b, targets_s[tb_], fams, hold={a: qa})
                    if r2["ok"]:
                        aa = cc.arm_arm({a: qa, b: np.array(r2["q"])})
                stages[stage] = {"ok": bool(aa.ok), "arm_arm_min": float(aa.min_distance)}
            detail = {"ok": all(v["ok"] for v in stages.values()), **stages}
        res[f"{a}{tags[0]}+{b}{tags[1]}"] = detail
    return res


def two_arm_items(items: geo.Items) -> dict:
    """Target indices of the two-arm checks of every sample: hem2, and side2 per side (_verify_sample)."""
    return {"hem2": items.hem2, "side2": items.side2}


def verify(placement: Placement, park: np.ndarray, maps: dict[str, rm.ReachMap], targets: np.ndarray, policy: str,
           workers: int, exhaustive_frac: float = 0.02, seed: int = 20261202) -> list[dict]:
    """Per-sample verification results (see module docstring)."""
    from training.seeds import training_rng

    item_idx = two_arm_items(geo.items())
    rng = training_rng(seed)
    S, T = targets.shape[:2]
    masks = rng.random((S, 2, T)) < exhaustive_frac
    any_maps = {n: m.ok for n, m in maps.items()}
    sig = {n: m.sigma_min for n, m in maps.items()}
    args = [(s, targets[s], policy, item_idx, masks[s]) for s in range(S)]
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, initializer=_init, initargs=(placement, park, any_maps, sig)) as pool:
        return list(pool.imap(_verify_sample, args, chunksize=2))


def summarize(results: list[dict], placement: Placement, maps: dict[str, rm.ReachMap], targets: np.ndarray, policy: str,
              samples: list[geo.ZoneSample]) -> dict:
    """Item coverage, per-target arm reach, errors and margins (worst cases) from verify() results."""
    items = geo.items()
    names = geo.target_names()
    S = len(results)
    pol = policy_families(policy)
    # Margin maps: any-yaw union of the policy's families (pick or place).
    any_pick = np.zeros_like(maps[pol["pick"][0]].any_yaw)
    for n in pol["pick"]:
        any_pick |= maps[n].any_yaw
    any_place = np.zeros_like(maps[pol["place"][0]].any_yaw)
    for n in pol["place"]:
        any_place |= maps[n].any_yaw
    arm_ok = {p: np.array([[r["arms"][p][t]["ok"] for t in range(len(names))] for r in results]) for p in ("left_", "right_")}
    poses = {"left_": placement.left, "right_": placement.right}
    margin = {}
    for p, pose in poses.items():
        loc = geo.to_base_frame(targets.reshape(-1, 2), pose.x, pose.y, pose.yaw).reshape(targets.shape)
        m_pick = rm.reach_margin(any_pick, loc.reshape(-1, 2)).reshape(S, len(names))
        m_place = rm.reach_margin(any_place, loc.reshape(-1, 2)).reshape(S, len(names))
        is_place = np.array([n.endswith("@place") for n in names])
        margin[p] = np.where(is_place[None], m_place, m_pick) * arm_ok[p]
    cov: dict[str, dict] = {}
    ok_of: dict[str, np.ndarray] = {}

    def item_entry(ok: np.ndarray, marg: np.ndarray | None) -> dict:
        e = {"covered": int(ok.sum()), "n": S, "fraction": round(float(ok.mean()), 4),
             "corners_covered": int(sum(ok[i] for i, s in enumerate(samples) if s.is_corner)),
             "corners_n": int(sum(s.is_corner for s in samples))}
        if marg is not None:
            e["worst_reach_margin_m"] = round(float(marg.min()), 4)
            e["p10_reach_margin_m"] = round(float(np.percentile(marg, 10)), 4)
        return e

    for name, t in items.kp.items():
        ok = arm_ok["left_"][:, t] | arm_ok["right_"][:, t]
        marg = np.maximum(margin["left_"][:, t], margin["right_"][:, t])
        e = item_entry(ok, marg)
        e["by_arm"] = {p.rstrip("_"): round(float(arm_ok[p][:, t].mean()), 4) for p in arm_ok}
        cov[name], ok_of[name] = e, ok
    for name, (tp, tq) in [*items.pair.items(), *items.relay.items()]:
        per_arm = {p: arm_ok[p][:, tp] & arm_ok[p][:, tq] for p in arm_ok}
        ok = per_arm["left_"] | per_arm["right_"]
        marg = np.maximum(np.minimum(margin["left_"][:, tp], margin["left_"][:, tq]) * per_arm["left_"],
                          np.minimum(margin["right_"][:, tp], margin["right_"][:, tq]) * per_arm["right_"])
        e = item_entry(ok, marg)
        e["by_arm"] = {p.rstrip("_"): round(float(v.mean()), 4) for p, v in per_arm.items()}
        cov[name], ok_of[name] = e, ok
    cov["hem_relay"] = item_entry(np.all([ok_of[n] for n in items.relay], axis=0), None)
    hem_ok = np.array([any(v["ok"] for v in r["hem2"].values()) for r in results])
    cov["hem2"] = item_entry(hem_ok, None)
    cov["hem_any"] = item_entry(hem_ok | np.all([ok_of[n] for n in items.relay], axis=0), None)
    cov["hem2"]["by_assignment"] = {
        k: round(float(np.mean([r["hem2"][k]["ok"] for r in results])), 4) for k in results[0]["hem2"]
    }
    # Side folds (decision 020's re-run): each side's core pairs (hem corner, shoulder) by some arm, one per
    # step (side:<side>); both at once, one arm each, clear of each other (side2:<side>, when verified).
    side_ok = {}
    for side in ("left", "right"):
        core = [n for n in items.core_side_pairs if n.startswith(f"pair:{side}_side:")]
        side_ok[side] = np.all([ok_of[n] for n in core], axis=0)
        cov[f"side:{side}"] = item_entry(side_ok[side], None)
        cov[f"side:{side}"]["pairs"] = core
        if all("side2" in r for r in results):
            two = np.array([any(v["ok"] for v in r["side2"][side].values()) for r in results])
            cov[f"side2:{side}"] = item_entry(two, None)
            cov[f"side2:{side}"]["by_assignment"] = {
                k: round(float(np.mean([r["side2"][side][k]["ok"] for r in results])), 4) for k in results[0]["side2"][side]
            }
    cov["sides"] = item_entry(side_ok["left"] & side_ok["right"], None)
    cov["three_folds"] = item_entry(side_ok["left"] & side_ok["right"] & hem_ok, None)
    # Literal reading: each hem corner reachable by EACH arm (the hem-fold bottom corners at x = +-W/4 after the
    # side folds, and the flat shirt's hem corners at x = +-W/2), picks only.
    (bl, _), (br, _) = items.hem2
    lit = np.all([arm_ok[p][:, t] for p in arm_ok for t in (bl, br)], axis=0)
    cov["hem_fold_corners_by_each_arm"] = item_entry(lit, None)
    hl, hr = items.kp["kp:hem_left"], items.kp["kp:hem_right"]
    lit2 = np.all([arm_ok[p][:, t] for p in arm_ok for t in (hl, hr)], axis=0)
    cov["flat_hem_corners_by_each_arm"] = item_entry(lit2, None)
    # Errors and margins over every accepted solution.
    sols = [x for r in results for p in ("left_", "right_") for x in r["arms"][p] if x["ok"]]
    fams = {}
    for x in sols:
        fams[x["family"]] = fams.get(x["family"], 0) + 1
    skips = [x for r in results for p in ("left_", "right_") for x in r["arms"][p] if x.get("map_skip")]
    exh = [x for r in results for p in ("left_", "right_") for x in r["arms"][p]
           if x.get("exhaustive_after_map_skip") or x.get("exhaustive_checked")]
    exh_found = [x for x in exh if x.get("ok")]
    tried_not_ok = [x for r in results for p in ("left_", "right_") for x in r["arms"][p]
                    if not x["ok"] and not x.get("map_skip")]

    def stats(vals, scale=1.0, nd=3):
        a = np.array(vals, float) * scale
        if not len(a):
            return None
        return {"min": round(float(a.min()), nd), "p50": round(float(np.median(a)), nd),
                "p95": round(float(np.percentile(a, 95)), nd), "max": round(float(a.max()), nd)}

    def two_arm_min(key: str, side: str | None = None) -> dict | None:
        """Arm-arm clearance (mm) of the two-arm checks that passed: per sample, the best passing assignment's
        smaller clearance over its pick and place stages."""
        vals = []
        for r in results:
            d = r.get(key)
            if d is None:
                continue
            d = d[side] if side else d
            best = [min(v["pick"]["arm_arm_min"], v["place"]["arm_arm_min"]) for v in d.values() if v["ok"] and "pick" in v]
            if best:
                vals.append(max(best))
        return stats(vals, 1e3, 1)

    gate_items = items.gate_a
    summary = {
        "policy": policy,
        "items": cov,
        "gate_a_items_all_covered": bool(all(cov[n]["covered"] == S for n in gate_items)),
        "gate_a_worst_item": min(gate_items, key=lambda n: cov[n]["fraction"]),
        "gate_a_worst_fraction": min(cov[n]["fraction"] for n in gate_items),
        "gate_a_relay_items_all_covered": bool(all(cov[n]["covered"] == S for n in items.gate_a_relay)),
        "gate_a_relay_worst_item": min(items.gate_a_relay, key=lambda n: cov[n]["fraction"]),
        "gate_a_relay_worst_fraction": min(cov[n]["fraction"] for n in items.gate_a_relay),
        "keypoints_worst_item": min(items.kp, key=lambda n: cov[n]["fraction"]),
        "keypoints_worst_fraction": min(cov[n]["fraction"] for n in items.kp),
        "core_side_pairs_worst_fraction": min(cov[n]["fraction"] for n in items.core_side_pairs),
        "all_items_worst": min(items.names, key=lambda n: cov[n]["fraction"]),
        "all_items_worst_fraction": min(cov[n]["fraction"] for n in items.names),
        "solutions": len(sols),
        "solutions_by_family": fams,
        "pos_err_mm": stats([x["pos_err"] for x in sols], 1e3),
        "rot_err_mrad": stats([x["rot_err"] for x in sols], 1e3),
        "sigma_min_m_per_rad": stats([x["sigma_min"] for x in sols], 1.0, 4),
        "joint_margin_rad": stats([x["joint_margin"] for x in sols], 1.0, 3),
        "arm_arm_min_mm": stats([x["arm_arm_min"] for x in sols], 1e3, 1),
        "table_min_mm": stats([x["table_min"] for x in sols], 1e3, 2),
        "hem2_arm_arm_min_mm": two_arm_min("hem2"),
        "side2_arm_arm_min_mm": ({side: two_arm_min("side2", side) for side in ("left", "right")}
                                 if all("side2" in r for r in results) else None),
        "side_folds_worst_fraction": min(cov[f"side:{s_}"]["fraction"] for s_ in ("left", "right")),
        "map_skipped": len(skips),
        "map_skipped_exhaustively_checked": len(exh),
        "map_skipped_but_reachable": len(exh_found),
        "map_said_reachable_but_ik_failed": len(tried_not_ok),
    }
    return summary
