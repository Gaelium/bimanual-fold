"""MuJoCo checks of the cloth gripper that need no cloth (decision 031): one registered run.

1. pitch: the Tier-1 pick pitches. Both variant arms stand at the rig's base
   poses (models/rig/rig.json) with the table. For every pick of the fold
   sequence (models/task/tier1_fold.json) at the nominal start and the 16
   corners of the Tier-1 zone (position +-2 cm, yaw +-7.5 deg, size x0.9 and
   x1.1; training.studies.placement.geometry's corner samples), the arm that
   folds that side (both arms for hem_centre) solves decision 006's frozen
   DLS IK with the lower fingertip's outer edge ON the table (z = 0), jaw
   open, tilt from 90 deg (top-down) down to 45 deg in 5 deg steps, 24
   headings each; the steepest tilt with an accepted solution is the pick's
   pitch. Accepted = arm-table (finger geoms >= -3 mm, every other non-base
   geom >= 5 mm) and arm-arm (>= 10 mm, the other arm parked) as decision
   006's checker. Self-collision on CAD meshes is NOT checked (the placement
   study's checker loads the stock meshes).
2. pinch: the tilted pinch on flat cloth. At every solved pick pose, a
   0.8 mm plate (one cloth layer, prior) lies on the table under the jaw;
   the grasp volume of the Phase B grasp model (training.cloth.grasp
   JawVolume: from the fixed grip face across the jaw opening, +-12 mm,
   from 10 mm behind the fingertip plane to 1 mm past it) must overlap the
   plate (box-box distance < 0, decision 006's exact box distance). The
   same per tilt from geometry alone, for this jaw and the stock jaw (the
   stock floor at 80 deg reproduces robot-sim #58's 3.2 mm).
3. press (C2): one actuated variant arm (the variant profile's servos) with
   the two finger z-flexures as sprung slide joints (cited PETG modulus,
   stops at their travel) presses at every pitch each arm's Tier-1 picks
   use (both arms, each alone), jaw open and closed (pads touching). The press
   is driven until the rigid lower fingertip point (where the tip would be
   without the flexure) sits 3 mm below the table: the commanded depth is
   searched, since the position servos sag and give. At the profile's servo
   gains and at 4x stiffer ones; every servo's held force vs its cap and
   stall. Rigid fingers at the same command, for comparison. The default
   contacts are soft enough that the sprung tips sink into the table
   (tip_sink_mm), so the presses are repeated with stiffer contacts
   (CONTACT_VARIANTS["stiff"]) at the profile's gains.
4. gravity (C5): decision 003's 20,000-pose gravity study (seed 0, the
   planning limits) on the variant vs the stock rig arm.
5. closing: the jaw closing on nothing, stock revolute jaw vs the variant's
   slide (which inherits the profile's armature 0.1 and frictionloss 0.1,
   read as kg and N), step and no-load-speed ramp (decision 031 question 2).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import mujoco
import numpy as np

from tools import arm_model as am

from . import model as M
from . import servo_load as SL
from .cad import params as P

REPO = am.REPO_ROOT
TILTS_DEG = tuple(range(90, 44, -5))
PSI_DEG = tuple(range(-180, 180, 15))
PLATE_MM = 0.8  # one T-shirt layer (prior; the flex training cloth is 0.919 mm, decision 028)
PRESS_M = 0.003
FINGER_GEOMS = ("lower_wedge_grip", "lower_wedge_outer", "upper_tip", "upper_tip_block", "upper_post")
WORKERS = 8
PITCH_TCP = M.TIP_POINT_F_M

_W: dict = {}


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------


def rig_arms():
    from training.kinematics.rig import ArmPlacement

    man = json.loads((REPO / "models" / "rig" / "rig.json").read_text())
    return [ArmPlacement(r["id"], tuple(r["basePosition"]), math.radians(r["baseYawDeg"])) for r in man["robots"]]


def park_q() -> dict[str, np.ndarray]:
    man = json.loads((REPO / "models" / "rig" / "rig.json").read_text())
    kf = man["keyframes"][0]
    q = dict(zip(kf["joints"], kf["qpos"]))
    return {f"{s}_": np.array([q[f"{s}_{j}"] for j in am.JOINTS[:6]]) for s in am.SIDES}


def pick_jobs() -> list[dict]:
    from training.garment import flat_shirt as fs
    from training.garment.tier1 import shirt_to_zone
    from training.studies.placement import geometry as geo
    from training.task_package import load_task

    task = load_task()
    cfg = task.tier1_config()
    base = task.target_params()
    samples = [s for s in geo.zone_samples(cfg.pos_range, math.degrees(cfg.yaw_range))
               if s.scale != 1.0 and abs(s.dx) == cfg.pos_range and abs(s.dy) == cfg.pos_range and s.dyaw != 0
               and abs(s.dyaw) == cfg.yaw_range]
    nominal = [s for s in geo.zone_samples(cfg.pos_range, math.degrees(cfg.yaw_range))
               if s.scale == 1.0 and s.dx == 0 and s.dy == 0 and s.dyaw == 0]
    jobs = []
    for si, s in enumerate(nominal + samples):
        p = base.scaled(s.scale)
        for step in fs.fold_plan(p):
            for name, xy in step.picks.items():
                w = shirt_to_zone(np.array([xy]), cfg.nominal_x + s.dx, cfg.nominal_y + s.dy, cfg.nominal_yaw + s.dyaw)[0]
                arms = ["left", "right"] if name == "hem_centre" else (
                    ["left"] if name.endswith("left") or name == "bottom_left_corner" else ["right"])
                for a in arms:
                    jobs.append({"sample": si, "dx": s.dx, "dy": s.dy, "dyaw_deg": math.degrees(s.dyaw), "scale": s.scale,
                                 "step": step.name, "pick": name, "arm": a, "xy": [float(w[0]), float(w[1])]})
    return jobs


# ---------------------------------------------------------------------------
# Jaw volume and plate
# ---------------------------------------------------------------------------


def jaw_volume_f(jaw: str) -> tuple[np.ndarray, np.ndarray]:
    """(lo, hi) of the grasp volume in the Fixed_Jaw frame (m): training.cloth.grasp's box for the stock jaw,
    the same box over this jaw's opening for the new one."""
    from training.cloth import grasp as cg

    if jaw == "stock":
        return np.array([cg.JAW_X_F[0], -cg.JAW_Y_HALF, cg.JAW_Z_F[0]]), np.array([cg.JAW_X_F[1], cg.JAW_Y_HALF, cg.JAW_Z_F[1]])
    x0 = P.GRIP_X / 1000.0
    return (np.array([x0, -cg.JAW_Y_HALF, cg.JAW_Z_F[0]]),
            np.array([x0 + P.APERTURE / 1000.0, cg.JAW_Y_HALF, cg.JAW_Z_F[1]]))


def _box_corners(c: np.ndarray, r: np.ndarray, s: np.ndarray) -> np.ndarray:
    sg = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    return c + (sg * s) @ r.T


def gripper_geoms(model: mujoco.MjModel, prefix: str) -> list[int]:
    bodies = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, prefix + b) for b in ("Fixed_Jaw", "Moving_Jaw")}
    return [g for g in range(model.ngeom) if model.geom_bodyid[g] in bodies]


def lowest_point(model, data, geoms) -> float:
    from training.kinematics.collision import plane_distance

    return min(plane_distance(model, data, g) for g in geoms)


def pinch_by_tilt(jaw: str, tilts=TILTS_DEG + (80,)) -> list[dict]:
    """Grasp-volume floor above the gripper's lowest point, per tilt, from the model geometry (jaw open)."""
    from training.kinematics import grasp
    from training.kinematics.rig import ArmPlacement, compose_rig

    rig = (compose_rig([ArmPlacement("left")], "box", table=False) if jaw == "stock"
           else M.compose_cloth_rig([ArmPlacement("left")], table=False))
    m, d = rig.model, mujoco.MjData(rig.model)
    mujoco.mj_kinematics(m, d)
    fj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_Fixed_Jaw")
    xf, rf = d.xpos[fj].copy(), d.xmat[fj].reshape(3, 3).copy()
    lo, hi = jaw_volume_f(jaw)
    vol_f = _box_corners((lo + hi) / 2, np.eye(3), (hi - lo) / 2)
    fingers = ({mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "left_" + n) for n in FINGER_GEOMS} if jaw == "new"
               else {grasp.lower_fingertip_geom(m, "left_")})
    pts_f, pts_body = [], []
    for g in gripper_geoms(m, "left_"):
        r = rf.T @ d.geom_xmat[g].reshape(3, 3)
        c = rf.T @ (d.geom_xpos[g] - xf)
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            pts = _box_corners(c, r, m.geom_size[g])
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER:  # rim points of the end circles
            a = np.linspace(0, 2 * np.pi, 72, endpoint=False)
            ring = np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], 1) * m.geom_size[g][0]
            pts = np.concatenate([c + (ring + [0, 0, s * m.geom_size[g][1]]) @ r.T for s in (-1, 1)])
        else:
            raise NotImplementedError(f"geom type {m.geom_type[g]}")
        pts_f.append(pts)
        if g not in fingers:
            pts_body.append(pts)
    pts_f, pts_body = np.concatenate(pts_f), np.concatenate(pts_body)
    rows = []
    for th in sorted(set(tilts), reverse=True):
        r = grasp.grasp_rotation(0.0, math.radians(th))
        h_g = (pts_f @ r.T)[:, 2].min()
        h_v = (vol_f @ r.T)[:, 2].min()
        h_b = (pts_body @ r.T)[:, 2].min()
        floor = (h_v - h_g) * 1000.0
        clear = (h_b - h_g) * 1000.0
        rows.append({"tilt_deg": th, "floor_mm": round(float(floor), 3), "catches_layer": bool(floor < PLATE_MM),
                     "reaches_midplane": bool(floor <= PLATE_MM / 2), "body_clearance_mm": round(float(clear), 2),
                     "body_clear_5mm": bool(clear >= 5.0)})
    return rows


# ---------------------------------------------------------------------------
# Pitch study (workers)
# ---------------------------------------------------------------------------


def _init() -> None:
    from training.kinematics.collision import CollisionChecker
    from training.kinematics.ik import ArmIK

    rig = M.compose_cloth_rig(rig_arms())
    _W["rig"] = rig
    _W["cc"] = CollisionChecker(rig)
    _W["ik"] = {a.name_prefix: ArmIK(rig.model, a.name_prefix, tcp=PITCH_TCP) for a in rig.arms}
    _W["park"] = park_q()
    m = rig.model
    _W["fingers"] = {a.name_prefix: [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, a.name_prefix + g) for g in FINGER_GEOMS]
                     for a in rig.arms}
    _W["grip"] = {a.name_prefix: gripper_geoms(m, a.name_prefix) for a in rig.arms}


def _plate_check(prefix: str, q: np.ndarray, xy) -> dict:
    from training.kinematics.collision import box_box_distance

    rig, cc = _W["rig"], _W["cc"]
    qs = dict(_W["park"])
    qs[prefix] = q
    cc.set_config(qs)
    m, d = rig.model, cc.data
    fj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, prefix + "Fixed_Jaw")
    xf, rf = d.xpos[fj], d.xmat[fj].reshape(3, 3)
    lo, hi = jaw_volume_f("new")
    c_v = xf + rf @ ((lo + hi) / 2)
    plate_c = np.array([xy[0], xy[1], PLATE_MM / 2000.0])
    plate_s = np.array([0.15, 0.15, PLATE_MM / 2000.0])
    dist = box_box_distance(c_v, rf, (hi - lo) / 2, plate_c, np.eye(3), plate_s)
    low = lowest_point(m, d, _W["grip"][prefix])
    floor = (c_v[2] - np.abs(rf[2]) @ ((hi - lo) / 2)) - low
    return {"plate_distance_mm": round(dist * 1000, 3), "caught": bool(dist < 0), "lowest_gripper_mm": round(low * 1000, 3),
            "floor_above_lowest_mm": round(float(floor) * 1000, 3)}


def _solve(job: dict) -> dict:
    from training.kinematics import grasp

    rig, cc = _W["rig"], _W["cc"]
    a = next(x for x in rig.arms if x.side == job["arm"])
    p = a.name_prefix
    ik = _W["ik"][p]
    xy = np.array(job["xy"])
    target = [xy[0], xy[1], 0.0]
    radial = math.degrees(math.atan2(xy[1] - a.base_pos[1], xy[0] - a.base_pos[0]))
    psis = sorted(PSI_DEG, key=lambda s: abs((s - radial + 180) % 360 - 180))
    allowed = {p: _W["fingers"][p]}
    tried = 0
    for th in TILTS_DEG:
        for psi in psis:
            rot = grasp.grasp_rotation(math.radians(psi), math.radians(th))

            def accept(q: np.ndarray) -> bool:
                qs = dict(_W["park"])
                qs[p] = q
                return cc.arm_table(qs, allowed).ok and cc.arm_arm(qs).ok

            tried += 1
            res = ik.solve(target, rot, accept=accept)
            if res.success:
                out = {**job, "pitch_deg": th, "psi_deg": psi, "q": [round(float(v), 6) for v in res.q],
                       "pos_err_mm": round(res.pos_err * 1000, 3), "rot_err_rad": round(res.rot_err, 5),
                       "reach_m": round(float(math.hypot(xy[0] - a.base_pos[0], xy[1] - a.base_pos[1])), 4),
                       "solves": tried}
                out.update(_plate_check(p, res.q, xy))
                return out
    return {**job, "pitch_deg": None, "solves": tried,
            "reach_m": round(float(math.hypot(xy[0] - a.base_pos[0], xy[1] - a.base_pos[1])), 4)}


def pitch_study(workers: int = WORKERS) -> list[dict]:
    jobs = pick_jobs()
    with mp.get_context("spawn").Pool(min(workers, 10), initializer=_init) as pool:
        return pool.map(_solve, jobs, chunksize=1)


def summarize_pitch(rows: list[dict]) -> dict:
    solved = [r for r in rows if r["pitch_deg"] is not None]
    by_pick: dict[str, dict] = {}
    for r in rows:
        key = f"{r['pick']}@{r['arm']}"
        e = by_pick.setdefault(key, {"pitches": [], "reach_m": [], "unsolved": 0, "caught": 0, "n": 0})
        e["n"] += 1
        e["reach_m"].append(r["reach_m"])
        if r["pitch_deg"] is None:
            e["unsolved"] += 1
        else:
            e["pitches"].append(r["pitch_deg"])
            e["caught"] += int(r["caught"])
    table = {k: {"n": v["n"], "unsolved": v["unsolved"], "pitch_min_deg": min(v["pitches"]) if v["pitches"] else None,
                 "pitch_max_deg": max(v["pitches"]) if v["pitches"] else None,
                 "reach_m": [round(min(v["reach_m"]), 3), round(max(v["reach_m"]), 3)], "plate_caught": v["caught"]}
             for k, v in sorted(by_pick.items())}
    hist = {str(t): sum(1 for r in solved if r["pitch_deg"] == t) for t in TILTS_DEG}
    return {"jobs": len(rows), "solved": len(solved), "unsolved": len(rows) - len(solved),
            "pitch_hist": hist, "pitch_min_deg": min((r["pitch_deg"] for r in solved), default=None),
            "plate_caught": sum(int(r["caught"]) for r in solved),
            "floor_max_mm": max((r["floor_above_lowest_mm"] for r in solved), default=None),
            "lowest_gripper_mm": [min((r["lowest_gripper_mm"] for r in solved), default=None),
                                  max((r["lowest_gripper_mm"] for r in solved), default=None)],
            "by_pick": table}


# ---------------------------------------------------------------------------
# The hem fold with both arms at once (review round 4)
# ---------------------------------------------------------------------------

# Decision 020 reads Gate A's "hem fold reachable by both arms" as both arms at once: one arm per bottom corner of the
# side-folded strip, at the same time and clear of each other (Gate A's hem2). The pitch study above solves each pick
# with the other arm parked, so its two hem-corner poses of a start need not clear each other. This study takes, per
# start, every accepted (tilt, heading) solution of each arm at its corner (the other arm parked, decision 006's
# checks), then the pair with the steepest shallower tilt (then the steepest sum) whose two arms clear each other
# (arm-arm >= 10 mm). It does so with the jaws open as the pitch study has them (48 mm) and, where no pair clears,
# with the jaws opened less (an executor may open only as far as a pick needs; R3 asks for +-5 mm of capture).
HEM_PAIR_PICKS = {"left": "bottom_left_corner", "right": "bottom_right_corner"}
HEM_PAIR_GAPS_MM = (48.0, 36.0, 24.0, 12.0)


def hem_pair_jobs() -> list[dict]:
    """Per start (the pitch study's 17 zone samples): the two bottom corners in the zone frame."""
    out: dict[int, dict] = {}
    for j in pick_jobs():
        if j["step"] == "hem_up" and HEM_PAIR_PICKS.get(j["arm"]) == j["pick"]:
            e = out.setdefault(j["sample"], {k: j[k] for k in ("sample", "dx", "dy", "dyaw_deg", "scale")})
            e[j["arm"]] = j["xy"]
    return [out[s] for s in sorted(out)]


def _gap_q(gap_mm: float) -> float:
    """Gripper joint (closing travel, m) for a jaw opening (mm)."""
    return (P.APERTURE - gap_mm) / 1000.0


def _arm_solutions(side: str, xy, qg: float) -> list[tuple[int, int, np.ndarray]]:
    """Every (tilt, heading) at which the arm's IK puts the fingertip on the table at xy, the jaw at qg, with
    decision 006's arm-table and arm-arm checks passed against the other arm parked."""
    from training.kinematics import grasp

    rig, cc = _W["rig"], _W["cc"]
    a = next(x for x in rig.arms if x.side == side)
    p = a.name_prefix
    allowed = {p: _W["fingers"][p]}
    out = []
    for th in TILTS_DEG:
        for psi in PSI_DEG:
            rot = grasp.grasp_rotation(math.radians(psi), math.radians(th))

            def accept(q: np.ndarray) -> bool:
                qs = {k: np.r_[v, 0.0] for k, v in _W["park"].items()}
                qs[p] = np.r_[q, qg]
                return cc.arm_table(qs, allowed).ok and cc.arm_arm(qs).ok

            res = _W["ik"][p].solve([xy[0], xy[1], 0.0], rot, accept=accept)
            if res.success:
                out.append((th, psi, res.q.copy()))
    return out


def best_pair(left: list, right: list, clear) -> tuple[tuple | None, int, float]:
    """The pair (l, r) with the steepest shallower tilt, then the steepest sum of tilts, for which clear(l, r) returns
    (ok, distance); ties keep the solutions' order. Returns (pair or None, pairs checked, best distance seen)."""
    order = sorted(((min(l[0], r[0]), l[0] + r[0], -i, -j) for i, l in enumerate(left) for j, r in enumerate(right)),
                   reverse=True)
    best_d, n = -math.inf, 0
    for _, _, mi, mj in order:
        ok, dist = clear(left[-mi], right[-mj])
        n += 1
        best_d = max(best_d, dist)
        if ok:
            return (left[-mi], right[-mj]), n, best_d
    return None, n, best_d


def _hem_pair_task(args: tuple[dict, float]) -> dict:
    job, gap = args
    if not _W:
        _init()
    rig, cc = _W["rig"], _W["cc"]
    pre = {a.side: a.name_prefix for a in rig.arms}
    qg = _gap_q(gap)
    sols = {side: _arm_solutions(side, job[side], qg) for side in ("left", "right")}

    def clear(l, r):
        res = cc.arm_arm({pre["left"]: np.r_[l[2], qg], pre["right"]: np.r_[r[2], qg]})
        return res.ok, float(res.min_distance)

    pair, n, best_d = best_pair(sols["left"], sols["right"], clear)
    out = {"sample": job["sample"], "dx": job["dx"], "dy": job["dy"], "dyaw_deg": job["dyaw_deg"], "scale": job["scale"],
           "gap_mm": gap, "solutions": {s: len(v) for s, v in sols.items()},
           "solo_pitch_deg": {s: (max(t for t, _, _ in v) if v else None) for s, v in sols.items()},
           "pairs_checked": n, "ok": pair is not None}
    if pair is None:
        out["best_arm_arm_mm"] = round(best_d * 1000, 2) if n else None
        return out
    qs = {pre["left"]: np.r_[pair[0][2], qg], pre["right"]: np.r_[pair[1][2], qg]}
    out["arm_arm_mm"] = round(float(cc.arm_arm(qs).min_distance) * 1000, 2)
    for side, (th, psi, q) in zip(("left", "right"), pair):
        e = {"pick": HEM_PAIR_PICKS[side], "xy": job[side], "pitch_deg": th, "psi_deg": psi,
             "q": [round(float(v), 6) for v in q]}
        e.update(_plate_check(pre[side], q, job[side]))
        out[side] = e
    return out


def _solo_pair_task(job: dict) -> dict:
    """The pitch study's own two corner poses of a start (_solve: each arm alone, the other parked), checked together."""
    if not _W:
        _init()
    rig, cc = _W["rig"], _W["cc"]
    pre = {a.side: a.name_prefix for a in rig.arms}
    rows = {side: _solve({"sample": job["sample"], "step": "hem_up", "pick": HEM_PAIR_PICKS[side], "arm": side,
                          "xy": job[side]}) for side in ("left", "right")}
    res = cc.arm_arm({pre[s]: np.array(rows[s]["q"]) for s in ("left", "right")})
    return {"sample": job["sample"], "scale": job["scale"], "pitch_deg": {s: rows[s]["pitch_deg"] for s in rows},
            "psi_deg": {s: rows[s]["psi_deg"] for s in rows}, "arm_arm_mm": round(float(res.min_distance) * 1000, 2),
            "ok": bool(res.ok)}


def hem_pair_study(workers: int = WORKERS) -> tuple[list[dict], list[dict]]:
    """(pairs, solo): every start at every opening of HEM_PAIR_GAPS_MM (the whole grid, so the record shows what each
    opening does), and the pitch study's own solo corner poses of every start checked together."""
    jobs = hem_pair_jobs()
    tasks = [(j, g) for g in HEM_PAIR_GAPS_MM for j in jobs]
    with mp.get_context("spawn").Pool(min(workers, 10), initializer=_init) as pool:
        return pool.map(_hem_pair_task, tasks, chunksize=1), pool.map(_solo_pair_task, jobs, chunksize=1)


def summarize_hem_pair(rows: list[dict], solo: list[dict] | None = None) -> dict:
    by_gap = {}
    for g in HEM_PAIR_GAPS_MM:
        rs = [r for r in rows if r["gap_mm"] == g]
        ok = [r for r in rs if r["ok"]]
        pitches = [r[s]["pitch_deg"] for r in ok for s in ("left", "right")]
        by_gap[str(g)] = {
            "starts": len(rs), "ok": len(ok),
            "failed_samples": [r["sample"] for r in rs if not r["ok"]],
            "failed_scales": sorted({r["scale"] for r in rs if not r["ok"]}),
            "pitch_hist": {str(t): pitches.count(t) for t in TILTS_DEG},
            "pitch_min_deg": min(pitches, default=None),
            "pitch_below_solo": sum(int(r[s]["pitch_deg"] < r["solo_pitch_deg"][s]) for r in ok for s in ("left", "right")),
            "arm_arm_mm_min": min((r["arm_arm_mm"] for r in ok), default=None),
            "plate_caught": sum(int(r[s]["caught"]) for r in ok for s in ("left", "right")),
            "best_arm_arm_mm_of_failed": [r["best_arm_arm_mm"] for r in rs if not r["ok"]],
        }
    widest = {}
    for r in sorted(rows, key=lambda r: -r["gap_mm"]):
        if r["ok"] and r["sample"] not in widest:
            widest[r["sample"]] = r["gap_mm"]
    n = len({r["sample"] for r in rows})
    out = {"starts": n, "by_gap": by_gap, "widest_ok_gap_mm": {str(k): v for k, v in sorted(widest.items())},
           "every_start_has_a_pair": len(widest) == n}
    if solo is not None:
        out["solo_pairs"] = {"ok": sum(int(r["ok"]) for r in solo),
                             "failed": [{"sample": r["sample"], "scale": r["scale"], "arm_arm_mm": r["arm_arm_mm"]}
                                        for r in solo if not r["ok"]],
                             "arm_arm_mm_min": min(r["arm_arm_mm"] for r in solo)}
    return out


# ---------------------------------------------------------------------------
# C2 press
# ---------------------------------------------------------------------------

# Contact models of the press (review of PR #21, round 2). "default": time constant 2 ms at a 1 ms step (2 x the step).
# It is soft: in a press the 2 g sprung tips sink up to about 0.6 mm into the table (tip_sink_mm in each case), so at
# a reached depth the flexures take less than the full 3 mm, and the hold loads depend on the contact model and the
# table's friction, not only on the flexures and gravity. "stiff": 0.5 ms at a 0.25 ms step, the same ratio; the
# presses are repeated with it at the profile's servo gains. Both use MuJoCo's defaults otherwise (pyramidal cone,
# friction 1).
CONTACT_VARIANTS = {"default": {"timestep": 0.001, "solref": [0.002, 1.0]},
                    "stiff": {"timestep": 0.00025, "solref": [0.0005, 1.0]}}
CONTACT_SOLREF = CONTACT_VARIANTS["default"]["solref"]
TIP_MASS_KG = 0.002  # sprung tip bodies (prior; their mass is already in the link inertials, so this adds 4 g)
JAW_CLOSED_M = P.APERTURE / 1000.0  # pads touching: where a jaw closed on nothing sits (see press_case)
PRESS_TOL_M = 5e-5  # the rigid tip point within 0.05 mm of 3 mm below the table (table friction makes the depth step by ~0.15 mm near 80 deg)
PRESS_MAX_ITERS = 20
PRESS_CMD_MAX_M = 0.02  # bound on the commanded depth (the search never needs more than 2x the bar)
# A negative command puts the IK target above the table: at some pitches the arm's sag alone takes the rigid tip point
# more than 3 mm below the table (both arms at 85 deg, open), so the search must be able to command less than 0.
PRESS_CMD_MIN_M = -0.01
PRESS_BRACKET_MIN_M = 1e-6  # a bracket of commands narrower than 0.001 mm that still straddles the band: a depth jump
KP_SCALES = (1.0, 4.0)  # the profile's arm servo gains, and 4x stiffer (sensitivity to the kp prior)
# (kp scale, contact model) of every flexure press: the profile's gains, 4x the gains, the profile's gains on stiff contacts
PRESS_VARIANTS = ((1.0, "default"), (4.0, "default"), (1.0, "stiff"))
SIDES_PRESSED = ("left", "right")
LOW_FRICTION_N = 0.5  # a press whose table friction on the tips stays below this counts as one the friction does not hold
AT_STOP_M = 1e-5  # a flexure within 0.01 mm of its travel stop counts as on the stop


def press_model(side: str, flexures: bool, kp_scale: float = 1.0, contact: str = "default") -> mujoco.MjModel:
    spec = M.actuated_variant_spec(side, f"{side}_")
    cv = CONTACT_VARIANTS[contact]
    solref = cv["solref"]
    spec.option.timestep = cv["timestep"]
    if kp_scale != 1.0:
        for j in am.JOINTS[:6]:  # the six arm servos; the gripper's kp is the grip flexure, not a servo gain
            a = spec.actuator(f"{side}_{j}")
            a.gainprm[0] *= kp_scale
            a.biasprm[1] *= kp_scale  # biasprm[2] holds the damping ratio (1): kv follows kp at compile time
    spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[1.0, 1.0, 0.02], pos=[0, 0, -0.02],
                            contype=0, conaffinity=1)
    for g in spec.geoms:
        g.solref = solref
        if g.name != "table":
            g.contype, g.conaffinity = 1, 0  # arm geoms touch the table only (no self contacts)
    if flexures:
        for link, stage, geoms in (("Fixed_Jaw", "lower_z", ("lower_wedge_grip", "lower_wedge_outer")),
                                   ("Moving_Jaw", "upper_z", ("upper_tip", "upper_tip_block"))):
            parent = spec.body(f"{side}_{link}")
            b = parent.add_body(name=f"{side}_{stage}_tip", pos=[0, 0, 0])
            b.mass = TIP_MASS_KG
            b.inertia = [1e-7, 1e-7, 1e-7]
            k = P.k(stage) * 1000.0
            j = b.add_joint(name=f"{side}_{stage}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1])
            j.stiffness = [k, 0.0, 0.0]  # MuJoCo 3.7: polynomial coefficients; linear spring
            j.springref = 0.0
            j.damping = [4 * math.sqrt(k * TIP_MASS_KG), 0.0, 0.0]  # twice critical
            j.range = [-P.BLADE[stage]["travel"] / 1000.0, 0.0]
            j.limited = mujoco.mjtLimited.mjLIMITED_TRUE
            for gname in geoms:
                g0 = spec.geom(f"{side}_{gname}")
                g1 = b.add_geom(name=f"{side}_{gname}_sprung", type=g0.type, size=g0.size, pos=g0.pos, quat=g0.quat,
                                contype=1, conaffinity=0)
                g1.mass = 0.0
                g1.solref = solref
                g0.contype, g0.conaffinity = 0, 0
    return spec.compile()


_PRESS_MODELS: dict = {}


def _press_model_cached(side: str, flexures: bool, kp_scale: float, contact: str = "default") -> mujoco.MjModel:
    key = (side, flexures, kp_scale, contact)
    if key not in _PRESS_MODELS:
        _PRESS_MODELS[key] = press_model(side, flexures, kp_scale, contact)
    return _PRESS_MODELS[key]


def _min_jerk(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def press_case(side: str, flexures: bool, tilt_deg: float, psi_deg: float, xy_base, jaw_ctrl: float,
               q_seed=None, press_cmd_m: float = PRESS_M, kp_scale: float = 1.0, contact: str = "default") -> dict | None:
    """One press: start at the pick pose (tip on the table), move the IK target press_cmd_m below the table
    (min-jerk, 1 s), hold 1.5 s; loads averaged over the last 0.5 s.

    press_cmd_m is the COMMANDED depth. The position servos sag and give, so the arm reaches a different depth:
    achieved_mm is how far the rigid lower fingertip point (where the tip would be without the flexure) sits
    below the table, averaged over the same window. press_to_depth searches the command that puts it at 3 mm.

    Closed jaw = jaw_ctrl JAW_CLOSED_M (pads touching). A real jaw closed on nothing stops at pad contact and
    its grip flexure takes the 4 mm closing command; the press model has no finger-finger contact, so a
    0.052 m command would carry the upper finger 4 mm past the lower one. The grip preload this leaves out
    (k_grip x 4 mm on the pinion) is added to the gripper's hold load in gripper_hold_with_preload_frac_stall.

    Also over the same window: tip_sink_mm, the deepest penetration of any arm geom into the table (how far contact
    softness lets the tips into it); the table's normal force on each finger (table_normal_lower_N,
    table_normal_upper_N: the Fixed_Jaw and Moving_Jaw links with their sprung tips) and its friction force
    (table_tangential_N, the magnitude of the summed tangential contact forces); table_contact_geoms_N, the mean normal
    force per geom that touches the table in the window (round 3: only the sprung tips should).

    peak_frac_cap and saturated look at the hold (from the end of the move). servo_load is the per-step check of
    Gate C's servo-load row (servo_load_monitor, review of PR #21, round 3) over EVERY step of the press (settle, move
    and hold), the grip preload added to the closed jaw's gripper: a step fails with a servo at its force cap (the cap
    is 0.59993 of stall, so a capped force reads under 60%), over 60% of stall, or the gripper past its flexure's stop.
    servo_load_pass covers SERVO_LOAD_JOINTS (the wrist servos and the gripper), C2's servos.
    """
    from training.kinematics import grasp
    from training.kinematics.ik import ArmIK

    m = _press_model_cached(side, flexures, kp_scale, contact)
    d = mujoco.MjData(m)
    ik = ArmIK(m, f"{side}_", tcp=PITCH_TCP)
    rot = grasp.grasp_rotation(math.radians(psi_deg), math.radians(tilt_deg))
    up = ik.solve([xy_base[0], xy_base[1], 0.0], rot, q_init=None if q_seed is None else np.asarray(q_seed))
    dn = ik.solve([xy_base[0], xy_base[1], -press_cmd_m], rot, q_init=up.q if up.success else None)
    if not (up.success and dn.success):
        return None
    jn = [f"{side}_{j}" for j in am.JOINTS]
    qadr = np.array([m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in jn])
    aid = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in jn])
    q_up = np.r_[up.q, jaw_ctrl]
    q_dn = np.r_[dn.q, jaw_ctrl]
    d.qpos[qadr] = q_up
    d.ctrl[aid] = q_up
    dt_ = m.opt.timestep
    t_settle, t_move, t_hold = 0.5, 1.0, 1.5
    n = int((t_settle + t_move + t_hold) / dt_)
    peak = np.zeros(len(jn))
    tail_f, tail_s, tail_n, tail_z, tail_c = [], [], [], [], []
    slides = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{s}") for s in ("lower_z", "upper_z")]
    tg = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table")
    groups = _finger_bodies(m, side)
    closed = jaw_ctrl >= JAW_CLOSED_M - 1e-9
    preload = grip_preload_torque_n_m() if closed else 0.0
    load = servo_load_monitor(m, aid, preload)  # every step: settle, move and hold
    for i in range(n):
        t = i * dt_
        s = _min_jerk((t - t_settle) / t_move)
        d.ctrl[aid] = q_up + (q_dn - q_up) * s
        mujoco.mj_step(m, d)
        load.update(d)
        f = d.actuator_force[aid].copy()
        if t >= t_settle + t_move:
            peak = np.maximum(peak, np.abs(f))
        if t >= t_settle + t_move + t_hold - 0.5:
            tail_f.append(f)
            tail_s.append([d.qpos[m.jnt_qposadr[j]] if j >= 0 else 0.0 for j in slides])
            tail_n.append(_table_normal_force(m, d, tg))
            tail_z.append(_tip_z(m, d, side))
            tail_c.append(_table_contacts(m, d, tg, groups))
    f_hold = np.mean(tail_f, axis=0)
    stall = np.array([P_STALL] * len(jn))
    cap = m.actuator_forcerange[aid, 1]
    # gripper: force (N) -> torque at the pinion
    torque = f_hold.copy()
    torque[-1] = f_hold[-1] * P.R_PITCH / 1000.0
    peak_t = peak.copy()
    peak_t[-1] = peak[-1] * P.R_PITCH / 1000.0
    cap_t = cap.copy()
    cap_t[-1] = cap[-1] * P.R_PITCH / 1000.0
    table_force = float(np.mean(tail_n))
    tc = {k: float(np.mean([c[k] for c in tail_c])) for k in tail_c[0] if k != "geoms"}
    touching = sorted({g for c in tail_c for g in c["geoms"]})
    geoms_n = {g: round(float(np.mean([c["geoms"].get(g, 0.0) for c in tail_c])), 3) for g in touching}
    defl = -np.mean(tail_s, axis=0)
    travel = [P.BLADE[s]["travel"] / 1000.0 for s in ("lower_z", "upper_z")]
    sl = load.result()
    return {"flexures": flexures, "tilt_deg": tilt_deg, "psi_deg": psi_deg, "jaw_ctrl": jaw_ctrl,
            "jaw": "closed" if closed else "open", "kp_scale": kp_scale, "contact": contact,
            "press_cmd_mm": round(press_cmd_m * 1000, 3), "achieved_mm": round(-float(np.mean(tail_z)) * 1000, 3),
            "hold_torque_N_m": dict(zip(am.JOINTS, np.round(torque, 4).tolist())),
            "hold_frac_stall": dict(zip(am.JOINTS, np.round(np.abs(torque) / stall, 4).tolist())),
            "gripper_hold_with_preload_frac_stall": round((abs(float(torque[-1])) + preload) / P_STALL, 4),
            "peak_frac_cap": dict(zip(am.JOINTS, np.round(peak_t / cap_t, 4).tolist())),
            "saturated": [j for j, a, c in zip(am.JOINTS, peak_t, cap_t) if a >= 0.999 * c],
            "servo_load": sl, "servo_load_pass": not any(sl["joints"][j]["steps_failed"] for j in SERVO_LOAD_JOINTS),
            "slide_defl_mm": np.round(defl * 1000, 3).tolist() if flexures else None,
            "flexure_at_stop": [bool(x >= tr - AT_STOP_M) for x, tr in zip(defl, travel)] if flexures else None,
            "table_normal_N": round(table_force, 3), "table_normal_lower_N": round(tc["lower"], 3),
            "table_normal_upper_N": round(tc["upper"], 3), "table_tangential_N": round(tc["tangential"], 3),
            "table_contact_geoms_N": geoms_n, "tip_sink_mm": round(tc["sink"] * 1000, 4)}


P_STALL = 2.942  # models/servos.json STS3215 derived stall_torque_N_m (read in run() and checked equal)


def grip_preload_torque_n_m() -> float:
    """The grip flexure's force at the 4 mm closing command, on the pinion (N m)."""
    return P.k("upper_x") * P.OVERTRAVEL_CMD * P.R_PITCH / 1000.0


# The joints Gate C's servo-load row and C2's bar cover (decision 031): the wrist servos and the gripper.
SERVO_LOAD_JOINTS = ("wrist_flex", "wrist_yaw_joint", "wrist_roll", "gripper")


def servo_load_monitor(m: mujoco.MjModel, aid, gripper_offset_n_m: float = 0.0) -> SL.ServoLoad:
    """The per-step servo-load check (servo_load.ServoLoad) over one arm's seven actuators, in am.JOINTS order: the
    gripper's slide force on the pinion's pitch radius, its grip flexure's stop as the slide's stop error, and an
    optional torque the model leaves out on the gripper (the closed jaw's grip preload in the C2 press)."""
    n = len(am.JOINTS)
    scale = [1.0] * (n - 1) + [P.R_PITCH / 1000.0]
    stop = [math.inf] * (n - 1) + [P.BLADE["upper_x"]["travel"] / 1000.0]
    offset = [0.0] * (n - 1) + [gripper_offset_n_m]
    return SL.ServoLoad(m, aid, am.JOINTS, scale, offset_torque=offset, stop_error=stop, stall=joint_stall_n_m())


def joint_stall_n_m() -> list[float]:
    """Each joint's servo stall torque (models/servos.json derived stall_torque_N_m), in am.JOINTS order."""
    s = json.loads((REPO / "models" / "servos.json").read_text())
    return [float(s["servos"][s["joint_servo_models"][j]]["derived"]["stall_torque_N_m"]) for j in am.JOINTS]


def _table_normal_force(m, d, tg: int) -> float:
    tot = 0.0
    w = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        if tg in (c.geom1, c.geom2):
            mujoco.mj_contactForce(m, d, i, w)
            tot += w[0]
    return float(tot)


def _finger_bodies(m, side: str) -> dict[str, set[int]]:
    """Body ids of each finger: the jaw link and, in the flexure model, its sprung tip body."""
    out = {}
    for name, bodies in (("lower", ("Fixed_Jaw", "lower_z_tip")), ("upper", ("Moving_Jaw", "upper_z_tip"))):
        ids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_{b}") for b in bodies}
        out[name] = {i for i in ids if i >= 0}
    return out


def _table_contacts(m, d, tg: int, groups: dict[str, set[int]]) -> dict[str, float]:
    """Normal force on the table per finger, the summed friction force's magnitude (world frame) and the deepest
    penetration (m) of any geom into the table, at this step; under "geoms", the normal force per touching geom (its
    name without the side prefix)."""
    out = {"lower": 0.0, "upper": 0.0, "tangential": 0.0, "sink": 0.0, "geoms": {}}
    w = np.zeros(6)
    ft = np.zeros(3)
    for i in range(d.ncon):
        c = d.contact[i]
        if tg not in (c.geom1, c.geom2):
            continue
        other = c.geom2 if c.geom1 == tg else c.geom1
        mujoco.mj_contactForce(m, d, i, w)
        body = m.geom_bodyid[other]
        for k, ids in groups.items():
            if body in ids:
                out[k] += w[0]
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, other) or f"{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, body)}/geom{other}"
        name = name.split("_", 1)[1] if name.startswith(("left_", "right_")) else name
        out["geoms"][name] = out["geoms"].get(name, 0.0) + float(w[0])
        frame = c.frame.reshape(3, 3)  # rows: normal, tangent 1, tangent 2 (world)
        ft += w[1] * frame[1] + w[2] * frame[2]
        out["sink"] = max(out["sink"], -float(c.dist))
    out["tangential"] = float(np.linalg.norm(ft))
    return out


def _tip_z(m, d, side: str) -> float:
    """World z of the rigid lower fingertip point (where the tip would be without the flexure)."""
    fj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_Fixed_Jaw")
    return float((d.xpos[fj] + d.xmat[fj].reshape(3, 3) @ np.array(PITCH_TCP))[2])


def press_to_depth(side: str, tilt_deg: float, psi_deg: float, xy_base, jaw_ctrl: float, q_seed,
                   kp_scale: float = 1.0, depth_m: float = PRESS_M, contact: str = "default") -> dict | None:
    """With the flexures: search the commanded depth until the rigid lower fingertip point sits depth_m below the
    table (within PRESS_TOL_M); the press that does, with the search history.

    Secant steps until a shallow and a deep press bracket the band, then regula falsi inside the bracket (bisection
    when a step would land near an end). Table friction can make the reached depth jump across the band (the tip sticks,
    then slips): if the bracket closes to PRESS_BRACKET_MIN_M without a hit, the deeper press is kept (a harsher press
    than the bar) and depth_jump_mm records both sides. reached is true only for a press within the band."""
    hist: list[tuple[float, float]] = []
    presses: list[dict] = []
    lo = hi = None  # (cmd, depth) of the deepest-commanded shallow press and the shallowest-commanded deep press
    cmd = depth_m
    hit = None
    jump = None
    for _ in range(PRESS_MAX_ITERS):
        res = press_case(side, True, tilt_deg, psi_deg, xy_base, jaw_ctrl, q_seed, cmd, kp_scale, contact)
        if res is None:
            return None
        a = res["achieved_mm"] / 1000.0
        hist.append((cmd, a))
        presses.append(res)
        if abs(a - depth_m) <= PRESS_TOL_M:
            hit = res
            break
        if a < depth_m:
            lo = (cmd, a) if lo is None or cmd > lo[0] else lo
        else:
            hi = (cmd, a) if hi is None or cmd < hi[0] else hi
        if lo is not None and hi is not None and lo[0] < hi[0]:
            (c0, a0), (c1, a1) = lo, hi
            w = c1 - c0
            if w < PRESS_BRACKET_MIN_M:
                jump = [round(a0 * 1000, 3), round(a1 * 1000, 3)]
                break
            cmd = c0 + (depth_m - a0) * w / (a1 - a0) if a1 > a0 else c0 + w / 2
            if not (c0 + 0.1 * w < cmd < c1 - 0.1 * w):
                cmd = c0 + w / 2
            continue
        if len(hist) >= 2 and abs(hist[-1][1] - hist[-2][1]) > 1e-7:
            (c0, a0), (c1, a1) = hist[-2], hist[-1]
            cmd = c1 + (depth_m - a1) * (c1 - c0) / (a1 - a0)
        else:
            cmd = cmd + (depth_m - a)
        cmd = min(max(cmd, PRESS_CMD_MIN_M), PRESS_CMD_MAX_M)
    if hit is not None:
        out = hit
    elif jump is not None:
        out = next(p for p, (c, _) in zip(presses, hist) if c == hi[0])
    else:
        out = min(presses, key=lambda p: abs(p["achieved_mm"] / 1000.0 - depth_m))
    out["reached"] = hit is not None
    out["depth_jump_mm"] = jump
    out["search_mm"] = [[round(c * 1000, 3), round(a * 1000, 3)] for c, a in hist]
    return out


def press_study(pitch_rows: list[dict], sides=SIDES_PRESSED) -> list[dict]:
    """Press at every pitch each arm's Tier-1 picks use: from the farthest such pick whose press IK solves, seeded
    with its pick pose, in the arm's base frame (the table plane is the same); open and closed jaw. Both arms: they
    are not mirror images (decision 002: the right arm is a renamed copy of the left; base yaws 160.8 and -134.2 deg),
    and the right arm alone uses 85 deg (one pick).

    With the flexures, each press is driven until the rigid tip point sits 3 mm below the table (press_to_depth), in
    each of PRESS_VARIANTS: the profile's servo gains, KP_SCALES' stiffer ones, and the profile's gains on stiffer
    contacts. With rigid fingers (the comparison), the same commanded depth as the flexure press at the profile's gains
    and default contacts; the table stops the tip, so it does not get 3 mm deep."""
    arms = {a.side: a for a in rig_arms()}
    out = []
    for side in sides:
        a = arms[side]
        c, s = math.cos(-a.base_yaw), math.sin(-a.base_yaw)
        tilts = sorted({r["pitch_deg"] for r in pitch_rows if r["pitch_deg"] is not None and r["arm"] == side},
                       reverse=True)
        for tilt in tilts:
            cand = sorted([r for r in pitch_rows if r["pitch_deg"] == tilt and r["arm"] == side],
                          key=lambda x: -x["reach_m"])
            for jaw in (0.0, JAW_CLOSED_M):
                for kp_scale, contact in PRESS_VARIANTS:
                    res = None
                    for r in cand:  # the farthest pick whose press IK solves
                        dx, dy = r["xy"][0] - a.base_pos[0], r["xy"][1] - a.base_pos[1]
                        xy_b = (c * dx - s * dy, s * dx + c * dy)
                        psi = r["psi_deg"] - math.degrees(a.base_yaw)
                        res = press_to_depth(side, tilt, psi, xy_b, jaw, r["q"], kp_scale, contact=contact)
                        if res is not None:
                            tag = {"arm": side, "pick": r["pick"], "sample": r["sample"], "reach_m": r["reach_m"],
                                   "xy_base_m": [round(float(v), 6) for v in xy_b]}
                            res.update(tag)
                            out.append(res)
                            if (kp_scale, contact) == PRESS_VARIANTS[0]:
                                rig = press_case(side, False, tilt, psi, xy_b, jaw, r["q"], res["press_cmd_mm"] / 1000.0)
                                if rig is not None:
                                    rig.update(tag)
                                out.append(rig or {"arm": side, "tilt_deg": tilt, "jaw_ctrl": jaw, "flexures": False,
                                                   "ik": "failed"})
                            break
                    if res is None:
                        out.append({"arm": side, "tilt_deg": tilt, "jaw_ctrl": jaw, "flexures": True, "kp_scale": kp_scale,
                                    "contact": contact, "ik": "failed"})
    return out


def _max_peak(cases: list[dict]) -> dict | None:
    """The largest actuator force during any move, as a fraction of its cap, and where."""
    best = None
    for c in cases:
        for j, v in c["peak_frac_cap"].items():
            if best is None or v > best["frac_cap"]:
                best = {"frac_cap": v, "joint": j, "arm": c.get("arm"), "tilt_deg": c["tilt_deg"], "jaw": c["jaw"]}
    return best


def _span(cases: list[dict], key, idx: int | None = None) -> list[float] | None:
    vals = [c[key] if idx is None else c[key][idx] for c in cases]
    return [min(vals), max(vals)] if vals else None


def _servo_load_summary(cases: list[dict]) -> dict:
    """The per-step servo-load check over a set of presses (SERVO_LOAD_JOINTS): how many fail, and per joint the
    largest torque and unclipped demand over every step, as fractions of stall, and the steps at the cap."""
    if not cases:
        return {"servo_load_failed": 0}
    per = {j: {"max_frac_stall": max(c["servo_load"]["joints"][j]["max_frac_stall"] for c in cases),
               "max_demand_frac_stall": max(c["servo_load"]["joints"][j]["max_demand_frac_stall"] for c in cases),
               "presses_at_cap": sum(1 for c in cases if c["servo_load"]["joints"][j]["steps_at_cap"]),
               "steps_at_cap": sum(c["servo_load"]["joints"][j]["steps_at_cap"] for c in cases),
               "presses_past_stop": sum(1 for c in cases if c["servo_load"]["joints"][j]["steps_past_stop"])}
           for j in SERVO_LOAD_JOINTS}
    failed = [{"arm": c.get("arm"), "tilt_deg": c["tilt_deg"], "jaw": c["jaw"], "joints": c["servo_load"]["failed"],
               "steps_failed": {j: c["servo_load"]["joints"][j]["steps_failed"] for j in SERVO_LOAD_JOINTS
                                if c["servo_load"]["joints"][j]["steps_failed"]}}
              for c in cases if not c["servo_load_pass"]]
    return {"servo_load_failed": len(failed), "servo_load_failures": failed, "servo_load_every_step": per}


def press_variant_key(kp_scale: float, contact: str) -> str:
    return f"flex_kp{kp_scale:g}" + ("" if contact == "default" else f"_{contact}")


def summarize_press(press: list[dict]) -> dict:
    """The C2 numbers the records quote: flexure presses at 3 mm achieved depth (per servo-gain scale and contact
    model), the rigid comparison, and how much the wrist loads move with the gains and with the contact model."""
    out = {}
    wrist = ("wrist_flex", "wrist_yaw_joint", "wrist_roll")
    for kp, contact in PRESS_VARIANTS:
        f = [c for c in press if c.get("flexures") and c.get("kp_scale") == kp and c.get("contact") == contact
             and "hold_frac_stall" in c]
        out[press_variant_key(kp, contact)] = {
            "cases": len(f), "ik_failed": sum(1 for c in press if c.get("flexures") and c.get("kp_scale") == kp
                                              and c.get("contact") == contact and c.get("ik") == "failed"),
            "arms": sorted({c["arm"] for c in f}), "reached_3mm": sum(c["reached"] for c in f),
            "depth_jumps": [{"arm": c["arm"], "tilt_deg": c["tilt_deg"], "jaw": c["jaw"], "depth_jump_mm": c["depth_jump_mm"]}
                            for c in f if c.get("depth_jump_mm")],
            "achieved_mm": _span(f, "achieved_mm"), "press_cmd_mm": _span(f, "press_cmd_mm"),
            "saturated": sum(1 for c in f if c["saturated"]),
            "flexure_at_stop": sum(1 for c in f if any(c["flexure_at_stop"])),
            "max_hold_frac_stall": {j: max(c["hold_frac_stall"][j] for c in f) for j in (*wrist, "gripper")} if f else None,
            "max_gripper_with_preload_frac_stall": max(c["gripper_hold_with_preload_frac_stall"] for c in f) if f else None,
            "max_peak_frac_cap": _max_peak(f),
            "lower_defl_mm": _span(f, "slide_defl_mm", 0), "upper_defl_mm": _span(f, "slide_defl_mm", 1),
            "table_N": _span(f, "table_normal_N"), "table_upper_N": _span(f, "table_normal_upper_N"),
            "table_tangential_N": _span(f, "table_tangential_N"), "tip_sink_mm": _span(f, "tip_sink_mm"),
            "rigid_part_on_table": [{"arm": c["arm"], "tilt_deg": c["tilt_deg"], "jaw": c["jaw"],
                                     "geoms_N": {g: v for g, v in c["table_contact_geoms_N"].items() if not g.endswith("_sprung")}}
                                    for c in f if any(not g.endswith("_sprung") for g in c["table_contact_geoms_N"])],
            **_servo_load_summary(f),
        }
    r = [c for c in press if c.get("flexures") is False and "hold_frac_stall" in c]
    out["rigid_kp1"] = {
        "cases": len(r),
        "achieved_mm": _span(r, "achieved_mm"),
        "saturated": sum(1 for c in r if c["saturated"]),
        "max_hold_frac_stall": {j: max(c["hold_frac_stall"][j] for c in r) for j in (*wrist, "gripper")} if r else None,
        "table_N": _span(r, "table_normal_N"), "table_tangential_N": _span(r, "table_tangential_N"),
        "tip_sink_mm": _span(r, "tip_sink_mm"),
        **_servo_load_summary(r),
    }
    # sensitivity: the same arm, pitch and jaw in two variants
    pairs: dict = {}
    for c in press:
        if c.get("flexures") and "hold_frac_stall" in c:
            pairs.setdefault((c["arm"], c["tilt_deg"], c["jaw"]), {})[(c["kp_scale"], c["contact"])] = c

    def diff(a, b, low_friction: bool = False) -> float | None:
        ds = [max(abs(v[a]["hold_frac_stall"][j] - v[b]["hold_frac_stall"][j]) for j in wrist)
              for v in pairs.values() if a in v and b in v
              and (not low_friction or max(v[a]["table_tangential_N"], v[b]["table_tangential_N"]) < LOW_FRICTION_N)]
        return round(max(ds), 4) if ds else None

    out["kp_sensitivity_max_wrist_diff_frac_stall"] = diff(PRESS_VARIANTS[0], PRESS_VARIANTS[1])
    out["contact_sensitivity_max_wrist_diff_frac_stall"] = diff(PRESS_VARIANTS[0], PRESS_VARIANTS[2])
    # the same split by how hard the table's friction holds the tip: below LOW_FRICTION_N in both presses, or not
    out["kp_sensitivity_low_friction_max_wrist_diff_frac_stall"] = diff(PRESS_VARIANTS[0], PRESS_VARIANTS[1], True)
    out["contact_sensitivity_low_friction_max_wrist_diff_frac_stall"] = diff(PRESS_VARIANTS[0], PRESS_VARIANTS[2], True)
    # the largest table load on the upper finger in any flexure press: it runs down the grip flexure's x-blades
    up = [c["table_normal_upper_N"] for c in press if c.get("flexures") and "hold_frac_stall" in c]
    out["max_upper_finger_table_N"] = max(up) if up else None
    return out


# ---------------------------------------------------------------------------
# Closing dynamics (decision 031 question 2: the slide inherits the profile's rotary armature and friction values)
# ---------------------------------------------------------------------------

CLOSE_SETTLE_S, CLOSE_RUN_S = 0.3, 1.5


def no_load_speed_rad_s() -> float:
    s = json.loads((REPO / "models" / "servos.json").read_text())
    return (math.pi / 3) / float(s["servos"]["STS3215"]["no_load_speed_s_per_60deg"]["value"])


def _gripper_ids(m: mujoco.MjModel, prefix: str = "left_") -> tuple[int, int, int]:
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, prefix + "gripper")
    return j, m.jnt_dofadr[j], mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, prefix + "gripper")


def _dof_inertia(m: mujoco.MjModel, dof: int) -> float:
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    full = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, full, d.qM)
    return float(full[dof, dof])


def _close_run(m: mujoco.MjModel, q_open: float, q_contact: float, q_cmd: float, rate: float | None) -> dict:
    """The jaw from open toward q_cmd, the arm held at q = 0: a step (rate None) or a ramp at `rate` (q units/s).
    t90: time to 90% of the stroke to pad contact; lag: the largest command-minus-position before contact."""
    j, dof, a = _gripper_ids(m)
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT  # closing on nothing: no jaw-link contacts (the
    # single-arm model collides the jaws with the wrist's Simulo box, which drags them)
    d = mujoco.MjData(m)
    qa = m.jnt_qposadr[j]
    d.qpos[qa] = q_open
    d.ctrl[a] = q_open
    dt_ = m.opt.timestep
    for _ in range(int(CLOSE_SETTLE_S / dt_)):
        mujoco.mj_step(m, d)
    sgn = 1.0 if q_cmd > q_open else -1.0
    target90 = q_open + 0.9 * (q_contact - q_open)
    t90, vmax, lag = None, 0.0, 0.0
    q0 = float(d.qpos[qa])
    for i in range(int(CLOSE_RUN_S / dt_)):
        t = (i + 1) * dt_
        c = q_cmd if rate is None else q_open + sgn * min(rate * t, abs(q_cmd - q_open))
        d.ctrl[a] = c
        mujoco.mj_step(m, d)
        q = float(d.qpos[qa])
        vmax = max(vmax, abs(float(d.qvel[dof])))
        if sgn * (q - q_contact) < 0:
            lag = max(lag, sgn * (c - q))
        if t90 is None and sgn * (q - target90) >= 0:
            t90 = t
    return {"t90_s": None if t90 is None else round(t90, 4), "peak_speed": round(vmax, 4), "max_lag": round(lag, 6),
            "start_q": round(q0, 6)}


def closing_study() -> dict:
    """The jaw closing on nothing in the actuated single-arm model (as Simulo injects actuators), arm held at q = 0,
    contacts off:
    the stock rig arm's revolute jaw (0.5 -> 1.11 rad, training.cloth.scene), the cloth variant's slide (0 -> pads
    touching, command 4 mm past), and the variant with the armature that would give it the stock jaw's natural
    frequency. Each with a step command and with a ramp at the STS3215's no-load speed (servos.json)."""
    from tools import actuator_study as ast
    from training.cloth.scene import GRIPPER_CLOSED_RAD, GRIPPER_OPEN_RAD

    rig_prof = json.loads(am.profile_path("left").read_text())
    stock = ast.actuated_model(am.urdf_path("left").read_text(), am.read_assets("left"), rig_prof["actuatorConfig"], "left_")
    var = M.actuated_variant_spec("left", "left_").compile()
    w_rad = no_load_speed_rad_s()
    r_m = P.R_PITCH / 1000.0
    _, dof_s, a_s = _gripper_ids(stock)
    _, dof_v, a_v = _gripper_ids(var)
    kp_s, kp_v = float(stock.actuator_gainprm[a_s, 0]), float(var.actuator_gainprm[a_v, 0])
    inertia_s, inertia_v = _dof_inertia(stock, dof_s), _dof_inertia(var, dof_v)
    w_s, w_v = math.sqrt(kp_s / inertia_s), math.sqrt(kp_v / inertia_v)
    arm_alt = kp_v / w_s**2 - (inertia_v - float(var.dof_armature[dof_v]))
    spec = M.actuated_variant_spec("left", "left_")
    spec.joint("left_gripper").armature = arm_alt
    alt = spec.compile()
    out = {"no_load_speed_rad_s": round(w_rad, 4), "no_load_rack_speed_m_s": round(w_rad * r_m, 5)}
    for name, m, q_open, q_contact, q_cmd, rate, unit in (
            ("stock_rig", stock, GRIPPER_OPEN_RAD, GRIPPER_CLOSED_RAD, GRIPPER_CLOSED_RAD, w_rad, "rad"),
            ("cloth_variant", var, 0.0, P.APERTURE / 1000.0, M.Q_MAX, w_rad * r_m, "m"),
            ("cloth_variant_stock_omega", alt, 0.0, P.APERTURE / 1000.0, M.Q_MAX, w_rad * r_m, "m")):
        _, dof, a = _gripper_ids(m)
        inertia = _dof_inertia(m, dof)
        out[name] = {
            "unit": unit, "armature": round(float(m.dof_armature[dof]), 6), "frictionloss": round(float(m.dof_frictionloss[dof]), 6),
            "damping": round(float(m.dof_damping[dof]), 6), "kp": round(float(m.actuator_gainprm[a, 0]), 4),
            "kv": round(-float(m.actuator_biasprm[a, 2]), 6), "dof_inertia": round(inertia, 6),
            "omega_n_rad_s": round(math.sqrt(float(m.actuator_gainprm[a, 0]) / inertia), 3),
            "forcerange": [round(float(v), 4) for v in m.actuator_forcerange[a]],
            "stroke_to_contact": round(abs(q_contact - q_open), 6),
            "no_load_stroke_time_s": round(abs(q_contact - q_open) / rate, 4),
            "step": _close_run(m, q_open, q_contact, q_cmd, None),
            "ramp_no_load_speed": _close_run(m, q_open, q_contact, q_cmd, rate),
        }
    return out


# ---------------------------------------------------------------------------
# C5 gravity
# ---------------------------------------------------------------------------


def gravity_study() -> dict:
    from tools import actuator_study as ast

    lo, hi = ast.planning_limits()
    rng = np.random.default_rng(ast.SEED)
    qs = rng.uniform(lo, hi, size=(ast.N_GRAVITY, len(ast.JOINTS)))
    stall = ast.stall_nm()
    rig_prof = json.loads(am.profile_path("left").read_text())
    stock = ast.actuated_model(am.urdf_path("left").read_text(), am.read_assets("left"), rig_prof["actuatorConfig"], "left_")
    var = M.actuated_variant_spec("left", "left_").compile()
    qv = qs.copy()
    qv[:, 6] = (qs[:, 6] - lo[6]) / (hi[6] - lo[6]) * M.Q_MAX  # same draws, mapped onto the slide's range
    out = {}
    for name, m, q in (("stock_rig", stock, qs), ("cloth_variant", var, qv)):
        g = np.abs(ast.gravity(m, q))
        if name == "cloth_variant":
            g[:, 6] *= P.R_PITCH / 1000.0  # N -> N m at the pinion
        fj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_Fixed_Jaw")
        out[name] = {"distal_mass_kg": round(float(m.body_subtreemass[fj]), 5),
                     "gravity_max_frac_stall": dict(zip(ast.JOINTS, (g.max(0) / stall).round(4).tolist())),
                     "gravity_p99_frac_stall": dict(zip(ast.JOINTS, (np.percentile(g, 99, axis=0) / stall).round(4).tolist()))}
    return {"n_poses": int(ast.N_GRAVITY), "seed": int(ast.SEED), **out}


# ---------------------------------------------------------------------------
# The registered run
# ---------------------------------------------------------------------------


def config() -> dict:
    return {"tilts_deg": list(TILTS_DEG), "psi_deg": list(PSI_DEG), "plate_mm": PLATE_MM, "press_m": PRESS_M,
            "press_tol_m": PRESS_TOL_M, "press_max_iters": PRESS_MAX_ITERS, "press_cmd_max_m": PRESS_CMD_MAX_M,
            "press_cmd_min_m": PRESS_CMD_MIN_M, "press_bracket_min_m": PRESS_BRACKET_MIN_M, "low_friction_n": LOW_FRICTION_N,
            "kp_scales": list(KP_SCALES), "jaw_closed_m": JAW_CLOSED_M,
            "finger_geoms": list(FINGER_GEOMS), "tcp_f_m": list(PITCH_TCP), "tip_mass_kg": TIP_MASS_KG, "contact_solref": CONTACT_SOLREF,
            "contact_variants": CONTACT_VARIANTS, "press_variants": [list(v) for v in PRESS_VARIANTS],
            "sides_pressed": list(SIDES_PRESSED), "contact_cone": "pyramidal (MuJoCo default)", "friction": "MuJoCo default (1)",
            "flexure_k_N_per_mm": {k: round(P.k(k), 4) for k in P.BLADE},
            "flexure_t_mm": {k: v["t"] for k, v in P.BLADE.items()},
            "closing_settle_s": CLOSE_SETTLE_S, "closing_run_s": CLOSE_RUN_S,
            "workers": WORKERS, "variant_rig": "models/rig-cloth/rig.json", "jaw_open_gap_mm": P.APERTURE,
            "servo_load": {"joints": list(SERVO_LOAD_JOINTS), "limit_frac_stall": SL.LIMIT_FRAC, "at_cap_frac": SL.AT_CAP_FRAC,
                           "gripper_stop_error_m": P.BLADE["upper_x"]["travel"] / 1000.0, "every_step": True}}


def run(workers: int = WORKERS) -> dict:
    s = json.loads((REPO / "models" / "servos.json").read_text())
    assert abs(s["servos"]["STS3215"]["derived"]["stall_torque_N_m"] - P_STALL) < 1e-9
    t0 = time.time()
    rows = pitch_study(workers)
    t1 = time.time()
    press = press_study(rows)
    t2 = time.time()
    grav = gravity_study()
    t3 = time.time()
    closing = closing_study()
    t4 = time.time()
    return {"pitch_rows": rows, "pitch": summarize_pitch(rows),
            "pinch_by_tilt": {"new": pinch_by_tilt("new"), "stock": pinch_by_tilt("stock")},
            "press": press, "press_summary": summarize_press(press), "gravity": grav, "closing": closing,
            "wall_s": {"pitch": round(t1 - t0, 1), "press": round(t2 - t1, 1), "gravity": round(t3 - t2, 1),
                       "closing": round(t4 - t3, 1)}}


def main(argv: list[str] | None = None) -> int:
    from tools import robot_sim
    from training.cloth.sweep import power_state
    from training.studies.gate_a import common

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--no-record", metavar="JSON", help="write the full result to this file (outside the repo) and no records")
    ap.add_argument("--supersedes", help="run_id this run corrects (experiments/README.md)")
    ap.add_argument("--hem-pair", action="store_true", help="run only the both-arms hem-corner study (its own run)")
    args = ap.parse_args(argv)
    if args.hem_pair:
        return main_hem_pair(args)
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + "-C-gripper-sim-checks"
    rec = robot_sim.run_record_fields(REPO)
    p0 = power_state()
    t = time.time()
    res = run(args.workers)
    wall = time.time() - t
    p1 = power_state()
    rec = common.recheck_clean(rec)  # before this run writes anything into the repo
    if args.no_record:
        Path(args.no_record).write_text(json.dumps(res, indent=1, default=float) + "\n")
        print(json.dumps(res["pitch"], indent=1, default=float))
        return 0
    raw_dir = common.raw_root() / "runs" / run_id
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "sim_checks.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    summary = {k: v for k, v in res.items() if k != "pitch_rows"}
    summary["run_id"] = run_id
    if args.supersedes:
        summary["supersedes"] = args.supersedes
    out = M.REPO / "hardware" / "gripper" / "results" / "sim_checks.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1, default=float) + "\n")
    pitch = res["pitch"]
    ps = res["press_summary"]
    f1, f4 = ps[press_variant_key(*PRESS_VARIANTS[0])], ps[press_variant_key(*PRESS_VARIANTS[1])]
    fs = ps[press_variant_key(*PRESS_VARIANTS[2])]
    cl = res["closing"]
    metrics = {
        "pitch_jobs": pitch["jobs"], "pitch_solved": pitch["solved"], "pitch_min_deg": pitch["pitch_min_deg"],
        "pitch_hist": pitch["pitch_hist"], "plate_caught": pitch["plate_caught"],
        "pinch_floor_new_45deg_mm": next(r["floor_mm"] for r in res["pinch_by_tilt"]["new"] if r["tilt_deg"] == 45),
        "pinch_floor_stock_80deg_mm": next(r["floor_mm"] for r in res["pinch_by_tilt"]["stock"] if r["tilt_deg"] == 80),
        "press_cases_flex": f1["cases"], "press_flex_arms": f1["arms"], "press_flex_reached_3mm": f1["reached_3mm"],
        "press_flex_achieved_mm": f1["achieved_mm"], "press_flex_cmd_mm": f1["press_cmd_mm"],
        "press_flex_saturated": f1["saturated"], "press_flex_at_stop": f1["flexure_at_stop"],
        "press_flex_max_hold_frac_stall": f1["max_hold_frac_stall"],
        "press_flex_max_gripper_with_preload_frac_stall": f1["max_gripper_with_preload_frac_stall"],
        "press_flex_stiff_servo_max_hold_frac_stall": f4["max_hold_frac_stall"], "press_flex_stiff_servo_saturated": f4["saturated"],
        "press_kp_sensitivity_max_wrist_diff_frac_stall": ps["kp_sensitivity_max_wrist_diff_frac_stall"],
        "press_flex_tip_sink_mm": f1["tip_sink_mm"], "press_flex_table_tangential_N": f1["table_tangential_N"],
        "press_flex_stiff_contact_max_hold_frac_stall": fs["max_hold_frac_stall"],
        "press_flex_stiff_contact_saturated": fs["saturated"], "press_flex_stiff_contact_tip_sink_mm": fs["tip_sink_mm"],
        "press_contact_sensitivity_max_wrist_diff_frac_stall": ps["contact_sensitivity_max_wrist_diff_frac_stall"],
        "press_kp_sensitivity_low_friction_max_wrist_diff_frac_stall": ps["kp_sensitivity_low_friction_max_wrist_diff_frac_stall"],
        "press_contact_sensitivity_low_friction_max_wrist_diff_frac_stall":
            ps["contact_sensitivity_low_friction_max_wrist_diff_frac_stall"],
        "press_depth_jumps": sum(len(ps[press_variant_key(*v)]["depth_jumps"]) for v in PRESS_VARIANTS),
        "press_flex_rigid_part_on_table": {press_variant_key(*v): len(ps[press_variant_key(*v)]["rigid_part_on_table"])
                                           for v in PRESS_VARIANTS},
        "press_max_upper_finger_table_N": ps["max_upper_finger_table_N"],
        "press_rigid_saturated": ps["rigid_kp1"]["saturated"], "press_rigid_max_hold_frac_stall": ps["rigid_kp1"]["max_hold_frac_stall"],
        "press_servo_load_failed": {k: ps[k]["servo_load_failed"] for k in [press_variant_key(*v) for v in PRESS_VARIANTS] + ["rigid_kp1"]},
        "press_servo_load_max_frac_stall_every_step": {
            k: {j: ps[k]["servo_load_every_step"][j]["max_frac_stall"] for j in SERVO_LOAD_JOINTS}
            for k in [press_variant_key(*v) for v in PRESS_VARIANTS] + ["rigid_kp1"] if "servo_load_every_step" in ps[k]},
        "press_servo_load_max_demand_frac_stall": {
            k: {j: ps[k]["servo_load_every_step"][j]["max_demand_frac_stall"] for j in SERVO_LOAD_JOINTS}
            for k in [press_variant_key(*v) for v in PRESS_VARIANTS] + ["rigid_kp1"] if "servo_load_every_step" in ps[k]},
        "closing_omega_n_rad_s": {k: cl[k]["omega_n_rad_s"] for k in ("stock_rig", "cloth_variant", "cloth_variant_stock_omega")},
        "closing_step_t90_s": {k: cl[k]["step"]["t90_s"] for k in ("stock_rig", "cloth_variant", "cloth_variant_stock_omega")},
        "gravity_wrist_flex_max_frac_stall": {k: res["gravity"][k]["gravity_max_frac_stall"]["wrist_flex"]
                                              for k in ("stock_rig", "cloth_variant")},
    }
    line = {"run_id": run_id, "date": now.isoformat(timespec="seconds"), "kind": "study", "phase": "C", "gate": None,
            **rec, "config_hash": common.config_hash(config()), "config": config(), "seeds": [int(res["gravity"]["seed"])],
            "wall_time_s": round(wall, 1), "metrics": metrics,
            "logs": [common.raw_rel(run_id, "sim_checks.json"), "hardware/gripper/results/sim_checks.json"],
            "media": [], "power": {"start": p0, "end": p1},
            "notes": "decision 031: Tier-1 pick pitches with the cloth gripper, tilted pinch on a 0.8 mm plate, C2 press "
                     "driven to 3 mm achieved depth on both arms (profile and 4x servo gains; default and stiff contacts), "
                     "C5 gravity (seed 0, decision 003's draw), jaw closing dynamics; per-step servo-load check (a servo at its "
                     f"force cap fails, review round 3); z-flexure blades {P.BLADE['upper_z']['t']:g} mm (upper), "
                     f"{P.BLADE['lower_z']['t']:g} mm (lower); no cloth"}
    if args.supersedes:
        line["supersedes"] = args.supersedes
    common.append_registry(line)
    print(run_id)
    return 0


def hem_pair_config() -> dict:
    return {"picks": HEM_PAIR_PICKS, "gaps_mm": list(HEM_PAIR_GAPS_MM), "tilts_deg": list(TILTS_DEG), "psi_deg": list(PSI_DEG),
            "plate_mm": PLATE_MM, "finger_geoms": list(FINGER_GEOMS), "tcp_f_m": list(PITCH_TCP), "workers": WORKERS,
            "variant_rig": "models/rig-cloth/rig.json", "jaw_open_gap_mm": P.APERTURE,
            "pair_rule": "steepest shallower tilt, then steepest sum; arm-arm >= 10 mm (decision 006)",
            "starts": "the pitch study's 17 zone samples (pick_jobs)"}


def main_hem_pair(args) -> int:
    from tools import robot_sim
    from training.cloth.sweep import power_state
    from training.studies.gate_a import common

    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + "-C-gripper-hem-pair"
    rec = robot_sim.run_record_fields(REPO)
    p0 = power_state()
    t = time.time()
    rows, solo = hem_pair_study(args.workers)
    wall = time.time() - t
    p1 = power_state()
    rec = common.recheck_clean(rec)
    res = {"rows": rows, "solo_pairs": solo, "summary": summarize_hem_pair(rows, solo), "wall_s": round(wall, 1)}
    if args.no_record:
        Path(args.no_record).write_text(json.dumps(res, indent=1, default=float) + "\n")
        print(json.dumps(res["summary"], indent=1, default=float))
        return 0
    raw_dir = common.raw_root() / "runs" / run_id
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "hem_pair.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    res["run_id"] = run_id
    if args.supersedes:
        res["supersedes"] = args.supersedes
    out = M.REPO / "hardware" / "gripper" / "results" / "hem_pair.json"
    out.write_text(json.dumps(res, indent=1, default=float) + "\n")
    sm = res["summary"]
    metrics = {"starts": sm["starts"], "every_start_has_a_pair": sm["every_start_has_a_pair"], "solo_pairs": sm["solo_pairs"],
               "widest_ok_gap_mm": sm["widest_ok_gap_mm"],
               "by_gap": {g: {k: v[k] for k in ("ok", "failed_scales", "pitch_hist", "pitch_min_deg", "pitch_below_solo",
                                                "arm_arm_mm_min", "plate_caught", "best_arm_arm_mm_of_failed")}
                          for g, v in sm["by_gap"].items()}}
    line = {"run_id": run_id, "date": now.isoformat(timespec="seconds"), "kind": "study", "phase": "C", "gate": None,
            **rec, "config_hash": common.config_hash(hem_pair_config()), "config": hem_pair_config(), "seeds": [],
            "wall_time_s": round(wall, 1), "metrics": metrics,
            "logs": [common.raw_rel(run_id, "hem_pair.json"), "hardware/gripper/results/hem_pair.json"],
            "media": [], "power": {"start": p0, "end": p1},
            "notes": "decision 031, review round 4: the hem fold with both arms at once (decision 020, Gate A's hem2) with "
                     "the cloth gripper: per start, the steepest pair of hem-corner pick poses that clear each other, at "
                     "jaw openings 48, 36, 24 and 12 mm; and the pitch study's own solo corner poses checked together; no cloth"}
    if args.supersedes:
        line["supersedes"] = args.supersedes
    common.append_registry(line)
    print(run_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
