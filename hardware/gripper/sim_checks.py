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
   stops at their travel) presses the lower fingertip 3 mm below the table
   at 90/75/60/45 deg, jaw open and closed; every servo's held force vs
   its cap and stall. The same with rigid fingers for comparison.
4. gravity (C5): decision 003's 20,000-pose gravity study (seed 0, the
   planning limits) on the variant vs the stock rig arm.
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
# C2 press
# ---------------------------------------------------------------------------

CONTACT_SOLREF = [0.002, 1.0]  # stiff contacts (2 x the 1 ms step), so the table, not contact softness, takes the press
TIP_MASS_KG = 0.002  # sprung tip bodies (prior; their mass is already in the link inertials, so this adds 4 g)


def press_model(side: str, flexures: bool) -> mujoco.MjModel:
    spec = M.actuated_variant_spec(side, f"{side}_")
    spec.option.timestep = 0.001
    spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[1.0, 1.0, 0.02], pos=[0, 0, -0.02],
                            contype=0, conaffinity=1)
    for g in spec.geoms:
        g.solref = CONTACT_SOLREF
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
                g1.solref = CONTACT_SOLREF
                g0.contype, g0.conaffinity = 0, 0
    return spec.compile()


def _min_jerk(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def press_case(side: str, flexures: bool, tilt_deg: float, psi_deg: float, xy_base, jaw_ctrl: float,
               q_seed=None) -> dict | None:
    from training.kinematics import grasp
    from training.kinematics.ik import ArmIK

    m = press_model(side, flexures)
    d = mujoco.MjData(m)
    ik = ArmIK(m, f"{side}_", tcp=PITCH_TCP)
    rot = grasp.grasp_rotation(math.radians(psi_deg), math.radians(tilt_deg))
    # start with the tip on the table (the pick pose), then press 3 mm below it
    up = ik.solve([xy_base[0], xy_base[1], 0.0], rot, q_init=None if q_seed is None else np.asarray(q_seed))
    dn = ik.solve([xy_base[0], xy_base[1], -PRESS_M], rot, q_init=up.q if up.success else None)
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
    tail_f, tail_s, tail_n = [], [], []
    slides = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{s}") for s in ("lower_z", "upper_z")]
    tg = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table")
    for i in range(n):
        t = i * dt_
        s = _min_jerk((t - t_settle) / t_move)
        d.ctrl[aid] = q_up + (q_dn - q_up) * s
        mujoco.mj_step(m, d)
        f = d.actuator_force[aid].copy()
        if t >= t_settle + t_move:
            peak = np.maximum(peak, np.abs(f))
        if t >= t_settle + t_move + t_hold - 0.5:
            tail_f.append(f)
            tail_s.append([d.qpos[m.jnt_qposadr[j]] if j >= 0 else 0.0 for j in slides])
            tail_n.append(_table_normal_force(m, d, tg))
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
    return {"flexures": flexures, "tilt_deg": tilt_deg, "psi_deg": psi_deg, "jaw_ctrl": jaw_ctrl,
            "hold_torque_N_m": dict(zip(am.JOINTS, np.round(torque, 4).tolist())),
            "hold_frac_stall": dict(zip(am.JOINTS, np.round(np.abs(torque) / stall, 4).tolist())),
            "peak_frac_cap": dict(zip(am.JOINTS, np.round(peak_t / cap_t, 4).tolist())),
            "saturated": [j for j, a, c in zip(am.JOINTS, peak_t, cap_t) if a >= 0.999 * c],
            "slide_defl_mm": np.round(-np.mean(tail_s, axis=0) * 1000, 3).tolist() if flexures else None,
            "table_normal_N": round(table_force, 3),
            "tip_z_mm": round(_tip_z(m, d, side) * 1000, 3)}


P_STALL = 2.942  # models/servos.json STS3215 derived stall_torque_N_m (read in run() and checked equal)


def _table_normal_force(m, d, tg: int) -> float:
    tot = 0.0
    w = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        if tg in (c.geom1, c.geom2):
            mujoco.mj_contactForce(m, d, i, w)
            tot += w[0]
    return float(tot)


def _tip_z(m, d, side: str) -> float:
    """World z of the rigid lower fingertip point (where the tip would be without the flexure)."""
    fj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_Fixed_Jaw")
    return float((d.xpos[fj] + d.xmat[fj].reshape(3, 3) @ np.array(PITCH_TCP))[2])


def press_study(pitch_rows: list[dict]) -> list[dict]:
    """Press at every pitch the left arm's Tier-1 picks use: from the farthest such pick whose press IK solves, seeded
    with its pick pose, in the arm's base frame (the table plane is the same); open and closed jaw, with and without
    the flexures."""
    arms = {a.side: a for a in rig_arms()}
    out = []
    tilts = sorted({r["pitch_deg"] for r in pitch_rows if r["pitch_deg"] is not None and r["arm"] == "left"}, reverse=True)
    a = arms["left"]
    c, s = math.cos(-a.base_yaw), math.sin(-a.base_yaw)
    for tilt in tilts:
        cand = sorted([r for r in pitch_rows if r["pitch_deg"] == tilt and r["arm"] == "left"], key=lambda x: -x["reach_m"])
        for jaw in (0.0, M.Q_MAX):
            for flex in (True, False):
                res = None
                for r in cand:  # the farthest pick whose 3 mm press IK solves
                    dx, dy = r["xy"][0] - a.base_pos[0], r["xy"][1] - a.base_pos[1]
                    xy_b = (c * dx - s * dy, s * dx + c * dy)
                    res = press_case("left", flex, tilt, r["psi_deg"] - math.degrees(a.base_yaw), xy_b, jaw, r["q"])
                    if res is not None:
                        res.update({"pick": r["pick"], "sample": r["sample"], "reach_m": r["reach_m"]})
                        break
                out.append(res or {"tilt_deg": tilt, "jaw_ctrl": jaw, "flexures": flex, "ik": "failed"})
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
            "finger_geoms": list(FINGER_GEOMS), "tcp_f_m": list(PITCH_TCP), "tip_mass_kg": TIP_MASS_KG, "contact_solref": CONTACT_SOLREF,
            "workers": WORKERS, "variant_rig": "models/rig-cloth/rig.json", "jaw_open_gap_mm": P.APERTURE}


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
    return {"pitch_rows": rows, "pitch": summarize_pitch(rows),
            "pinch_by_tilt": {"new": pinch_by_tilt("new"), "stock": pinch_by_tilt("stock")},
            "press": press, "gravity": grav,
            "wall_s": {"pitch": round(t1 - t0, 1), "press": round(t2 - t1, 1), "gravity": round(t3 - t2, 1)}}


def main(argv: list[str] | None = None) -> int:
    from tools import robot_sim
    from training.cloth.sweep import power_state
    from training.studies.gate_a import common

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--no-record", metavar="JSON", help="write the full result to this file (outside the repo) and no records")
    args = ap.parse_args(argv)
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
    out = M.REPO / "hardware" / "gripper" / "results" / "sim_checks.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1, default=float) + "\n")
    pitch = res["pitch"]
    flex_ok = [c for c in res["press"] if c.get("flexures") and "hold_frac_stall" in c]
    metrics = {
        "pitch_jobs": pitch["jobs"], "pitch_solved": pitch["solved"], "pitch_min_deg": pitch["pitch_min_deg"],
        "pitch_hist": pitch["pitch_hist"], "plate_caught": pitch["plate_caught"],
        "pinch_floor_new_45deg_mm": next(r["floor_mm"] for r in res["pinch_by_tilt"]["new"] if r["tilt_deg"] == 45),
        "pinch_floor_stock_80deg_mm": next(r["floor_mm"] for r in res["pinch_by_tilt"]["stock"] if r["tilt_deg"] == 80),
        "press_cases_flex": len(flex_ok),
        "press_flex_saturated": sum(1 for c in flex_ok if c["saturated"]),
        "press_flex_max_wrist_frac_stall": max(max(c["hold_frac_stall"][j] for j in ("wrist_flex", "wrist_yaw_joint", "wrist_roll"))
                                               for c in flex_ok) if flex_ok else None,
        "press_flex_max_gripper_frac_stall": max(c["hold_frac_stall"]["gripper"] for c in flex_ok) if flex_ok else None,
        "gravity_wrist_flex_max_frac_stall": {k: res["gravity"][k]["gravity_max_frac_stall"]["wrist_flex"]
                                              for k in ("stock_rig", "cloth_variant")},
    }
    line = {"run_id": run_id, "date": now.isoformat(timespec="seconds"), "kind": "study", "phase": "C", "gate": None,
            **rec, "config_hash": common.config_hash(config()), "config": config(), "seeds": [],
            "wall_time_s": round(wall, 1), "metrics": metrics,
            "logs": [common.raw_rel(run_id, "sim_checks.json"), "hardware/gripper/results/sim_checks.json"],
            "media": [], "power": {"start": p0, "end": p1},
            "notes": "decision 031: Tier-1 pick pitches with the cloth gripper, tilted pinch on a 0.8 mm plate, C2 press, "
                     "C5 gravity; no cloth"}
    common.append_registry(line)
    print(run_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
