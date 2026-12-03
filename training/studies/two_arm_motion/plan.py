"""Plan the first two-arm motion on the rig: park, the hem fold's two corners with both arms at once, park (decision 021).

This is a SCRIPTED demonstration on the nominal start, not Phase D's executor. Everything runs on the native
rig model (models/rig/rig.xml) with the frozen IK of decision 006 (training.kinematics.ik) and its
sweep-bounded collision check (training.kinematics.collision), plus the CAD-mesh self-collision check of the
placement study and the camera platform's boxes.

Targets (decision 020: the hem fold with both arms at once): the nominal Tier-1 start of placement.json
(size x1, no offset); the left arm takes the hem strip's bottom-left corner, the right arm its bottom-right
corner (flat_shirt.fold_plan's hem_up picks, as the placement study's hem2), and each lays it on the collar
line (the picks' place_in_target points).

Grasps: the from_above policy of decision 020 (top-down, or pinches tilted 75, 60 or 45 deg down), at the
placement study's heights (reach_map.family_tcp_z) and its 15 deg yaw grid. A grasp is a candidate for an arm
when the IK solves it with the arm-table, arm-arm and CAD self-collision checks passing and the other arm
parked, and the TCP can rise LIFT_M straight up from it with the IK warm-started every STEP_M (no joint moving
more than JUMP_RAD between steps, so the solution stays on one branch).

Path per arm (TCP, straight lines every STEP_M, orientation slerped, IK warm-started):
    park -> above pick                    joint-space straight line
    above pick -> pick                    Cartesian, straight down LIFT_M
    close the gripper (to the largest angle <= GRIP_CLOSE_RAD that keeps the table margin)
    pick -> above pick -> apex -> above place -> place
                                          Cartesian; apex = midpoint of the two "above" points at APEX_Z_M
    open the gripper
    place -> above place                  Cartesian, straight up LIFT_M
    above place -> park                   joint-space straight line

Selection (deterministic): per arm, every (pick, place) pair of candidate grasps whose carry solves, ranked by
joint travel (sum of |dq| along the carry), the first TOP_K kept; then left x right pairs ranked by the smallest
arm-arm distance along the carry (CARRY_SCREEN_SAMPLES points), largest first; the first pair whose whole motion
passes `check_motion` is the plan.

check_motion: both arms move together on one normalized path parameter, so between consecutive knots of either
arm both are linear in it; the two-arm waypoints are taken at the union of both arms' knots, which makes the
checked joint-space segments exactly the commanded path. Every segment is sampled with decision 006's sweep
bound (no geom point moves more than 10 mm between samples) and each sample must pass: arm-arm >= 10 mm,
arm-table >= 5 mm (decision 006), CAD self-collision free for both arms, and every arm box >= PLATFORM_CLEARANCE_M
from the camera platform placeholder and the ZED Mini body.
"""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass, field

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from tools import rig_model as rmod
from training.kinematics.collision import CollisionChecker, box_box_distance
from training.kinematics.ik import ArmIK
from training.kinematics.rig import ArmPlacement, Rig

PREFIXES = ("left_", "right_")
CORNERS = {"left_": "bottom_left_corner", "right_": "bottom_right_corner"}
POLICY = "from_above"
LIFT_M = 0.05
APEX_Z_M = 0.10
STEP_M = 0.005
JUMP_RAD = 0.15
TOP_K = 40
CARRY_SCREEN_SAMPLES = 25
GRIP_OPEN_RAD = 0.0
GRIP_CLOSE_RAD = 0.8  # below the 0.835 rad at which the stock jaws' boxes meet (training/kinematics/grasp.py)
GRIP_SEARCH_STEPS = 16
PLATFORM_CLEARANCE_M = 0.03  # decision 008's platform margin
PLATFORM_EXACT_BELOW_M = 0.10
PLATFORM_GEOMS = ("platform_placeholder_post", "platform_placeholder_boom", "platform_placeholder_clamp", "zed_mini_body")


def config() -> dict:
    return {"policy": POLICY, "lift_m": LIFT_M, "apex_z_m": APEX_Z_M, "step_m": STEP_M, "jump_rad": JUMP_RAD, "top_k": TOP_K,
            "carry_screen_samples": CARRY_SCREEN_SAMPLES, "grip_open_rad": GRIP_OPEN_RAD, "grip_close_rad": GRIP_CLOSE_RAD,
            "platform_clearance_m": PLATFORM_CLEARANCE_M, "corners": CORNERS}


# ---------------------------------------------------------------------------
# The rig for planning
# ---------------------------------------------------------------------------


def planning_rig(model: mujoco.MjModel | None = None) -> Rig:
    """rig.xml wrapped for training.kinematics (the arms by name prefix; the table is the plane z = 0)."""
    m = rmod.load_rig() if model is None else model
    return Rig(m, (ArmPlacement("left"), ArmPlacement("right")), "box")


def park_poses() -> dict[str, np.ndarray]:
    d = json.loads((rmod.REPO_ROOT / "models" / "rig" / "park_poses.json").read_text())
    return {f"{s}_": np.asarray(a["q_rad"], float) for s, a in d["arms"].items()}


def hem_targets(placement: dict | None = None) -> dict[str, dict[str, np.ndarray]]:
    """{prefix: {"pick": xy, "place": xy}} in the zone frame for the nominal start (module docstring)."""
    from training.garment import flat_shirt as fs
    from training.garment.tier1 import shirt_to_zone

    pl = placement or json.loads((rmod.REPO_ROOT / "models" / "rig" / "placement.json").read_text())
    p = fs.ShirtParams(**pl["shirt"]["params_m"])
    n = pl["shirt"]["nominal_pose"]
    hem = {s.name: s for s in fs.fold_plan(p)}["hem_up"]
    z = lambda v: shirt_to_zone(v, n["x"], n["y"], math.radians(n["yaw_deg"]))[0]  # noqa: E731
    return {pre: {"pick": z(hem.picks[c]), "place": z(hem.place_in_target[c])} for pre, c in CORNERS.items()}


# ---------------------------------------------------------------------------
# Cartesian paths
# ---------------------------------------------------------------------------


@dataclass
class Grasp:
    family: str
    psi_deg: float  # world yaw of the grasp frame (training.kinematics.grasp.grasp_rotation)
    p: np.ndarray  # TCP position
    R: np.ndarray  # gripper frame
    q: np.ndarray  # IK solution (6)
    up: list[np.ndarray] = field(default_factory=list)  # the lift, STEP_M at a time, last = LIFT_M above


@dataclass
class Carry:
    pick: Grasp
    place: Grasp
    knots: list[np.ndarray]  # from the pick (first) to the place (last), 6 values each
    retreat: list[np.ndarray]  # from the place straight up, STEP_M at a time, last = LIFT_M above
    travel: float


def line(pa, pb, Ra, Rb, step: float = STEP_M) -> list[tuple[np.ndarray, np.ndarray]]:
    """Poses every <= step along the straight line pa -> pb (pa excluded), orientation slerped Ra -> Rb."""
    pa, pb = np.asarray(pa, float), np.asarray(pb, float)
    n = max(1, math.ceil(float(np.linalg.norm(pb - pa)) / step))
    sl = Slerp([0.0, 1.0], Rotation.from_matrix([Ra, Rb]))
    ts = np.linspace(0.0, 1.0, n + 1)[1:]
    rots = sl(ts).as_matrix()
    return [((1 - t) * pa + t * pb, r) for t, r in zip(ts, rots)]


def solve_path(ik: ArmIK, poses, q0: np.ndarray) -> list[np.ndarray] | None:
    """Warm-started IK along poses; None if any pose fails, needs a restart, or jumps more than JUMP_RAD."""
    out, q = [], np.asarray(q0, float)
    for p, R in poses:
        res = ik.solve(p, R, q_init=q)
        if not res.success or res.start_index != 0 or float(np.max(np.abs(res.q - q))) > JUMP_RAD:
            return None
        q = res.q
        out.append(q)
    return out


def grasp_candidates(prefix: str, xy: np.ndarray, kind: str, ik: ArmIK, cc: CollisionChecker, self_coll, parks: dict) -> list[Grasp]:
    """Liftable from_above grasps of one arm at one table point (module docstring)."""
    from training.studies.placement import reach_map as rm
    from training.studies.placement.search import policy_families

    other = "right_" if prefix == "left_" else "left_"
    out = []
    for fam in policy_families(POLICY)[kind]:
        f = rm.FAMILIES[fam]
        z = rm.family_tcp_z(f, cc.model, prefix=prefix)
        for psi_deg in rm.PSI_GRID_DEG:
            R = rm.family_rotation(f, math.radians(psi_deg))
            p = np.array([float(xy[0]), float(xy[1]), z])

            def accept(q: np.ndarray) -> bool:
                cc.set_config({prefix: q, other: parks[other]})
                return cc.arm_table_now().ok and cc.arm_arm_now().ok and self_coll.free(q)

            res = ik.solve(p, R, accept=accept)
            if not res.success:
                continue
            up = solve_path(ik, line(p, p + [0, 0, LIFT_M], R, R), res.q)
            if up is not None:
                out.append(Grasp(fam, psi_deg, p, R, res.q, up))
    return out


def carry(ik: ArmIK, pick: Grasp, place: Grasp) -> Carry | None:
    """The carry from the pick to the place (module docstring), or None if the IK cannot follow it."""
    a, b = pick.p + [0, 0, LIFT_M], place.p + [0, 0, LIFT_M]
    apex = (a + b) / 2
    apex[2] = max(APEX_Z_M, apex[2])
    Rm = Slerp([0.0, 1.0], Rotation.from_matrix([pick.R, place.R]))([0.5]).as_matrix()[0]
    poses = line(a, apex, pick.R, Rm) + line(apex, b, Rm, place.R) + line(b, place.p, place.R, place.R)
    seq = solve_path(ik, poses, pick.up[-1])
    if seq is None:
        return None
    retreat = solve_path(ik, line(place.p, b, place.R, place.R), seq[-1])
    if retreat is None:
        return None
    knots = [pick.q, *pick.up, *seq]
    travel = float(sum(np.abs(x - y).sum() for x, y in zip(knots[1:], knots[:-1])))
    return Carry(pick, place, knots, retreat, travel)


# ---------------------------------------------------------------------------
# Two-arm paths and their check
# ---------------------------------------------------------------------------


def arc_param(knots: list[np.ndarray]) -> np.ndarray:
    """Normalized cumulative infinity-norm arc length of a joint-space polyline (0 ... 1)."""
    k = np.asarray(knots, float)
    s = np.r_[0.0, np.cumsum(np.max(np.abs(np.diff(k, axis=0)), axis=1))] if len(k) > 1 else np.zeros(1)
    return s / s[-1] if s[-1] > 0 else np.linspace(0.0, 1.0, len(k))


def at(knots: list[np.ndarray], s_knots: np.ndarray, s: float) -> np.ndarray:
    k = np.asarray(knots, float)
    return np.array([np.interp(s, s_knots, k[:, j]) for j in range(k.shape[1])])


def joint_paths(paths: dict[str, list[np.ndarray]]) -> list[dict[str, np.ndarray]]:
    """Two-arm waypoints at the union of both arms' knots on the shared path parameter (module docstring)."""
    s = {p: arc_param(k) for p, k in paths.items()}
    union = np.unique(np.concatenate(list(s.values())))
    return [{p: at(paths[p], s[p], float(u)) for p in paths} for u in union]


@dataclass
class Segment:
    """One stage of the motion: both arms follow their knot lists (7 values each: six joints and the gripper)."""

    name: str
    knots: dict[str, list[np.ndarray]]
    kind: str  # "joint" (straight joint-space line), "cartesian" (IK knots), "gripper", "dwell"

    def waypoints(self) -> list[dict[str, np.ndarray]]:
        return joint_paths(self.knots)


class MotionChecker:
    """check_motion of the module docstring, on the planning rig."""

    def __init__(self, rig: Rig, self_coll=None):
        from training.studies.placement import reach_map as rm

        self.cc = CollisionChecker(rig)
        self.self_coll = self_coll or rm.SelfCollision("left")  # both arms are the same build (decision 002)
        m = rig.model
        self.platform = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in PLATFORM_GEOMS]
        if min(self.platform) < 0:
            raise KeyError(f"rig lacks platform geoms {PLATFORM_GEOMS}")
        self.arm_geoms = [g for p in PREFIXES for g in self.cc.arm_geoms[p]]

    def platform_distance(self) -> float:
        """Smallest distance from an arm box to a platform or ZED box: exact below PLATFORM_EXACT_BELOW_M, else a lower
        bound (bounding spheres), which is enough to show the PLATFORM_CLEARANCE_M margin holds."""
        m, d = self.cc.model, self.cc.data
        best = math.inf
        for pg in self.platform:
            c2, r2, s2 = d.geom_xpos[pg], d.geom_xmat[pg].reshape(3, 3), m.geom_size[pg]
            for g in self.arm_geoms:
                lb = float(np.linalg.norm(d.geom_xpos[g] - c2)) - m.geom_rbound[g] - m.geom_rbound[pg]
                if lb < PLATFORM_EXACT_BELOW_M:
                    lb = box_box_distance(d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g], c2, r2, s2)
                best = min(best, lb)
        return best

    def check(self, segments: list[Segment]) -> dict:
        out = {"ok": True, "samples": 0, "segments": []}
        for seg in segments:
            wps = seg.waypoints()
            samples = self.cc.trajectory_samples(wps) if len(wps) > 1 else [(0, wps[0])]
            st = {"name": seg.name, "samples": len(samples), "min_arm_arm_m": math.inf, "min_table_m": math.inf,
                  "min_platform_m": math.inf, "self_collisions": 0, "ok": True}
            for _, q in samples:
                self.cc.set_config(q)
                aa, tb = self.cc.arm_arm_now(), self.cc.arm_table_now()
                pd = self.platform_distance()
                sc = sum(0 if self.self_coll.free(v[:6], float(v[6])) else 1 for v in q.values())
                st["min_arm_arm_m"] = min(st["min_arm_arm_m"], aa.min_distance)
                st["min_table_m"] = min(st["min_table_m"], tb.min_distance)
                st["min_platform_m"] = min(st["min_platform_m"], pd)
                st["self_collisions"] += sc
                if not (aa.ok and tb.ok and sc == 0 and pd >= PLATFORM_CLEARANCE_M):
                    st["ok"] = False
            for k in ("min_arm_arm_m", "min_table_m", "min_platform_m"):
                st[k] = round(float(st[k]), 5)
            out["segments"].append(st)
            out["samples"] += len(samples)
            out["ok"] = out["ok"] and st["ok"]
        for k in ("min_arm_arm_m", "min_table_m", "min_platform_m"):
            out[k] = min(s[k] for s in out["segments"])
        return out


def close_angle(cc: CollisionChecker, q: dict[str, np.ndarray], prefix: str) -> float:
    """Largest gripper angle in [GRIP_OPEN_RAD, GRIP_CLOSE_RAD] (on a GRIP_SEARCH_STEPS grid) whose whole sweep keeps
    the arm-table and arm-arm margins with the arm at q[prefix] (the other arm at its own q, gripper as given)."""
    best = GRIP_OPEN_RAD
    for g in np.linspace(GRIP_OPEN_RAD, GRIP_CLOSE_RAD, GRIP_SEARCH_STEPS + 1)[1:]:
        cfg = {p: v.copy() for p, v in q.items()}
        cfg[prefix][6] = g
        cc.set_config(cfg)
        if not (cc.arm_table_now().ok and cc.arm_arm_now().ok):
            break
        best = float(g)
    return best


def _g(q6: np.ndarray, g: float) -> np.ndarray:
    return np.r_[np.asarray(q6, float), g]


def build_segments(carries: dict[str, Carry], parks: dict[str, np.ndarray], grip: dict[str, float]) -> list[Segment]:
    o = GRIP_OPEN_RAD
    pre = {p: c.pick.up[-1] for p, c in carries.items()}
    return [
        Segment("park -> above pick", {p: [_g(parks[p], o), _g(pre[p], o)] for p in PREFIXES}, "joint"),
        Segment("above pick -> pick", {p: [_g(q, o) for q in (c.pick.up[::-1] + [c.pick.q])] for p, c in carries.items()}, "cartesian"),
        Segment("close", {p: [_g(c.pick.q, o), _g(c.pick.q, grip[p])] for p, c in carries.items()}, "gripper"),
        Segment("carry: pick -> apex -> place", {p: [_g(q, grip[p]) for q in c.knots] for p, c in carries.items()}, "cartesian"),
        Segment("open", {p: [_g(c.knots[-1], grip[p]), _g(c.knots[-1], o)] for p, c in carries.items()}, "gripper"),
        Segment("place -> above place", {p: [_g(q, o) for q in ([c.knots[-1]] + c.retreat)] for p, c in carries.items()}, "cartesian"),
        Segment("above place -> park", {p: [_g(c.retreat[-1], o), _g(parks[p], o)] for p, c in carries.items()}, "joint"),
    ]


@dataclass
class Plan:
    segments: list[Segment]
    carries: dict[str, Carry]
    grip: dict[str, float]
    check: dict
    search: dict


def plan_motion(model: mujoco.MjModel | None = None, log=print) -> Plan:
    """The scripted two-arm motion (module docstring). Raises RuntimeError if no candidate pair passes."""
    from training.studies.placement import reach_map as rm

    rig = planning_rig(model)
    mc = MotionChecker(rig)
    cc = mc.cc
    parks = park_poses()
    tg = hem_targets()
    iks = {p: ArmIK(rig.model, p) for p in PREFIXES}
    search: dict = {"candidates": {}, "carries": {}}
    ranked: dict[str, list[Carry]] = {}
    for p in PREFIXES:
        picks = grasp_candidates(p, tg[p]["pick"], "pick", iks[p], cc, mc.self_coll, parks)
        places = grasp_candidates(p, tg[p]["place"], "place", iks[p], cc, mc.self_coll, parks)
        cs = [c for a, b in itertools.product(picks, places) if (c := carry(iks[p], a, b)) is not None]
        cs.sort(key=lambda c: (round(c.travel, 9), c.pick.family, c.pick.psi_deg, c.place.family, c.place.psi_deg))
        ranked[p] = cs[:TOP_K]
        search["candidates"][p] = {"picks": len(picks), "places": len(places)}
        search["carries"][p] = len(cs)
        log(f"{p}: {len(picks)} liftable picks, {len(places)} liftable places, {len(cs)} carries")
    screened = []
    for i, a in enumerate(ranked["left_"]):
        for j, b in enumerate(ranked["right_"]):
            sa, sb = arc_param(a.knots), arc_param(b.knots)
            m = math.inf
            for s in np.linspace(0.0, 1.0, CARRY_SCREEN_SAMPLES):
                r = cc.arm_arm({"left_": _g(at(a.knots, sa, s), GRIP_CLOSE_RAD), "right_": _g(at(b.knots, sb, s), GRIP_CLOSE_RAD)})
                m = min(m, r.min_distance)
            screened.append((round(m, 9), i, j))
    screened.sort(key=lambda t: (-t[0], t[1], t[2]))
    search["pairs_screened"] = len(screened)
    for rank, (m, i, j) in enumerate(screened):
        if m < cc.arm_margin:
            break
        carries = {"left_": ranked["left_"][i], "right_": ranked["right_"][j]}
        at_pick = {p: _g(c.pick.q, GRIP_OPEN_RAD) for p, c in carries.items()}
        grip = {p: close_angle(cc, at_pick, p) for p in PREFIXES}
        segs = build_segments(carries, parks, grip)
        chk = mc.check(segs)
        log(f"pair rank {rank}: screen {m * 1000:.1f} mm, check {'PASS' if chk['ok'] else 'fail'} "
            f"(arm-arm {chk['min_arm_arm_m'] * 1000:.1f} mm, table {chk['min_table_m'] * 1000:.1f} mm)")
        if chk["ok"]:
            search["pair_rank"] = rank
            search["screen_min_arm_arm_m"] = m
            return Plan(segs, carries, grip, chk, search)
    raise RuntimeError("no left/right carry pair passes the motion check")


def plan_summary(plan: Plan) -> dict:
    out = {"search": plan.search, "grip_close_rad": plan.grip, "check": plan.check, "grasps": {}}
    for p, c in plan.carries.items():
        out["grasps"][p] = {
            "pick": {"family": c.pick.family, "psi_deg": c.pick.psi_deg, "tcp_m": [round(float(v), 5) for v in c.pick.p],
                     "q_rad": [round(float(v), 6) for v in c.pick.q]},
            "place": {"family": c.place.family, "psi_deg": c.place.psi_deg, "tcp_m": [round(float(v), 5) for v in c.place.p],
                      "q_rad": [round(float(v), 6) for v in c.knots[-1]]},
            "carry_knots": len(c.knots), "carry_travel_rad": round(c.travel, 4),
        }
    return out
