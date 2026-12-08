"""Spec 8's step as two arms' motion: grasp pose, IK paths, timing and the collision check (decision 045).

A step (`training.expert.primitive.Action`) becomes, for each acting arm (decision 008: an arm not acting stays at its
park pose; both acting arms move at once):

1. **Grasp pose.** The jaw frame F (the arm's `Fixed_Jaw`) is put where the floating executor puts it (decision 042,
   training/expert/episode.py): the closing axis along the action's yaw, the point GRASP_POINT_F (x_F of the stock
   jaw's TCP, -3 mm, 7 mm into the grasp from the grip plane, on the fingertip plane z_F = 104 mm, which the cloth jaw
   shares with the stock one) over the pick, and the lowest point of the jaw (its lower fingertip's outer edge,
   decision 031's IK point `TIP_POINT_F_M`) at the script's `grasp_tip_height` above the table (0: on it). Top-down
   (pinch from above, tilt 90 deg) first; if the step is infeasible top-down, the same yaw at decision 031's pick
   pitches, 85 down to 50 deg in 5 deg steps (the tilt of `training.kinematics.grasp.grasp_rotation`), the first that
   is feasible. The scoop is refused, as in the floating executor (v1 never asks for it).
2. **IK paths** (decision 006's IK, `ArmIK`, planning limits of models/joint-limits.json, on decision 031's IK point):
   pre-grasp (the grasp pose `approach_height` higher) from the park pose with restarts; then warm-started every
   STEP_M along the descent, the carry (decision 028's half-ellipse with the action's lift, the orientation held, as
   the floating executor's carry), and the rise (`approach_height` straight up from the place, where the fingertips
   are `place_tip_height` above the table). Every point must converge from the previous one with no joint moving more
   than JUMP_RAD (decision 021's path rule, training/studies/two_arm_motion/plan.py): one IK branch along the step.
3. **Segments** (joint-space waypoints of both arms, gripper last): approach (park to pre-grasp, a straight joint-space
   line), descend, close, carry, release, rise, park (a straight joint-space line back), and a settle before the
   re-observation.
4. **Timing by the servo speed limits.** Arm joints: minimum-jerk, no joint above V_PEAK_RAD_S = 1.0 rad/s (decision
   021: half the mirror's 2.0 rad/s slew cap, from robot-sim's bridge docs/profiles-and-calibration.md), T >= T_MIN_S
   on joint-space lines (decision 021); the Cartesian segments keep the floating executor's times (FoldScript descend
   speed, carry speed, rise time) and are slowed until no joint exceeds the cap. The jaw: a ramp at the gripper
   servo's no-load speed on the pinion (decision 031's recommendation; STS3215 0.222 s/60 deg, models/servos.json,
   decision 003; 12.5 mm pitch radius, decision 031): 59 mm/s, 0.81 s from open to pads touching.
5. **Collision check before anything runs** (decision 006's `CollisionChecker` on decision 031's arms,
   `hardware.gripper.model.compose_cloth_rig`, the jaw at the segment's opening): arm-arm >= 10 mm and arm-table >=
   5 mm along every segment (decision 006's sampling), except the four fingertip geoms (`pinch.TIP_FINGER`: the lower
   finger's lower_wedge_grip and lower_wedge_outer, the upper finger's upper_tip and upper_tip_block), which may go
   3 mm into the table (decision 006's ALLOWED_TABLE_MIN) in the descend, the close and the carry only
   (`pinch.PLAN_WINDOW_SEGMENTS`). **Connor's pinch rule** (decision 047, answer 2, with his answer A; decision 048)
   replaces the earlier allowance (both fingers, upper_post included, on every segment, decision 045 option 6): the
   tips may touch only from touchdown to lift-off at the pick, at most 3 mm deep; the fixed (lower) finger within 5 mm
   (horizontal) of where it touched down, the moving (upper) finger free along the jaw's closing direction and within
   5 mm across it; no contact while carrying or at the place. The plan check runs the rule's own count (`pinch.walk`)
   on the planned tip path (`Executor.pinch_check`: the descend, the close at the grasp pose, the carry), a tip
   touching where it is planned within `pinch.PLAN_TOUCH_M` (the IK's 0.5 mm) of the table; a pick tilt whose close
   breaks it, or whose upper post, not a tip, comes within decision 006's 5 mm table margin as the jaw closes
   (`Kinematics.jaw_rule`; top-down the post is 4.0 mm over the table with the jaw closed, at 85 deg 4.8 mm), is
   refused, and a step with no pick or carry that keeps the rule is infeasible with the reason "pinch_rule". The jaw's
   own opening and closing are checked at both openings. **Each arm against itself** (decision 045's addendum, decision 006's open item): every sample also
   runs the per-arm self check (`CollisionChecker.self_now`, SELF_MARGIN_M = 5 mm, decision 006's exact distances and
   sweep-bound sampling) on the pairs `training.executor.selfcheck` lists as checked; a failing sample makes the
   segment collide with kind "self", and so does a pair of stock links that two joints move colliding on decision
   003's CAD meshes (`selfcheck.cad_map_hits`: their boxes are not the links). The grasp-pose search's single-arm path check
   (`_clear`) rejects a self-colliding path as it rejects one into the table, and says which (stage "self" or
   "table").

   The gripper-internal pairs are checked for contact only (option (e), decision 048: `selfcheck.contact_only_pairs`).

If any arm has no feasible grasp pose, or any segment of the step collides, the step is infeasible (`StepPlan.ok`
False, with the reason "ik", "pinch_rule" or "collision", the arm and the segment); a start, target or duration that
is not finite is refused with the reason "non_finite" (PR #36's review: a NaN jaw used to plan with NaN everywhere).
`training.executor.episode` reports it to the planner (decision 045's rule).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from hardware.gripper import model as M
from hardware.gripper import sim_checks as SC
from hardware.gripper.cad import params as P
from tools import arm_model as am
from training.cloth import scripted_fold as sf
from training.expert.primitive import ARMS, Action
from training.kinematics import grasp as kgrasp
from training.executor import pinch as PR
from training.executor import selfcheck as SCK
from training.kinematics.collision import ARM_TABLE_MARGIN_M, SELF_MARGIN_M, CollisionChecker
from training.kinematics.ik import ArmIK
from training.kinematics.rig import ArmPlacement

SIDES = ARMS
V_PEAK_RAD_S = 1.0  # decision 021 (training/studies/two_arm_motion/simulate.py): half the bridge's 2.0 rad/s slew cap
T_MIN_S = 0.5  # decision 021
STEP_M = 0.005  # decision 021's IK path step (training/studies/two_arm_motion/plan.py)
JUMP_RAD = 0.15  # decision 021's largest joint move between path points
TILTS_DEG = (90, 85, 80, 75, 70, 65, 60, 55, 50)  # top-down, then decision 031's pick pitches
JAW_OPEN_Q = 0.0
JAW_CLOSED_Q = P.APERTURE / 1000.0  # pads touching; the 4 mm overtravel command enters as the grip preload (episode)
GRASP_POINT_F = (kgrasp.TCP_FIXED_JAW[0], 0.0, P.TIP_Z / 1000.0)
TIP_F = np.asarray(M.TIP_POINT_F_M)
# Decision 031's finger geoms (both fingers, upper_post included): the runtime's finger / non-finger contact split.
FINGER_GEOMS = SC.FINGER_GEOMS
# The plan check's table allowance (3 mm into the table, in pinch.PLAN_WINDOW_SEGMENTS only): the four tips of
# Connor's pinch rule (decision 047, answer 2; decision 048).
TIP_GEOMS = tuple(PR.TIP_FINGER)
CARRY_MIN_S = 0.2  # the floating executor's floor on the carry time (training/expert/episode.py)
# The upper post's table margin (decision 051): decision 006's arm-table margin, as built (decision 048). A parameter of
# the executor (`Kinematics(post_margin_m=...)`, `Executor(post_margin_m=...)`), never assumed by a planner: Connor is
# asked whether to relax it to 3.5 mm; a smaller margin only widens what the executor can plan.
POST_MARGIN_M = ARM_TABLE_MARGIN_M
POST_GEOM = "upper_post"
# The carry search's failure stages by how far a candidate got (decision 051, PR #39's review): the report names the
# furthest stage any candidate reached (ties: the first seen) and counts every one.
CARRY_STAGE_RANK = {"carry": 0, "joint_carry": 0, "rise": 1, "table": 2, "self": 2, "pinch_rule": 3}


@lru_cache(maxsize=1)
def grip_speed_m_s() -> float:
    """The jaw's slide speed at the gripper servo's no-load speed (decision 031's ramp; decision 003's prior)."""
    s = json.loads((am.MODELS_DIR / "servos.json").read_text())
    model = s["joint_servo_models"]["gripper"]
    t60 = float(s["servos"][model]["no_load_speed_s_per_60deg"]["value"])
    return (math.pi / 3.0) / t60 * (P.R_PITCH / 1000.0)


def config() -> dict:
    """The executor's motion constants, for run records."""
    return {"v_peak_rad_s": V_PEAK_RAD_S, "t_min_s": T_MIN_S, "grip_speed_m_s": grip_speed_m_s(), "step_m": STEP_M,
            "jump_rad": JUMP_RAD, "tilts_deg": list(TILTS_DEG), "place_yaw_offsets_deg": list(PLACE_YAW_OFFSETS_DEG),
            "apex_yaw_offsets_deg": list(APEX_YAW_OFFSETS_DEG), "apex_tilts_deg": list(APEX_TILTS_DEG),
            "max_apex_tries": MAX_APEX_TRIES, "n_end_tilts": N_END_TILTS, "jaw_closed_q_m": JAW_CLOSED_Q,
            "grasp_point_f_m": list(GRASP_POINT_F), "ik_point_f_m": [float(v) for v in TIP_F],
            "finger_geoms_allowed": list(TIP_GEOMS), "finger_geoms_allowed_segments": list(PR.PLAN_WINDOW_SEGMENTS),
            "carry_min_s": CARRY_MIN_S, "joint_sample_rad": JOINT_SAMPLE_RAD, "joint_dip_m": JOINT_DIP_M,
            "jaw_step_count": "ceil", "close_samples": CLOSE_SAMPLES, "pinch_rule": PR.config(),
            "post_margin_m": POST_MARGIN_M, "carry_stage_rank": dict(CARRY_STAGE_RANK), **self_check_config()}


def self_check_config() -> dict:
    """The per-arm self check as the pre-run check and the runtime count use it (decision 045's addendum)."""
    data = SCK.load()
    return {"self_margin_m": SELF_MARGIN_M, "self_exemptions_run": data.get("run_id"),
            "self_exemptions_sha256": SCK.file_sha256(),
            "self_pairs_checked": sum(1 for p in data["pairs"] if p["class"] == "checked"),
            "self_contact_only_pairs": len(SCK.contact_only_labels()),
            "self_designed_contacts": sorted(map(list, SCK.DESIGNED_CONTACTS))}


def speed_caps() -> np.ndarray:
    """Per joint (am.JOINTS order, gripper last): rad/s for the arm joints, m/s for the jaw slide."""
    return np.array([V_PEAK_RAD_S] * 6 + [grip_speed_m_s()])


def placements() -> list[ArmPlacement]:
    from training.executor.scene import load_manifest

    man = load_manifest()
    return [ArmPlacement(r["id"], tuple(r["basePosition"]), math.radians(r["baseYawDeg"])) for r in man["robots"]]


CLOSE_SAMPLES = 481  # the plan check's jaw slide samples over the close (0.1 mm apart)
PLATFORM_MARGIN_M = 0.030  # decisions 008 and 021: every arm box at least 30 mm from the platform and ZED boxes


def arm_envelope_bounds(side: str) -> dict:
    """Guaranteed reach of decision 031's cloth arm as the pre-run check models it (`compose_cloth_rig`'s boxes), at
    any joint angles: the camera study's method (training.studies.camera.platform.arm_envelope, decision 008) on this
    arm. Every geom below the shoulder lift stays within decision 006's lever bound of the lift's anchor; the geoms
    above it turn only about the pan axis. Both jaw ends (open, pads touching) are bounded; a point's distance from
    a fixed point is convex along the jaw's straight slide, so the two ends bound every opening. Base frame, pan
    axis through the origin."""
    import mujoco

    from training.kinematics.ik import ARM_JOINTS
    from training.studies.camera.platform import box_corners

    out = {"height_m": 0.0, "radius_m": 0.0}
    for jaw_q in (JAW_OPEN_Q, JAW_CLOSED_Q):
        rig = M.compose_cloth_rig([ArmPlacement(side)], table=False, jaw_q=jaw_q)
        cc = CollisionChecker(rig)
        m, d, p = rig.model, cc.data, f"{side}_"
        jids = cc._jids[p]
        cc.set_config({p: np.zeros(6)})
        pan, lift = jids[ARM_JOINTS.index("shoulder_pan")], jids[ARM_JOINTS.index("shoulder_lift")]
        axis = d.xanchor[pan][:2].copy()
        a = d.xanchor[lift].copy()
        lever = float(cc.levers[p][ARM_JOINTS.index("shoulder_lift")])
        lift_body = int(m.jnt_bodyid[lift])

        def below_lift(g: int) -> bool:
            b = int(m.geom_bodyid[g])
            while b > 0:
                if b == lift_body:
                    return True
                b = int(m.body_parentid[b])
            return False

        upper = [g for g in cc.arm_geoms[p] if not below_lift(g)]
        top = rad = 0.0
        for ang in np.linspace(-math.pi, math.pi, 73):  # the geoms above the lift turn about the pan axis only
            q = np.zeros(6)
            q[0] = ang
            cc.set_config({p: q})
            c = box_corners(m, d, upper)
            top, rad = max(top, float(c[:, 2].max())), max(rad, float(np.hypot(*(c[:, :2] - axis).T).max()))
        if np.hypot(*axis) > 1e-9 or not all(m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX for g in upper):
            raise ValueError("the envelope assumes box geoms and the pan axis through the base origin")
        out["height_m"] = max(out["height_m"], float(a[2]) + lever, top)
        out["radius_m"] = max(out["radius_m"], float(np.hypot(*(a[:2] - axis))) + lever, rad)
    return out


def platform_clearance() -> dict:
    """The rig-cloth manifest's camera-platform boxes and ZED body (the executor scene's colliders besides the table
    and the arms) against both arms' guaranteed envelope: each box clears an arm if its bottom is above the arm's
    height bound plus PLATFORM_MARGIN_M or its nearest point in the table plane is beyond the radius bound plus the
    margin from the pan axis. The pre-run check leaves these boxes out (decision 045, option 6) on this result."""
    from training.executor.scene import PLATFORM_OBJECTS, load_manifest

    man = load_manifest()
    env = {r["id"]: arm_envelope_bounds(r["id"]) for r in man["robots"]}
    base = {r["id"]: np.asarray(r["basePosition"][:2], float) for r in man["robots"]}
    out: dict = {"margin_m": PLATFORM_MARGIN_M, "envelope": env, "boxes": {}}
    for o in man["staticObjects"]:
        if o["id"] not in PLATFORM_OBJECTS and o["id"] != "zed_mini_body":
            continue
        w, x, y, z = o.get("quaternion", (1.0, 0.0, 0.0, 0.0))
        r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        if abs(abs(r[2, 2]) - 1.0) > 1e-6:
            raise ValueError(f"{o['id']}: a box tilted out of the vertical is not handled")
        c, h = np.asarray(o["position"], float), np.asarray(o["size"], float)
        zmin = float(c[2] - h[2])
        rec = {"zmin_m": round(zmin, 4)}
        for s in base:
            loc = r.T[:2, :2] @ (base[s] - c[:2])  # the pan axis in the box's frame (the box turns about z only)
            dxy = float(np.hypot(*np.maximum(np.abs(loc) - h[:2], 0.0)))
            spare = max(zmin - env[s]["height_m"], dxy - env[s]["radius_m"]) - PLATFORM_MARGIN_M
            rec[s] = {"xy_from_pan_axis_m": round(dxy, 4), "spare_beyond_margin_m": round(spare, 4),
                      "by": "height" if zmin - env[s]["height_m"] >= dxy - env[s]["radius_m"] else "radius"}
        out["boxes"][o["id"]] = rec
    out["clear"] = all(rec[s]["spare_beyond_margin_m"] >= 0 for rec in out["boxes"].values() for s in base)
    return out


# ---------------------------------------------------------------------------
# Kinematic models (light: no cloth)
# ---------------------------------------------------------------------------


class Kinematics:
    """IK per arm and the collision checkers (jaw open, jaw closed) on decision 031's arms at the rig-cloth bases."""

    def __init__(self, post_margin_m: float = POST_MARGIN_M):
        """post_margin_m: the upper post's table margin (POST_MARGIN_M, decision 051), in the jaw rule and every check."""
        import mujoco

        from training.executor.scene import park_q

        if not (math.isfinite(post_margin_m) and 0.0 <= post_margin_m <= ARM_TABLE_MARGIN_M):
            raise ValueError(f"post_margin_m must be 0 to decision 006's {ARM_TABLE_MARGIN_M} m (only widening), "
                             f"got {post_margin_m!r}")
        self.post_margin_m = float(post_margin_m)
        arms = placements()
        self.rig_open = M.compose_cloth_rig(arms, table=True, jaw_q=JAW_OPEN_Q)
        self.rig_closed = M.compose_cloth_rig(arms, table=True, jaw_q=JAW_CLOSED_Q)
        self.check = {}
        self.post_geoms: dict[str, dict[str, list[int]]] = {}
        for jaw, rig in (("open", self.rig_open), ("closed", self.rig_closed)):
            pairs = {f"{s}_": SCK.checked_pairs(rig.model, rig.geom_ids(f"{s}_"), f"{s}_") for s in SIDES}
            contact = {f"{s}_": SCK.contact_only_pairs(rig.model, rig.geom_ids(f"{s}_"), f"{s}_") for s in SIDES}
            self.post_geoms[jaw] = {f"{s}_": [mujoco.mj_name2id(rig.model, mujoco.mjtObj.mjOBJ_GEOM, f"{s}_{POST_GEOM}")]
                                    for s in SIDES}
            if min(g for gs in self.post_geoms[jaw].values() for g in gs) < 0:
                raise KeyError(f"{POST_GEOM} missing in the {jaw} rig")
            margins = {g: self.post_margin_m for gs in self.post_geoms[jaw].values() for g in gs}
            self.check[jaw] = CollisionChecker(rig, self_pairs=pairs, self_contact_pairs=contact,
                                               geom_table_margins=margins)
        self.park_q = park_q()
        self.ik = {s: ArmIK(self.rig_open.model, f"{s}_", tcp=TIP_F) for s in SIDES}
        self.ik_path = {s: ArmIK(self.rig_open.model, f"{s}_", tcp=TIP_F) for s in SIDES}
        self.lo = {s: self.ik[s].lo for s in SIDES}
        self.hi = {s: self.ik[s].hi for s in SIDES}
        self.allowed = {}
        for jaw, chk in self.check.items():
            m = chk.model
            self.allowed[jaw] = {f"{s}_": [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{s}_{g}") for g in TIP_GEOMS]
                                 for s in SIDES}
            for s in SIDES:
                if min(self.allowed[jaw][f"{s}_"]) < 0:
                    raise KeyError(f"finger geoms missing on {s}")
        # decision 045's earlier allowance (both fingers, upper_post included): only to say whether the rule was what
        # refused a pick ("feasible_without_rule"), never to plan
        self.finger_allowed = {jaw: {f"{s}_": [mujoco.mj_name2id(chk.model, mujoco.mjtObj.mjOBJ_GEOM, f"{s}_{g}")
                                               for g in FINGER_GEOMS] for s in SIDES} for jaw, chk in self.check.items()}
        self.jaw_f, self.rigid_f = {}, {}
        for s in SIDES:
            self.jaw_f[s], self.rigid_f[s] = self._jaw_frame(s)

    def _jaw_frame(self, side: str) -> tuple[dict, dict]:
        """The jaw's box geoms in its frame F, jaw open (label -> (8 corners, rides on Moving_Jaw)), and each finger's
        rigid tip point in F (`pinch.rigid_tip_points`), from the open rig."""
        import mujoco

        chk = self.check["open"]
        m, d, p = chk.model, chk.data, f"{side}_"
        chk.set_config({f"{s}_": self.park_q[s] for s in SIDES})
        fj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, p + "Fixed_Jaw")
        mj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, p + "Moving_Jaw")
        o, r = d.xpos[fj].copy(), d.xmat[fj].reshape(3, 3).copy()
        signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
        out = {}
        for g in chk.arm_geoms[p]:
            if m.geom_bodyid[g] not in (fj, mj) or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
                continue
            w = d.geom_xpos[g] + (signs * m.geom_size[g]) @ d.geom_xmat[g].reshape(3, 3).T
            out[SCK.geom_label(m, g, p)] = ((w - o) @ r, bool(m.geom_bodyid[g] == mj))
        ids = PR.tip_point_ids(m, side)
        pts = PR.rigid_tip_points(m, d, side, ids)
        rigid = {"lower": (r.T @ (pts["lower"] - o), False), "upper": (r.T @ (pts["upper"] - o), True)}
        return out, rigid

    def fk_origin(self, side: str, q6: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(F origin, F rotation) at q6."""
        p_tip, r = self.ik[side].fk(np.asarray(q6, float))
        return p_tip - r @ TIP_F, r

    # -- the pinch rule on the jaw alone ---------------------------------------------------------
    def plan_walk(self, side: str, states) -> dict:
        """pinch.walk on this arm's tips: states are (segment, F origin, F rotation, jaw slide)."""
        tips = {n: v for n, v in self.jaw_f[side].items() if n in PR.TIP_FINGER}
        return PR.walk(tips, self.rigid_f[side], states, grasp_f=GRASP_POINT_F)

    def close_states(self, g: np.ndarray, r: np.ndarray) -> list:
        """The grasp pose's end of the descend (jaw open) and the close (the slide from open to pads touching, every
        0.1 mm), with F's grasp point at g."""
        o = np.asarray(g, float) - r @ np.asarray(GRASP_POINT_F)
        return [("descend", o, r, JAW_OPEN_Q)] + [("close", o, r, float(q))
                                                  for q in np.linspace(JAW_OPEN_Q, JAW_CLOSED_Q, CLOSE_SAMPLES)]

    def jaw_close_drift(self, side: str, g: np.ndarray, r: np.ndarray) -> dict:
        """Per finger, the rule's drift of its tips (as planned) while the jaw closes at the grasp pose: the fixed
        finger's horizontal slide, the moving finger's slide across the closing direction (answer A; its stroke along
        it is the walk's `max_stroke_m`)."""
        return self.plan_walk(side, self.close_states(g, r))["max_drift_m"]

    def jaw_clearance(self, side: str, g: np.ndarray, r: np.ndarray) -> dict[str, float]:
        """Each jaw box's lowest point above the table over the close at the grasp pose (the slide's two ends bound
        it: a box's lowest point moves linearly along the slide)."""
        o = np.asarray(g, float) - r @ np.asarray(GRASP_POINT_F)
        out = {}
        for n, (c, moving) in self.jaw_f[side].items():
            lows = []
            for q in ((JAW_OPEN_Q, JAW_CLOSED_Q) if moving else (JAW_OPEN_Q,)):
                lows.append(float((o + (c - np.array([q, 0.0, 0.0]) * moving) @ r.T)[:, 2].min()))
            out[n] = min(lows)
        return out

    def jaw_rule(self, side: str, g: np.ndarray, r: np.ndarray) -> dict | None:
        """The pinch rule on the close at a grasp pose, the jaw alone (no IK): the first violation of the tips (their
        value the largest over the close), else a non-tip jaw box within its table margin over the close (decision
        006's, and the executor's post_margin_m for the upper post, which the earlier allowance let through as a finger
        geom), else None. `refusal` says which: "pinch_rule" (the tips), "post_margin" (the upper post's margin,
        decision 051) or "non_tip" (another jaw box)."""
        rec = self.plan_walk(side, self.close_states(g, r))
        if not rec["ok"]:
            return {**rec["violation"], "geom": None, "refusal": "pinch_rule"}
        low = {n: h for n, h in self.jaw_clearance(side, g, r).items() if n not in PR.TIP_FINGER}
        margin = {n: (self.post_margin_m if n == POST_GEOM else self.check["open"].table_margin) for n in low}
        bad = [n for n in low if low[n] < margin[n]]
        if bad:
            n = min(bad, key=low.get)
            return {"kind": "non_tip", "finger": None, "geom": n, "value_m": round(low[n], 6), "segment": "close",
                    "refusal": "post_margin" if n == POST_GEOM else "non_tip", "margin_m": margin[n]}
        return None


def _geom_name(chk: CollisionChecker, g: int) -> str:
    import mujoco

    return mujoco.mj_id2name(chk.model, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or chk._body(int(g))


def frame_for(xy: np.ndarray, tip_height: float, yaw: float, tilt_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """(grasp point in the world, rotation of F): GRASP_POINT_F over xy, the lower fingertip edge at tip_height."""
    r = kgrasp.grasp_rotation(float(yaw), math.radians(tilt_deg))
    lift = (r @ (np.asarray(GRASP_POINT_F) - TIP_F))[2]
    return np.array([float(xy[0]), float(xy[1]), tip_height + lift]), r


def tip_of(g: np.ndarray, r: np.ndarray) -> np.ndarray:
    """The IK point (decision 031's TIP_POINT_F_M) for the grasp point g with F at rotation r."""
    return np.asarray(g, float) + r @ (TIP_F - np.asarray(GRASP_POINT_F))


def line(a: np.ndarray, b: np.ndarray, step: float = STEP_M) -> list[np.ndarray]:
    n = max(1, math.ceil(float(np.linalg.norm(b - a)) / step))
    return [a + (b - a) * k / n for k in range(n + 1)]


def arc(a: np.ndarray, b: np.ndarray, lift: float, step: float = STEP_M) -> list[np.ndarray]:
    """The floating carry's half-ellipse (training/expert/episode.py `_carry`), uniform in its angle, from a to b, with
    at least one point per `step` of its length."""
    mid, half = 0.5 * (a + b), 0.5 * (a - b)

    def point(th: float) -> np.ndarray:
        p = mid + half * math.cos(th)
        p[2] += lift * math.sin(th)
        return p

    fine = np.array([point(th) for th in np.linspace(0.0, math.pi, 257)])
    length = float(np.linalg.norm(np.diff(fine, axis=0), axis=1).sum())
    n = max(2, math.ceil(length / step))
    return [point(math.pi * k / n) for k in range(n + 1)]


def slerp_path(rots: list[np.ndarray], n: int) -> list[np.ndarray]:
    """n + 1 rotations from rots[0] to rots[-1] through the others, each leg slerped over an equal share of the path."""
    from scipy.spatial.transform import Rotation, Slerp

    k = len(rots) - 1
    sl = Slerp(np.linspace(0.0, 1.0, k + 1), Rotation.from_matrix(np.array(rots)))
    return list(sl(np.linspace(0.0, 1.0, n + 1)).as_matrix())


def rot_angle(a: np.ndarray, b: np.ndarray) -> float:
    c = (np.trace(a.T @ b) - 1.0) / 2.0
    return float(math.acos(min(1.0, max(-1.0, c))))


def non_finite_field(fields: dict) -> str | None:
    """The first of a step's target fields (pick, place, yaw, lift) that is given but not finite, else None."""
    for name, v in fields.items():
        if v is None:
            continue
        try:
            vals = [float(x) for x in np.ravel(np.asarray(v, dtype=float))]
        except (TypeError, ValueError):
            return name
        if not all(math.isfinite(x) for x in vals):
            return name
    return None


# ---------------------------------------------------------------------------
# Plans
# ---------------------------------------------------------------------------


@dataclass
class ArmStepPlan:
    side: str
    tilt_deg: float
    yaw: float
    pregrasp: np.ndarray  # q6
    descend: np.ndarray  # (n, 6) pre-grasp -> grasp
    carry: np.ndarray  # (n, 6) grasp -> place
    rise: np.ndarray  # (n, 6) place -> up
    tried: list[dict] = field(default_factory=list)
    place_tilt_deg: float = 90.0
    place_yaw_offset_deg: float = 0.0
    carry_via: str = "slerp"
    pinch: dict | None = None  # the plan check's pinch-rule record (Executor.pinch_check)


@dataclass
class Segment:
    """Joint-space waypoints of every arm (n, 7: six joints and the jaw slide), uniform in the path parameter s, run
    with s(t) minimum-jerk ("minjerk") or linear ("ramp") over `duration`."""

    name: str
    q: dict[str, np.ndarray]
    duration: float
    profile: str = "minjerk"
    jaw: str = "open"  # the opening the collision check used ("open", "closed", or "both")
    # the carry: per acting arm, the path parameter s at which the commanded grasp point is pinch.CARRY_START_M (5 mm)
    # horizontally from where it was at the end of the close (decision 047: lift-off must come before it)
    carry_start: dict[str, float] = field(default_factory=dict)

    def n_steps(self, dt: float) -> int:
        """Control steps to run it at dt: rounded up, so no joint (the jaw included) is commanded faster than the
        speed its duration was set for (decision 048; rounding to the nearest could shorten it)."""
        return max(1, math.ceil(self.duration / dt - 1e-9))

    def s_at(self, t: float) -> float:
        """The path parameter at time t (0 to 1)."""
        tau = 1.0 if self.duration <= 0 else min(max(t / self.duration, 0.0), 1.0)
        return float(sf._min_jerk(tau)) if self.profile == "minjerk" else tau

    def at(self, t: float) -> dict[str, np.ndarray]:
        return self.at_s(self.s_at(t))

    def at_s(self, s: float) -> dict[str, np.ndarray]:
        """Every arm's command at path parameter s (linear between waypoints)."""
        out = {}
        for k, w in self.q.items():
            n = len(w) - 1
            if n == 0:
                out[k] = w[0].copy()
                continue
            x = s * n
            i = min(int(x), n - 1)
            f = x - i
            out[k] = w[i] + (w[i + 1] - w[i]) * f
        return out


@dataclass
class StepPlan:
    ok: bool
    segments: list[Segment]
    arms: dict[str, ArmStepPlan]
    infeasible: dict | None = None
    checks: list[dict] = field(default_factory=list)

    @property
    def pinch(self) -> dict[str, dict | None]:
        """Per acting arm, the plan check's pinch-rule record."""
        return {s: a.pinch for s, a in self.arms.items()}

    def to_dict(self) -> dict:
        return {"ok": self.ok, "infeasible": self.infeasible,
                "segments": [{"name": s.name, "duration_s": round(s.duration, 4), "profile": s.profile, "jaw": s.jaw,
                              **({"carry_start": {k: round(v, 4) for k, v in s.carry_start.items()}} if s.carry_start else {}),
                              "waypoints": int(max(len(w) for w in s.q.values()))} for s in self.segments],
                "arms": {k: {"tilt_deg": a.tilt_deg, "place_tilt_deg": a.place_tilt_deg,
                              "place_yaw_offset_deg": a.place_yaw_offset_deg, "carry_via": a.carry_via,
                              "yaw": a.yaw, "tried": a.tried, "pinch": a.pinch} for k, a in self.arms.items()},
                "checks": self.checks}


def min_jerk_time(q: dict[str, np.ndarray], floor: float, caps: np.ndarray) -> float:
    """Shortest minimum-jerk time over waypoints uniform in s with every joint at or below its cap (and >= floor):
    peak ds/dt of a minimum-jerk profile is 1.875 / T, and dq/ds on a waypoint interval is its change times (n - 1)."""
    need = floor
    for w in q.values():
        if len(w) < 2:
            continue
        rate = np.abs(np.diff(w, axis=0)).max(axis=0) * (len(w) - 1)
        need = max(need, float((1.875 * rate / caps).max()))
    return need


def ramp_time(q: dict[str, np.ndarray], caps: np.ndarray) -> float:
    t = 0.0
    for w in q.values():
        t = max(t, float((np.abs(w[-1] - w[0]) / caps).max()))
    return t


def resample(path: np.ndarray, n: int) -> np.ndarray:
    """A path (m, d) at n points uniform in its index parameter (linear interpolation)."""
    path = np.asarray(path, float)
    if len(path) == n:
        return path.copy()
    s_old = np.linspace(0.0, 1.0, len(path))
    s_new = np.linspace(0.0, 1.0, n)
    return np.column_stack([np.interp(s_new, s_old, path[:, j]) for j in range(path.shape[1])])


N_END_TILTS = 2  # pick and place tilts tried per arm (the steepest feasible ones)
PLACE_YAW_OFFSETS_DEG = (0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180)
APEX_YAW_OFFSETS_DEG = (0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180)
APEX_TILTS_DEG = (75, 60, 45, 30, 15)
MAX_APEX_TRIES = 8
JOINT_SAMPLE_RAD = 0.02  # the joint-space carry's sampling (decision 045)
JOINT_DIP_M = 0.005  # how far the jaw may dip below the lower end of a joint-space carry move (decision 045)


def precheck(action: Action, start: dict[str, np.ndarray]) -> StepPlan | None:
    """The checks before any planning, in order: a start that is not finite, then the action's (`precheck_action`).
    Each failure is an infeasible StepPlan with the reason "non_finite" (PR #36's review); a malformed action raises.
    None: go on."""
    for s in SIDES:  # PR #36's review: a NaN jaw in the start planned "ok" with NaN in every segment
        if not np.all(np.isfinite(np.asarray(start[s], float))):
            return StepPlan(False, [], {}, {"reason": "non_finite", "what": "start", "arm": s, "stage": "start",
                                           "arms": {s: "start"}})
    return precheck_action(action)


def precheck_action(action: Action) -> StepPlan | None:
    """The action's own checks, in order: a target that is not finite (an infeasible StepPlan, reason "non_finite"),
    then `action.validate()` (raises on a malformed step). Shared by `Executor.plan` and `episode.plan_step`, so a
    malformed scoop is refused as any malformed step before it is called unsupported (decision 051)."""
    for s in action.acting:
        a = action.arms[s]
        bad = non_finite_field({"pick": a.pick, "place": a.place, "yaw": a.yaw, "lift": a.lift})
        if bad is not None:
            return StepPlan(False, [], {}, {"reason": "non_finite", "what": "target", "arm": s, "stage": "target",
                                           "field": bad, "arms": {s: "target"}})
    action.validate()
    return None


class Executor:
    """Turns an action into a checked StepPlan (no physics here; training/executor/episode.py runs it).

    Carry orientation (module docstring, step 2): the jaw's rotation is slerped from the pick's to the place's along the
    arc (decision 021's carry); if that path has no single IK branch, through an apex rotation at the arc's top, tried
    from the grid APEX_YAW_OFFSETS_DEG x APEX_TILTS_DEG (yaw relative to the action's, the from-above tilts down to
    15 deg) in order of their angle from the slerp's midpoint, at most MAX_APEX_TRIES whose apex alone solves. The
    pick and the place keep the action's yaw; only the jaw in the air turns. Up to N_END_TILTS pick and place tilts
    (the steepest feasible) are combined."""

    def __init__(self, script: sf.FoldScript, park: dict[str, np.ndarray], carry_cap_m: float,
                 kin: Kinematics | None = None, tilts_deg: tuple[float, ...] = TILTS_DEG,
                 post_margin_m: float | None = None):
        """carry_cap_m: the floating executor's cap on the carry path (scripted_fold.max_carry_distance).
        post_margin_m: the upper post's table margin (default POST_MARGIN_M; a given `kin` must have been built with
        it)."""
        self.script = script
        self.carry_cap_m = float(carry_cap_m)
        self.park = {s: np.asarray(park[s], float) for s in SIDES}
        if kin is None:
            kin = Kinematics(POST_MARGIN_M if post_margin_m is None else post_margin_m)
        elif post_margin_m is not None and kin.post_margin_m != post_margin_m:
            raise ValueError(f"kin was built with post_margin_m {kin.post_margin_m}, not {post_margin_m}")
        self.kin = kin
        self.post_margin_m = kin.post_margin_m
        self._memo: dict | None = None  # arm_plan's results by their exact inputs (`enable_memo`), off by default
        self.place_rise_first = False  # decision 051: keep only place poses whose rise has a top (`_place_candidates`)
        self.tilts = tuple(tilts_deg)
        self.self_rejections = 0  # single-arm paths `_clear` rejected for a self-collision (the audit's count)
        self.caps = speed_caps()

    # -- per arm -------------------------------------------------------------------------------
    def _follow(self, side: str, q0: np.ndarray, gs: list[np.ndarray], rs: list[np.ndarray]) -> np.ndarray | None:
        """Warm-started IK along grasp points gs with rotations rs (gs[0], rs[0] is q0's pose); None if a point fails,
        needs a restart or moves a joint more than JUMP_RAD (decision 021's path rule)."""
        ik = self.kin.ik_path[side]
        out = [np.asarray(q0, float)]
        q = out[0]
        for g, r in zip(gs[1:], rs[1:]):
            res = ik.solve(tip_of(g, r), r, q_init=q)
            if not res.success or res.start_index != 0 or float(np.max(np.abs(res.q - q))) > JUMP_RAD:
                return None
            q = res.q
            out.append(q)
        return np.array(out)

    def _clear(self, side: str, path: np.ndarray, jaw: str, window: bool = True, allowed: dict | None = None
               ) -> str | None:
        """This arm alone (the other at park) along a path's points (the two-arm check comes later): None if it clears
        the table and itself at every point, else "table" or "self" for the first point that does not. A self-collision
        is treated as a table collision is (decision 045's addendum). window: the path is part of the pinch's window
        (the descend, the carry), where the tips may go 3 mm into the table; elsewhere (the rise) they keep the margin.
        allowed: another allowance (the earlier one, only for `feasible_without_rule`)."""
        chk = self.kin.check[jaw]
        other = [s for s in SIDES if s != side][0]
        if allowed is None:
            allowed = self.kin.allowed[jaw] if window else None
        for q in path:
            chk.set_config({f"{side}_": q, f"{other}_": self.park[other]})
            if not chk.arm_table_now(allowed).ok:
                return "table"
            if not chk.self_now([f"{side}_"]).ok or not chk.self_contact_now([f"{side}_"]).ok or SCK.cad_map_hit(q):
                self.self_rejections += 1
                return "self"
        return None

    def _table_ok(self, side: str, path: np.ndarray, jaw: str, window: bool = True) -> bool:
        """This arm alone clears the table and itself along a path's points (`_clear`)."""
        return self._clear(side, path, jaw, window) is None

    def pinch_check(self, side: str, descend: np.ndarray, carry: np.ndarray) -> dict:
        """Connor's pinch rule on the planned tip path (`pinch.walk`): the descend's IK points (jaw open), the close at
        the grasp (the descend's last point), the carry's IK points (jaw closed). Returns the walk's record (`ok`,
        `violation`, touchdown, lift-off, the largest depth and drift per finger)."""
        states = [("descend", *self.kin.fk_origin(side, q), JAW_OPEN_Q) for q in descend]
        o, r = self.kin.fk_origin(side, descend[-1])
        states += [("close", o, r, float(q)) for q in np.linspace(JAW_OPEN_Q, JAW_CLOSED_Q, CLOSE_SAMPLES)]
        states += [("carry", *self.kin.fk_origin(side, q), JAW_CLOSED_Q) for q in carry]
        rec = self.kin.plan_walk(side, states)
        rec.pop("violations", None)
        return rec

    def carry_start(self, side: str, q: np.ndarray) -> float:
        """On a carry's waypoints (n, 7) for one arm: the path parameter at which the commanded grasp point is first
        pinch.CARRY_START_M horizontally from the first waypoint's, linear between waypoints (decision 047's reading);
        1.0 if it never is."""
        gp = []
        for w in q:
            o, r = self.kin.fk_origin(side, w[:6])
            gp.append(o + r @ np.asarray(GRASP_POINT_F))
        d = np.hypot(*(np.array(gp) - gp[0])[:, :2].T)
        hit = np.flatnonzero(d >= PR.CARRY_START_M)
        if not len(hit) or len(q) < 2:
            return 1.0
        i = int(hit[0])
        f = (PR.CARRY_START_M - d[i - 1]) / (d[i] - d[i - 1]) if d[i] > d[i - 1] else 1.0
        return float((i - 1 + f) / (len(q) - 1))

    def _pick_candidates(self, side: str, pick, yaw: float) -> tuple[list[dict], list[dict]]:
        sp = self.script
        up = np.array([0.0, 0.0, sp.approach_height])
        out, tried = [], []
        for tilt in self.tilts:
            g, r = frame_for(np.asarray(pick, float), sp.grasp_tip_height, yaw, tilt)
            rule = self.kin.jaw_rule(side, g, r)  # None: the close at this tilt can keep the pinch rule
            pts = line(g + up, g)
            box: dict = {}

            def accept(q: np.ndarray) -> bool:
                d = self._follow(side, q, pts, [r] * len(pts))
                if d is None:
                    return False
                why = self._clear(side, d, "open", allowed=self.kin.finger_allowed["open"] if rule is not None else None)
                if why is not None:
                    box[why] = box.get(why, 0) + 1
                    return False
                box["descend"] = d
                return True

            res = self.kin.ik[side].solve(tip_of(g + up, r), r, q_init=self.park[side], accept=accept)
            ok = bool(res.success and "descend" in box)
            tried.append({"stage": "pick", "tilt_deg": tilt, "ok": ok and rule is None, "rejected": int(res.rejected),
                          "rejected_self": int(box.get("self", 0)),
                          **({"pinch": rule, "feasible_without_rule": ok} if rule is not None else {})})
            if ok and rule is None:
                out.append({"tilt": float(tilt), "g": g, "r": r, "pre": res.q.copy(), "descend": box["descend"]})
                if len(out) >= N_END_TILTS:
                    break
        return out, tried

    def _place_candidates(self, side: str, place, yaw: float) -> tuple[list[dict], list[dict]]:
        """Place poses: the step names the grasp's yaw, not the place's, so the jaw may arrive turned: yaw offsets
        PLACE_YAW_OFFSETS_DEG (smallest first), each at the from-above tilts (steepest first). With `place_rise_first`
        (decision 051, off by default) a pose whose rise has no top (no IK solution `approach_height` above it, in its
        orientation) is passed over for the next tilt, so the N_END_TILTS poses kept are ones the rise can leave."""
        sp = self.script
        up = np.array([0.0, 0.0, sp.approach_height])
        out, tried = [], []
        for dy in PLACE_YAW_OFFSETS_DEG:
            for tilt in self.tilts:
                g, r = frame_for(np.asarray(place, float), sp.place_tip_height, yaw + math.radians(dy), tilt)
                res = self.kin.ik[side].solve(tip_of(g, r), r, q_init=self.park[side])
                tried.append({"stage": "place", "yaw_offset_deg": dy, "tilt_deg": tilt, "ok": bool(res.success)})
                if res.success and self.place_rise_first and \
                        not self.kin.ik[side].solve(tip_of(g + up, r), r, q_init=self.park[side]).success:
                    tried[-1].update(ok=False, rise_top=False)
                    continue
                if res.success:
                    out.append({"tilt": float(tilt), "yaw_offset": float(dy), "g": g, "r": r})
                    break  # the steepest tilt at this yaw
            if len(out) >= N_END_TILTS:
                break
        return out, tried

    def place_poses(self, side: str, place, yaw: float) -> list[dict]:
        """The place poses `_place_candidates` finds whose rise has a top: an IK solution `approach_height` above the
        place in the place's orientation, as the rise and the joint carry need (decision 051: expert v2 asks this before
        a full plan; `arm_plan` still decides). Adds nothing to what `arm_plan` accepts or refuses."""
        up = np.array([0.0, 0.0, self.script.approach_height])
        places, _ = self._place_candidates(side, place, yaw)
        return [pl for pl in places
                if self.kin.ik[side].solve(tip_of(pl["g"] + up, pl["r"]), pl["r"], q_init=self.park[side]).success]

    def _apex_candidates(self, side: str, g_apex: np.ndarray, r_mid: np.ndarray, yaw: float, q_init: np.ndarray
                         ) -> list[np.ndarray]:
        grid = []
        for dy in APEX_YAW_OFFSETS_DEG:
            for th in APEX_TILTS_DEG:
                r = kgrasp.grasp_rotation(yaw + math.radians(dy), math.radians(th))
                grid.append((rot_angle(r, r_mid), dy, th, r))
        grid.sort(key=lambda t: (t[0], t[1], t[2]))
        out = []
        for _, _, _, r in grid:
            if self.kin.ik[side].solve(tip_of(g_apex, r), r, q_init=q_init).success:
                out.append(r)
                if len(out) >= MAX_APEX_TRIES:
                    break
        return out

    def enable_memo(self, size: int = 64) -> None:
        """Keep up to `size` arm_plan results by their exact inputs (decision 051: expert v2 asks the executor what it
        can plan, then the episode plans the chosen step again). arm_plan is deterministic (decision 006's IK restarts
        are a fixed Halton sequence), so a kept result is the one a new call would return."""
        from collections import OrderedDict

        self._memo = OrderedDict()
        self._memo_size = int(size)

    def arm_plan(self, side: str, pick, place, yaw: float, lift: float) -> ArmStepPlan | dict:
        if self._memo is None:
            return self._arm_plan(side, pick, place, yaw, lift)
        try:
            key = (side, *(float(v) for v in np.ravel(pick)), *(float(v) for v in np.ravel(place)), float(yaw),
                   float(lift))
        except (TypeError, ValueError):
            return self._arm_plan(side, pick, place, yaw, lift)
        if key in self._memo:
            self._memo.move_to_end(key)
            self.memo_hits = getattr(self, "memo_hits", 0) + 1
            return self._memo[key]
        res = self._arm_plan(side, pick, place, yaw, lift)
        self._memo[key] = res
        while len(self._memo) > self._memo_size:
            self._memo.popitem(last=False)
        return res

    def _arm_plan(self, side: str, pick, place, yaw: float, lift: float) -> ArmStepPlan | dict:
        bad = non_finite_field({"pick": pick, "place": place, "yaw": yaw, "lift": lift})
        if bad is not None:
            return {"reason": "non_finite", "what": "target", "arm": side, "stage": "target", "field": bad}
        sp = self.script
        up = np.array([0.0, 0.0, sp.approach_height])
        picks, tried = self._pick_candidates(side, pick, yaw)
        if not picks:
            refused = [t for t in tried if t.get("pinch") and t.get("feasible_without_rule")]
            if refused:  # a pick the search would take without the rule, but no tilt's close keeps it
                tally: dict[str, int] = {}
                for t in refused:
                    k = t["pinch"].get("refusal", "pinch_rule")
                    tally[k] = tally.get(k, 0) + 1
                # decision 051: refused by the upper post's margin alone is its own kind ("refusal"); reason and kind
                # stay decision 048's ("pinch_rule", "non_tip": tests/test_executor_pinch_stroke.py)
                post = set(tally) == {"post_margin"}
                return {"reason": "pinch_rule", "arm": side, "stage": "pick", "kind": refused[0]["pinch"]["kind"],
                        "violation": refused[0]["pinch"], "tried": tried,
                        "refusal": "post_margin" if post else "pinch_rule", "refusals": tally,
                        **({"margin_m": self.post_margin_m} if post else {})}
            return {"reason": "ik", "arm": side, "stage": "pick", "tried": tried}
        places, t2 = self._place_candidates(side, place, yaw)
        tried += t2
        if not places:
            return {"reason": "ik", "arm": side, "stage": "place", "tried": tried}
        apex_cache: dict = {}
        stages: dict[str, int] = {}  # every candidate's failure stage, counted (decision 051)
        furthest = {"stage": None, "rule": None}

        def fail(st: str, rule: dict | None = None) -> None:
            stages[st] = stages.get(st, 0) + 1
            if furthest["stage"] is None or CARRY_STAGE_RANK[st] > CARRY_STAGE_RANK[furthest["stage"]]:
                furthest["stage"] = st
            if rule is not None:
                furthest["rule"] = rule

        for pk in picks:
            for pl in places:
                gs = arc(pk["g"], pl["g"], lift)
                n = len(gs) - 1
                q_grasp = pk["descend"][-1]
                options = [("slerp", [pk["r"], pl["r"]])]
                key = (pk["tilt"], pl["tilt"])
                mid = slerp_path([pk["r"], pl["r"]], 2)[1]
                if key not in apex_cache:
                    apex_cache[key] = self._apex_candidates(side, gs[n // 2], mid, yaw, q_grasp)
                options += [("apex", [pk["r"], ra, pl["r"]]) for ra in apex_cache[key]]
                for kind, rots in options:
                    rs = slerp_path(rots, n)
                    c = self._follow(side, q_grasp, gs, rs)
                    if c is None:
                        fail("carry")
                        tried.append({"stage": "carry", "pick_tilt": pk["tilt"], "place_tilt": pl["tilt"], "via": kind,
                                      "ok": False})
                        continue
                    ups = line(pl["g"], pl["g"] + up)
                    u = self._follow(side, c[-1], ups, [rs[-1]] * len(ups))
                    if u is None:
                        fail("rise")
                        tried.append({"stage": "rise", "pick_tilt": pk["tilt"], "place_tilt": pl["tilt"], "via": kind,
                                      "ok": False})
                        continue
                    why = self._clear(side, c, "closed") or self._clear(side, u, "open", window=False)
                    if why is not None:  # "table" or "self": the same rejection (decision 045's addendum)
                        fail(why)
                        tried.append({"stage": why, "pick_tilt": pk["tilt"], "place_tilt": pl["tilt"], "via": kind,
                                      "ok": False})
                        continue
                    rule = self.pinch_check(side, pk["descend"], c)
                    if not rule["ok"]:
                        fail("pinch_rule", rule["violation"])
                        tried.append({"stage": "pinch_rule", "pick_tilt": pk["tilt"], "place_tilt": pl["tilt"],
                                      "via": kind, "ok": False, "pinch": rule["violation"]})
                        continue
                    tried.append({"stage": "carry", "pick_tilt": pk["tilt"], "place_tilt": pl["tilt"], "via": kind,
                                  "ok": True})
                    return ArmStepPlan(side, pk["tilt"], float(yaw), pk["pre"], pk["descend"], c, u, tried,
                                       place_tilt_deg=pl["tilt"], place_yaw_offset_deg=pl["yaw_offset"], carry_via=kind,
                                       pinch=rule)
        for pk in picks:  # no single IK branch along the arc: the joint-space carry through an apex
            for pl in places:
                cu = self._joint_carry(side, pk, pl, lift, apex_cache, yaw)
                rule = self.pinch_check(side, pk["descend"], cu[0]) if cu is not None else None
                if rule is not None and not rule["ok"]:
                    fail("pinch_rule", rule["violation"])
                    tried.append({"stage": "pinch_rule", "pick_tilt": pk["tilt"], "place_tilt": pl["tilt"],
                                  "via": "joint", "ok": False, "pinch": rule["violation"]})
                    continue
                if cu is None:
                    fail("joint_carry")
                tried.append({"stage": "carry", "pick_tilt": pk["tilt"], "place_tilt": pl["tilt"], "via": "joint",
                              "ok": cu is not None})
                if cu is not None:
                    return ArmStepPlan(side, pk["tilt"], float(yaw), pk["pre"], pk["descend"], cu[0], cu[1], tried,
                                       place_tilt_deg=pl["tilt"], place_yaw_offset_deg=pl["yaw_offset"], carry_via="joint",
                                       pinch=rule)
        # decision 051 (PR #39's review): the furthest stage any candidate reached, not the last one set
        if furthest["stage"] == "pinch_rule":
            return {"reason": "pinch_rule", "arm": side, "stage": "carry", "kind": furthest["rule"]["kind"],
                    "violation": furthest["rule"], "tried": tried, "stages": stages, "refusal": "pinch_rule"}
        return {"reason": "ik", "arm": side, "stage": furthest["stage"] or "carry", "tried": tried, "stages": stages}

    def _joint_carry(self, side: str, pk: dict, pl: dict, lift: float, apex_cache: dict, yaw: float
                     ) -> tuple[np.ndarray, np.ndarray] | None:
        """The carry when no single IK branch follows the arc (decision 045): back up the pick's own descent to the
        pre-grasp, a straight joint-space move to an apex configuration (the arc's top, a rotation of the apex grid),
        another to a configuration `approach_height` above the place, then straight down to the place on one IK branch.
        The rise is that descent reversed. The joint-space moves are sampled every JOINT_SAMPLE_RAD and must keep the
        lowest jaw point no more than JOINT_DIP_M below the lower of their two ends (no drag over the table or the cloth);
        every point passes the single-arm table check (jaw closed)."""
        sp = self.script
        up = np.array([0.0, 0.0, sp.approach_height])
        ik = self.kin.ik[side]
        gs = arc(pk["g"], pl["g"], lift)
        g_apex = gs[(len(gs) - 1) // 2]
        key = ("joint", pk["tilt"], pl["tilt"], pl["yaw_offset"])
        if key not in apex_cache:
            mid = slerp_path([pk["r"], pl["r"]], 2)[1]
            apex_cache[key] = self._apex_candidates(side, g_apex, mid, yaw, pk["pre"])
        down = line(pl["g"] + up, pl["g"])
        q_pre = pk["descend"][0]
        for q_init in (q_pre, self.park[side]):
            res = ik.solve(tip_of(pl["g"] + up, pl["r"]), pl["r"], q_init=q_init)
            if not res.success:
                continue
            d = self._follow(side, res.q, down, [pl["r"]] * len(down))
            if d is None or not self._table_ok(side, d, "closed") or not self._table_ok(side, d, "open", window=False):
                continue
            for ra in apex_cache[key]:
                ra_res = ik.solve(tip_of(g_apex, ra), ra, q_init=q_pre)
                if not ra_res.success:
                    continue
                legs = [self._joint_leg(side, q_pre, ra_res.q), self._joint_leg(side, ra_res.q, d[0])]
                if any(leg is None for leg in legs):
                    continue
                path = np.vstack([pk["descend"][::-1], legs[0][1:], legs[1][1:], d[1:]])
                if self._table_ok(side, path, "closed"):
                    return path, d[::-1].copy()
        return None

    def _joint_leg(self, side: str, qa: np.ndarray, qb: np.ndarray) -> np.ndarray | None:
        n = max(1, math.ceil(float(np.abs(qb - qa).max()) / JOINT_SAMPLE_RAD))
        leg = np.array([qa + (qb - qa) * k / n for k in range(n + 1)])
        z = np.array([self.kin.ik[side].fk(q)[0][2] for q in leg])
        return leg if z.min() >= min(z[0], z[-1]) - JOINT_DIP_M else None

    # -- both arms -----------------------------------------------------------------------------
    @staticmethod
    def _q7(q6: np.ndarray, jaw: float) -> np.ndarray:
        q6 = np.atleast_2d(q6)
        return np.column_stack([q6, np.full(len(q6), jaw)])

    @staticmethod
    def _joint_line(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {s: np.vstack([a[s], b[s]]) for s in SIDES}

    def _cart(self, paths: dict[str, np.ndarray], hold: dict[str, np.ndarray], jaw: float) -> dict[str, np.ndarray]:
        n = max(len(p) for p in paths.values())
        out = {}
        for s in SIDES:
            out[s] = self._q7(resample(paths[s], n), jaw) if s in paths else np.repeat(hold[s][None, :], n, axis=0)
        return out

    def _check(self, seg: Segment) -> dict:
        jaws = ("open", "closed") if seg.jaw == "both" else (seg.jaw,)
        rec = {"segment": seg.name, "ok": True}
        window = seg.name.split(":")[0] in PR.PLAN_WINDOW_SEGMENTS  # the tips' 3 mm allowance (the pinch rule)
        for jaw in jaws:
            chk = self.kin.check[jaw]
            allowed = self.kin.allowed[jaw] if window else None
            if seg.jaw == "both":  # the jaw moves, the arm holds: the configuration at each opening
                wps = [{f"{s}_": seg.q[s][0, :6] for s in SIDES}]
            else:
                n = len(next(iter(seg.q.values())))
                wps = [{f"{s}_": w[k, :6] for s, w in seg.q.items()} for k in range(n)]
            tr = chk.trajectory(wps, allowed=allowed, check_self=True)
            samples = chk.trajectory_samples(wps)
            # the two-joint pairs of stock links on decision 003's CAD maps (selfcheck.cad_map_hits), at every sample
            cad = next((i for i, (_, q) in enumerate(samples)
                        if any(SCK.cad_map_hit(q[f"{s}_"]) for s in SIDES)), None)
            rec[jaw] = {"ok": tr.ok and cad is None, "samples": tr.n_samples,
                        "min_arm_arm_m": round(tr.min_arm_arm, 5), "min_arm_table_m": round(tr.min_arm_table, 5),
                        "min_self_m": round(tr.min_self, 5), "min_self_contact_m": round(tr.min_self_contact, 6),
                        "cad_map_ok": cad is None}
            if tr.ok and cad is None:
                continue
            rec["ok"] = False
            first = tr.first_bad_sample if cad is None or (not tr.ok and tr.first_bad_sample <= cad) else cad
            bad_q = samples[first][1]
            chk.set_config(bad_q)
            aa, tb, sf = chk.arm_arm_now(), chk.arm_table_now(allowed), chk.self_now()
            sc = chk.self_contact_now()
            cad_arms = [(s, pr) for s in SIDES for pr in SCK.cad_map_hits(bad_q[f"{s}_"])]
            bad = list(aa.violations) + list(tb.violations) + list(sf.violations) + list(sc.violations)
            rec["first_bad"] = [{"a": v.body_a, "b": v.body_b, "d": round(v.distance, 5)} for v in bad[:3]]
            rec["first_bad"] += [{"a": f"{s}_{pr[0][5:]}", "b": f"{s}_{pr[1][5:]}", "d": None, "cad_map": True}
                                 for s, pr in cad_arms][:max(0, 3 - len(rec["first_bad"]))]
            rec["kind"] = "arm-arm" if not aa.ok else ("arm-table" if not tb.ok else "self")
            if not sf.ok or not sc.ok or cad_arms:
                rec["self_pairs"] = [{"a": chk._body(v.geom_a), "b": chk._body(v.geom_b),
                                      "geoms": [_geom_name(chk, v.geom_a), _geom_name(chk, v.geom_b)],
                                      "d": round(v.distance, 5)} for v in sf.violations[:3]]
                rec["self_pairs"] += [{"a": chk._body(v.geom_a), "b": chk._body(v.geom_b),
                                       "geoms": [_geom_name(chk, v.geom_a), _geom_name(chk, v.geom_b)],
                                       "d": round(v.distance, 6), "contact_only": True} for v in sc.violations[:3]]
                rec["self_pairs"] += [{"a": f"{s}_{pr[0][5:]}", "b": f"{s}_{pr[1][5:]}", "cad_map": True}
                                      for s, pr in cad_arms]
            rec["at"] = round(first / max(tr.n_samples - 1, 1), 3)
        return rec

    def _free_moves(self, name: str, a: dict[str, np.ndarray], b: dict[str, np.ndarray], movers: list[str]
                    ) -> tuple[list[Segment], list[dict]]:
        """Joint-space lines from a to b (decision 021's timing): both movers at once, or if that collides, one
        after the other (left first, then right first). Returns the first checked option and every check made."""
        caps = self.caps
        options: list[list[tuple[str, dict, dict]]] = [[(name, a, b)]]
        if len(movers) == 2:
            for first in SIDES:
                mid = {s: (b[s] if s == first else a[s]) for s in SIDES}
                options.append([(f"{name}:{first}", a, mid), (f"{name}:{[s for s in SIDES if s != first][0]}", mid, b)])
        checks = []
        for opt in options:
            segs = []
            for nm, x, y in opt:
                q = self._joint_line(x, y)
                segs.append(Segment(nm, q, min_jerk_time(q, T_MIN_S, caps), "minjerk", "open"))
            recs = [self._check(sg) for sg in segs]
            checks += recs
            if all(r["ok"] for r in recs):
                return segs, checks
        return [], checks

    def plan(self, action: Action, start: dict[str, np.ndarray]) -> StepPlan:
        """The step's segments from the arms' current configuration `start` (q7 per arm, normally park, jaw open)."""
        pre = precheck(action, start)
        if pre is not None:
            return pre
        sp = self.script
        acting = list(action.acting)
        for s in acting:
            if action.arms[s].mode != "pinch":
                raise NotImplementedError("the full-arm executor models the pinch only (decision 045, as decision 042)")
        arms: dict[str, ArmStepPlan] = {}
        infeasible = []
        for s in acting:
            a = action.arms[s]
            res = self.arm_plan(s, a.pick, a.place, a.yaw, a.lift)
            if isinstance(res, dict):
                infeasible.append(res)
            else:
                arms[s] = res
        if infeasible:  # every acting arm is planned, so the report names each arm that cannot do its part
            first = dict(infeasible[0])
            first["arms"] = {r["arm"]: r["stage"] for r in infeasible}
            return StepPlan(False, [], arms, first)
        caps = self.caps
        start = {s: np.asarray(start[s], float) for s in SIDES}
        park7 = {s: np.r_[self.park[s], JAW_OPEN_Q] for s in SIDES}
        pre7 = {s: (np.r_[arms[s].pregrasp, JAW_OPEN_Q] if s in arms else start[s]) for s in SIDES}
        segs: list[Segment] = []
        checks: list[dict] = []
        app, recs = self._free_moves("approach", start, pre7, acting)
        checks += recs
        if not app:
            bad = next(r for r in recs if not r["ok"])
            return StepPlan(False, [], arms, {"reason": "collision", "segment": "approach", "kind": bad.get("kind"),
                                             "detail": bad}, checks)
        segs += app
        q = self._cart({s: arms[s].descend for s in arms}, pre7, JAW_OPEN_Q)
        segs.append(Segment("descend", q, min_jerk_time(q, sp.approach_height / sp.descend_speed, caps), "minjerk", "open"))
        grasp7 = {s: q[s][-1] for s in SIDES}
        closed7 = {s: (np.r_[grasp7[s][:6], JAW_CLOSED_Q] if s in arms else grasp7[s]) for s in SIDES}
        q = self._joint_line(grasp7, closed7)
        segs.append(Segment("close", q, ramp_time(q, caps), "ramp", "both"))
        # carry time: the floating executor's rule (training/expert/episode.py), then slowed to the joint caps
        dist = 0.0
        for s in arms:
            a = action.arms[s]
            span = float(np.linalg.norm(np.asarray(a.place) - np.asarray(a.pick)))
            ratio = a.lift / (0.5 * span) if span > 0 else 0.0
            dist = max(dist, 0.5 * math.pi * span * max(1.0, ratio))
        carry_float = max(min(dist, self.carry_cap_m) / sp.carry_speed, CARRY_MIN_S)
        q = self._cart({s: arms[s].carry for s in arms}, closed7, JAW_CLOSED_Q)
        segs.append(Segment("carry", q, min_jerk_time(q, carry_float, caps), "minjerk", "closed",
                            carry_start={s: self.carry_start(s, q[s]) for s in arms}))
        placed7 = {s: q[s][-1] for s in SIDES}
        opened7 = {s: (np.r_[placed7[s][:6], JAW_OPEN_Q] if s in arms else placed7[s]) for s in SIDES}
        q = self._joint_line(placed7, opened7)
        segs.append(Segment("release", q, ramp_time(q, caps), "ramp", "both"))
        q = self._cart({s: arms[s].rise for s in arms}, opened7, JAW_OPEN_Q)
        segs.append(Segment("rise", q, min_jerk_time(q, sp.rise_time, caps), "minjerk", "open"))
        for seg in segs:
            if not (math.isfinite(seg.duration) and all(np.all(np.isfinite(w)) for w in seg.q.values())):
                return StepPlan(False, [], arms, {"reason": "non_finite", "what": "duration", "segment": seg.name,
                                                  "arm": acting[0], "stage": seg.name,
                                                  "arms": {s: seg.name for s in acting}}, checks)
        for seg in segs[len(app):]:
            rec = self._check(seg)
            checks.append(rec)
            if not rec["ok"]:
                return StepPlan(False, segs, arms, {"reason": "collision", "segment": seg.name, "kind": rec.get("kind"),
                                                    "detail": rec}, checks)
        up7 = {s: segs[-1].q[s][-1] for s in SIDES}
        back, recs = self._free_moves("park", up7, park7, acting)
        checks += recs
        if not back:
            bad = next(r for r in recs if not r["ok"])
            return StepPlan(False, segs, arms, {"reason": "collision", "segment": "park", "kind": bad.get("kind"),
                                                "detail": bad}, checks)
        if not all(math.isfinite(sg.duration) for sg in back):
            return StepPlan(False, [], arms, {"reason": "non_finite", "what": "duration", "segment": "park",
                                              "arm": acting[0], "stage": "park", "arms": {s: "park" for s in acting}},
                            checks)
        segs += back
        return StepPlan(True, segs, arms, None, checks)
