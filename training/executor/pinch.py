"""Connor's pinch rule (decision 047, answer 2; his answer A; decision 048): the fingertips may touch the table only from
touchdown to lift-off at the pick, at most 3 mm deep; the fixed finger within 5 mm (horizontal) of where it touched
down, the moving finger free along the jaw's closing direction and within 5 mm in any other. No contact while
carrying, and none at the place (the orchestrator's reading, in Connor's place).

Connor's words (answer 2, 7 Dec 2026): "(b), but including the wait: the tips may touch, up to 3 mm deep, from
touchdown to lift-off at the pick spot, staying within 5 mm (horizontal) of where they touched down. No contact while
carrying." And (answer A, 7 Dec 2026, ~12:40): "The 5 mm rule is about dragging the jaw, not the jaw's own stroke. The
fixed finger stays within 5 mm of touchdown; the moving finger may travel along the closing direction and drift no
more than 5 mm in any other direction; both tips stay within 3 mm depth." Answer A replaces decision 047's literal
reading (each finger within 5 mm of its touchdown, the moving finger's stroke included).

Decision 047's measurement, which `PinchRuleMonitor` implements, per arm and per step:

- **The tips** are the four sprung fingertip geoms (TIP_FINGER). `upper_post` is not a tip: its table contact is a
  non-tip contact, as any other arm geom's.
- **Touchdown** is the first physics step of the step at which any tip of the arm touches the table; it must fall in
  the descend, the wait before the close or the close (TOUCHDOWN_SEGMENTS). **Lift-off** is the first physics step
  after the close at which no tip touches. The window runs from touchdown to lift-off; tips may leave and touch again
  before the close has ended. **Where carrying starts** (decision 047's reading added in review): at the physics step at
  which the carry's commanded path has moved the jaw's grasp point CARRY_START_M (5 mm) horizontally from where it was
  at the end of the close; lift-off must come before it, and a tip still on the table then is contact while carrying.
  The plan marks that step (`motion.Segment.carry_start`), so the plan check and the runtime count read the same one.
  **Lift-off, decision 051's reading** (the orchestrator's, in Connor's place, 7 Dec 2026): lift-off is the last step
  with tip contact before carrying starts. A gap after the close leaves the window pending; a tip that touches again
  before carrying starts, within the depth and drift limits (read as in the window, from each finger's touchdown), is
  part of the pick (`retouches`, allowed) and the window stays open; one beyond either limit, or any touch once carrying
  has started or the step has reached the place, is contact while carrying (the place's own kind there). `liftoff` is
  the first step without contact after the last one. The earlier reading (lift-off at the first step without contact
  after the close) is `retouch=False`, kept for the re-count of decision 048's exercise only.
- **Depth**: each finger's rigid tip point (`rigid_tip_points`: decision 031's C2 reading, the point where the tip
  would be without its z-flexure) at most DEPTH_MAX_M below the table top, at every physics step of the window, with
  no tolerance.
- **Drift**: each finger has its own touchdown step. At every later step of the window, each contact point c of one
  of its tips g is expressed in g's frame, and the same body-fixed point c0 is taken at g's pose at the finger's
  touchdown; d is c - c0 in the table plane (x, y). The fixed finger (FIXED_FINGER, the lower one on Fixed_Jaw):
  |d| at most DRIFT_MAX_M. The moving finger (MOVING_FINGER, the upper one on the slide): d less its component along
  the jaw's closing direction at that step (the slide's axis, `<side>_gripper`, projected on the table plane and
  normalised; `axis` in `update`) at most DRIFT_MAX_M; the component along it is its stroke, free and reported
  (`max_stroke_m`). Readings made here in Connor's place (decision 048): "any other direction" is read in the table
  plane, as answer 2's "(horizontal)", since the vertical is the 3 mm depth limit's; the closing direction is the
  slide's at the current step (the jaw's own stroke runs along it). A closing axis within AXIS_MIN_H of vertical has no
  horizontal direction, so the moving finger's whole horizontal displacement is drift there.
- **Violations**, one kind per (finger, physics step): a tip contact outside the window (`outside_window`; any contact
  of an arm that is not acting in the step, and any between steps), during the carry after lift-off
  (`while_carrying`), at the place (`at_place`: the wait before the release, the release and the rise, window or
  not), a rigid tip point deeper than 3 mm (`depth_over_3mm`), a contact point farther than 5 mm (`drift_over_5mm`),
  and any other arm geom on the table (`non_tip`).

The same monitor is the plan check's (training/executor/motion.py, `Kinematics.plan_walk`): fed the planned tip path
(the descend, the close at the grasp pose, the carry) with a tip "touching" where its planned lowest point is within
PLAN_TOUCH_M of the table, so a step whose planned tip path cannot meet the rule is refused before it runs.

The rule's numbers are Connor's (3 mm, 5 mm). PLAN_TOUCH_M is an executor choice (decision 048): the IK's position
tolerance (decision 006), the closest the plan can place a tip.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from hardware.gripper import model as M
from training.kinematics.ik import IKConfig

DEPTH_MAX_M = 0.003  # Connor, answer 2: "up to 3 mm deep" (decision 031's C2 press depth)
DRIFT_MAX_M = 0.005  # Connor, answer 2: "within 5 mm (horizontal) of where they touched down"; answer A for the moving finger
FIXED_FINGER = "lower"  # on <side>_Fixed_Jaw: "The fixed finger stays within 5 mm of touchdown" (answer A)
MOVING_FINGER = "upper"  # on the slide (<side>_Moving_Jaw): "may travel along the closing direction" (answer A)
AXIS_MIN_H = 1e-6  # a unit closing axis whose horizontal part is shorter than this has no direction in the table plane
CARRY_START_M = 0.005  # decision 047 (review reading): carrying starts when the grasp point has moved 5 mm horizontally
TIP_FINGER = {"lower_wedge_grip": "lower", "lower_wedge_outer": "lower", "upper_tip": "upper", "upper_tip_block": "upper"}
FINGERS = ("lower", "upper")
TOUCHDOWN_SEGMENTS = ("descend", "arrive_close", "close")
CARRY_SEGMENTS = ("carry",)
PLACE_SEGMENTS = ("arrive_release", "release", "rise")
KINDS = ("outside_window", "at_place", "while_carrying", "depth_over_3mm", "drift_over_5mm", "non_tip")
PLAN_TOUCH_M = IKConfig().pos_tol  # 0.5 mm: a planned tip this close to the table is planned as touching it
PLAN_WINDOW_SEGMENTS = ("descend", "close", "carry")  # the plan check lets the tips go 3 mm into the table only here
MAX_LISTED = 20  # violations listed per arm and step (all are counted)


def config() -> dict:
    return {"depth_max_m": DEPTH_MAX_M, "drift_max_m": DRIFT_MAX_M, "carry_start_m": CARRY_START_M, "tips": dict(TIP_FINGER),
            "liftoff": "the last step with tip contact before carrying starts; a re-touch at the pick spot before then, "
                       "within the depth and drift limits, is part of the pick (decision 051)",
            "fixed_finger": FIXED_FINGER, "moving_finger": MOVING_FINGER,
            "moving_finger_drift": "horizontal displacement less its component along the jaw's closing direction "
                                   "(Connor's answer A, 7 Dec 2026)",
            "touchdown_segments": list(TOUCHDOWN_SEGMENTS), "place_segments": list(PLACE_SEGMENTS),
            "plan_touch_m": PLAN_TOUCH_M, "plan_window_segments": list(PLAN_WINDOW_SEGMENTS)}


def upper_tip_point_local(model: mujoco.MjModel, geom: int) -> np.ndarray:
    """The upper finger's rigid tip point in its rigid `upper_tip` geom's frame: the edge of the tip face (the box's
    +z face, on the tip plane) toward the lower finger (the box's -x side), on its mid-plane."""
    sx, _, sz = model.geom_size[geom]
    return np.array([-sx, 0.0, sz])


def tip_point_ids(model: mujoco.MjModel, side: str) -> tuple[int, int]:
    """(the arm's Fixed_Jaw body, its rigid upper_tip geom)."""
    b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_Fixed_Jaw")
    g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_upper_tip")
    if b < 0 or g < 0:
        raise KeyError(f"{side}: Fixed_Jaw or upper_tip missing")
    return b, g


def rigid_tip_points(model: mujoco.MjModel, data: mujoco.MjData, side: str,
                     ids: tuple[int, int] | None = None) -> dict[str, np.ndarray]:
    """Each finger's rigid tip point in the world (decision 047's depth reading): the lower one is C2's
    (`sim_checks._tip_z`: TIP_POINT_F_M on Fixed_Jaw); the upper one is the matching edge of the rigid upper_tip geom
    (which rides on Moving_Jaw, not on the flexure)."""
    b, g = ids if ids is not None else tip_point_ids(model, side)
    lower = data.xpos[b] + data.xmat[b].reshape(3, 3) @ np.asarray(M.TIP_POINT_F_M)
    upper = data.geom_xpos[g] + data.geom_xmat[g].reshape(3, 3) @ upper_tip_point_local(model, g)
    return {"lower": lower.copy(), "upper": upper.copy()}


def _counts() -> dict:
    return {"contact": 0, "allowed": 0, **{k: 0 for k in KINDS}}


class _Arm:
    def __init__(self, acting: bool):
        self.acting = acting
        self.window = "before"  # before -> open -> closed
        self.n = 0
        self.touchdown: dict | None = None
        self.liftoff: dict | None = None
        self.carry_bound: dict | None = None  # the window closed by the carry's 5 mm with a tip still down
        self.pending: dict | None = None  # decision 051: a gap after the close, lift-off unless a tip touches again
        self.retouches = 0  # re-touches at the pick spot before carrying, within the limits (decision 051)
        self.finger_td: dict[str, dict | None] = {f: None for f in FINGERS}
        self.td_poses: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {}
        self.max_depth = {f: -math.inf for f in FINGERS}
        self.max_drift = {f: 0.0 for f in FINGERS}
        self.max_stroke = 0.0  # the moving finger's largest displacement along the closing direction
        self.kinds = {k: 0 for k in KINDS}
        self.violation_steps = 0
        self.tip_steps = 0
        self.window_steps = 0
        self.violations: list[dict] = []
        self.by: dict[str, dict[str, dict]] = {}

    def cell(self, finger: str, seg: str) -> dict:
        return self.by.setdefault(finger, {}).setdefault(seg, _counts())

    def record(self) -> dict:
        return {"acting": self.acting, "physics_steps": self.n, "touchdown": self.touchdown,
                "liftoff": self.liftoff if self.liftoff is not None else self.pending,
                "carry_bound": self.carry_bound, "retouches": self.retouches,
                "finger_touchdown": dict(self.finger_td), "tip_contact_steps": self.tip_steps,
                "window_steps": self.window_steps,
                "max_depth_m": {f: (None if v == -math.inf else round(v, 6)) for f, v in self.max_depth.items()},
                "max_drift_m": {f: round(v, 6) for f, v in self.max_drift.items()},
                "max_stroke_m": {MOVING_FINGER: round(self.max_stroke, 6)},
                "kinds": dict(self.kinds), "violation_steps": self.violation_steps, "violations": list(self.violations)}


class PinchRuleMonitor:
    """Decision 047's count (module docstring). `tips`: per arm, its tip geoms (id -> tip name, a TIP_FINGER key).

    Per physics step and arm call `update`; `begin_step(acting)` / `end_step()` bracket a step (an arm acting in it
    gets a window); calls outside a step count as between steps (no window)."""

    def __init__(self, tips: dict[str, dict[int, str]], retouch: bool = True):
        """retouch: decision 051's lift-off reading (the rule in force); False: the earlier one (module docstring)."""
        self.retouch = bool(retouch)
        for s, gs in tips.items():
            if not set(gs.values()) <= set(TIP_FINGER):
                raise ValueError(f"{s}: tips must be named from {sorted(TIP_FINGER)}")
        self.tips = {s: {int(g): n for g, n in gs.items()} for s, gs in tips.items()}
        self.sides = list(tips)
        self.steps: list[dict] = []
        self._cur: dict[str, _Arm] | None = None
        self._between = {s: _Arm(False) for s in self.sides}

    def begin_step(self, acting) -> None:
        if self._cur is not None:
            raise RuntimeError("begin_step inside a step")
        acting = set(acting)
        self._cur = {s: _Arm(s in acting) for s in self.sides}

    def end_step(self) -> dict:
        if self._cur is None:
            raise RuntimeError("end_step outside a step")
        rec = self._block(self._cur)
        rec["acting"] = [s for s in self.sides if self._cur[s].acting]
        self.steps.append(rec)
        self._cur = None
        return rec

    def _block(self, arms: dict[str, _Arm]) -> dict:
        n = sum(a.violation_steps for a in arms.values())
        return {"ok": n == 0, "violation_steps": n, "physics_steps": max((a.n for a in arms.values()), default=0),
                "arms": {s: a.record() for s, a in arms.items()},
                "by_finger_segment": {s: {f: {seg: dict(c) for seg, c in segs.items()} for f, segs in a.by.items()}
                                      for s, a in arms.items()}}

    def update(self, segment: str, side: str, contacts, poses: dict, depths: dict, nontip,
               carrying: bool = False, *, axis) -> list[dict]:
        """One physics step of one arm. contacts: [(tip geom id, world contact point)] of its tips on the table;
        poses: {tip geom id: (world position, 3x3 rotation)} of its tips at this step; depths: {finger: depth of its
        rigid tip point below the table top (m)}; nontip: names of its other geoms on the table; carrying: in the carry,
        the commanded path has moved the grasp point CARRY_START_M horizontally (the window cannot last past it);
        axis: the jaw's closing direction in the world at this step (the slide's axis; its sign does not matter).
        Returns this step's violations."""
        u = np.asarray(axis, float)
        u = u[:2] / float(np.linalg.norm(u))  # the unit axis's horizontal part
        nu = float(np.hypot(*u))
        u = u / nu if nu >= AXIS_MIN_H else None
        a = (self._cur or self._between)[side]
        a.n += 1
        step = a.n - 1
        names = self.tips[side]
        touching: dict[str, list[tuple[int, np.ndarray]]] = {}
        for g, c in contacts:
            touching.setdefault(TIP_FINGER[names[int(g)]], []).append((int(g), np.asarray(c, float)))
        if touching:
            a.tip_steps += 1
        retouch_out: dict[str, dict] = {}  # decision 051: a re-touch beyond the limits, per finger (its readings)
        if a.acting:
            if a.window == "before" and touching and segment in TOUCHDOWN_SEGMENTS:
                a.window = "open"
                a.touchdown = {"segment": segment, "step": step}
            elif a.window == "open" and not touching and segment not in TOUCHDOWN_SEGMENTS:
                if self.retouch and segment in CARRY_SEGMENTS and not carrying:
                    a.window = "pending"  # lift-off unless a tip touches again before carrying starts
                    a.pending = {"segment": segment, "step": step}
                else:
                    a.window = "closed"
                    a.liftoff = {"segment": segment, "step": step}
            elif a.window == "open" and carrying and segment in CARRY_SEGMENTS:  # still down: now carrying
                a.window = "closed"
                a.carry_bound = {"segment": segment, "step": step}
            elif a.window == "pending" and (carrying or segment not in CARRY_SEGMENTS):
                a.window = "closed"  # carrying has started (or the step moved on) with the tips up: lift-off stands
                a.liftoff, a.pending = a.pending, None
            elif a.window == "pending" and touching:  # a re-touch before carrying starts: at the pick spot?
                readings = {f: (float(depths[f]), self._drift(a, f, cs, poses, u, record=False))
                            for f, cs in touching.items()}
                retouch_out = {f: {"depth_m": round(d, 6), "drift_m": round(dr, 6)} for f, (d, dr) in readings.items()
                               if a.finger_td[f] is None or d > DEPTH_MAX_M or dr > DRIFT_MAX_M}
                if any(float(depths[f]) > DEPTH_MAX_M for f in FINGERS) and not retouch_out:
                    retouch_out = {f: {"depth_m": round(float(depths[f]), 6), "drift_m": round(readings[f][1], 6)}
                                   for f in touching}
                if retouch_out:  # beyond a limit: not the pick; lift-off stands, this is contact while carrying
                    a.window = "closed"
                    a.liftoff, a.pending = a.pending, None
                else:
                    a.window = "open"
                    a.pending = None
                    a.retouches += 1
        in_window = a.window == "open" and segment in TOUCHDOWN_SEGMENTS + CARRY_SEGMENTS
        found: list[dict] = []
        if in_window:
            a.window_steps += 1
            for f in FINGERS:
                d = float(depths[f])
                a.max_depth[f] = max(a.max_depth[f], d)
                if d > DEPTH_MAX_M:
                    found.append({"kind": "depth_over_3mm", "finger": f, "value_m": round(d, 6)})
            for f, cs in touching.items():
                if a.finger_td[f] is None:
                    a.finger_td[f] = {"segment": segment, "step": step}
                    a.td_poses[f] = {g: (np.asarray(p, float).copy(), np.asarray(r, float).copy())
                                     for g, (p, r) in poses.items() if TIP_FINGER[names[int(g)]] == f}
                drift = self._drift(a, f, cs, poses, u)
                a.max_drift[f] = max(a.max_drift[f], drift)
                if drift > DRIFT_MAX_M:
                    found.append({"kind": "drift_over_5mm", "finger": f, "value_m": round(drift, 6)})
        else:
            kind = ("outside_window" if not a.acting else "while_carrying" if segment in CARRY_SEGMENTS
                    else "at_place" if segment in PLACE_SEGMENTS else "outside_window")
            for f in touching:
                found.append({"kind": kind, "finger": f, "value_m": None,
                              **({"retouch": retouch_out[f]} if f in retouch_out else {})})
        for f in touching:
            a.cell(f, segment)["contact"] += 1
        bad_f: dict[str, set] = {}
        for v in found:
            bad_f.setdefault(v["finger"], set()).add(v["kind"])
        for f, ks in bad_f.items():
            for k in ks:
                a.cell(f, segment)[k] += 1
        for f in touching:
            if in_window and f not in bad_f:
                a.cell(f, segment)["allowed"] += 1
        if nontip:
            c = a.cell("non_tip", segment)
            c["contact"] += 1
            c["non_tip"] += 1
            found.append({"kind": "non_tip", "finger": None, "geoms": sorted(set(nontip)), "value_m": None})
        if found:
            a.violation_steps += 1
            for k in {v["kind"] for v in found}:
                a.kinds[k] += 1
            for v in found:
                v.update(segment=segment, step=step)
                if len(a.violations) < MAX_LISTED:
                    a.violations.append(v)
        return found

    @staticmethod
    def _drift(a: _Arm, f: str, cs, poses: dict, u, record: bool = True) -> float:
        """The finger's drift at this step (module docstring): the largest over its contacts; 0 before its touchdown."""
        if a.finger_td[f] is None or f not in a.td_poses:
            return 0.0
        drift = 0.0
        for g, c in cs:
            p, r = poses[g]
            p0, r0 = a.td_poses[f][g]
            c0 = np.asarray(p0) + np.asarray(r0) @ (np.asarray(r).T @ (c - np.asarray(p)))
            dh = (c - c0)[:2]
            if f == MOVING_FINGER and u is not None:  # answer A: its stroke along the closing direction is free
                along = float(dh @ u)
                if record:
                    a.max_stroke = max(a.max_stroke, abs(along))
                dh = dh - along * u
            drift = max(drift, float(np.hypot(*dh)))
        return drift

    def result(self) -> dict:
        between = self._block(self._between)
        total = sum(r["violation_steps"] for r in self.steps) + between["violation_steps"]
        kinds = {k: 0 for k in KINDS}
        for r in [*self.steps, between]:
            for a in r["arms"].values():
                for k, v in a["kinds"].items():
                    kinds[k] += v
        return {"rule": config(), "ok": total == 0, "violation_steps": total, "kinds": kinds, "steps": list(self.steps),
                "between_steps": between}


# ---------------------------------------------------------------------------
# The plan check: the planned tip path through the same monitor
# ---------------------------------------------------------------------------


def walk(tips_f: dict[str, tuple[np.ndarray, bool]], rigid_f: dict[str, tuple[np.ndarray, bool]], states,
         band: float = PLAN_TOUCH_M, grasp_f=None, retouch: bool = True) -> dict:
    """The rule on a planned tip path. tips_f: per tip name, (its box corners (8, 3) in the jaw frame F with the jaw
    open, whether it rides on Moving_Jaw); rigid_f: per finger, (its rigid tip point in F with the jaw open, whether
    it rides on Moving_Jaw); states: (segment, F origin, F rotation, jaw slide q) in order. Moving_Jaw's parts are
    shifted by -q along x_F (`hardware.gripper.model.variant_arm_spec`). A tip touches where a corner is within `band`
    of the table; its contact points are those corners. grasp_f: the grasp point in F; given, a carry state is
    carrying once its grasp point is CARRY_START_M horizontally from the last state before the carry.

    Returns the arm's record (PinchRuleMonitor's), with `ok` and `violation`: the first violation found, its value
    the largest of that kind and finger over the path."""
    names = list(tips_f)
    ids = {n: i for i, n in enumerate(names)}
    mon = PinchRuleMonitor({"arm": {i: n for n, i in ids.items()}}, retouch=retouch)
    mon.begin_step(["arm"])
    first = None
    ref = None
    prev = None
    for seg, o, r, q in states:
        o, r = np.asarray(o, float), np.asarray(r, float)
        carrying = False
        if grasp_f is not None:
            gp = o + r @ np.asarray(grasp_f, float)
            if seg in CARRY_SEGMENTS:
                ref = prev if ref is None else ref
                carrying = ref is not None and float(np.hypot(*(gp - ref)[:2])) >= CARRY_START_M
            else:
                prev = gp
        shift = np.array([-q, 0.0, 0.0])
        contacts, poses = [], {}
        for n, (corners, moving) in tips_f.items():
            p = o + r @ (shift if moving else np.zeros(3))
            poses[ids[n]] = (p, r)
            w = p + corners @ r.T
            for c in w[w[:, 2] <= band]:
                contacts.append((ids[n], c))
        depths = {}
        for f, (pt, moving) in rigid_f.items():
            depths[f] = -float((o + r @ (pt + (shift if moving else 0.0)))[2])
        # the closing direction: the slide moves Moving_Jaw along x_F (`<side>_gripper`'s axis is -x_F)
        found = mon.update(seg, "arm", contacts, poses, depths, [], carrying, axis=r[:, 0])
        if found and first is None:
            first = found[0]
    rec = mon.end_step()["arms"]["arm"]
    rec["ok"] = first is None
    if first is not None:
        f, k = first["finger"], first["kind"]
        val = rec["max_drift_m"][f] if k == "drift_over_5mm" else rec["max_depth_m"][f] if k == "depth_over_3mm" else None
        first = {**first, "value_m": val}
    rec["violation"] = first
    rec["band_m"] = band
    return rec
