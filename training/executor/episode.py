"""One expert episode through the full-arm executor on the training cloth (decision 045).

`FullArmEpisode.execute` runs a checked `motion.StepPlan` in the full-arm scene: every physics step it sets both arms'
servo commands from the plan's segments (joints and jaw slide), closes the attachment grasp at the start of the jaw's
close (the vertices inside the cloth jaw's volume at the jaw's simulated pose and opening; the episode's miss and slip
draws), gathers over the close, lets a grasp slip during the carry, detaches at the start of the release, and parks
both arms; the settle that follows is the re-observation's wait (the planner then reads the cloth's vertices, as in
decision 042). After every physics step it accounts:

- **Servo loads** (`hardware.gripper.servo_load.ServoLoad` per arm via `sim_checks.servo_load_monitor`: every joint's
  torque as a fraction of its servo's stall, decisions 003/017/031; the gripper's slide force on the 12.5 mm pinion,
  plus decision 031's 4 mm grip preload while the jaw is closed, ramped over the close and the release).
- **Contacts** from MuJoCo's contacts: arm-arm, arm-table by a non-finger geom, arm-platform/ZED, and the steps at
  which any arm joint is outside its planning limits (spec S3's joint-limit hits). "Finger" is the plan check's set,
  decision 031's FINGER_GEOMS (scene.FINGER_OF: both fingers, upper_post included). The fingertip-table contacts are
  counted too, split by finger (lower, upper), by geom and by the segment they happen in, with the largest normal force
  at one contact point per finger (a box on the table makes up to four, so a finger's total can be higher). These
  counts are kept as recorded since the first run; S3's reading is now Connor's pinch rule (next item).
- **Connor's pinch rule** (decision 047, answer 2; his answer A; decision 048): `pinch.PinchRuleMonitor`, every
  physics step and arm, from MuJoCo's table contacts (the four sprung tips' contact points, any other arm geom), the
  tips' geom poses, each finger's rigid tip point and the jaw slide's axis (the closing direction, along which the
  moving finger's stroke is free): the window from touchdown to lift-off, the depth and the drift, and every
  violation by kind, per step, arm, finger and segment (`pinch_rule` in the result). Not a success criterion here.
- **The jaw's speed** (Connor's answer 13): the commanded and the executed slide speed, largest per segment; every
  segment runs `Segment.n_steps` control steps (rounded up), so no command is faster than the speed the plan set.
- **Arm-cloth pass-through** (diagnostic; the arms do not collide with the cloth, scene.py): every PASS_EVERY steps,
  the cloth vertices inside any arm collider box.
- **Self-contacts** (decision 045's addendum): every physics step, `selfcheck.SelfContactMonitor` runs the pre-run
  check's distance query on each arm's checked geom pairs at the executed joint states (the scene excludes every pair
  of one arm's bodies, so MuJoCo makes no self-contact and the physics is unchanged), per arm, per segment and per pair.

`run_full_arm_episode` is decision 042's episode loop (training/expert/episode.py) with this executor: the planner
(unchanged) proposes a step from the cloth's vertices; the executor plans it; an infeasible plan (IK or collision) is
reported to the planner through `report_infeasible` (decision 045's rule, `replan_infeasible`): a planner with a
`step_infeasible(action, report)` method gets the report, and its answer is used: None stops the episode on the
report, a done action ends it as the planner's done, any other action is planned in the infeasible step's place (and
runs if feasible), at most MAX_REPLANS answers per step. Expert v1 has no such method, so its episode stops at the
first infeasible step with the reason. A step the executor does not model (a scoop: decision 045 option 3) is an
infeasible step with the reason "unsupported" (`plan_step`), reported the same way; the episode's failure is then
"unsupported", not a crash. The spec 7 grasp check is a stub (`GraspCheckHook`, TODO).
"""

from __future__ import annotations

import math
import resource
import time
from dataclasses import asdict

import mujoco
import numpy as np

from hardware.gripper import sim_checks as SC
from training.cloth import scripted_fold as sf
from training.cloth.grasp import GraspNoise
from training.cloth.scene import SceneConfig
from training.executor import motion as MO
from training.executor import pinch as PR
from training.executor import selfcheck as SCK
from training.executor.grasp import ArmAttachmentGrasp
from training.executor.scene import SIDES, ArmClothScene, build_arm_scene
from training.expert.planner import Planner, PlannerConfig
from training.expert.primitive import MAX_STEPS, Action
from training.garment.mesh import GarmentMesh

FOLD_NAMES = ("sleeves", "left_side", "right_side", "hem_up")
PASS_EVERY = 20  # physics steps between arm-cloth pass-through counts
# Before the jaw closes (and before it opens), the executor waits for the arms to arrive, as spec 9's executor waits
# for joint readback within tolerance: until no acting-arm joint moves faster than ARRIVE_VEL_RAD_S, at least
# ARRIVE_MIN_S and at most ARRIVE_MAX_S (executor choices, decision 045; the servos' P loop leaves a steady sag).
ARRIVE_VEL_RAD_S = 0.02
ARRIVE_MIN_S = 0.05
ARRIVE_MAX_S = 0.5
FAILURE_REASONS = ("ik_infeasible", "collision", "miss", "slip", "unfinished_fold", "step_limit", "sim_error",
                   "unsupported", "pinch_rule", "non_finite", "post_margin")
# Decision 051: the pinch rule's lift-off reading in force (True: a re-touch at the pick spot before carrying starts,
# within the limits, is part of the pick) and the earlier one, counted beside it on the same contacts for the re-count.
PINCH_READINGS = {"rule": True, "answer_a_liftoff": False}
# an infeasible report's reason -> the episode's failure category
INFEASIBLE_FAILURE = {"ik": "ik_infeasible", "collision": "collision", "unsupported": "unsupported",
                      "pinch_rule": "pinch_rule", "non_finite": "non_finite"}
# A planner's answers to step_infeasible that the executor plans for one step before the episode stops on the last
# report (decision 045, option 7): a planner that keeps answering with infeasible steps cannot hang the episode.
MAX_REPLANS = 3


class GraspCheckHook:
    """Spec 7's free-baseline grasp check after each close (decision 033's GraspCheck / RetryPolicy).

    TODO(spec 7): wire training.sensors.check.GraspCheck with the free baseline's features (jaw encoder, servo load)
    and RetryPolicy here. This stub accepts every grasp and is not the free baseline: nothing in decision 045's results
    uses a grasp check."""

    name = "stub-accept"

    def after_close(self, side: str, attachment) -> str:
        return "accept"


def plan_step(ex, action: Action, start: dict[str, np.ndarray]) -> MO.StepPlan:
    """ex.plan, except that a step the executor does not model is an infeasible step with the reason "unsupported"
    (decision 045, option 3: the full-arm executor models the pinch only; a scoop used to raise and end the episode as
    a sim_error). It then goes to the planner's hook like any infeasible step."""
    pre = MO.precheck_action(action)  # decision 051: non-finite and malformed steps first, as for a pinch
    if pre is not None:
        return pre
    other = {s: action.arms[s].mode for s in action.acting if action.arms[s].mode != "pinch"}
    if other:
        first = next(iter(other))
        return MO.StepPlan(False, [], {}, {"reason": "unsupported", "arm": first, "stage": other[first], "arms": other,
                                           "note": "the full-arm executor models the pinch only (decision 045, option 3)"})
    return ex.plan(action, start)


def report_infeasible(planner, action: Action, report: dict):
    """Decision 045's hook: hand the infeasible step to the planner if it takes it; None means stop the episode."""
    hook = getattr(planner, "step_infeasible", None)
    if hook is None:
        return None
    return hook(action, report)


def replan_infeasible(planner, ex, action: Action, plan: MO.StepPlan, start: dict[str, np.ndarray], step_no: int,
                      max_replans: int = MAX_REPLANS) -> tuple[Action, MO.StepPlan | None, list[dict], list[dict]]:
    """Decision 045's rule for an infeasible step, as the episode loop applies it. While `plan` is infeasible: record
    the report; past `max_replans` planned answers, stop; else hand it to the planner (`report_infeasible`). Its answer
    None stops the episode on the report; a done action ends the episode as the planner's done; any other action is
    planned from `start` (`ex.plan`) in the infeasible step's place, and if it is feasible it runs as this step.

    Returns (action, plan, reports, plans): `plan.ok` -> run `action`; plan None -> `action` is the planner's done;
    else stop on `reports[-1]`. `reports` holds every infeasible report of this step (with `replan`, the number of
    answers planned before it), `plans` a record of each answer's plan."""
    reports: list[dict] = []
    plans: list[dict] = []
    n = 0
    while not plan.ok:
        rep = {"step": int(step_no), "label": action.label, "replan": n, **plan.infeasible}
        reports.append(rep)
        if n >= max_replans:
            rep["replans_exhausted"] = True
            return action, plan, reports, plans
        nxt = report_infeasible(planner, action, plan.infeasible)
        if nxt is None:
            return action, plan, reports, plans
        if nxt.done:
            return nxt, None, reports, plans
        n += 1
        action = nxt
        t = time.perf_counter()
        plan = plan_step(ex, action, start)
        plans.append({"label": action.label, "ok": plan.ok, "infeasible": plan.infeasible, "replan": n,
                      "plan_wall_s": round(time.perf_counter() - t, 2)})
    return action, plan, reports, plans


class FullArmEpisode(sf.Episode):
    """scripted_fold.Episode on the full-arm scene: arms driven by position servos, the cloth jaw's grasp."""

    def __init__(self, arm_scene: ArmClothScene, script: sf.FoldScript, noise: GraspNoise = GraspNoise(),
                 rng: np.random.Generator | None = None, recorder: sf.EpisodeRecorder | None = None,
                 grasp_check: GraspCheckHook | None = None, speed_caps: dict[str, np.ndarray] | None = None):
        """speed_caps: per arm, a speed cap (rad/s) on each of the six arm joints' set point (training/executor/servo.py,
        decision 051's servo tracking error); None: the set point is the plan's command (every run before 051)."""
        super().__init__(arm_scene.cloth, script, noise, rng, recorder)
        self.arm = arm_scene
        self.speed_caps = None if speed_caps is None else {s: np.asarray(speed_caps[s], float) for s in SIDES}
        self._target = {s: arm_scene.data.ctrl[arm_scene.arms[s].act].copy() for s in SIDES}
        self.grasp = ArmAttachmentGrasp(arm_scene, noise, self.grasp.rng, independent=script.gather and script.independent)
        self.grasp_check = grasp_check or GraspCheckHook()
        m = arm_scene.model
        self.preload = SC.grip_preload_torque_n_m()
        self.loads = {s: SC.servo_load_monitor(m, arm_scene.arms[s].act, 0.0) for s in SIDES}
        self.step_loads: dict[str, dict] = {}
        self._jaw_frac = {s: 0.0 for s in SIDES}
        # contact classes: geom -> owner
        self._arm_geom = np.zeros(m.ngeom, dtype=int)  # 0 none, 1 left, 2 right
        for k, s in enumerate(SIDES, start=1):
            self._arm_geom[arm_scene.arms[s].geoms] = k
        self._finger = np.zeros(m.ngeom, dtype=bool)
        self._finger_kind = np.zeros(m.ngeom, dtype=int)  # 0 not a finger geom, 1 lower finger, 2 upper finger
        for s in SIDES:
            a = arm_scene.arms[s]
            self._finger[a.finger_geoms] = True
            self._finger_kind[a.finger_geoms] = [1 if k == "lower" else 2 for k in a.finger_kind]
        self._table = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table")
        self._platform = np.zeros(m.ngeom, dtype=bool)
        for g in range(m.ngeom):
            n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if n.startswith("platform_placeholder") or n == "zed_mini_body":
                self._platform[g] = True
        # finger_table_steps: steps with a finger on the table and no non-finger geom on it (as recorded since the
        # first run); the by-finger, by-segment and by-geom counts take every step with a finger on the table
        self.contacts = {"arm_arm_steps": 0, "arm_table_nonfinger_steps": 0, "finger_table_steps": 0,
                         "arm_platform_steps": 0, "nonfinger_geoms": {},
                         "finger_table_steps_by_finger": {"lower": 0, "upper": 0},
                         "finger_table_steps_by_segment": {}, "finger_geoms": {},
                         "finger_table_max_normal_N": {"lower": 0.0, "upper": 0.0}}
        self.segment = "none"  # the part of the step the physics step belongs to (run_segment, arrive, hold)
        self._f6 = np.zeros(6)
        self.limit_hits = {s: 0 for s in SIDES}
        self.passthrough = {"checks": 0, "max_vertices": 0, "steps_with_any": 0}
        self._boxes = [(g, s) for s in SIDES for g in arm_scene.arms[s].geoms
                       if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
        self.selfmon = SCK.SelfContactMonitor(m, arm_scene.arms)
        # Connor's pinch rule: each arm's four sprung tips (FINGER_GEOMS minus upper_post)
        self._tips = {s: {int(g): n for g, n in zip(arm_scene.arms[s].finger_geoms, SC.FINGER_GEOMS) if n in PR.TIP_FINGER}
                      for s in SIDES}
        if any(len(v) != len(PR.TIP_FINGER) for v in self._tips.values()):
            raise KeyError("the four tip geoms are missing from an arm")
        self._tip_ids = {s: PR.tip_point_ids(m, s) for s in SIDES}
        # the jaw's slide joint per arm: its world axis is the closing direction of Connor's answer A
        self._slide = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{s}_gripper") for s in SIDES}
        if min(self._slide.values()) < 0:
            raise KeyError("an arm's gripper slide joint is missing")
        self._geom_name = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or str(g) for g in range(m.ngeom)]
        self.pinch = PR.PinchRuleMonitor(self._tips, retouch=PINCH_READINGS["rule"])
        # decision 051's re-count: the same contacts under the earlier lift-off reading (a record, never the rule)
        self.pinch_before = PR.PinchRuleMonitor(self._tips, retouch=PINCH_READINGS["answer_a_liftoff"])
        self.jaw_speed = {"commanded": {}, "executed": {}}
        self.carrying = {s: False for s in SIDES}  # the carry's commanded grasp point is 5 mm from the close's end

    # -- per physics step ----------------------------------------------------------------------
    def _account(self) -> None:
        m, d, a = self.arm.model, self.arm.data, self.arm.arms
        for s in SIDES:
            self.loads[s].offset[-1] = self.preload * self._jaw_frac[s]
            self.loads[s].update(d)
            q = d.qpos[a[s].qadr[:6]]
            if np.any(q < a[s].limits[:, 0] - 1e-9) or np.any(q > a[s].limits[:, 1] + 1e-9):
                self.limit_hits[s] += 1
        n = int(d.ncon)
        if n:
            g = d.contact.geom[:n]
            ok = (g[:, 0] >= 0) & (g[:, 1] >= 0)
            cid = np.flatnonzero(ok)
            g = g[ok]
            if len(g):
                o1, o2 = self._arm_geom[g[:, 0]], self._arm_geom[g[:, 1]]
                arm_any = (o1 > 0) | (o2 > 0)
                if arm_any.any():
                    if np.any((o1 > 0) & (o2 > 0) & (o1 != o2)):
                        self.contacts["arm_arm_steps"] += 1
                    tab = arm_any & ((g[:, 0] == self._table) | (g[:, 1] == self._table))
                    if tab.any():
                        tg = np.where(g[tab, 0] == self._table, g[tab, 1], g[tab, 0])
                        nf = tg[~self._finger[tg]]
                        if len(nf):
                            self.contacts["arm_table_nonfinger_steps"] += 1
                            for x in set(nf.tolist()):
                                nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(x)) or str(x)
                                self.contacts["nonfinger_geoms"][nm] = self.contacts["nonfinger_geoms"].get(nm, 0) + 1
                        else:
                            self.contacts["finger_table_steps"] += 1
                        fk = self._finger_kind[tg]
                        if (fk > 0).any():
                            self._account_fingers(tg[fk > 0], fk[fk > 0], cid[tab][fk > 0])
                    if np.any(arm_any & (self._platform[g[:, 0]] | self._platform[g[:, 1]])):
                        self.contacts["arm_platform_steps"] += 1
        self.selfmon.update(d, self.segment)
        self._pinch_update()
        for s in SIDES:
            v = abs(float(d.qvel[a[s].dofadr[6]]))
            ex = self.jaw_speed["executed"].setdefault(self.segment, {x: 0.0 for x in SIDES})
            ex[s] = max(ex[s], v)
        if self.stats["physics_steps"] % PASS_EVERY == 0:
            self.passthrough["checks"] += 1
            k = self._inside_arm()
            self.passthrough["max_vertices"] = max(self.passthrough["max_vertices"], k)
            self.passthrough["steps_with_any"] += int(k > 0)

    def closing_axis(self, side: str) -> np.ndarray:
        """The jaw's closing direction in the world now: the `<side>_gripper` slide's axis (-x_F), as MuJoCo computes
        it with the geom poses (the state the step started from)."""
        return self.arm.data.xaxis[self._slide[side]].copy()

    def _pinch_update(self) -> None:
        """One physics step of Connor's pinch rule for both arms (`pinch.PinchRuleMonitor.update`): the table contacts
        of each arm's tips (contact point) and of its other geoms (name), its tips' poses, its rigid tip points' depths.
        Contacts and poses are those of the state the step started from (mj_step's collision pass)."""
        m, d = self.arm.model, self.arm.data
        per = {s: ([], []) for s in SIDES}
        n = int(d.ncon)
        if n:
            g = d.contact.geom[:n]
            on = np.flatnonzero((g[:, 0] == self._table) | (g[:, 1] == self._table))
            for i in on.tolist():
                other = int(g[i, 1] if g[i, 0] == self._table else g[i, 0])
                k = int(self._arm_geom[other]) if other >= 0 else 0
                if k == 0:
                    continue
                s = SIDES[k - 1]
                if other in self._tips[s]:
                    per[s][0].append((other, d.contact.pos[i].copy()))
                else:
                    per[s][1].append(self._geom_name[other])
        for s in SIDES:
            poses = {g: (d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3)) for g in self._tips[s]}
            pts = PR.rigid_tip_points(m, d, s, self._tip_ids[s])
            depth = {f: -float(pts[f][2]) for f in PR.FINGERS}
            axis = self.closing_axis(s)
            for mon in (self.pinch, self.pinch_before):
                mon.update(self.segment, s, per[s][0], poses, depth, per[s][1], self.carrying[s], axis=axis)

    def _account_fingers(self, geoms: np.ndarray, kinds: np.ndarray, contacts: np.ndarray) -> None:
        """One physics step's fingertip-table contacts: by finger, by segment, by geom, and the largest normal force at
        one contact point (not a finger's total)."""
        m, d, c = self.arm.model, self.arm.data, self.contacts
        seg = c["finger_table_steps_by_segment"].setdefault(self.segment, {"any": 0, "lower": 0, "upper": 0})
        seg["any"] += 1
        for k, name in ((1, "lower"), (2, "upper")):
            if np.any(kinds == k):
                c["finger_table_steps_by_finger"][name] += 1
                seg[name] += 1
        for x in set(geoms.tolist()):
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(x)) or str(x)
            c["finger_geoms"][nm] = c["finger_geoms"].get(nm, 0) + 1
        for ci, k in zip(contacts.tolist(), kinds.tolist()):
            mujoco.mj_contactForce(m, d, int(ci), self._f6)
            name = "lower" if k == 1 else "upper"
            c["finger_table_max_normal_N"][name] = max(c["finger_table_max_normal_N"][name], float(abs(self._f6[0])))

    def _inside_arm(self) -> int:
        d, m = self.arm.data, self.arm.model
        x = self.arm.positions()
        inside = np.zeros(len(x), dtype=bool)
        for g, _ in self._boxes:
            r = d.geom_xmat[g].reshape(3, 3)
            loc = np.abs((x - d.geom_xpos[g]) @ r)
            inside |= np.all(loc <= m.geom_size[g], axis=1)
        return int(inside.sum())

    def step_physics(self, n: int, phase: str) -> bool:
        for _ in range(n):
            if self.speed_caps is not None:
                self._slew()
            if not super().step_physics(1, phase):
                return False
            self._account()
        return True

    def _slew(self) -> None:
        """Decision 051's speed cap: each arm joint's set point moves toward its command by at most cap x dt."""
        d, dt = self.arm.data, self.arm.model.opt.timestep
        for s in SIDES:
            act = self.arm.arms[s].act
            cur = d.ctrl[act[:6]]
            d.ctrl[act[:6]] = cur + np.clip(self._target[s][:6] - cur, -self.speed_caps[s] * dt, self.speed_caps[s] * dt)
            d.ctrl[act[6]] = self._target[s][6]

    def _command(self, s: str, q7: np.ndarray) -> None:
        """The plan's command for arm s: the set point itself, or (speed caps) the target the set point slews to."""
        act = self.arm.arms[s].act
        if self.speed_caps is None:
            self.arm.data.ctrl[act] = q7
        else:
            self._target[s] = np.asarray(q7, float).copy()
            self.arm.data.ctrl[act[6]] = q7[6]

    # -- the step ------------------------------------------------------------------------------
    def current_q7(self) -> dict[str, np.ndarray]:
        """Each arm's command (the plan's; with speed caps, the target the set point is slewing to)."""
        d = self.arm.data
        if self.speed_caps is not None:
            return {s: self._target[s].copy() for s in SIDES}
        return {s: d.ctrl[self.arm.arms[s].act].copy() for s in SIDES}

    def hold(self, duration: float, phase: str) -> bool:
        self.segment = phase.split(":")[-1]  # start_settle, settle, final_settle
        n = max(1, int(round(duration / self.arm.model.opt.timestep)))
        return self.step_physics(n, phase)

    def run_segment(self, seg: MO.Segment, acting: list[str], name: str) -> bool:
        d, dt = self.arm.data, self.arm.model.opt.timestep
        n = seg.n_steps(dt)  # rounded up: never faster than the plan's speeds (the jaw's no-load speed, answer 13)
        kind = seg.name.split(":")[0]
        self.segment = kind
        cmd = self.jaw_speed["commanded"].setdefault(kind, {x: 0.0 for x in SIDES})
        for k in range(1, n + 1):
            t = seg.duration * k / n
            q = seg.at(t)
            if seg.carry_start:
                sv = seg.s_at(t)
                for s in seg.carry_start:
                    self.carrying[s] = sv >= seg.carry_start[s]
            for s in SIDES:
                act = self.arm.arms[s].act
                cmd[s] = max(cmd[s], abs(float(q[s][6]) - float(d.ctrl[act[6]])) / dt)
                self._command(s, q[s])
            frac = k / n
            if kind == "close":
                for s in acting:
                    self._jaw_frac[s] = frac
                    if self.script.gather:
                        self.grasp.set_closure(s, frac)
            elif kind == "release":
                for s in acting:
                    self._jaw_frac[s] = 1.0 - frac
            elif kind == "carry":
                for s in acting:
                    self.grasp.maybe_slip(s, frac)
            if not self.step_physics(1, f"{name}:{seg.name}"):
                self.carrying = {s: False for s in SIDES}
                return False
        self.carrying = {s: False for s in SIDES}
        return True

    def arrive(self, acting: list[str], phase: str) -> tuple[bool, float]:
        """Hold the commands until the acting arms have arrived (ARRIVE_*); returns (ok, seconds waited)."""
        d, dt = self.arm.data, self.arm.model.opt.timestep
        n_min, n_max = max(1, int(round(ARRIVE_MIN_S / dt))), max(1, int(round(ARRIVE_MAX_S / dt)))
        dofs = np.concatenate([self.arm.arms[s].dofadr[:6] for s in acting]) if acting else np.zeros(0, int)
        self.segment = phase.split(":")[-1]  # arrive_close, arrive_release
        for k in range(1, n_max + 1):
            if not self.step_physics(1, phase):
                return False, k * dt
            if k >= n_min and (not len(dofs) or float(np.abs(d.qvel[dofs]).max()) < ARRIVE_VEL_RAD_S):
                return True, k * dt
        return True, n_max * dt

    def execute(self, plan: MO.StepPlan, action: Action) -> dict:
        name = action.label or "step"
        acting = list(plan.arms)
        log_start = len(self.grasp.log)
        held, checks = {}, {}
        ok = True
        seg_wall = {}
        t_step = time.perf_counter()
        sim_t0 = float(self.arm.data.time)
        waits, at_close = {}, {}
        self.pinch.begin_step(acting)
        self.pinch_before.begin_step(acting)
        for seg in plan.segments:
            kind = seg.name.split(":")[0]
            if kind in ("close", "release"):
                ok, waits[kind] = self.arrive(acting, f"{name}:arrive_{kind}")
                if not ok:
                    break
            if kind == "close":
                for s in acting:
                    o, r = self.arm.jaw_pose(s)
                    gp, tip = o + r @ np.asarray(MO.GRASP_POINT_F), o + r @ MO.TIP_F
                    pick = np.asarray(action.arms[s].pick, float)
                    at_close[s] = {"tip_z_m": round(float(tip[2]), 5),
                                   "grasp_point_xy_error_m": round(float(np.linalg.norm(gp[:2] - pick)), 5)}
                    att = self.grasp.close(s)
                    held[s] = int(len(att.vertices))
                    checks[s] = self.grasp_check.after_close(s, att)
            if kind == "release":
                for s in acting:
                    self.grasp.release(s)
            tw = time.perf_counter()
            ok = self.run_segment(seg, acting, name)
            seg_wall[seg.name] = round(time.perf_counter() - tw, 2)
            if not ok:
                break
        for s in acting:  # a step that stopped early holds nothing
            if self.grasp.held[s].held:
                self.grasp.release(s)
            self._jaw_frac[s] = 0.0
        if ok:
            ok = self.hold(self.script.settle_time, f"{name}:settle")
        rule = self.pinch.end_step()
        rule_before = self.pinch_before.end_step()
        events = self.grasp.log[log_start:]
        slipped = sorted({e["gripper"] for e in events if e["event"] == "slip"})
        missed = sorted({e["gripper"] for e in events if e["event"] == "close" and e["missed"]})
        self.n_steps += 1
        self.stats["steps_taken"] = self.n_steps
        out = {"step": name, "ok": ok, "acting": acting, "action": action.to_dict(), "held": held, "missed": missed,
               "slipped": slipped, "grasp_check": checks, "plan": plan.to_dict(), "sim_s": float(self.arm.data.time) - sim_t0,
               "wall_s": round(time.perf_counter() - t_step, 2), "segment_wall_s": seg_wall, "arrive_wait_s": waits,
               "jaw_at_close": at_close, "pinch_rule_ok": rule["ok"], "pinch_rule_violation_steps": rule["violation_steps"],
               "pinch_rule_answer_a_liftoff_ok": rule_before["ok"],
               "grasp_events": events}
        if ok:
            out["rest_stretch"] = self.stretch()
            out["layering"], _ = self.layering()
        return out


EXERCISE_SHIFT_M = 0.08  # the executor exercise's carry: each grasp moved this far toward the cloth's centre


def exercise_action(planner: Planner, x_now: np.ndarray) -> Action | None:
    """Decision 045's executor exercise (not an expert step, unscored): expert v1's own hem-fold grasps on the cloth as
    it lies (`Planner.plan_fold` for `hem_up`, v1's code: each arm its own hem corner, the closing axis toward the
    cloth's centroid), each carried EXERCISE_SHIFT_M along its grasp yaw (toward the centroid) instead of across the
    hem line, with v1's lift rule on that distance. v1's own steps are out of the arms' reach (decision 045), so this
    is the step that exercises the attachment, the carry, the release, the park, the servo loads and the contacts."""
    from training.expert.primitive import ArmAction

    act = planner.plan_fold(x_now, ("hem_up",), "hem_up:exercise", band=False)
    if act is None:
        return None
    arms = {}
    for s, a in act.arms.items():
        if not a.act:
            arms[s] = a
            continue
        u = np.array([math.cos(a.yaw), math.sin(a.yaw)])
        place = np.asarray(a.pick, float) + EXERCISE_SHIFT_M * u
        lift = planner.p.lift_ratio * 0.5 * EXERCISE_SHIFT_M
        arms[s] = ArmAction(True, a.pick, a.yaw, a.mode, (float(place[0]), float(place[1])), float(lift))
    out = Action(arms, label="hem_up:exercise", note={**act.note, "exercise_shift_m": EXERCISE_SHIFT_M})
    out.validate()
    return out


def maxrss_mb() -> float:
    """This process's peak resident set (MB): ru_maxrss is bytes on macOS, kB on Linux."""
    import sys

    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2 ** 20 if sys.platform == "darwin" else r / 2 ** 10


def failure_reason(result: dict) -> str | None:
    """Decision 045's failure category of an episode (None for a success)."""
    if result["metric"].get("success"):
        return None
    if result.get("infeasible"):
        if result["infeasible"].get("refusal") == "post_margin":  # decision 051: the upper post's margin, its own kind
            return "post_margin"
        return INFEASIBLE_FAILURE.get(result["infeasible"]["reason"], "collision")
    if not result.get("ok", True):
        return "sim_error"
    # the planner ends a 12-step episode with done("step limit") (training/expert/planner.py), so `done` is set then
    if result.get("steps_taken", 0) >= MAX_STEPS or result.get("done") == "step limit":
        return "step_limit"
    if any(s.get("missed") for s in result["steps"]):
        return "miss"
    if any(s.get("slipped") for s in result["steps"]):
        return "slip"
    return "unfinished_fold"


def run_full_arm_episode(mesh: GarmentMesh, cfg: SceneConfig, pcfg: PlannerConfig = PlannerConfig(),
                         script: sf.FoldScript = sf.FoldScript(), noise: GraspNoise = GraspNoise(),
                         rng: np.random.Generator | None = None, recorder: sf.EpisodeRecorder | None = None,
                         kin: MO.Kinematics | None = None, exercise: bool = False, cad_visuals: bool = False,
                         planner_factory=None, servo: dict | None = None) -> dict:
    """Decision 042's episode loop through the full-arm executor (module docstring).

    exercise=True is decision 045's executor exercise, not an expert episode: `exercise_action` (v1's hem grasps on the
    settled start, each carried EXERCISE_SHIFT_M inward) with each arm whose part the executor can plan (the others
    wait at park), run once, then the episode ends unscored.

    Decision 051 (additive; None keeps every earlier run's behaviour): planner_factory(mesh, cfg, ex) builds the
    planner with the episode's executor (expert v2 asks it what it can plan), else expert v1's `Planner`; servo is a
    `training.executor.servo.draw` (the servo tracking error), applied to the scene before the start settle. Every
    episode records the hidden-pick reading of each step that ran (`training.expert.visibility`) at its planning state."""
    from training.expert import visibility as VIS

    t_build = time.perf_counter()
    sc = build_arm_scene(mesh, cfg, cad_visuals=cad_visuals)
    caps = None
    if servo is not None:
        from training.executor import servo as SV

        caps = SV.apply(sc, servo)
    build_s = time.perf_counter() - t_build
    ep = FullArmEpisode(sc, script, noise, rng, recorder, speed_caps=caps)
    ex = MO.Executor(script, sc.park, sf.max_carry_distance(cfg, script), kin)
    planner = Planner(mesh, cfg, pcfg) if planner_factory is None else planner_factory(mesh, cfg, ex)
    hidden_steps: list[dict] = []
    t0 = time.perf_counter()
    result: dict = {"steps": [], "infeasible": None, "infeasible_reports": [], "plans": []}
    ok = ep.hold(script.start_settle, "start_settle")
    result["rest_stretch"] = ep.stretch() if ok else float("nan")
    states_lay: list[dict | None] = []
    if ok:
        result["layering_start"], _ = ep.layering()
    final_action = None
    plan_wall = 0.0
    while ok:
        x_now = sc.positions()
        action = planner.next_action(x_now, ep.n_steps)
        if "metric_after_folds" not in result and "hem_up" in planner.phase_end:
            result["metric_after_folds"] = planner.f.metric(x_now, ep.n_steps)
        if action.done:
            final_action = action
            break
        if ep.n_steps >= MAX_STEPS:
            raise RuntimeError("planner asked for more than 12 steps")
        tp = time.perf_counter()
        if exercise:
            action = exercise_action(planner, x_now)
            if action is None:
                result["exercise_arms"] = []
                break
        plan = plan_step(ex, action, ep.current_q7())
        if not plan.ok and exercise:
            from training.expert.primitive import ArmAction

            ok_arms = [s for s in action.acting
                       if not isinstance(ex.arm_plan(s, action.arms[s].pick, action.arms[s].place, action.arms[s].yaw,
                                                     action.arms[s].lift), dict)]
            result["exercise_full_report"] = plan.infeasible
            if ok_arms:
                action = Action({s: (action.arms[s] if s in ok_arms else ArmAction()) for s in action.arms},
                                label=action.label, note=action.note)
                plan = plan_step(ex, action, ep.current_q7())
        if exercise:
            result["exercise_arms"] = list(plan.arms) if plan.ok else []
            result["exercise_action"] = action.to_dict()
        result["plans"].append({"label": action.label, "ok": plan.ok, "infeasible": plan.infeasible,
                                "plan_wall_s": round(time.perf_counter() - tp, 2)})
        if not plan.ok:  # decision 045's rule: the planner hears of it, and its answer is used
            action, plan, reports, replans = replan_infeasible(planner, ex, action, plan, ep.current_q7(),
                                                               ep.n_steps + 1)
            result["infeasible_reports"] += reports
            result["plans"] += replans
        plan_wall += time.perf_counter() - tp
        if plan is None:  # the planner answered with done
            final_action = action
            break
        if not plan.ok:  # the planner answered None, or MAX_REPLANS answers were infeasible
            result["infeasible"] = result["infeasible_reports"][-1]
            break
        hp = VIS.step_hidden(x_now, mesh.triangles, action)  # decision 051: the planning state, the step that runs
        st = ep.execute(plan, action)
        st["hidden_pick"] = hp
        hidden_steps.append(hp)
        if st["ok"]:
            x_after = sc.positions()
            st["iou_after"] = float(planner.f.metric(x_after, ep.n_steps)["iou"])
            st["extra_after_m2"] = planner.f.extra_by_edge(x_after)
        result["steps"].append(st)
        states_lay.append(st.get("layering"))
        if not st["ok"]:
            ok = False
            break
        if exercise:
            break
    if ok:
        ok = ep.hold(script.final_settle, "final_settle")
    result["final_rest_stretch"] = ep.stretch() if ok else float("nan")
    final = sc.positions()
    if ok:
        result["layering_final"], _ = ep.layering()
    wall = time.perf_counter() - t0
    result["metric"] = planner.f.metric(final, ep.n_steps)
    if not ok or result["infeasible"] is not None or exercise:
        result["metric"]["success"] = False
    after = {}
    for name in FOLD_NAMES:
        k = planner.phase_end.get(name)
        if k is not None and 1 <= k <= len(states_lay) and states_lay[k - 1] is not None:
            after[name] = {"after_step": int(k), **states_lay[k - 1]}
    result["layering_after_fold"] = after
    st = ep.stats
    result.update({
        "ok": ok, "finite": st["finite"], "exploded": st["exploded"], "warnings": sc.cloth.warnings(),
        "peak_stretch": st["peak_stretch"], "max_speed_m_s": st["max_speed_m_s"], "sim_time_s": float(sc.data.time),
        "wall_s": wall, "build_s": build_s, "plan_wall_s": plan_wall,
        "rtf": float(sc.data.time) / wall if wall > 0 else float("nan"),
        "physics_steps": st["physics_steps"], "solver_iter_mean": st["solver_iter_sum"] / max(st["physics_steps"], 1),
        "solver_iter_max": st["solver_iter_max"], "ncon_max": st["ncon_max"], "nefc_max": st["nefc_max"],
        "steps_taken": ep.n_steps, "done": final_action.label if final_action is not None else None,
        "planner_log": planner.log, "grasp_log": ep.grasp.log, "noise": asdict(noise),
        "servo_load": {s: ep.loads[s].result() for s in SIDES}, "contacts": ep.contacts,
        "self_contacts": ep.selfmon.result(), "pinch_rule": ep.pinch.result(),
        "pinch_rule_answer_a_liftoff": ep.pinch_before.result(),
        "jaw_speed": {"cap_m_s": MO.grip_speed_m_s(),
                      "commanded_max_m_s": {k: {s: round(v, 6) for s, v in x.items()}
                                            for k, x in ep.jaw_speed["commanded"].items()},
                      "executed_max_m_s": {k: {s: round(v, 6) for s, v in x.items()}
                                           for k, x in ep.jaw_speed["executed"].items()}},
        "joint_limit_hit_steps": ep.limit_hits, "arm_cloth_passthrough": ep.passthrough,
        "hidden_pick": VIS.episode_hidden(hidden_steps), "servo": servo,
        "grasp_check": ep.grasp_check.name, "exercise": exercise, "scene_info": sc.info,
        "maxrss_mb": maxrss_mb(),
    })
    result["failure"] = None if exercise else failure_reason(result)
    rest = [result["rest_stretch"], *(s["rest_stretch"] for s in result["steps"] if "rest_stretch" in s),
            result["final_rest_stretch"]]
    rest = [v for v in rest if math.isfinite(v)]
    result["rest_stretch_worst"] = max(rest) if rest else float("nan")
    return result
