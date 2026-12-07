"""The floating-gripper executor for spec 8's step, and one expert episode on the training cloth (decision 042).

The executor runs one `primitive.Action` with decision 028's gripper motion (training/cloth/scripted_fold.py), with
the action's own pick, yaw, place and lift in place of the script's: for each acting arm, teleport above the pick,
descend until the fingertips are `grasp_tip_height` above the table, close (attachment grasp with gathering,
training/cloth/grasp.py, with the episode's miss and slip draws), carry along a half-ellipse whose peak is the arm's
`lift` above the straight pick-place line (minimum-jerk timing, average speed `carry_speed` along the longer path,
the path capped at the table's diagonal), stop with the fingertips `place_tip_height` above the table, release, rise,
then let the cloth settle. A waiting arm is parked (scene.park_position). Both acting arms move at once and take the
same time. A pinch only: the "scoop" mode is refused here (primitive.py).

`run_expert_episode` builds the scene, settles the start, asks the planner for an action after every step from the
cloth as it lies, executes it, and scores the final state with spec 1's metric, with the number of steps taken.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict

import numpy as np

from training.cloth import scripted_fold as sf
from training.cloth.grasp import GraspNoise, JawVolume
from training.cloth.scene import GRIPPER_CLOSED_RAD, GRIPPER_OPEN_RAD, SceneConfig, build_scene, park_position
from training.eval import fold_metric
from training.expert.planner import Planner, PlannerConfig
from training.expert.primitive import ARMS, MAX_STEPS, Action
from training.garment.mesh import GarmentMesh
from training.kinematics import grasp as kgrasp

FOLD_NAMES = ("sleeves", "left_side", "right_side", "hem_up")


class ExpertEpisode(sf.Episode):
    """scripted_fold.Episode with a step that takes spec 8's action."""

    def _jaws_of(self, grippers: list[str], target: float, duration: float, phase: str, gather: bool = False) -> bool:
        n = max(1, int(round(duration / self.scene.model.opt.timestep)))
        a0 = {g: self.angle[g] for g in grippers}
        pos = {g: self.scene.data.mocap_pos[self.scene.gripper_mocap[g]].copy() for g in grippers}
        for k in range(1, n + 1):
            for g in grippers:
                self.angle[g] = a0[g] + (target - a0[g]) * k / n
                if gather:
                    self.grasp.set_closure(g, k / n)
            self._set_all(pos)
            if not self.step_physics(1, phase):
                return False
        return True

    def _carry(self, start: dict[str, np.ndarray], end: dict[str, np.ndarray], lift: dict[str, float], duration: float,
               phase: str) -> bool:
        """Half-ellipse carries (decision 028's arc) with each arm's own peak height, slips drawn along the way."""
        n = max(1, int(round(duration / self.scene.model.opt.timestep)))
        for k in range(1, n + 1):
            th = math.pi * float(sf._min_jerk(k / n))
            pos = {}
            for g in start:
                mid = 0.5 * (start[g] + end[g])
                half = 0.5 * (start[g] - end[g])
                p = mid + half * math.cos(th)
                p[2] += lift[g] * math.sin(th)
                pos[g] = p
            self._set_all(pos)
            for g in start:
                self.grasp.maybe_slip(g, k / n)
            if not self.step_physics(1, phase):
                return False
        return True

    def execute(self, action: Action) -> dict:
        """Run one step; returns its record (what was held, missed or slipped, the state's layering and stretch)."""
        action.validate()
        sc, sp = self.scene, self.script
        acting = action.acting
        for g in acting:
            if action.arms[g].mode != "pinch":
                raise NotImplementedError("the floating executor models the pinch only (decision 042)")
        name = action.label or "step"
        log_start = len(self.grasp.log)
        tip = JawVolume().tip_below_tcp
        grasp_z, place_z = sp.grasp_tip_height + tip, sp.place_tip_height + tip
        picks, approach, places, lift = {}, {}, {}, {}
        for g in acting:
            a = action.arms[g]
            self.rot[g] = kgrasp.top_down(float(a.yaw))
            picks[g] = np.array([a.pick[0], a.pick[1], grasp_z])
            approach[g] = picks[g] + np.array([0.0, 0.0, sp.approach_height])
            places[g] = np.array([a.place[0], a.place[1], place_z])
            lift[g] = float(a.lift)
        for g in ARMS:
            self.angle[g] = GRIPPER_OPEN_RAD
            if g not in acting:
                self.rot[g] = kgrasp.top_down(0.0)
                sc.set_gripper(g, park_position(g), self.rot[g], GRIPPER_OPEN_RAD)
        self._set_all(approach)
        ok = self._move(approach, picks, sp.approach_height / sp.descend_speed, f"{name}:descend")
        held = {}
        if ok:
            for g in acting:
                held[g] = int(len(self.grasp.close(g).vertices))
            ok = self._jaws_of(acting, GRIPPER_CLOSED_RAD, sp.close_time, f"{name}:close", gather=sp.gather)
        # carry time by decision 028's fold_step rule: path 0.5 pi |place - pick| max(1, arc ratio), the longer arm's,
        # capped at the table's diagonal along the arc (a pick read from an exploded state cannot lengthen the step),
        # at FoldScript.carry_speed on every step. fold_step takes FoldScript.carry(step), whose hem-fold fields
        # (hem_carry_speed, hem_arc_height_ratio; decision 028 addendum) are None for sweep.TRAINING_CLOTH, so the two
        # agree on every run of decision 042 (as does the planner's lift_ratio 0.8 with arc_height_ratio). A cloth
        # with those fields set would need FoldScript.carry(action.label) here and in the planner's lift;
        # run_expert_episode refuses one until then.
        dist = 0.0
        for g in acting:
            span = float(np.linalg.norm(places[g][:2] - picks[g][:2]))
            ratio = lift[g] / (0.5 * span) if span > 0 else 0.0
            dist = max(dist, 0.5 * math.pi * span * max(1.0, ratio))
        dist = min(dist, sf.max_carry_distance(sc.config, sp))
        carry_t = max(dist / sp.carry_speed, 0.2)
        if ok:
            ok = self._carry(picks, places, lift, carry_t, f"{name}:carry")
        events = self.grasp.log[log_start:]
        slipped = sorted({e["gripper"] for e in events if e["event"] == "slip"})
        missed = sorted({e["gripper"] for e in events if e["event"] == "close" and e["missed"]})
        for g in acting:
            self.grasp.release(g)
        if ok:
            ok = self._jaws_of(acting, GRIPPER_OPEN_RAD, sp.release_time, f"{name}:release")
        if ok:
            up = {g: places[g] + np.array([0.0, 0.0, sp.approach_height]) for g in acting}
            ok = self._move(places, up, sp.rise_time, f"{name}:rise")
        if ok:
            ok = self._hold(sp.settle_time, f"{name}:settle")
        self.n_steps += 1
        self.stats["steps_taken"] = self.n_steps
        out = {"step": name, "ok": ok, "acting": acting, "action": action.to_dict(), "held": held, "missed": missed,
               "slipped": slipped, "carry_s": carry_t}
        if ok:
            out["rest_stretch"] = self.stretch()
            out["layering"], _ = self.layering()
        return out


def run_expert_episode(mesh: GarmentMesh, cfg: SceneConfig, pcfg: PlannerConfig = PlannerConfig(),
                       script: sf.FoldScript = sf.FoldScript(), noise: GraspNoise = GraspNoise(),
                       rng: np.random.Generator | None = None, recorder: sf.EpisodeRecorder | None = None,
                       boundaries: list | None = None) -> dict:
    """Settle the start, then plan and execute until the planner says done (at most 12 steps), settle, score.

    boundaries: if a list, (label, vertex positions as float32) is appended after the start settle, after every step
    that ran to its end, and after the final settle (spec 10's trajectory log; at most 14 states)."""
    # The executor carries every step at script.carry_speed and the planner lifts every step at pcfg.lift_ratio, so
    # decision 028's hem-fold timing (FoldScript.carry(HEM_STEP), its addendum's hem fields) holds only while it equals
    # them (PR #30's post-approval review). True for the training cloth and every run of decision 042.
    hem, runs = script.carry(sf.HEM_STEP), (script.carry_speed, pcfg.lift_ratio)
    if hem != runs:
        raise AssertionError(
            f"the hem fold's carry (speed, arc ratio) is {hem} for this script (decision 028: FoldScript.carry"
            f"({sf.HEM_STEP!r})), but this executor and planner would run it at {runs} (FoldScript.carry_speed, "
            "PlannerConfig.lift_ratio, as every step); use FoldScript.carry(action.label) in ExpertEpisode.execute and "
            "the planner's lift before running such a script")
    t_build = time.perf_counter()
    scene = build_scene(mesh, cfg)
    build_s = time.perf_counter() - t_build
    ep = ExpertEpisode(scene, script, noise, rng, recorder)
    planner = Planner(mesh, cfg, pcfg)
    t0 = time.perf_counter()
    result: dict = {"steps": []}
    ok = ep.step_physics(max(1, int(round(script.start_settle / cfg.timestep))), "start_settle")
    result["rest_stretch"] = ep.stretch() if ok else float("nan")
    states_lay: list[dict | None] = []
    if ok:
        lay0, _ = ep.layering()
        result["layering_start"] = lay0
        if boundaries is not None:
            boundaries.append(("start_settle", scene.positions().astype(np.float32)))
    final_action = None
    while ok:
        x_now = scene.positions()
        action = planner.next_action(x_now, ep.n_steps)
        if "metric_after_folds" not in result and "hem_up" in planner.phase_end:
            # the state when the planner finished the hem fold, before any correction (no final settle)
            result["metric_after_folds"] = planner.f.metric(x_now, ep.n_steps)
        if action.done:
            final_action = action
            break
        if ep.n_steps >= MAX_STEPS:  # the planner never asks for a 13th step; refuse it if it did
            raise RuntimeError("planner asked for more than 12 steps")
        st = ep.execute(action)
        if st["ok"]:  # spec 1's IoU on the state after the step (its settle), and the cloth past each target edge
            x_after = scene.positions()
            st["iou_after"] = float(planner.f.metric(x_after, ep.n_steps)["iou"])
            st["extra_after_m2"] = planner.f.extra_by_edge(x_after)
        result["steps"].append(st)
        states_lay.append(st.get("layering"))
        if not st["ok"]:
            ok = False
            break
        if boundaries is not None:
            boundaries.append((st["step"], scene.positions().astype(np.float32)))
    if ok:
        ok = ep._hold(script.final_settle, "final_settle")
    result["final_rest_stretch"] = ep.stretch() if ok else float("nan")
    final = scene.positions()
    if ok:
        result["layering_final"], _ = ep.layering()
        if boundaries is not None:
            boundaries.append(("final_settle", final.astype(np.float32)))
    wall = time.perf_counter() - t0
    result["metric"] = planner.f.metric(final, ep.n_steps)
    if not ok:
        result["metric"]["success"] = False
    # layering after each fold: the state when the planner moved past the fold (its last step's settle)
    after = {}
    for name in FOLD_NAMES:
        k = planner.phase_end.get(name)
        if k is not None and k >= 1 and k <= len(states_lay) and states_lay[k - 1] is not None:
            after[name] = {"after_step": int(k), **states_lay[k - 1]}
    result["layering_after_fold"] = after
    st = ep.stats
    result.update({
        "ok": ok, "finite": st["finite"], "exploded": st["exploded"], "warnings": scene.warnings(),
        "peak_stretch": st["peak_stretch"], "max_speed_m_s": st["max_speed_m_s"], "sim_time_s": float(scene.data.time),
        "wall_s": wall, "build_s": build_s, "rtf": float(scene.data.time) / wall if wall > 0 else float("nan"),
        "physics_steps": st["physics_steps"], "solver_iter_mean": st["solver_iter_sum"] / max(st["physics_steps"], 1),
        "solver_iter_max": st["solver_iter_max"], "ncon_max": st["ncon_max"], "nefc_max": st["nefc_max"],
        "steps_taken": ep.n_steps, "done": final_action.label if final_action is not None else None,
        "planner_log": planner.log, "grasp_log": ep.grasp.log, "noise": asdict(noise),
        "build_info": {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in scene.build_info.items()},
    })
    rest = [result["rest_stretch"], *(s["rest_stretch"] for s in result["steps"] if "rest_stretch" in s),
            result["final_rest_stretch"]]
    rest = [v for v in rest if math.isfinite(v)]
    result["rest_stretch_worst"] = max(rest) if rest else float("nan")
    return result
