"""Scripted three-step fold with two floating grippers, and the episode runner (decision 028).

A precursor of Phase D's expert, not the expert: it reads keypoint vertices
from the simulator (ground truth, allowed for the expert and labels, spec 3),
plans the three folds of spec 1 in the shirt's starting frame and runs them
open loop. It does not re-plan, un-tuck or retry.

The three steps (spec 1; fold geometry from decision 005's `fold_plan`):
1. **Left side fold:** the left gripper takes the left sleeve tip, the right
   gripper takes the left hem corner. Both go to their places across the
   fold line x = -W/4: the hem corner onto the centre line, the sleeve tip
   to its plain mirror image (the default, `sleeve_place="mirror"`) or,
   with `sleeve_place="in_target"`, to its mirror image folded back into
   the band (`place_in_target`).
2. **Right side fold:** the same on the right (right gripper on the sleeve
   tip, left gripper on the hem corner).
3. **Hem fold, both arms at once (decision 020's hem2):** each gripper takes
   one bottom corner of the side-folded strip, (+-W/4, -L/2) in the starting
   frame, and carries it to the collar line (+-W/4, +L/2). The pick is the
   hem vertex whose rest position is nearest that corner.

Each step, for each gripper (both move at the same time and take the same
time): teleport to `approach_height` above the pick (floating grippers need
no transit), descend at `descend_speed` until the fingertips are
`grasp_tip_height` above the table, close (attach, training/cloth/grasp.py),
carry along an arc to the place (`lift_height` peak above the straight
line, minimum-jerk timing, average speed `carry_speed` for the longer of the
two paths), stop with the fingertips `place_tip_height` above the table,
release, rise by `approach_height`, then let the cloth settle for
`settle_time`. The closing axis points from the pick toward the cloth's
centroid, so the jaw volume covers cloth rather than table.

A carry's path length is capped at the longest path between two points of
the table top (`max_carry_distance`), so a pick read from an exploded state
cannot lengthen the episode: every phase has a constant bound, and so do the
physics steps of an episode and a recorder's frame count. Picks and places on
the table never reach the cap.

Worst edge stretch at rest (Gate B: < 1.3x) is measured after the start
settle (`rest_stretch`), after each fold's settle (`steps[i].rest_stretch`)
and after the final settle (`final_rest_stretch`); `rest_stretch_worst` is
the largest of them. A step's `slipped` lists the grippers that slipped
during that step only.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field

import mujoco
import numpy as np

from training.cloth import layering
from training.cloth.grasp import AttachmentGrasp, GraspNoise, JawVolume
from training.cloth.scene import GRIPPER_CLOSED_RAD, GRIPPER_OPEN_RAD, ClothScene, SceneConfig, build_scene
from training.eval import fold_metric
from training.garment import flat_shirt as fs
from training.garment.mesh import GarmentMesh, MeshConfig, unique_edges
from training.kinematics import grasp as kgrasp


@dataclass(frozen=True)
class FoldScript:
    """Gripper path parameters (metres, seconds). Defaults are decision 028's."""

    start_settle: float = 0.5
    approach_height: float = 0.04
    descend_speed: float = 0.15
    grasp_tip_height: float = 0.0
    place_tip_height: float = 0.01
    close_time: float = 0.2
    path: str = "arc"  # "arc": half-ellipse over the pick-place midpoint; "lift": straight line plus a sine lift
    arc_height_ratio: float = 0.8  # "arc": peak height above the pick-place line / half the pick-place distance
    lift_height: float = 0.10  # "lift" only
    carry_speed: float = 0.30
    release_time: float = 0.1
    rise_time: float = 0.2
    settle_time: float = 0.5
    final_settle: float = 0.5
    sleeve_place: str = "mirror"  # "mirror" | "in_target"
    gather: bool = True  # closing jaws sweep the caught cloth into the gap (training/cloth/grasp.py)
    independent: bool = True  # when gathering, hold an independent set of the caught vertices (no shared edge)
    # the hem fold's own carry (decision 028 addendum); None: the values above. Additive: left out of to_dict() at None
    hem_carry_speed: float | None = None
    hem_arc_height_ratio: float | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in SCRIPT_ADDITIVE:  # later fields appear only when set, so earlier candidates' records still match
            if d[k] is None:
                del d[k]
        return d

    def carry(self, step: str) -> tuple[float, float]:
        """(average carry speed, arc height ratio) of a fold step: the hem fold's own when set."""
        if step == HEM_STEP:
            return (self.hem_carry_speed if self.hem_carry_speed is not None else self.carry_speed,
                    self.hem_arc_height_ratio if self.hem_arc_height_ratio is not None else self.arc_height_ratio)
        return self.carry_speed, self.arc_height_ratio


SCRIPT_ADDITIVE = ("hem_carry_speed", "hem_arc_height_ratio")
MAX_CONTACTS_PER_PAIR = 50  # mjMAXCONPAIR, MuJoCo 3.7.0 (include/mujoco/mjmodel.h; engine_collision_driver.c)
HEM_STEP = "hem_up"  # flat_shirt.fold_plan's third step
# The episode's explosion test (decision 028; Gate B's stability, decision 029): every STRETCH_EVERY physics steps, any
# cloth vertex velocity component above EXPLOSION_SPEED_M_S or position coordinate beyond +-EXPLOSION_BOUND_M stops it
EXPLOSION_SPEED_M_S = 20.0
EXPLOSION_BOUND_M = 3.0
STRETCH_EVERY = 4


@dataclass
class StepPlan:
    name: str
    picks: dict[str, np.ndarray]  # gripper -> world xy
    places: dict[str, np.ndarray]  # gripper -> world xy
    labels: dict[str, str]


def start_pose(mesh: GarmentMesh) -> fold_metric.Pose2D:
    p = mesh.meta.get("placement") or {"x": 0.0, "y": 0.0, "yaw": 0.0}
    return fold_metric.Pose2D(float(p["x"]), float(p["y"]), float(p["yaw"]))


def _to_world(pose: fold_metric.Pose2D, xy: np.ndarray) -> np.ndarray:
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    v = np.asarray(xy, dtype=float)
    return np.array([pose.x + c * v[0] - s * v[1], pose.y + s * v[0] + c * v[1]])


def hem_corner_vertex(mesh: GarmentMesh, xy_shirt: np.ndarray, rest_shirt: np.ndarray) -> int:
    """The hem-opening vertex whose rest (shirt-frame) position is nearest xy_shirt."""
    hem = np.asarray(mesh.openings["hem"])
    d = np.linalg.norm(rest_shirt[hem, :2] - np.asarray(xy_shirt)[None], axis=1)
    return int(hem[int(np.argmin(d))])


def plan_steps(mesh: GarmentMesh, rest_shirt: np.ndarray, script: FoldScript) -> list[tuple[str, dict[str, int], dict[str, np.ndarray]]]:
    """[(step name, {gripper: vertex id to pick}, {gripper: place xy in the shirt frame})] for the three folds."""
    p = mesh.params
    steps = fs.fold_plan(p)
    kp = mesh.keypoints
    out = []
    for step, side in zip(steps[:2], ("left", "right")):
        other = "right" if side == "left" else "left"
        sleeve = f"sleeve_tip_{side}"
        hem = f"hem_{side}"
        place_sleeve = step.place_in_target[sleeve] if script.sleeve_place == "in_target" else step.places[sleeve]
        out.append((step.name, {side: int(kp[sleeve]["front"]), other: int(kp[hem]["front"])},
                    {side: np.asarray(place_sleeve), other: np.asarray(step.place_in_target[hem])}))
    hem_step = steps[2]
    vl = hem_corner_vertex(mesh, hem_step.picks["bottom_left_corner"], rest_shirt)
    vr = hem_corner_vertex(mesh, hem_step.picks["bottom_right_corner"], rest_shirt)
    out.append((hem_step.name, {"left": vl, "right": vr},
                {"left": np.asarray(hem_step.places["bottom_left_corner"]), "right": np.asarray(hem_step.places["bottom_right_corner"])}))
    return out


def max_carry_distance(cfg: SceneConfig, script: FoldScript) -> float:
    """The longest carry path between two points of the table top: the table's diagonal, along the script's path."""
    return max_carry_distance_for(cfg.table_half, script)


def _min_jerk(t: np.ndarray | float) -> np.ndarray | float:
    t = np.clip(t, 0.0, 1.0)
    return 10 * t**3 - 15 * t**4 + 6 * t**5


# ---------------------------------------------------------------------------
# One fold step's gripper motion, shared by every cloth backend (decision 030)
# ---------------------------------------------------------------------------


@dataclass
class FoldMotion:
    """One fold step's gripper motion in the world frame: what both backends run (flex here, XPBD in xpbd_episode).

    Per gripper: the TCP rotation (top-down, closing axis toward the cloth's centroid), the approach point above the
    pick, the pick (fingertips `grasp_tip_height` above the table), the place (fingertips `place_tip_height` up) and
    the point `approach_height` above it. Phases, in order: descend (approach -> pick), close, carry (pick -> place,
    `arc` or a straight line with `lift`), release, rise (place -> up), settle. `carry_s` is bounded by the table.
    """

    name: str
    rot: dict[str, np.ndarray]
    yaw: dict[str, float]
    approach: dict[str, np.ndarray]
    pick: dict[str, np.ndarray]
    place: dict[str, np.ndarray]
    up: dict[str, np.ndarray]
    descend_s: float
    close_s: float
    carry_s: float
    release_s: float
    rise_s: float
    settle_s: float
    arc: float | None  # half-ellipse peak ratio ("arc" path), or None: a straight line plus `lift` sin(pi s)
    lift: float


def plan_fold_motion(name: str, x: np.ndarray, pick_vertex: dict[str, int], place_world: dict[str, np.ndarray],
                     script: FoldScript, table_half: tuple[float, float]) -> FoldMotion:
    """The gripper motion of fold step `name` from the cloth's current positions x (picks read from x)."""
    sp = script
    tip = JawVolume().tip_below_tcp
    centroid = x[:, :2].mean(axis=0)
    grasp_z = sp.grasp_tip_height + tip
    place_z = sp.place_tip_height + tip
    rot, yaws, picks, approach, places = {}, {}, {}, {}, {}
    for g, v in pick_vertex.items():
        pxy = x[v, :2]
        inward = centroid - pxy
        yaw = math.atan2(inward[1], inward[0]) if np.linalg.norm(inward) > 1e-6 else 0.0
        yaws[g] = yaw
        rot[g] = kgrasp.top_down(yaw)
        picks[g] = np.array([pxy[0], pxy[1], grasp_z])
        approach[g] = picks[g] + np.array([0.0, 0.0, sp.approach_height])
        places[g] = np.array([place_world[g][0], place_world[g][1], place_z])
    speed, arc = sp.carry(name)
    if sp.path == "arc":
        dist = max(0.5 * math.pi * float(np.linalg.norm(places[g][:2] - picks[g][:2])) * max(1.0, arc) for g in picks)
    else:
        dist = max(float(np.linalg.norm(places[g][:2] - picks[g][:2])) for g in picks)
    dist = min(dist, max_carry_distance_for(table_half, sp))  # a pick off the table cannot lengthen the episode
    carry_t = max(dist / speed, 0.2)
    up = {g: places[g] + np.array([0.0, 0.0, sp.approach_height]) for g in places}
    return FoldMotion(name=name, rot=rot, yaw=yaws, approach=approach, pick=picks, place=places, up=up,
                      descend_s=sp.approach_height / sp.descend_speed, close_s=sp.close_time, carry_s=carry_t,
                      release_s=sp.release_time, rise_s=sp.rise_time, settle_s=sp.settle_time,
                      arc=arc if sp.path == "arc" else None, lift=sp.lift_height)


def path_point(start: np.ndarray, end: np.ndarray, s: float, lift: float = 0.0, arc_ratio: float | None = None) -> np.ndarray:
    """A gripper's position a (minimum-jerk) fraction s of the way from start to end.

    arc_ratio: a half-ellipse about the horizontal axis through the midpoint, perpendicular to the move (the grasped
    point turns over the fold line as a rigid flap would; 1 = a semicircle); None: a straight line plus lift sin(pi s).
    """
    if arc_ratio is None:
        p = start + (end - start) * s
        p = p.copy()
        p[2] += lift * math.sin(math.pi * s)
    else:
        th = math.pi * s
        mid = 0.5 * (start + end)
        half = 0.5 * (start - end)
        p = mid + half * math.cos(th)
        p = p.copy()
        p[2] += arc_ratio * float(np.linalg.norm(half[:2])) * math.sin(th)
    return p


def max_carry_distance_for(table_half: tuple[float, float], script: FoldScript) -> float:
    """The longest carry path between two points of a table top of half-extents table_half, along the script's path."""
    diag = 2.0 * math.hypot(*table_half)
    ratio = max(script.carry(HEM_STEP)[1], script.arc_height_ratio)
    return diag * (0.5 * math.pi * max(1.0, ratio) if script.path == "arc" else 1.0)


@dataclass
class EpisodeRecorder:
    """Optional per-frame capture for rendering: positions and gripper poses every `every` steps."""

    every: int = 4
    frames: list[dict] = field(default_factory=list)

    def capture(self, scene: ClothScene, phase: str) -> None:
        d = scene.data
        self.frames.append({"time": float(d.time), "phase": phase, "qpos": d.qpos.copy(), "mocap_pos": d.mocap_pos.copy(),
                            "mocap_quat": d.mocap_quat.copy()})


class Episode:
    """One scripted fold episode in one scene."""

    def __init__(self, scene: ClothScene, script: FoldScript = FoldScript(), noise: GraspNoise = GraspNoise(),
                 rng: np.random.Generator | None = None, recorder: EpisodeRecorder | None = None,
                 stretch_every: int = STRETCH_EVERY, layering_also_tau: tuple[float, ...] = ()):
        self.scene = scene
        self.layering_also_tau = tuple(float(t) for t in layering_also_tau)
        self.script = script
        self.grasp = AttachmentGrasp(scene, noise, rng, independent=script.gather and script.independent)
        self.recorder = recorder
        self.stretch_every = stretch_every
        self.edges = unique_edges(scene.mesh.triangles)
        self.rest_len = np.linalg.norm(scene.mesh.rest[self.edges[:, 0]] - scene.mesh.rest[self.edges[:, 1]], axis=1)
        self.n_steps = 0
        self.stats = {"finite": True, "exploded": False, "max_speed_m_s": 0.0, "peak_stretch": 0.0, "solver_iter_max": 0,
                      "solver_iter_sum": 0, "ncon_max": 0, "nefc_max": 0, "steps_taken": 0, "physics_steps": 0}
        # MuJoCo keeps at most MAX_CONTACTS_PER_PAIR element-element contacts per flex pair (flex self-collision or
        # collision patches): count the steps at which some pair reached it, where there is such a pair
        m = scene.model
        self.track_cap = bool(m.nflex > 1 or (m.flex_selfcollide[0] and m.flex_contype[0] & m.flex_conaffinity[0]))
        if self.track_cap:
            self.stats.update({"cap_steps": 0, "ee_contacts_max": 0})
        self._prev_pose: dict | None = None
        self.angle = {n: GRIPPER_OPEN_RAD for n in scene.gripper_mocap}
        self.rot = {n: kgrasp.top_down(0.0) for n in scene.gripper_mocap}

    # -- low level ---------------------------------------------------------------------------------
    def layering(self) -> tuple[dict, list[dict]]:
        """Layering of the current state at the default threshold, and at each extra threshold (same state)."""
        x, tri = self.scene.positions(), self.scene.mesh.triangles
        lay = _layering_record(layering.inside_other_layer(x, tri))
        return lay, [_layering_record(layering.inside_other_layer(x, tri, tau=t)) for t in self.layering_also_tau]

    def stretch(self) -> float:
        x = self.scene.positions()
        return float((np.linalg.norm(x[self.edges[:, 0]] - x[self.edges[:, 1]], axis=1) / self.rest_len).max())

    def step_physics(self, n: int, phase: str) -> bool:
        """Advance n physics steps; returns False (and stops) on a non-finite state or an explosion."""
        sc, d, m = self.scene, self.scene.data, self.scene.model
        for _ in range(n):
            if self.grasp.mode == "kinematic":
                self.grasp.before_step(self._prev_pose)
            mujoco.mj_step(m, d)
            st = self.stats
            st["physics_steps"] += 1
            st["solver_iter_max"] = max(st["solver_iter_max"], int(d.solver_niter[0]))
            st["solver_iter_sum"] += int(d.solver_niter[0])
            st["ncon_max"] = max(st["ncon_max"], int(d.ncon))
            if self.track_cap and d.ncon:
                self._count_cap()
            st["nefc_max"] = max(st["nefc_max"], int(d.nefc))
            if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
                st["finite"] = False
                return False
            if st["physics_steps"] % self.stretch_every == 0:
                v = float(np.abs(d.qvel[sc.vert_dofadr]).max())
                st["max_speed_m_s"] = max(st["max_speed_m_s"], v)
                x = sc.positions()
                if v > EXPLOSION_SPEED_M_S or np.abs(x).max() > EXPLOSION_BOUND_M:
                    st["exploded"] = True
                    return False
                st["peak_stretch"] = max(st["peak_stretch"], self.stretch())
            if self.recorder is not None and st["physics_steps"] % self.recorder.every == 0:
                self.recorder.capture(sc, phase)
        return True

    def _count_cap(self) -> None:
        """Element-element contacts this step: their number, and whether some flex pair is at MuJoCo's cap."""
        d, nf = self.scene.data, int(self.scene.model.nflex)
        n = int(d.ncon)
        el = d.contact.elem[:n]
        ee = (el[:, 0] >= 0) & (el[:, 1] >= 0)
        k = int(ee.sum())
        if not k:
            return
        fl = d.contact.flex[:n][ee]
        per_pair = np.bincount(fl[:, 0] * nf + fl[:, 1], minlength=nf * nf)  # sized by the model, never by the state
        st = self.stats
        st["ee_contacts_max"] = max(st["ee_contacts_max"], k)
        if int(per_pair.max()) >= MAX_CONTACTS_PER_PAIR:
            st["cap_steps"] += 1

    def _set_all(self, pos: dict[str, np.ndarray]) -> None:
        self._prev_pose = {n: (self.scene.data.mocap_pos[self.scene.gripper_mocap[n]].copy(), self.rot[n]) for n in pos}
        for n, p in pos.items():
            self.scene.set_gripper(n, p, self.rot[n], self.angle[n])

    def _move(self, start: dict[str, np.ndarray], end: dict[str, np.ndarray], duration: float, phase: str,
              lift: float = 0.0, slip: bool = False, arc_ratio: float | None = None) -> bool:
        """Move grippers from start to end. arc_ratio: half-ellipse (fold arc); else a straight line plus lift*sin."""
        dt = self.scene.model.opt.timestep
        n = max(1, int(round(duration / dt)))
        for k in range(1, n + 1):
            s = float(_min_jerk(k / n))
            pos = {g: path_point(start[g], end[g], s, lift, arc_ratio) for g in start}
            self._set_all(pos)
            if slip:
                for g in start:
                    self.grasp.maybe_slip(g, k / n)
            if not self.step_physics(1, phase):
                return False
        return True

    def _hold(self, duration: float, phase: str) -> bool:
        n = max(1, int(round(duration / self.scene.model.opt.timestep)))
        self._prev_pose = {g: (self.scene.data.mocap_pos[self.scene.gripper_mocap[g]].copy(), self.rot[g]) for g in self.rot}
        return self.step_physics(n, phase)

    def _jaws(self, target: float, duration: float, phase: str, gather: bool = False) -> bool:
        n = max(1, int(round(duration / self.scene.model.opt.timestep)))
        a0 = dict(self.angle)
        pos = {g: self.scene.data.mocap_pos[self.scene.gripper_mocap[g]].copy() for g in self.angle}
        for k in range(1, n + 1):
            for g in self.angle:
                self.angle[g] = a0[g] + (target - a0[g]) * k / n
                if gather:
                    self.grasp.set_closure(g, k / n)
            self._set_all(pos)
            if not self.step_physics(1, phase):
                return False
        return True

    # -- one fold step -----------------------------------------------------------------------------
    def fold_step(self, name: str, pick_vertex: dict[str, int], place_world: dict[str, np.ndarray]) -> dict:
        sc, sp = self.scene, self.script
        cap0, phys0 = self.stats.get("cap_steps"), self.stats["physics_steps"]
        log_start = len(self.grasp.log)  # this step's grasp events are the ones appended from here on
        mo = plan_fold_motion(name, sc.positions(), pick_vertex, place_world, sp, sc.config.table_half)
        self.rot.update(mo.rot)
        picks, places, carry_t = mo.pick, mo.place, mo.carry_s
        for g in self.angle:
            self.angle[g] = GRIPPER_OPEN_RAD
        self._set_all(mo.approach)
        ok = self._move(mo.approach, picks, mo.descend_s, f"{name}:descend")
        held = {}
        if ok:
            for g in picks:
                att = self.grasp.close(g)
                held[g] = int(len(att.vertices))
            ok = self._jaws(GRIPPER_CLOSED_RAD, mo.close_s, f"{name}:close", gather=sp.gather)
        if ok:
            ok = self._move(picks, places, carry_t, f"{name}:carry", lift=mo.lift, slip=True, arc_ratio=mo.arc)
        slipped = [g for g in picks if any(e["event"] == "slip" and e["gripper"] == g for e in self.grasp.log[log_start:])]
        for g in picks:
            self.grasp.release(g)
        if ok:
            ok = self._jaws(GRIPPER_OPEN_RAD, mo.release_s, f"{name}:release")
        if ok:
            ok = self._move(places, mo.up, mo.rise_s, f"{name}:rise")
        if ok:
            ok = self._hold(mo.settle_s, f"{name}:settle")
        self.n_steps += 1
        self.stats["steps_taken"] = self.n_steps
        out = {"step": name, "ok": ok, "held": held, "carry_s": carry_t, "slipped": slipped}
        if cap0 is not None:
            out["cap_steps"] = self.stats["cap_steps"] - cap0
            out["physics_steps"] = self.stats["physics_steps"] - phys0
        if ok:
            out["rest_stretch"] = self.stretch()
            out["layering"], also = self.layering()
            if self.layering_also_tau:
                out["layering_also"] = also
        return out


def _layering_record(lay: dict) -> dict:
    return {k: v for k, v in lay.items() if k != "flags"}


def run_episode(mesh: GarmentMesh, cfg: SceneConfig = SceneConfig(), script: FoldScript = FoldScript(),
                noise: GraspNoise = GraspNoise(), rng: np.random.Generator | None = None,
                recorder: EpisodeRecorder | None = None, rest_shirt: np.ndarray | None = None,
                metric: fold_metric.MetricParams = fold_metric.MetricParams(),
                layering_also_tau: tuple[float, ...] = (), boundaries: list | None = None) -> dict:
    """Build the scene for a placed garment, settle, fold three times, settle, score. Returns metrics.

    layering_also_tau: extra layering thresholds (m), each reported next to the default one on the same states
    (`layering_start_also`, `steps[].layering_also`); none by default.
    boundaries: if a list, (phase, vertex positions as float32) is appended at every step boundary (after the start
    settle, after each fold step that ran to its end, after the final settle): spec 10's trajectory log. Off by
    default; it reads the state and changes nothing.
    """
    t_build = time.perf_counter()
    scene = build_scene(mesh, cfg)
    build_s = time.perf_counter() - t_build
    pose = start_pose(mesh)
    if rest_shirt is None:
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        d = mesh.rest[:, :2] - np.array([pose.x, pose.y])
        rest_shirt = np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], mesh.rest[:, 2]])
    ep = Episode(scene, script, noise, rng, recorder, layering_also_tau=layering_also_tau)
    t0 = time.perf_counter()
    result: dict = {"steps": []}
    ok = ep.step_physics(max(1, int(round(script.start_settle / cfg.timestep))), "start_settle")
    result["rest_stretch"] = ep.stretch() if ok else float("nan")
    if ok and boundaries is not None:
        boundaries.append(("start_settle", scene.positions().astype(np.float32)))
    if ok:
        result["layering_start"], also0 = ep.layering()
        if layering_also_tau:
            result["layering_start_also"] = also0
    plan = plan_steps(mesh, rest_shirt, script) if ok else []
    for name, picks, places_shirt in plan:
        places = {g: _to_world(pose, xy) for g, xy in places_shirt.items()}
        st = ep.fold_step(name, picks, places)
        result["steps"].append(st)
        if not st["ok"]:
            ok = False
            break
        if boundaries is not None:
            boundaries.append((name, scene.positions().astype(np.float32)))
    if ok:
        ok = ep._hold(script.final_settle, "final_settle")
    result["final_rest_stretch"] = ep.stretch() if ok else float("nan")
    if ok and boundaries is not None:
        boundaries.append(("final_settle", scene.positions().astype(np.float32)))
    wall = time.perf_counter() - t0
    hx, hy = cfg.table_half
    cx, cy = cfg.table_center
    final = scene.positions()
    result["metric"] = fold_metric.evaluate(final, mesh.triangles, rest_shirt, mesh.params, pose,
                                            (cx - hx, cx + hx, cy - hy, cy + hy), ep.n_steps, params=metric)
    if not ok:
        result["metric"]["success"] = False
    st = ep.stats
    result.update({
        "ok": ok,
        "finite": st["finite"],
        "exploded": st["exploded"],
        "warnings": scene.warnings(),
        "peak_stretch": st["peak_stretch"],
        "max_speed_m_s": st["max_speed_m_s"],
        "sim_time_s": float(scene.data.time),
        "wall_s": wall,
        "build_s": build_s,
        "rtf": float(scene.data.time) / wall if wall > 0 else float("nan"),
        "physics_steps": st["physics_steps"],
        "solver_iter_mean": st["solver_iter_sum"] / max(st["physics_steps"], 1),
        "solver_iter_max": st["solver_iter_max"],
        "ncon_max": st["ncon_max"],
        **({"cap_steps": st["cap_steps"], "ee_contacts_max": st["ee_contacts_max"]} if "cap_steps" in st else {}),
        "nefc_max": st["nefc_max"],
        "grasp_log": ep.grasp.log,
        "build_info": {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in scene.build_info.items()},
    })
    result["layering_max"] = max([s.get("layering", {}).get("fraction", 0.0) for s in result["steps"]] or [float("nan")])
    rest = [result["rest_stretch"], *(s["rest_stretch"] for s in result["steps"] if "rest_stretch" in s), result["final_rest_stretch"]]
    rest = [v for v in rest if math.isfinite(v)]
    result["rest_stretch_worst"] = max(rest) if rest else float("nan")
    return result


# ---------------------------------------------------------------------------
# Seeded Tier-1 episodes
# ---------------------------------------------------------------------------

# Decision 020 (Connor, 2 Dec 2026): Tier-1 position +-2 cm, yaw +-7.5 deg about decision 005's nominal pose.
TIER1_POS_RANGE_M = 0.02
TIER1_YAW_RANGE_RAD = math.radians(7.5)
EPISODE_STREAM_KEY = 28  # SeedSequence spawn key of the episode's grasp-noise stream (the decision number)


def tier1_config():
    from training.garment import tier1

    return tier1.Tier1Config(pos_range=TIER1_POS_RANGE_M, yaw_range=TIER1_YAW_RANGE_RAD)


def seeded_garment(seed: int, perturbation: bool = True, tuck: bool = True, mesh_config: MeshConfig | None = None) -> GarmentMesh:
    """Decision 027's randomized garment for a training seed, placed at the seed's Tier-1 start (decision 020 zone).

    tuck=False keeps the wrinkles but drops a tucked sleeve or corner (decision 027 section 6: tucked starts
    are not contact-free). mesh_config sets the mesh resolution (default: decision 027's MeshConfig); the shirt's
    size, proportions, Tier-1 pose, tuck and wrinkle draws come from the seed whatever the resolution.
    """
    from training.garment import randomize as rz
    from training.garment import tier1

    rnd = rz.load_randomization()
    if not tuck:
        rnd = {**rnd, "tuck": {**rnd["tuck"], "probability": 0.0}}
    mesh = rz.sample_garment(seed, perturbation=perturbation, rnd=rnd, **({"config": mesh_config} if mesh_config else {}))
    start = tier1.sample_tier1_start(seed, rz.target_params(rnd=rnd), tier1_config())
    placed = mesh.placed(start.x, start.y, start.yaw)
    placed.meta["tier1"] = {"x": start.x, "y": start.y, "yaw": start.yaw, "size_scale": start.size_scale,
                            "pos_range_m": TIER1_POS_RANGE_M, "yaw_range_rad": TIER1_YAW_RANGE_RAD}
    return placed


def episode_rng(seed: int) -> np.random.Generator:
    from training.seeds import training_seed

    s = training_seed(seed)
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(s, spawn_key=(EPISODE_STREAM_KEY,))))


def sample_noise(rng: np.random.Generator, miss_range: tuple[float, float], slip_range: tuple[float, float]) -> GraspNoise:
    return GraspNoise(float(rng.uniform(*miss_range)), float(rng.uniform(*slip_range)))


def seeded_episode(seed: int, cfg: SceneConfig = SceneConfig(), script: FoldScript = FoldScript(),
                   noise: GraspNoise | tuple[tuple[float, float], tuple[float, float]] = GraspNoise(),
                   perturbation: bool = True, tuck: bool = True, recorder: EpisodeRecorder | None = None,
                   layering_also_tau: tuple[float, ...] = (), mesh_config: MeshConfig | None = None,
                   boundaries: list | None = None) -> dict:
    """One Tier-1 episode for a training seed: garment, start pose, grasp noise all from the seed."""
    mesh = seeded_garment(seed, perturbation=perturbation, tuck=tuck, mesh_config=mesh_config)
    rng = episode_rng(seed)
    if not isinstance(noise, GraspNoise):
        noise = sample_noise(rng, noise[0], noise[1])
    out = run_episode(mesh, cfg, script, noise, rng, recorder, layering_also_tau=layering_also_tau, boundaries=boundaries)
    out.update({"seed": int(seed), "noise": asdict(noise), "tuck": mesh.meta.get("tuck"), "tier1": mesh.meta["tier1"],
                "size_scale": mesh.meta.get("size_scale"), "n_vertices": mesh.n_vertices})
    return out
