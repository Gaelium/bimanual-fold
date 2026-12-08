"""One episode in which the expert or a student acts on rendered observations while the expert labels every step: the
data path of behaviour cloning (the expert acts) and of DAgger (the student acts, the expert labels), spec 8.

The loop (`run_episode`), every step until the action taken is "done" or 12 steps have run:

    positions --(observe: SimCamera, the render and decision 034's pipeline)--> LoopObservation  (the policy's input)
    positions --(expert Planner.next_action, privileged)--> label                                (the training target)
    positions --(keypoints: the keypoint vertices and what the rendered camera sees of them)--> policy 1's label
    actor = expert with probability beta, else the student (drawn per step from the seed's DAgger stream)
    taken = label if the expert acts, else student.act(observation)
    env.step(taken) -> (step record, the action that ran)  (the floating or the full-arm executor)

The student sees only the observation (`policy.act(LoopObservation)`, the real loop's interface; decision 046). The
expert reads the vertex state, which spec 8 allows for labels ("Expert labels may use privileged sim state").

The expert labeller is expert v1's own `Planner`, called once per step on the state the episode visits, as in its own
episodes. It is stateful (which fold it is on, how many attempts): when the student acts, the planner's state advances
as if its own label had run. That is an approximation of "the expert's action at this state", recorded in decision 050;
an expert whose label is a function of the state alone would remove it.

Environments (`Env`): `FloatingEnv` (decision 042's floating grippers, pinch only: a student's scoop runs as a pinch and
the step record says so) and `FullArmEnv` (decision 045's full-arm executor: an infeasible step goes to the acting
policy's `step_infeasible` hook under decision 045's rule, and the policy's answer runs in its place; with no answer,
the episode stops on the report). Both give the step and episode records the expert's own runners give, so decision
043's rule (`stretch_rule.classify`) reads them unchanged. At each rest point (the start settle, each step's settle,
the final settle) the loop also records how many mesh edges are at or over 1.3x (`rest_edges_at_or_over`,
`steps[i].rest_edges_at_or_over`, `final_rest_edges_at_or_over`; decision 043 item 4's recommendation), which the rule
reads at the flagged readings.

What a sample records (`dataset.Sample`): `taken` is the action the step carried out, which `env.step` returns: the
acting policy's action, the pinch the floating executor ran for a scoop, the policy's answer to an infeasible step
(`replan_infeasible`), or the done it answered with; when nothing ran, the refused action. `outcome` says which:
"ran" (the step ran, or its done ended the episode), "refused" (the executor refused it and no answer ran) or
"step_limit" (a 13th step, never run). When the expert acts and answers its own infeasible step, its answer is its
demonstration at that state, so the label becomes the answer and the refused proposal is kept in the episode record
(`expert_answers`). When the student acts, the label stays the expert's own proposal at the state, and nothing plans it
on the arms (only the acting policy's step goes to the executor), so on the full-arm executor a student-step label
may be one the arms cannot run.

Seeds: training seeds only, outside Gate B's paired seeds (dataset.check_seed); every draw comes from the seed's own
streams (garment, start, grasp noise, material, appearance, observation randomization, the DAgger mixing stream).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from training.expert.planner import Planner, PlannerConfig
from training.expert.primitive import MAX_STEPS, MODES, Action, ArmAction
from training.seeds import training_seed
from training.student import dataset as D

DAGGER_STREAM = 50  # spawn key of the per-step mixing draws (the decision number), apart from every other stream
# The peak memory of one worker process that simulates and renders one episode (floating executor, decision 034's
# renderer and pipeline, policy 1's labels): 3170.1 MB, seed 7625 alone in a fresh process, registry line
# 20261207-173913-D-student-budget (tag run/20261207-173913-D-student-budget; the first measurement of it, 3181.6 MB
# at de580cc, raw student-smoke/20261207-161338, had no registry line of its own). A renderer's memory is not all
# returned when an episode ends (the render-only peak grew from 3.5 to 3.9 GB between two and three camera builds in
# one process), so workers run one episode each. The peak of a full-arm worker whose arms move is not measured
# (UNVERIFIED; 2.88-2.92 GB with one observation rendered; the full-arm physics alone peaked at 1.25 GB in decision
# 045's exercise).
EPISODE_PEAK_MB = 3170.1
MAX_RENDER_PROCESSES = 4  # budget.online_processes(EPISODE_PEAK_MB): 4 x 3.2 GB in the 14 GB memory plan


def mixing_rng(seed: object, round_index: int) -> np.random.Generator:
    """The DAgger round's mixing stream of a training seed (rejects every reserved-range seed)."""
    s = training_seed(seed)
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(s, spawn_key=(DAGGER_STREAM, int(round_index)))))


# ---------------------------------------------------------------------------------------------------------------------
# Environments
# ---------------------------------------------------------------------------------------------------------------------

class Env:
    """An episode's simulation: `start()` settles the start; `positions()`, `joints()`; `step(action, hook)` runs one step
    (hook: the acting policy, asked about an infeasible step); `finish(ok, final_action)` settles and returns the
    episode-level fields; `n_steps`; `edges_at_or_over()` counts the mesh edges at or over decision 043's bar in the
    current state (None: this environment cannot count them)."""

    name = "env"
    n_steps = 0

    def start(self) -> bool: ...
    def stretch(self) -> float: ...
    def positions(self) -> np.ndarray: ...
    def joints(self) -> dict: ...
    def step(self, action: Action, hook) -> tuple[dict, Action | None]: ...  # (step record, the action that ran)
    def finish(self, ok: bool) -> dict: ...

    def edges_at_or_over(self) -> int | None:
        return None


def _mesh_edges_at_or_over(ep, x: np.ndarray) -> int:
    """Decision 043 item 4's count on an executor's episode: its mesh edges and rest lengths (scripted_fold.Episode, the
    ratio `stretch()` reads) at the vertex state `x`."""
    from training.student import stretch_rule as SR

    return SR.edges_at_or_over(x, ep.edges, ep.rest_len)


def as_pinch(action: Action) -> tuple[Action, list[str]]:
    """The floating executor models the pinch only (decision 042): a scoop runs as a pinch; returns the arms changed."""
    changed = [s for s in action.acting if action.arms[s].mode != MODES[0]]
    if not changed:
        return action, []
    arms = {s: (ArmAction(True, a.pick, a.yaw, MODES[0], a.place, a.lift) if s in changed else a)
            for s, a in action.arms.items()}
    return Action(arms, label=action.label, note=action.note), changed


class FloatingEnv(Env):
    name = "floating"

    def __init__(self, mesh, cfg, script, noise, rng):
        from training.cloth.scene import build_scene
        from training.expert.episode import ExpertEpisode

        t = time.perf_counter()
        self.scene = build_scene(mesh, cfg)
        self.build_s = time.perf_counter() - t
        self.ep = ExpertEpisode(self.scene, script, noise, rng)
        self.script, self.cfg = script, cfg

    @property
    def n_steps(self) -> int:
        return self.ep.n_steps

    def start(self) -> bool:
        return self.ep.step_physics(max(1, int(round(self.script.start_settle / self.cfg.timestep))), "start_settle")

    def stretch(self) -> float:
        return self.ep.stretch()

    def positions(self) -> np.ndarray:
        return self.scene.positions()

    def edges_at_or_over(self) -> int:
        return _mesh_edges_at_or_over(self.ep, self.positions())

    def joints(self) -> dict:
        from training.student.observation import park_joints

        return park_joints()

    def step(self, action: Action, hook) -> tuple[dict, Action]:
        run, changed = as_pinch(action)
        st = self.ep.execute(run)
        if changed:
            st["scoop_run_as_pinch"] = changed
        return st, run

    def finish(self, ok: bool) -> dict:
        if ok:
            ok = self.ep._hold(self.script.final_settle, "final_settle")
        st = self.ep.stats
        return {"ok": ok, "final_rest_stretch": self.ep.stretch() if ok else float("nan"), "finite": st["finite"],
                "exploded": st["exploded"], "warnings": self.scene.warnings(), "peak_stretch": st["peak_stretch"],
                "sim_time_s": float(self.scene.data.time), "physics_steps": st["physics_steps"], "build_s": self.build_s,
                "infeasible": None}


class FullArmEnv(Env):
    name = "full_arm"

    def __init__(self, mesh, cfg, script, noise, rng, kin=None):
        from training.cloth import scripted_fold as sf
        from training.executor import motion as MO
        from training.executor.episode import FullArmEpisode
        from training.executor.scene import build_arm_scene

        t = time.perf_counter()
        self.sc = build_arm_scene(mesh, cfg)
        self.build_s = time.perf_counter() - t
        self.ep = FullArmEpisode(self.sc, script, noise, rng)
        self.ex = MO.Executor(script, self.sc.park, sf.max_carry_distance(cfg, script), kin)
        self.script = script
        self.infeasible: dict | None = None
        self.reports: list[dict] = []

    @property
    def n_steps(self) -> int:
        return self.ep.n_steps

    def start(self) -> bool:
        return self.ep.hold(self.script.start_settle, "start_settle")

    def stretch(self) -> float:
        return self.ep.stretch()

    def positions(self) -> np.ndarray:
        return self.sc.positions()

    def edges_at_or_over(self) -> int:
        return _mesh_edges_at_or_over(self.ep, self.positions())

    def joints(self) -> dict:
        return self.ep.current_q7()

    def step(self, action: Action, hook) -> tuple[dict, Action | None]:
        from training.executor.episode import plan_step, replan_infeasible

        plan = plan_step(self.ex, action, self.ep.current_q7())
        answers = 0
        if not plan.ok:
            action, plan, reports, plans = replan_infeasible(hook, self.ex, action, plan, self.ep.current_q7(),
                                                             self.ep.n_steps + 1)
            self.reports += reports
            if plan is None:  # the acting policy answered with done
                return {"ok": True, "ran": False, "done_label": action.label}, action
            if not plan.ok:
                self.infeasible = reports[-1]
                return {"ok": True, "ran": False, "infeasible": reports[-1]}, None
            answers = len(plans)  # the policy's answer runs in the refused step's place
        st = self.ep.execute(plan, action)
        st["ran"] = True
        if answers:
            st["replanned"] = answers
        return st, action

    def finish(self, ok: bool) -> dict:
        from training.executor.episode import SIDES

        if ok:
            ok = self.ep.hold(self.script.final_settle, "final_settle")
        st = self.ep.stats
        return {"ok": ok, "final_rest_stretch": self.ep.stretch() if ok else float("nan"), "finite": st["finite"],
                "exploded": st["exploded"], "warnings": self.sc.cloth.warnings(), "peak_stretch": st["peak_stretch"],
                "sim_time_s": float(self.sc.data.time), "physics_steps": st["physics_steps"], "build_s": self.build_s,
                "infeasible": self.infeasible, "infeasible_reports": self.reports,
                "servo_load": {s: self.ep.loads[s].result() for s in SIDES}, "contacts": self.ep.contacts,
                "self_contacts": self.ep.selfmon.result(), "joint_limit_hit_steps": self.ep.limit_hits,
                "pinch_rule": self.ep.pinch.result()}  # decision 048's record: S3's fingertip exception reads it


# ---------------------------------------------------------------------------------------------------------------------
# The episode loop
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class Episode:
    record: dict
    samples: list[D.Sample] = field(default_factory=list)


def run_episode(env: Env, expert: Planner, observe, student=None, beta: float = 1.0,
                mix: np.random.Generator | None = None, label_only: bool = False, keypoints=None) -> Episode:
    """The loop in the module docstring. `observe(positions, step, joints) -> LoopObservation`; `student` has `act`
    (and optionally `step_infeasible`); beta is the expert's share of the steps (1: the expert acts every step, a
    demonstration; 0: the student acts every step). `label_only` skips the expert's labels (an evaluation episode).
    `keypoints(positions) -> (xyz (10, 3), visible (10,))` labels policy 1's keypoints on the capture just observed
    (privileged: a label, never an input)."""
    if student is None and beta < 1.0:
        raise ValueError("beta < 1 needs a student")
    if not 0.0 <= beta <= 1.0:
        raise ValueError(f"beta must lie in [0, 1], got {beta}")
    if 0.0 < beta < 1.0 and mix is None:
        raise ValueError("a mixed episode needs the seed's mixing stream")
    t0 = time.perf_counter()
    rec: dict = {"env": env.name, "steps": [], "actors": [], "beta": beta}
    samples: list[D.Sample] = []
    ok = env.start()
    rec["rest_stretch"] = env.stretch() if ok else float("nan")
    if ok:
        _count_edges(env, rec, "rest_edges_at_or_over")
    final = None
    obs_s = kp_s = 0.0
    while ok:
        x = env.positions()
        t = time.perf_counter()
        obs = observe(x, env.n_steps, env.joints())
        obs_s += time.perf_counter() - t
        kp = None
        if keypoints is not None and not label_only:
            t = time.perf_counter()
            kp = keypoints(x)
            kp_s += time.perf_counter() - t
        label = None if label_only else expert.next_action(x, env.n_steps)
        by_expert = beta >= 1.0 or (beta > 0.0 and float(mix.random()) < beta)
        if by_expert and label is None:
            label = expert.next_action(x, env.n_steps)
        taken = label if by_expert else student.act(obs)
        taken.validate()
        rec["actors"].append("expert" if by_expert else "student")
        sample = None
        if label is not None:
            sample = D.Sample(obs, label, taken, "expert" if by_expert else "student",
                              keypoints=None if kp is None else kp[0], keypoints_visible=None if kp is None else kp[1])
            samples.append(sample)
        if taken.done:
            final = taken
            break
        if env.n_steps >= MAX_STEPS:  # a 13th step is never run (spec 8: the limit is 12 steps)
            rec["step_limit"] = True
            if sample is not None:
                sample.outcome = "step_limit"
            break
        k = env.n_steps
        st, executed = env.step(taken, expert if by_expert else student)
        answered = bool(st.get("replanned")) or st.get("done_label") is not None  # the policy's own answer ran
        if executed is not None:
            executed.validate()
            if by_expert and answered:
                rec.setdefault("expert_answers", []).append({"step": k, "refused": taken.label, "ran": executed.label})
        if sample is not None:
            if executed is None:
                sample.outcome = "refused"  # `taken` keeps the refused action; nothing ran
            else:
                sample.taken = executed
                if by_expert and answered:
                    sample.label = executed  # the expert's demonstration at this state is its answer that ran
        if st.get("ran", True) is False:  # nothing of it ran: not a step record (as the expert's runners keep it)
            rec.setdefault("not_run", []).append(st)
            if st.get("done_label") is not None:  # the acting policy answered an infeasible step with done
                rec["done_after_infeasible"] = st["done_label"]
            break
        if "rest_stretch" in st:  # the step's settle ran: count where its rest reading was taken
            _count_edges(env, st, "rest_edges_at_or_over")
        rec["steps"].append(st)
        if not st["ok"]:
            ok = False
    rec.update(env.finish(ok))
    if rec.get("ok") is True:
        _count_edges(env, rec, "final_rest_edges_at_or_over")
    final_x = env.positions()
    rec["metric"] = expert.f.metric(final_x, env.n_steps)  # spec 1's metric, privileged (scoring, never an input)
    if not rec["ok"] or rec.get("infeasible") is not None:
        rec["metric"]["success"] = False
    rec["steps_taken"] = env.n_steps
    rec["done"] = final.label if final is not None else rec.get("done_after_infeasible")
    rest = [rec["rest_stretch"], *(s["rest_stretch"] for s in rec["steps"] if "rest_stretch" in s),
            rec["final_rest_stretch"]]
    rest = [v for v in rest if v is not None and math.isfinite(v)]
    rec["rest_stretch_worst"] = max(rest) if rest else float("nan")
    rec["observe_s"] = obs_s
    rec["keypoint_label_s"] = kp_s
    rec["wall_s"] = time.perf_counter() - t0
    return Episode(rec, samples)


def _count_edges(env: Env, into: dict, key: str) -> None:
    """Decision 043 item 4's recommended count at a rest point (the state its rest reading was just taken in), when the
    environment can count."""
    n = env.edges_at_or_over()
    if n is not None:
        into[key] = int(n)


# ---------------------------------------------------------------------------------------------------------------------
# One seed, end to end
# ---------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class EpisodeSpec:
    seed: int
    env: str = "floating"  # floating | full_arm
    noise: str = "off"  # grasp miss/slip draws: off | on
    material: str = "nominal"  # nominal | randomized (decision 029's draw)
    beta: float = 1.0
    round_index: int = 0
    randomize_obs: bool = True


@dataclass
class Draws:
    """Everything an episode draws from its seed: the garment and start, the scene (material), the grasp-noise stream,
    the appearance and the observation randomization. `training_draws` builds them for a training seed; the evaluation
    harness (training/eval/gates/student.py) builds them for a held-out seed with its own unguarded twins."""

    seed: int
    mesh: object
    cfg: object
    script: object
    material: dict | None
    noise: object
    rng: np.random.Generator
    appearance: object
    obs_draw: object
    obs_rng: np.random.Generator


def training_draws(spec: EpisodeSpec, obs_randomization=None) -> Draws:
    """A training seed's draws (every sampler here refuses reserved seeds; Gate B's paired seeds are refused too)."""
    from real.stereo_render import appearance as ap
    from training.cloth import scripted_fold as sf
    from training.cloth import sweep
    from training.cloth.grasp import GraspNoise
    from training.expert import run as XR
    from training.student import observation as O

    seed = D.check_seed(spec.seed)
    cfg, mat = XR.episode_scene(seed, spec.material)
    _, script = sweep.candidate(XR.CLOTH)
    mesh = sf.seeded_garment(seed, mesh_config=sweep.candidate_mesh(XR.CLOTH))
    rng = sf.episode_rng(seed)
    gn = sf.sample_noise(rng, XR.MISS_RATE_RANGE, XR.SLIP_RATE_RANGE) if spec.noise == "on" else GraspNoise()
    orng = O.observation_rng(seed)
    draw = (obs_randomization or O.ObsRandomization()).draw(orng) if spec.randomize_obs else O.NOMINAL
    return Draws(seed, mesh, cfg, script, mat, gn, rng, ap.sample_appearance(seed), draw, orng)


def episode_from_draws(d: Draws, spec: EpisodeSpec, student=None, pcfg: PlannerConfig = PlannerConfig(),
                       renderer_factory=None, kin=None, label_only: bool = False, mix=None) -> Episode:
    """One episode from its draws, observed through SimCamera (the render and decision 034's pipeline)."""
    from training.student import observation as O

    env = (FloatingEnv(d.mesh, d.cfg, d.script, d.noise, d.rng) if spec.env == "floating"
           else FullArmEnv(d.mesh, d.cfg, d.script, d.noise, d.rng, kin))
    expert = Planner(d.mesh, d.cfg, pcfg)
    kp_ids = O.keypoint_vertices(d.mesh)
    with O.SimCamera(d.mesh.triangles, O.cloth_uv(d.mesh), np.asarray(d.mesh.initial), d.appearance, d.obs_draw,
                     d.obs_rng, renderer_factory) as cam:
        ep = run_episode(env, expert, lambda x, k, j: cam.observe(x, k, j), student, spec.beta, mix, label_only,
                         keypoints=lambda x: cam.keypoint_labels(kp_ids))
        ep.record["camera"] = cam.describe()
    import resource

    ep.record.update({"seed": d.seed, "spec": {**spec.__dict__}, "material": d.material, "tuck": d.mesh.meta.get("tuck"),
                      "size_scale": d.mesh.meta.get("size_scale"), "n_vertices": d.mesh.n_vertices,
                      "maxrss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20})  # the process's peak
    return ep


def seed_episode(spec: EpisodeSpec, student=None, pcfg: PlannerConfig = PlannerConfig(), renderer_factory=None,
                 kin=None) -> Episode:
    """One episode of a training seed on the training cloth (training_draws, episode_from_draws)."""
    mix = mixing_rng(spec.seed, spec.round_index) if spec.beta < 1.0 else None
    return episode_from_draws(training_draws(spec), spec, student, pcfg, renderer_factory, kin, mix=mix)
