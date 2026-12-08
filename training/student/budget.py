"""Phase D's data budget (decision 036, amendment 1: "Phase D's planned episodes must fit in 48 hours of Mac compute,
measured"): the per-unit costs this item measures, and the plan laid out from them and from the registry's episode
costs.

`measure` times the student's observation path on logged cloth states: building an episode's camera (the renderer and
the pipeline's processor), then per observation the render (RigStereoRenderer.set_cloth and render) and the pipeline
(`observation.policy_input`: rectify, SGBM, grid), at 1 process and at N processes at once (each process its own
renderer, as collection runs them; at most `rollout.MAX_RENDER_PROCESSES`, the memory plan's cap). It also times a
training step of each network on MPS and one ONNX inference on CPU. States come from a logged expert run's trajectories
(`runs/<run>/traj/<seed>.npz`, the start, every step and the final state), so the render sees the cloth shapes an expert
episode passes through; nothing is simulated in that part. Then one whole episode alone (`--episode-seed`): expert v1
on the floating executor, simulated, rendered and labelled in a fresh process, as a collection worker runs it, for the
peak memory of one simulating and rendering process (which sizes the collection pool) and its wall time alone on the
machine. The run checks `pmset -g log` for a system sleep inside its window (a timed run that spans one is invalid).

`plan` lays the episodes out (`PLANS`: Gate D's S1, S2 and T2 lines included, S1 and T2 at a stand-in cost for Simulo's
worker) and projects their compute from these measurements and the registry's rates. It is a PROJECTION: by decision 036's "Not settled by his words", the item that measures the budget cannot choose the
looser reading (a measured rate times the planned episodes) on its own; the budget is measured when the plan runs,
by its own compute time, unless Connor accepts the projection.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
MEMORY_PLAN_MB = 14000  # all render processes together stay under this (memguard kills at 20 GB in total)
MAX_PROCESSES = 10  # the machine's rule: never more than 10 processes at once, physics and rendering together


def raw_root() -> Path:
    """../bimanual-fold-raw beside the main checkout (fold_rate's rule, so a worktree finds it too)."""
    from training.cloth import fold_rate as fr

    r = fr._raw_root()
    if r is None:
        raise FileNotFoundError("../bimanual-fold-raw (beside the main checkout) does not exist")
    return r


def _states(run_id: str, seeds: list[int]) -> dict[int, np.ndarray]:
    d = raw_root() / "runs" / run_id / "traj"
    out = {}
    for s in seeds:
        with np.load(d / f"{s}.npz") as z:
            out[s] = z["positions"].astype(np.float64)
    return out


def _obs_worker(args) -> dict:
    """One process: for each seed, build its camera, then render and run the pipeline on each logged state."""
    run_id, seeds, reps = args
    os.environ.setdefault("MUJOCO_GL", "cgl")
    from real.stereo_render import appearance as ap
    from training.cloth import scripted_fold as sf
    from training.cloth import sweep
    from training.expert import run as XR
    from training.student import observation as O

    states = _states(run_id, seeds)
    build, render, pipe = [], [], []
    t_all = time.perf_counter()
    for s in seeds:
        mesh = sf.seeded_garment(s, mesh_config=sweep.candidate_mesh(XR.CLOTH))
        orng = O.observation_rng(s)
        draw = O.ObsRandomization().draw(orng)
        t = time.perf_counter()
        cam = O.SimCamera(mesh.triangles, O.cloth_uv(mesh), np.asarray(mesh.initial), ap.sample_appearance(s), draw, orng)
        build.append(time.perf_counter() - t)
        joints = O.park_joints()
        for _ in range(reps):
            for k, x in enumerate(states[s]):
                t = time.perf_counter()
                cap = cam.capture(x)
                t1 = time.perf_counter()
                ob = O.policy_input(cap, cam.processor, cam.draw, cam.rng, k, joints, {})
                t2 = time.perf_counter()
                assert ob.grid.shape == (2, 136, 168)
                render.append(t1 - t)
                pipe.append(t2 - t1)
        cam.close()
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # bytes on macOS -> MB
    return {"build_s": build, "render_s": render, "pipeline_s": pipe, "wall_s": time.perf_counter() - t_all,
            "maxrss_mb": rss}


def measure_observations(run_id: str, seeds: list[int], processes: int, reps: int = 1) -> dict:
    """Observation cost at `processes` processes at once (each gets its own seeds' states)."""
    import multiprocessing as mp

    from training.student.rollout import MAX_RENDER_PROCESSES

    if not 1 <= processes <= MAX_RENDER_PROCESSES:  # each renderer holds about 4 GB (the 7 Dec measurements)
        raise ValueError(f"1 to {MAX_RENDER_PROCESSES} render processes (rollout.MAX_RENDER_PROCESSES)")
    chunks = [seeds[i::processes] for i in range(processes)]
    t0 = time.perf_counter()
    if processes == 1:
        res = [_obs_worker((run_id, chunks[0], reps))]
    else:
        with mp.get_context("spawn").Pool(processes, maxtasksperchild=1) as pool:
            res = pool.map(_obs_worker, [(run_id, c, reps) for c in chunks], chunksize=1)
    wall = time.perf_counter() - t0
    b = np.concatenate([r["build_s"] for r in res])
    r_ = np.concatenate([r["render_s"] for r in res])
    p = np.concatenate([r["pipeline_s"] for r in res])
    n = len(r_)
    return {"processes": processes, "seeds": seeds, "observations": int(n), "wall_s": wall,
            "observations_per_hour": n / wall * 3600.0,
            "render_s": {"mean": float(r_.mean()), "median": float(np.median(r_)), "max": float(r_.max())},
            "pipeline_s": {"mean": float(p.mean()), "median": float(np.median(p)), "max": float(p.max())},
            "observation_s_mean": float((r_ + p).mean()),
            "camera_build_s": {"mean": float(b.mean()), "max": float(b.max()), "n": int(len(b))},
            "process_wall_s": [r["wall_s"] for r in res], "maxrss_mb": max(r["maxrss_mb"] for r in res)}


def measure_training(batch_size: int = 32, width: int = 32) -> dict:
    import torch

    from training.student import nets as N
    from training.student import train as T

    out = {}
    for name, cls in (("policy2", N.PickPlaceNet), ("policy1", N.KeypointNet)):
        torch.manual_seed(0)
        m = cls(width)
        out[name] = T.step_time(m, batch_size, steps=30)
        data = N.export_onnx(m)
        sess = N.onnx_session(data)
        g, a = N.example_inputs(1)
        feed = {"grid": g.numpy(), "aux": a.numpy()}
        sess.run(None, feed)
        ts = []
        for _ in range(20):
            t = time.perf_counter()
            sess.run(None, feed)
            ts.append(time.perf_counter() - t)
        out[name]["onnx_cpu_inference_s_median"] = float(np.median(ts))
        out[name]["onnx_bytes"] = len(data)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# The plan
# ---------------------------------------------------------------------------------------------------------------------

# Episode costs from the registry: seconds of ONE process per episode while 10 run at once (no rendering), on the
# training cloth emp256_m0.5_2k_mu_mem256.
COSTS = {
    # floating grippers, expert v1: a line through its two confirmation runs at 10 processes,
    # (A) 170.39 s at 3.205 steps (20261206-085810-D-expert-confirm, noise off) and (B) 232.85 s at 5.28 steps
    # (20261206-095549-D-expert-confirm, noise on): 30.10 s per step and 73.92 s per episode besides its steps
    # (build, start and final settle). It predicts (C) 231.8 s at 5.245 steps against 237.77 s measured
    # (20261206-111501-D-expert-confirm, randomized material): 2.5% low.
    "floating_step_s": (232.847 - 170.390) / (5.28 - 3.205),
    "floating_episode_s": 170.390 - 3.205 * (232.847 - 170.390) / (5.28 - 3.205),
    # full arms: decision 045's executor exercise, 228 s of wall per step (14.2 s simulated) on 10 processes
    # (20261207-031634-D-executor-exercise, docs/studies/executor-full-arm.md); multi-step full-arm episodes have not
    # been run, so the per-episode part is ASSUMED equal to the floating one (UNVERIFIED). It gives 293 s for the
    # exercise's 0.96 steps against 255 s and 290 s measured (031634, 073654).
    "full_arm_step_s": 228.0,
    "full_arm_episode_s": None,  # = floating_episode_s (assumption above)
    "expert_steps": 5.245,  # expert v1, noise on, randomized material (C)
    "student_steps": 12.0,  # a student that never says done: the upper bound
    # Simulo's worker (S1 and T2; decision 036: "S1 runs there headless in parallel", compute on this Mac all the
    # same): an episode there costs the native episode times this factor. The only measurement of Simulo against
    # native on the training cloth is Gate B's parity: an S1-sized batch, 50 episodes on 10 processes, 1,172.1 s in
    # flex-run against 908.0 s natively on the gateB_parity set (20261206-205100-B-gate-parity-friction; 1,120.5 s
    # against 882.1 s on training seeds 1000-1049, 20261206-194202-B-flex-parity-friction): the larger ratio is taken.
    # Those were floating-gripper, open-loop scripted folds; a full-arm episode with the student's observation
    # rendered and run through the pipeline in the worker has not run in Simulo (robot-sim's step-level PolicyRunner
    # does not exist), so this factor is a stand-in, UNVERIFIED for these episodes.
    "simulo_over_native": 1172.1 / 908.0,
    # T2 (crumpled start): spec 1 lets the policy flatten before folding, and neither a crumpled-start generator nor a
    # Tier-2 expert exists, so its steps are unknown; the 12-step limit bounds them (UNVERIFIED), as for a student
    # episode above
    "t2_steps": 12.0,
}

# Phase D's episodes, as this item lays them out: choices, not cited; the data-generation item fixes them in its own
# decision. Which episodes the 48 h covers is not settled (decision 036, amendment 1), so one plan per reading:
# - "strict": every planned episode counts (the reading that loosens nothing, the one this item may take, decision 029's
#   rule), Gate D's evaluations included. Spec 8: "Gate D: S1, S2 and S3 from section 1, with T2 reported" and "Ship
#   whichever scores higher on S2 and report both". So: S2 for both policies, 1000 full-arm episodes (S3 reads "every
#   sim evaluation episode", so S2 runs on the arms); S1 (50) and T2 (50) for the shipped policy, in Simulo's worker on
#   full arms (spec 1), at the native full-arm cost times `simulo_over_native` (UNVERIFIED), T2 at `t2_steps`. S3 is
#   read from those same episodes and adds none. *Reading:* "report both" is read as both policies' S2 (the comparison
#   that picks the shipped one), so S1 and T2 run for the shipped policy only; the other policy's S1 and T2 are left
#   out, and `excluded_hours` gives what they would add. Section 10's verification (a fresh subagent re-runs S1 and S2)
#   comes after Phase D and is not Phase D's plan: left out, its hours given by `excluded_hours` too;
# - "strict_min": the strict reading with its floating episodes cut by a quarter. Review round 1 showed it as what fits;
#   review round 2 added S1 and T2 (the first version left them out), and it no longer fits: Gate D's evaluations and
#   the training alone are over 48 h at today's full-arm step, so no cut of the floating episodes makes a strict plan fit
#   (decision 050, section 12). Kept as that demonstration;
# - "data_only": the expert rollouts, DAgger rounds, validation, ablations and training count, the gate evaluations
#   do not (the looser reading: Connor's answer to give, not this item's). Its gate lines are projected, outside.
# Collection is floating-gripper (spec 8: "expert rollouts in floating-gripper mode first, then DAgger rounds");
# validation selects the round's student on floating validation-set episodes; each ablation (spec 8: no
# randomization, no DAgger, mask only, height only) is evaluated on floating episodes, three are trained again ("no
# DAgger" is the behaviour-cloning student); the "no randomization" ablation's own unrandomized data is NOT planned.
GATE_D = {"S1": "gate_S1_simulo", "S2": "gate_S2_full_arm", "T2": "gate_T2_simulo"}  # Gate D's lines in every plan
# The lowest stand-in for S1 and T2 (review round 2's): Simulo's episode at native's cost, T2 at the expert's Tier-1
# steps. `plan` reports the plans at it beside this item's stand-in (COSTS), so the finding is read at both.
LOWEST_STAND_IN = {"simulo_over_native": 1.0, "t2_steps": COSTS["expert_steps"]}
PLANS = {
    "strict": {
        "expert_floating": 400,
        "dagger_floating": 2 * 80,  # up to 2 student rounds of 80 (the stop may come earlier)
        "validation_floating": 2 * 2 * 20,  # 20 validation-set episodes per student round and policy
        "ablations_floating": 4 * 20,
        "gate_S2_full_arm": 2 * 500,
        "gate_S1_simulo": 50,  # the shipped policy's
        "gate_T2_simulo": 50,  # the shipped policy's
        "training_steps": (2 * 3 + 3) * 5000,  # (BC + 2 rounds) x 2 policies + 3 ablation variants, 5k steps each
    },
    "strict_min": {
        "expert_floating": 300,
        "dagger_floating": 2 * 60,
        "validation_floating": 2 * 2 * 15,
        "ablations_floating": 4 * 15,
        "gate_S2_full_arm": 2 * 500,
        "gate_S1_simulo": 50,
        "gate_T2_simulo": 50,
        "training_steps": (2 * 3 + 3) * 5000,
    },
    "data_only": {
        "expert_floating": 2000,
        "dagger_floating": 3 * 300,
        "validation_floating": 2 * 4 * 50,
        "ablations_floating": 4 * 100,
        "gate_S2_full_arm": 2 * 500,  # projected, outside the 48 h under this reading
        "gate_S1_simulo": 50,  # projected, outside
        "gate_T2_simulo": 50,  # projected, outside
        "training_steps": (2 * 4 + 3) * 20000,
    },
}
PLAN = PLANS["strict"]


def episode_s(kind: str, steps: float, obs_s: float, cam_build_s: float, c: dict = COSTS) -> float:
    """One process's seconds per episode at 10 processes, with its observations (steps + 1) rendered. "simulo": a
    full-arm episode in Simulo's worker, the native one times `simulo_over_native` (a stand-in, UNVERIFIED)."""
    base = c["floating_episode_s"] if c.get("full_arm_episode_s") is None else c["full_arm_episode_s"]
    per = c["floating_step_s"] if kind == "floating" else c["full_arm_step_s"]
    native = base + steps * per + (steps + 1) * obs_s + cam_build_s
    return native * c["simulo_over_native"] if kind == "simulo" else native


def project(obs_s: float, cam_build_s: float, train_step_s: float, plan: dict = PLAN, c: dict = COSTS,
            processes: int = 10) -> dict:
    """Hours of wall on `processes` processes per line of the plan (a PROJECTION: module docstring)."""
    ex = episode_s("floating", c["expert_steps"], obs_s, cam_build_s, c)
    st = episode_s("floating", c["student_steps"], obs_s, cam_build_s, c)
    fa = episode_s("full_arm", c["expert_steps"], obs_s, cam_build_s, c)  # a student as good as the expert
    s1 = episode_s("simulo", c["expert_steps"], obs_s, cam_build_s, c)  # S1: Tier-1, as S2, in Simulo's worker
    t2 = episode_s("simulo", c["t2_steps"], obs_s, cam_build_s, c)  # T2: crumpled, its steps bounded by the limit
    h = {
        "expert_floating": plan["expert_floating"] * ex / processes / 3600,
        "dagger_floating": plan["dagger_floating"] * st / processes / 3600,
        "validation_floating": plan["validation_floating"] * st / processes / 3600,
        "ablations_floating": plan["ablations_floating"] * st / processes / 3600,
        "gate_S2_full_arm": plan["gate_S2_full_arm"] * fa / processes / 3600,
        # Simulo's worker on `processes` processes too (its own process count and memory for these episodes are not
        # measured: a stand-in)
        "gate_S1_simulo": plan.get("gate_S1_simulo", 0) * s1 / processes / 3600,
        "gate_T2_simulo": plan.get("gate_T2_simulo", 0) * t2 / processes / 3600,
        "training": plan["training_steps"] * train_step_s / 3600,
    }
    gates = sum(h[k] for k in GATE_D.values())
    return {"hours": h, "total_h": sum(h.values()), "without_gates_h": sum(h.values()) - gates, "gates_h": gates,
            "episode_s": {"expert_floating": ex, "student_floating_12_steps": st, "full_arm_5_steps": fa,
                          "simulo_full_arm_5_steps": s1, "simulo_full_arm_t2_steps": t2},
            "episodes_per_hour": {"expert_floating": processes * 3600 / ex, "student_floating": processes * 3600 / st,
                                  "full_arm": processes * 3600 / fa}}


def excluded_hours(inp: dict, processes: int, c: dict = COSTS) -> dict:
    """Hours the strict plans leave out (PLANS' comment), on `processes` processes, so the reader sees what each would
    add: the policy not shipped's S1 and T2 ("report both" read as both policies' S2), and section 10's verification
    (a fresh subagent re-runs S1 and S2 for the shipped policy, after Phase D)."""
    other = project(inp["obs_s"], inp["cam_build_s"], inp["train_step_s"],
                    {**{k: 0 for k in PLANS["strict"]}, "gate_S1_simulo": 50, "gate_T2_simulo": 50}, c, processes)
    ver = project(inp["obs_s"], inp["cam_build_s"], inp["train_step_s"],
                  {**{k: 0 for k in PLANS["strict"]}, "gate_S1_simulo": 50, "gate_S2_full_arm": 500}, c, processes)
    return {"other_policy_S1_T2_h": other["total_h"], "section10_verification_S1_S2_h": ver["total_h"]}


def online_processes(peak_mb: float) -> int:
    """The collection pool as built (each worker simulates and renders): as many processes as MEMORY_PLAN_MB holds at
    the measured per-process peak, at least 1 and at most MAX_PROCESSES (the machine's process rule)."""
    return max(1, min(MAX_PROCESSES, int(MEMORY_PLAN_MB // peak_mb)))


EPISODE_KINDS = (("expert_floating", "expert_steps"), ("student_floating_12_steps", "student_steps"),
                 ("full_arm_5_steps", "expert_steps"))


def render_needed(physics: int, inp: dict, c: dict = COSTS) -> dict[str, int]:
    """Render processes that keep up with `physics` physics processes, per episode kind: each physics process asks for
    (steps + 1) observations per episode, each costing obs_s of a render process."""
    eps = project(inp["obs_s"], inp["cam_build_s"], inp["train_step_s"], PLAN, c, processes=physics)["episode_s"]
    return {k: max(0, math.ceil(physics * (c[steps] + 1) * inp["obs_s"] / eps[k] - 1e-9)) for k, steps in EPISODE_KINDS}


def split_processes(inp: dict, c: dict = COSTS, total: int = MAX_PROCESSES) -> tuple[int, int]:
    """(physics, render) for the split layout: the most physics processes whose observations the remaining render
    processes keep up with, physics + render <= total (the machine's 10), at least one render process."""
    for render in range(1, total):
        physics = total - render
        if max(render_needed(physics, inp, c).values()) <= render:
            return physics, render
    return 1, total - 1  # pragma: no cover (rendering slower than any physics: one physics process)


def layouts(inp: dict, plan: dict = PLAN, c: dict = COSTS) -> dict:
    """The plan's hours in two collection layouts, each within MAX_PROCESSES processes in all (`total_processes`):
    - "online" (as built in rollout.py): every worker simulates and renders its own observations, so the pool is
      memory-bound (online_processes of the measured peak of one simulating and rendering process);
    - "split" (NOT BUILT): the physics on `processes` processes and the observations on `render_processes` separate
      render processes, the two together at most MAX_PROCESSES (`split_processes`); each episode still waits for its
      observations (they are in its seconds). With rendering this cheap: 9 physics and 1 render process.
    Both use the registry's per-episode costs at 10 processes; at fewer processes each is likely faster (less
    contention), so these hours are an over-estimate by an unmeasured amount (UNVERIFIED). S1 and T2 run in Simulo's
    worker, which renders in its own processes; they are projected on the same process count as the native episodes
    (`project`), a stand-in."""
    out = {}
    p = online_processes(inp["peak_mb"])
    out["online"] = {"processes": p, "total_processes": p,
                     **project(inp["obs_s"], inp["cam_build_s"], inp["train_step_s"], plan, c, processes=p)}
    phys, rend = split_processes(inp, c)
    out["split"] = {"processes": phys, "render_processes": rend, "total_processes": phys + rend,
                    "render_needed": render_needed(phys, inp, c),
                    **project(inp["obs_s"], inp["cam_build_s"], inp["train_step_s"], plan, c, processes=phys)}
    return out


def full_arm_step_to_fit(inp: dict, plan: dict = PLAN, processes: int = 10, budget_h: float = 48.0,
                         c: dict = COSTS) -> float | None:
    """The full-arm seconds per step (wall, per process as the registry's 10-process runs measured it) at which the
    plan's total on `processes` physics processes is exactly budget_h, or None when the rest of the plan already takes
    the budget. The total is linear in that cost (S2 natively, S1 and T2 in Simulo's worker at the stand-in factor)."""
    def total(x: float) -> float:
        return project(inp["obs_s"], inp["cam_build_s"], inp["train_step_s"], plan, {**c, "full_arm_step_s": x},
                       processes)["total_h"]

    rest = total(0.0)
    if rest >= budget_h:
        return None
    return (budget_h - rest) / (total(1.0) - rest)


def _episode_worker(seed: int) -> dict:
    """One floating episode of expert v1 on a training seed, simulated, rendered and labelled (rollout.seed_episode,
    the rehearsal's conditions: grasp noise on, decision 026's material, the observation randomization), in its own
    process: its wall time and this process's peak memory."""
    os.environ.setdefault("MUJOCO_GL", "cgl")
    from training.student import stretch_rule as SR
    from training.student.rollout import EpisodeSpec, seed_episode

    t = time.perf_counter()
    ep = seed_episode(EpisodeSpec(int(seed), env="floating", noise="on", material="randomized", beta=1.0))
    wall = time.perf_counter() - t
    r = ep.record
    v = SR.classify(r)
    return {"seed": int(seed), "wall_s": wall, "maxrss_mb": float(r["maxrss_mb"]), "steps_taken": int(r["steps_taken"]),
            "success": bool(r["metric"].get("success")), "iou": r["metric"].get("iou"), "observe_s": r["observe_s"],
            "keypoint_label_s": r["keypoint_label_s"], "samples": len(ep.samples), "ok": bool(r["ok"]),
            "rule": v.to_dict()}


def measure_episode(seed: int) -> dict:
    """`_episode_worker` in a fresh spawned process (its peak is that process's alone, as a collection worker's)."""
    import multiprocessing as mp

    from training.student.dataset import check_seed

    check_seed(seed)
    with mp.get_context("spawn").Pool(1, maxtasksperchild=1) as pool:
        return pool.apply(_episode_worker, (int(seed),))


def _power() -> str | None:
    from training.cloth import sweep

    return sweep.power_state()


def cmd_measure(a) -> int:
    from training.cloth import fold_rate as fr

    from training.eval.flex_parity import clock_check

    seeds = [int(s) for s in a.seeds.split(",")]
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + "-D-student-budget"
    fields = fr.record_fields()
    power = {"start": _power()}
    t0 = time.perf_counter()
    res = {"observation": {}}
    rss = None
    for p in [int(x) for x in a.processes.split(",")]:
        if rss is not None and p * rss > MEMORY_PLAN_MB:  # size the pool by the measured per-process peak, never guess
            p = max(1, int(MEMORY_PLAN_MB // rss))
            print(f"pool reduced to {p} processes: {rss:.0f} MB per process", flush=True)
        use = seeds[: max(p, 1) * a.seeds_per_process]
        res["observation"][str(p)] = measure_observations(a.source_run, use, p, a.reps)
        rss = res["observation"][str(p)]["maxrss_mb"]
        print(json.dumps({p: {k: res["observation"][str(p)][k] for k in ("observations", "wall_s", "observation_s_mean",
                                                                         "observations_per_hour", "maxrss_mb")}}), flush=True)
    res["training"] = measure_training()
    if a.episode_seed is not None:
        res["episode"] = measure_episode(a.episode_seed)
        print(json.dumps({"episode": {k: res["episode"][k] for k in ("seed", "wall_s", "maxrss_mb", "steps_taken")}}),
              flush=True)
    wall = time.perf_counter() - t0
    power["end"] = _power()
    clock = clock_check(now, dt.datetime.now())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = {"stage": "student-budget", "source_run": a.source_run, "seeds": seeds, "processes": a.processes,
           "seeds_per_process": a.seeds_per_process, "reps": a.reps, "observation": "observation.SimCamera + policy_input",
           "randomization": "ObsRandomization() (PROPOSED ranges)", "episode_seed": a.episode_seed,
           "episode": "expert v1, floating, noise on, randomized material, rendered and labelled, one process alone"}
    (out / "budget_measure.json").write_text(json.dumps({"run_id": run_id, "config": cfg, "result": res, "power": power,
                                                         "clock": clock, "wall_s": wall}, indent=1, default=float) + "\n")
    if a.no_record:
        return 0
    from training.cloth.scene import config_hash

    rendered = {x for v in res["observation"].values() for x in v["seeds"]}
    if "episode" in res:
        rendered.add(res["episode"]["seed"])
    line = {"run_id": run_id, "date": now.isoformat(timespec="seconds"), "kind": "bench", "phase": "D", "gate": None,
            **fields, "config_hash": config_hash(cfg), "config": cfg,
            "seeds": sorted(rendered),  # the seeds rendered (and the episode's seed, simulated)
            "wall_time_s": round(wall, 1), "power": power, "sleeps_during_run": clock["system_sleep_events"],
            "metrics": res,
            "logs": [f"../bimanual-fold-raw/runs/{run_id}/budget_measure.json"], "media": [],
            **({"supersedes": a.supersedes} if a.supersedes else {}),
            "notes": "Phase D student pipeline (decision 050): per-observation cost of the render plus decision 034's "
                     f"depth pipeline on logged expert states, at {' and '.join(res['observation'])} process(es) "
                     f"(requested {a.processes}; the pool is sized by the measured per-process peak, "
                     f"{MEMORY_PLAN_MB} MB in all); MPS training-step and ONNX inference times"
                     + (f"; one floating expert-v1 episode alone (seed {a.episode_seed}), simulated, rendered and "
                        "labelled in a fresh process: its peak memory and wall" if a.episode_seed is not None else "")
                     + f"; system sleeps in the window: {clock['system_sleep_events']}. Decides nothing (a data-budget "
                     "input, not the budget)."}
    fr._append_registry(line)
    raw = raw_root() / "runs" / run_id
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "budget_measure.json").write_text((out / "budget_measure.json").read_text())
    print(f"registry line {run_id}")
    return 0


def measured_inputs(measure: dict, peak_mb: float | None = None) -> dict:
    """The projection's inputs from a `measure` output: observation and camera-build seconds at the most processes
    measured, the slower network's MPS training step, and the peak of one process that simulates and renders: given;
    else the measured episode's (`--episode-seed`); else the render-only peak measured here (an under-estimate)."""
    o = measure["result"]["observation"]
    key = max(o, key=int)
    tr = measure["result"]["training"]
    ep = measure["result"].get("episode")
    render_peak = max(v["maxrss_mb"] for v in o.values())
    if peak_mb is not None:
        peak, src = float(peak_mb), "given"
    elif ep is not None:
        peak, src = float(ep["maxrss_mb"]), "measured episode"
    else:
        peak, src = render_peak, "render only (an under-estimate)"
    return {"obs_s": o[key]["observation_s_mean"], "cam_build_s": o[key]["camera_build_s"]["mean"],
            "train_step_s": max(tr["policy2"]["median_s"], tr["policy1"]["median_s"]), "processes_measured": int(key),
            "render_peak_mb": render_peak, "peak_mb": peak, "peak_source": src,
            **({"episode_alone_wall_s": ep["wall_s"], "episode_alone_steps": ep["steps_taken"]} if ep else {})}


def cmd_plan(a) -> int:
    m = json.loads(Path(a.measure).read_text())
    inp = measured_inputs(m, a.peak_mb)
    out = {"inputs": inp, "source_run": m["run_id"], "costs": COSTS, "lowest_stand_in": LOWEST_STAND_IN,
           "memory_plan_mb": MEMORY_PLAN_MB,
           "max_processes": MAX_PROCESSES, "budget_h": a.budget_h, "plans": {}}
    for n, p in PLANS.items():
        lay = layouts(inp, p)
        out["plans"][n] = {"episodes": p, "layouts": lay,
                           "full_arm_step_s_to_fit": {k: full_arm_step_to_fit(inp, p, v["processes"], a.budget_h)
                                                      for k, v in lay.items()},
                           "excluded_h": {k: excluded_hours(inp, v["processes"]) for k, v in lay.items()}}
        low = {**COSTS, **LOWEST_STAND_IN}
        out["plans"][n]["lowest_stand_in"] = {
            k: {"total_h": project(inp["obs_s"], inp["cam_build_s"], inp["train_step_s"], p, low, v["processes"])["total_h"],
                "full_arm_step_s_to_fit": full_arm_step_to_fit(inp, p, v["processes"], a.budget_h, low),
                "excluded_h": excluded_hours(inp, v["processes"], low)} for k, v in lay.items()}
    print(json.dumps(out, indent=1, default=float))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1, default=float) + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap_ = argparse.ArgumentParser(description="Phase D's data budget: measurements and plan")
    sub = ap_.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("plan", help="project the plans from a measure output (no simulation)")
    pl.add_argument("--measure", required=True)
    pl.add_argument("--out", default=None)
    pl.add_argument("--peak-mb", type=float, default=None, help="peak MB of one process that simulates and renders")
    pl.add_argument("--budget-h", type=float, default=48.0)
    m = sub.add_parser("measure")
    m.add_argument("--source-run", default="20261206-111501-D-expert-confirm")
    m.add_argument("--seeds", default=",".join(str(s) for s in range(7000, 7020)))
    m.add_argument("--processes", default="1,10")
    m.add_argument("--seeds-per-process", type=int, default=2)
    m.add_argument("--reps", type=int, default=1)
    m.add_argument("--out", required=True)
    m.add_argument("--no-record", action="store_true")
    m.add_argument("--supersedes", default=None, help="run_id of the line this run corrects")
    m.add_argument("--episode-seed", type=int, default=7625,
                   help="a training seed for the one-episode peak and wall (expert v1, floating); -1 skips it")
    a = ap_.parse_args(argv)
    if a.cmd == "measure" and a.episode_seed is not None and a.episode_seed < 0:
        a.episode_seed = None
    return cmd_plan(a) if a.cmd == "plan" else cmd_measure(a)


if __name__ == "__main__":
    raise SystemExit(main())
