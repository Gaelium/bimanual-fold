"""Phase D's data budget (decision 036, amendment 1: "Phase D's planned episodes must fit in 48 hours of Mac compute,
measured"): the per-unit costs this item measures, and the plan laid out from them and from the registry's episode
costs.

`measure` times the student's observation path on logged cloth states: building an episode's camera (the renderer and
the pipeline's processor), then per observation the render (RigStereoRenderer.set_cloth and render) and the pipeline
(`observation.policy_input`: rectify, SGBM, grid), at 1 process and at N processes at once (each process its own
renderer, as collection runs them). It also times a training step of each network on MPS and one ONNX inference on
CPU. States come from a logged expert run's trajectories (`runs/<run>/traj/<seed>.npz`, the start, every step and the
final state), so the render sees the cloth shapes an expert episode passes through; nothing is simulated here.

`plan` lays the episodes out (`PLAN`) and projects their compute from these measurements and the registry's rates. It
is a PROJECTION: by decision 036's "Not settled by his words", the item that measures the budget cannot choose the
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

    if not 1 <= processes <= 10:
        raise ValueError("1 to 10 processes")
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
}

# Phase D's episodes, as this item lays them out: choices, not cited; the data-generation item fixes them in its own
# decision. Which episodes the 48 h covers is not settled (decision 036, amendment 1), so one plan per reading:
# - "strict": every planned episode counts, spec 1's S2 for both policies included (spec 8: "Ship whichever scores
#   higher on S2 and report both"; the reading that loosens nothing, the one this item may take, decision 029's rule).
#   S2 is 1000 full-arm episodes (S3 reads "every sim evaluation episode", so S2 runs on the arms), which leaves little
#   beside it;
# - "data_only": the expert rollouts, DAgger rounds, validation, ablations and training count, the gate evaluations
#   do not (the looser reading: Connor's answer to give, not this item's).
# Collection is floating-gripper (spec 8: "expert rollouts in floating-gripper mode first, then DAgger rounds");
# validation selects the round's student on floating validation-set episodes; each ablation (spec 8: no
# randomization, no DAgger, mask only, height only) is evaluated on floating episodes, three are trained again ("no
# DAgger" is the behaviour-cloning student); the "no randomization" ablation's own unrandomized data is NOT planned.
PLANS = {
    "strict": {
        "expert_floating": 400,
        "dagger_floating": 2 * 80,  # up to 2 student rounds of 80 (the stop may come earlier)
        "validation_floating": 2 * 2 * 20,  # 20 validation-set episodes per student round and policy
        "ablations_floating": 4 * 20,
        "gate_S2_full_arm": 2 * 500,
        "training_steps": (2 * 3 + 3) * 5000,  # (BC + 2 rounds) x 2 policies + 3 ablation variants, 5k steps each
    },
    "data_only": {
        "expert_floating": 2000,
        "dagger_floating": 3 * 300,
        "validation_floating": 2 * 4 * 50,
        "ablations_floating": 4 * 100,
        "gate_S2_full_arm": 2 * 500,  # projected, outside the 48 h under this reading
        "training_steps": (2 * 4 + 3) * 20000,
    },
}
PLAN = PLANS["strict"]


def episode_s(kind: str, steps: float, obs_s: float, cam_build_s: float, c: dict = COSTS) -> float:
    """One process's seconds per episode at 10 processes, with its observations (steps + 1) rendered."""
    base = c["floating_episode_s"] if c.get("full_arm_episode_s") is None else c["full_arm_episode_s"]
    per = c["floating_step_s"] if kind == "floating" else c["full_arm_step_s"]
    return base + steps * per + (steps + 1) * obs_s + cam_build_s


def project(obs_s: float, cam_build_s: float, train_step_s: float, plan: dict = PLAN, c: dict = COSTS,
            processes: int = 10) -> dict:
    """Hours of wall on `processes` processes per line of the plan (a PROJECTION: module docstring)."""
    ex = episode_s("floating", c["expert_steps"], obs_s, cam_build_s, c)
    st = episode_s("floating", c["student_steps"], obs_s, cam_build_s, c)
    fa = episode_s("full_arm", c["expert_steps"], obs_s, cam_build_s, c)  # a student as good as the expert
    h = {
        "expert_floating": plan["expert_floating"] * ex / processes / 3600,
        "dagger_floating": plan["dagger_floating"] * st / processes / 3600,
        "validation_floating": plan["validation_floating"] * st / processes / 3600,
        "ablations_floating": plan["ablations_floating"] * st / processes / 3600,
        "gate_S2_full_arm": plan["gate_S2_full_arm"] * fa / processes / 3600,
        "training": plan["training_steps"] * train_step_s / 3600,
    }
    return {"hours": h, "total_h": sum(h.values()), "without_gates_h": sum(v for k, v in h.items() if not k.startswith("gate")),
            "episode_s": {"expert_floating": ex, "student_floating_12_steps": st, "full_arm_5_steps": fa},
            "episodes_per_hour": {"expert_floating": processes * 3600 / ex, "student_floating": processes * 3600 / st,
                                  "full_arm": processes * 3600 / fa}}


def online_processes(peak_mb: float) -> int:
    """The collection pool as built (each worker simulates and renders): as many processes as MEMORY_PLAN_MB holds at
    the measured per-process peak, at least 1 and at most 10 (the machine's process rule)."""
    return max(1, min(10, int(MEMORY_PLAN_MB // peak_mb)))


def layouts(inp: dict, plan: dict = PLAN, c: dict = COSTS) -> dict:
    """The plan's hours in two collection layouts:
    - "online" (as built in rollout.py): every worker simulates and renders its own observations, so the pool is
      memory-bound (online_processes of the measured peak of one simulating and rendering process);
    - "split" (NOT BUILT): the physics on 10 processes, as the registry's runs, and the observations on separate render
      processes; each episode still waits for its observations (they are in its seconds), and `render_processes`
      says how many render processes keep up with 10 physics processes at the measured observation cost.
    Both use the registry's per-episode costs at 10 processes; at fewer processes each is likely faster (less
    contention), so the online hours are an over-estimate by an unmeasured amount (UNVERIFIED)."""
    out = {}
    for name, p in (("online", online_processes(inp["peak_mb"])), ("split", 10)):
        out[name] = {"processes": p, **project(inp["obs_s"], inp["cam_build_s"], inp["train_step_s"], plan, c,
                                               processes=p)}
    sp = out["split"]
    sp["render_processes"] = {k: math.ceil(10 * (steps + 1) * inp["obs_s"] / sp["episode_s"][k] - 1e-9)
                              for k, steps in (("expert_floating", c["expert_steps"]),
                                               ("student_floating_12_steps", c["student_steps"]),
                                               ("full_arm_5_steps", c["expert_steps"]))}
    return out


def full_arm_step_to_fit(inp: dict, plan: dict = PLAN, processes: int = 10, budget_h: float = 48.0,
                         c: dict = COSTS) -> float | None:
    """The full-arm seconds per step (wall, at 10 processes) at which the plan's total is exactly budget_h, or None
    when the rest of the plan already takes the budget. The total is linear in that cost."""
    rest = project(inp["obs_s"], inp["cam_build_s"], inp["train_step_s"], plan, {**c, "full_arm_step_s": 0.0},
                   processes)["total_h"]
    if rest >= budget_h:
        return None
    return (budget_h - rest) / (plan["gate_S2_full_arm"] * c["expert_steps"] / processes / 3600)


def _power() -> str | None:
    from training.cloth import sweep

    return sweep.power_state()


def cmd_measure(a) -> int:
    from training.cloth import fold_rate as fr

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
    wall = time.perf_counter() - t0
    power["end"] = _power()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = {"stage": "student-budget", "source_run": a.source_run, "seeds": seeds, "processes": a.processes,
           "seeds_per_process": a.seeds_per_process, "reps": a.reps, "observation": "observation.SimCamera + policy_input",
           "randomization": "ObsRandomization() (PROPOSED ranges)"}
    (out / "budget_measure.json").write_text(json.dumps({"run_id": run_id, "config": cfg, "result": res, "power": power,
                                                         "wall_s": wall}, indent=1, default=float) + "\n")
    if a.no_record:
        return 0
    from training.cloth.scene import config_hash

    line = {"run_id": run_id, "date": now.isoformat(timespec="seconds"), "kind": "bench", "phase": "D", "gate": None,
            **fields, "config_hash": config_hash(cfg), "config": cfg,
            "seeds": sorted({x for v in res["observation"].values() for x in v["seeds"]}),  # the seeds rendered
            "wall_time_s": round(wall, 1), "power": power, "metrics": res,
            "logs": [f"../bimanual-fold-raw/runs/{run_id}/budget_measure.json"], "media": [],
            **({"supersedes": a.supersedes} if a.supersedes else {}),
            "notes": "Phase D student pipeline (decision 050): per-observation cost of the render plus decision 034's "
                     f"depth pipeline on logged expert states, at {' and '.join(res['observation'])} process(es) "
                     f"(requested {a.processes}; the pool is sized by the measured per-process peak, "
                     f"{MEMORY_PLAN_MB} MB in all); MPS training-step and ONNX inference times. Decides nothing (a "
                     "data-budget input, not the budget)."}
    fr._append_registry(line)
    raw = raw_root() / "runs" / run_id
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "budget_measure.json").write_text((out / "budget_measure.json").read_text())
    print(f"registry line {run_id}")
    return 0


def measured_inputs(measure: dict, peak_mb: float | None = None) -> dict:
    """The projection's inputs from a `measure` output: observation and camera-build seconds at the most processes
    measured, the slower network's MPS training step, and the peak of one process that simulates and renders (given,
    from a rehearsal record's maxrss_mb; else the render-only peak measured here, an under-estimate)."""
    o = measure["result"]["observation"]
    key = max(o, key=int)
    tr = measure["result"]["training"]
    return {"obs_s": o[key]["observation_s_mean"], "cam_build_s": o[key]["camera_build_s"]["mean"],
            "train_step_s": max(tr["policy2"]["median_s"], tr["policy1"]["median_s"]), "processes_measured": int(key),
            "render_peak_mb": max(v["maxrss_mb"] for v in o.values()),
            "peak_mb": float(peak_mb) if peak_mb is not None else max(v["maxrss_mb"] for v in o.values()),
            "peak_source": "given" if peak_mb is not None else "render only (an under-estimate)"}


def cmd_plan(a) -> int:
    m = json.loads(Path(a.measure).read_text())
    inp = measured_inputs(m, a.peak_mb)
    out = {"inputs": inp, "source_run": m["run_id"], "costs": COSTS, "memory_plan_mb": MEMORY_PLAN_MB,
           "budget_h": a.budget_h, "plans": {}}
    for n, p in PLANS.items():
        lay = layouts(inp, p)
        out["plans"][n] = {"episodes": p, "layouts": lay,
                           "full_arm_step_s_to_fit": {k: full_arm_step_to_fit(inp, p, v["processes"], a.budget_h)
                                                      for k, v in lay.items()}}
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
    a = ap_.parse_args(argv)
    return cmd_plan(a) if a.cmd == "plan" else cmd_measure(a)


if __name__ == "__main__":
    raise SystemExit(main())
