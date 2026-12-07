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

# Phase D's episodes, as this item plans them (choices, not cited; the data-generation item fixes them in its decision).
PLAN = {
    "expert_floating": {"episodes": 3000, "why": "behaviour cloning's demonstrations, floating grippers first (spec 8)"},
    "dagger_floating": {"rounds": 4, "episodes_per_round": 500,
                        "why": "student rounds until success stops improving (spec 8); 4 is the planned cap, the stop "
                               "usually comes earlier"},
    "dagger_full_arm": {"rounds": 1, "episodes_per_round": 500, "why": "one round on the full-arm executor, whose "
                        "infeasible steps and arm contacts the floating rounds never meet"},
    "validation": {"episodes": 4 * 2 * 100, "why": "model selection between rounds and the two policies, 100 episodes "
                   "of the validation set per round and policy (floating)"},
    "ablations": {"variants": 4, "episodes": 200, "why": "spec 8's ablations (no randomization, no DAgger, mask only, "
                  "height only) on 200 validation episodes each, full-arm"},
    "gates": {"S2": 2 * 500, "S1": 2 * 50, "T2": 2 * 50, "why": "both policies on S2 (native, full-arm); S1 and T2 in "
              "Simulo (spec 8: train both, ship the one that scores higher on S2, report both)"},
    "training": {"runs": 2 * 5 + 4, "steps_per_run": 20000, "batch": 32,
                 "why": "two policies x (behaviour cloning + 4 rounds) + 4 ablation variants"},
}


def project(obs: dict, train: dict, rates: dict, plan: dict = PLAN) -> dict:
    """Hours per line of the plan from measured per-unit costs (module docstring: a projection, not the budget).

    obs: the observation cost at the collection's process count (seconds of one process per observation);
    rates: episodes per hour on 10 processes from the registry, by kind, with steps per episode."""
    out = {}
    t_obs = obs["observation_s_mean_at_10"]
    build = obs["camera_build_s_at_10"]

    def per_hour(kind: str, extra_obs: float) -> float:
        r = rates[kind]
        per_proc_s = 10 * 3600.0 / r["episodes_per_hour"]  # one process's seconds per episode, as measured at 10
        return 10 * 3600.0 / (per_proc_s + extra_obs * t_obs + build)

    fe = per_hour("floating_expert", rates["floating_expert"]["steps_mean"] + 1)
    fs = per_hour("floating_student", rates["floating_student"]["steps_mean"] + 1)
    fa = per_hour("full_arm", rates["full_arm"]["steps_mean"] + 1)
    p = plan
    out["expert_floating_h"] = p["expert_floating"]["episodes"] / fe
    out["dagger_floating_h"] = p["dagger_floating"]["rounds"] * p["dagger_floating"]["episodes_per_round"] / fs
    out["dagger_full_arm_h"] = p["dagger_full_arm"]["rounds"] * p["dagger_full_arm"]["episodes_per_round"] / fa
    out["validation_h"] = p["validation"]["episodes"] / fs
    out["ablations_h"] = p["ablations"]["variants"] * p["ablations"]["episodes"] / fa
    out["gate_S2_h"] = p["gates"]["S2"] / fa
    st = max(train["policy2"]["median_s"], train["policy1"]["median_s"])
    out["training_h"] = p["training"]["runs"] * p["training"]["steps_per_run"] * st / 3600.0
    out["native_total_h"] = sum(v for k, v in out.items() if k.endswith("_h"))
    out["rates_used"] = {"floating_expert": fe, "floating_student": fs, "full_arm": fa}
    return out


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
            **fields, "config_hash": config_hash(cfg), "config": cfg, "seeds": seeds,
            "wall_time_s": round(wall, 1), "power": power, "metrics": res,
            "logs": [f"../bimanual-fold-raw/runs/{run_id}/budget_measure.json"], "media": [],
            "notes": "Phase D student pipeline (decision 050): per-observation cost of the render plus decision 034's "
                     "depth pipeline on logged expert states, at 1 and 10 processes; MPS training-step and ONNX "
                     "inference times. Decides nothing (a data-budget input, not the budget)."}
    fr._append_registry(line)
    raw = raw_root() / "runs" / run_id
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "budget_measure.json").write_text((out / "budget_measure.json").read_text())
    print(f"registry line {run_id}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap_ = argparse.ArgumentParser(description="Phase D's data budget: measurements and plan")
    sub = ap_.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--source-run", default="20261206-111501-D-expert-confirm")
    m.add_argument("--seeds", default=",".join(str(s) for s in range(7000, 7020)))
    m.add_argument("--processes", default="1,10")
    m.add_argument("--seeds-per-process", type=int, default=2)
    m.add_argument("--reps", type=int, default=1)
    m.add_argument("--out", required=True)
    m.add_argument("--no-record", action="store_true")
    a = ap_.parse_args(argv)
    return cmd_measure(a)


if __name__ == "__main__":
    raise SystemExit(main())
