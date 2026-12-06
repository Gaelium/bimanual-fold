"""XPBD feasibility sweeps: candidate configurations x the flex grid's Tier-1 starts, one registry line per run (decision 030).

The same episodes as the flex grid (`training.cloth.sweep`, stage "grid"):
training seeds 1000-1049, tucked starts on, zero grasp noise, decision 028's
scripted three-step fold with floating grippers, scored by `fold_metric` and
`layering` exactly as flex is (`training.cloth.xpbd_episode`). One candidate
is one `xpbd-serve` process running all its seeds as one lockstep batch on
the GPU (batch <= 64), so a run never has more than one simulation process.

Stages:

- `grid`: every candidate in CANDIDATES (or `--configs`) on seeds 1000-1049.
- `throughput`: one candidate in P processes x B envs started together
  (spec 6's "episodes per hour across all cores": all episodes x 3,600 / wall
  from the first start to the last exit). P is 1 to `MAX_PROCESSES` (5),
  refused before anything runs: each worker starts its own Node `xpbd-serve`
  GPU process, so P workers are 2P processes, and the memory rule of 2 Dec
  2026 caps a job at 10 (`sweep.MAX_PROCESSES`). Connor's 3 Dec answer 1 let
  Gate B's throughput measurement go past 10; this stage does not use that
  (its runs used 1 and 4, and amendment 1 of 4 Dec replaced the throughput
  bar with a data budget). It stays under memguard.

Each run writes runs/<run_id>/episodes.jsonl and summary.json, copies them to
../bimanual-fold-raw/runs/<run_id>/, and appends one line to
experiments/registry.jsonl with both commits and the power state.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import multiprocessing as mp
import shutil
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from training.cloth import priors, sweep
from training.cloth.grasp import GraspNoise
from training.cloth.scene import config_hash
from training.cloth.scripted_fold import TIER1_POS_RANGE_M, TIER1_YAW_RANGE_RAD, FoldScript
from training.cloth.sweep import GATE_B_EPISODES_PER_HOUR, GATE_B_LAYERING, GATE_B_STRETCH_AT_REST, _raw_root, power_state, summarize
from training.cloth.xpbd_client import robot_sim_env_dir
from training.cloth.xpbd_episode import XpbdConfig, run_batch

REPO_ROOT = Path(__file__).resolve().parents[2]
GRID_SEEDS = (1000, 50)  # the flex grid's starts (training.cloth.sweep STAGE_SEEDS["grid"])
MAX_BATCH = 64  # the client's and server's envs cap
# Throughput workers: each starts its own Node xpbd-serve (GPU) process, so a worker counts twice against the memory
# rule's 10 processes per job (sweep.MAX_PROCESSES, since the crash of 2 Dec 2026).
MAX_PROCESSES = sweep.MAX_PROCESSES // 2
FOLDS = ("left_side", "right_side", "hem_up")

# Stretch compliance (m/N) that gives decision 026's hang elongation, per solver setting: run
# 20261203-230032-B-xpbd-calibration (two-point hang of the nominal youth XS without self-contact, checked at the
# interpolated values). At 10 substeps the inextensible limit already hangs 4.02% (the prior's high end, 4.03%), so no
# compliance >= 0 reaches 2.9%; at 20 substeps 0.77% is out of reach (1.07% at 0).
CAL_ALPHA = {
    "s20": {"nominal": 0.018567969323789683, "high": 0.030417590136439927},
    "s40": {"low": 0.004828821708829658, "nominal": 0.02636807587062998, "high": 0.03878950823559885},
}

_BASE = XpbdConfig()
_S20 = dict(substeps=20, detect_every=10, stretch_compliance=CAL_ALPHA["s20"]["nominal"])
_S40 = dict(substeps=40, detect_every=20, stretch_compliance=CAL_ALPHA["s40"]["nominal"])
_LO = priors.prior_range
CANDIDATES: dict[str, tuple[dict, dict]] = {
    # name: (XpbdConfig overrides, FoldScript overrides). Detection twice per step everywhere unless named.
    "default": ({}, {}),  # the server's defaults: 10 substeps, inextensible (hangs 4.02%), stock jaws, damping 1/s
    "s20_cal": (_S20, {}),
    "s40_cal": (_S40, {}),
    "s40_cal_hang_low": ({**_S40, "stretch_compliance": CAL_ALPHA["s40"]["low"]}, {}),  # decision 026's range ends
    "s40_cal_hang_high": ({**_S40, "stretch_compliance": CAL_ALPHA["s40"]["high"]}, {}),
    "s40_cal_detect4": ({**_S40, "detect_every": 4}, {}),
    "s40_cal_damp5": ({**_S40, "damping": 5.0}, {}),
    "s40_cal_hc1mm": ({**_S40, "self_thickness": 0.001}, {}),
    "s40_cal_mu_low": ({**_S40, "table_mu": _LO("friction_cloth_surface")[0], "self_mu": _LO("friction_cloth_cloth")[0]}, {}),
    "s40_cal_nojaw": ({**_S40, "jaw": "none"}, {}),
    # supplementary grid (after 20261203-234816-B-xpbd-grid, where every episode with self-contact overflowed the
    # server's 16 contact candidates per vertex and per edge): the server's largest capacity, and heavier damping
    "default_cap64": ({"vt_capacity": 64, "ee_capacity": 64}, {}),
    "s40_cal_cap64": ({**_S40, "vt_capacity": 64, "ee_capacity": 64}, {}),
    "s40_cal_detect4_cap64": ({**_S40, "detect_every": 4, "vt_capacity": 64, "ee_capacity": 64}, {}),
    "s40_cal_damp20": ({**_S40, "damping": 20.0}, {}),
    # diagnostic, not a training candidate: no cloth-cloth contact at all
    "s40_cal_noself": ({**_S40, "self_contact": False}, {}),
}


def candidate(name: str) -> tuple[XpbdConfig, FoldScript]:
    over, script = CANDIDATES[name]
    cfg = replace(_BASE, **over)
    cfg.validate()
    return cfg, FoldScript(**script)


def candidate_record(name: str) -> dict:
    cfg, script = candidate(name)
    return {"xpbd": cfg.to_dict(), "xpbd_hash": cfg.hash(), "script": asdict(script), "overrides": CANDIDATES[name][0],
            "script_overrides": CANDIDATES[name][1]}


def summarize_xpbd(rs: list[dict], wall_s: float, timing: dict | None = None) -> dict:
    """`sweep.summarize` (the flex fields) plus what XPBD's pre-check needs: stability counts, layering per fold over
    every episode (an episode that exploded before a fold has no reading there: counted, not averaged), off-table
    episodes apart from explosions (Gate B answers Q4), and the batch's measured episodes per hour."""
    s = summarize(rs, wall_s=wall_s, processes=1)
    n = len(rs)
    stable = [r for r in rs if r.get("finite") and not r.get("exploded")]
    per_fold = {}
    for i, f in enumerate(FOLDS):
        vals = [r["steps"][i]["layering"]["fraction"] for r in rs if len(r.get("steps", [])) > i and "layering" in r["steps"][i]]
        per_fold[f] = {"measured": len(vals), "mean": float(np.mean(vals)) if vals else None,
                       "median": float(np.median(vals)) if vals else None, "max": float(np.max(vals)) if vals else None,
                       "below_1pct": int(sum(v < GATE_B_LAYERING for v in vals)),
                       "per_episode": [None if not (len(r.get("steps", [])) > i and "layering" in r["steps"][i])
                                       else r["steps"][i]["layering"]["fraction"] for r in rs]}
    start = [r["layering_start"]["fraction"] for r in rs if r.get("layering_start")]  # none for a start that exploded
    start_t = [r["layering_start"]["fraction"] for r in rs if r.get("layering_start") and r.get("tuck")]
    start_u = [r["layering_start"]["fraction"] for r in rs if r.get("layering_start") and not r.get("tuck")]
    rest_start = [r["rest_stretch"] for r in rs if math.isfinite(r.get("rest_stretch", float("nan")))]
    folded_rest = [r["rest_stretch_worst"] for r in stable if math.isfinite(r.get("rest_stretch_worst", float("nan")))]
    cap = [r.get("capacity", {}) for r in rs]
    s.update({
        "stable": len(stable), "unstable": n - len(stable),
        "exploded_by_stretch": sum(1 for r in rs if r.get("exploded") and r.get("finite")),
        "non_finite": sum(1 for r in rs if not r.get("finite")),
        "out_of_bounds_3m": sum(1 for r in rs if r.get("out_of_bounds")),
        "off_table_not_exploded": sum(1 for r in rs if not r.get("exploded") and r.get("metric", {}).get("vertices_off_table", 0) > 0),
        "exploded_at_fold": {f: sum(1 for r in rs if r.get("exploded") and len(r.get("steps", [])) == i + 1 and not r["steps"][i].get("ok"))
                             for i, f in enumerate(FOLDS)},
        "exploded_at_start_settle": sum(1 for r in rs if r.get("exploded") and not r.get("steps")),
        "layering_start": {"measured": len(start), "mean": float(np.mean(start)) if start else None,
                           "max": float(np.max(start)) if start else None,
                           "tucked_mean": float(np.mean(start_t)) if start_t else None,
                           "untucked_mean": float(np.mean(start_u)) if start_u else None},
        "layering_after_fold": per_fold,
        "rest_stretch_start_max": max(rest_start) if rest_start else None,
        "rest_stretch_worst_stable_max": max(folded_rest) if folded_rest else None,
        "capacity_overflow_episodes": sum(1 for c in cap if c.get("capacity_overflow_steps", 0) > 0),
        "margin_exceeded_total": int(sum(c.get("margin_exceeded", 0) for c in cap)),
        "rtf_batch": float(np.mean([r["sim_time_s"] for r in rs])) * n / wall_s if wall_s > 0 else None,
        "episodes_per_hour_batch": n * 3600.0 / wall_s if wall_s > 0 else None,
        **({"timing": timing} if timing else {}),
    })
    return s


def precheck(s: dict) -> dict:
    """Gate B's cloth bars on one candidate's summary (pre-check only; not a Gate B run)."""
    lay = {f: (v["mean"] if v["measured"] == s["episodes"] else None) for f, v in s["layering_after_fold"].items()}
    return {
        "every_episode_stable": s["unstable"] == 0,
        "layering_mean_below_1pct_each_fold": all(v is not None and v < GATE_B_LAYERING for v in lay.values()),
        "layering_mean_per_fold_all_episodes": lay,
        "rest_stretch_below_1.3": (s["rest_stretch_worst_stable_max"] is not None and s["unstable"] == 0
                                   and s["rest_stretch_worst_stable_max"] < GATE_B_STRETCH_AT_REST),
        "episodes_per_hour_ge_500_one_process": (s["episodes_per_hour_batch"] or 0) >= GATE_B_EPISODES_PER_HOUR,
    }


def _pct(v: float | None) -> str:
    return "-" if v is None else f"{100 * v:.2f}%"  # a mean of 0.0 is a reading, not a missing one


def run_candidate(name: str, seeds: list[int], tuck: bool, noise: GraspNoise, out: Path) -> tuple[list[dict], dict]:
    cfg, script = candidate(name)
    if len(seeds) > MAX_BATCH:
        raise ValueError(f"{len(seeds)} seeds is more than one batch ({MAX_BATCH})")
    t0 = time.perf_counter()
    eps, timing = run_batch(seeds, cfg, script, noise, tuck, work_dir=out / "work", robot_sim_dir=robot_sim_env_dir(),
                            stderr_path=out / f"server-{name}.err")
    wall = time.perf_counter() - t0
    for r in eps:
        r["config"] = name
    return eps, {**timing, "wall_s_candidate": wall}


def process_count(text: str) -> int:
    """argparse type for --processes: 1 to MAX_PROCESSES, else a usage error before anything runs (the memory rule)."""
    n = int(text)
    if not 1 <= n <= MAX_PROCESSES:
        raise argparse.ArgumentTypeError(
            f"--processes must be 1 to {MAX_PROCESSES} (each worker starts its own xpbd-serve, so at most "
            f"{2 * MAX_PROCESSES} processes: memory rule since 2 Dec 2026), got {n}")
    return n


def _throughput_task(args: tuple) -> dict:
    name, seeds, out = args
    t0 = time.time()
    eps, timing = run_candidate(name, seeds, True, GraspNoise(), Path(out))
    return {"start": t0, "end": time.time(), "episodes": len(eps), "timing": timing,
            "exploded": sum(1 for r in eps if r.get("exploded")), "success": sum(1 for r in eps if r["metric"].get("success"))}


def main(argv: list[str] | None = None) -> int:
    from tools.robot_sim import run_record_fields

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("grid", "throughput", "probe"))
    ap.add_argument("--configs", default=None, help="comma-separated candidate names (default: all)")
    ap.add_argument("--seeds", default=None, help="start,count (default: the grid's 1000,50)")
    ap.add_argument("--processes", type=process_count, default=1,
                    help=f"throughput: worker processes started together, 1 to {MAX_PROCESSES} (each with its own xpbd-serve)")
    ap.add_argument("--batch", type=int, default=64, help="throughput: envs per process")
    ap.add_argument("--no-tuck", action="store_true")
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--supersedes", default=None)
    args = ap.parse_args(argv)
    configs = args.configs.split(",") if args.configs else list(CANDIDATES)
    for c in configs:
        if c not in CANDIDATES:
            raise SystemExit(f"unknown candidate {c!r}")
    s0, n = (int(v) for v in args.seeds.split(",")) if args.seeds else GRID_SEEDS
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + f"-B-xpbd-{args.stage}"
    rec = run_record_fields(REPO_ROOT)
    out = REPO_ROOT / "runs" / run_id
    out.mkdir(parents=True, exist_ok=True)
    power = {"start": power_state()}
    t0 = time.perf_counter()
    summary: dict = {}
    if args.stage in ("grid", "probe"):
        seeds = list(range(s0, s0 + n))
        with (out / "episodes.jsonl").open("w") as f:
            for c in configs:
                eps, timing = run_candidate(c, seeds, not args.no_tuck, GraspNoise(), out)
                for r in eps:
                    f.write(json.dumps(r, separators=(",", ":"), default=float) + "\n")
                s = summarize_xpbd(eps, timing["wall_s_episodes"], timing)
                s["precheck"] = precheck(s)
                summary[c] = s
                lay = s["layering_after_fold"]
                print(f"== {c}: stable {s['stable']}/{n} success {s['success']} explosions {s['explosions']} "
                      f"(at fold {s['exploded_at_fold']}) layering mean "
                      + " / ".join(f"{_pct(v['mean'])} (n={v['measured']})" for v in lay.values())
                      + f" start {_pct(s['layering_start']['mean'])} (n={s['layering_start']['measured']}, "
                      f"{s['exploded_at_start_settle']} exploded in the start settle) eph(batch {n}) {s['episodes_per_hour_batch']:.0f}",
                      flush=True)
        processes = 1
    else:
        name = configs[0]
        p, b = args.processes, args.batch
        seed_sets = [list(range(s0 + k * b, s0 + (k + 1) * b)) for k in range(p)]
        ctx = mp.get_context("spawn")
        t_start = time.time()
        with ctx.Pool(p) as pool:
            res = pool.map(_throughput_task, [(name, ss, str(out / f"p{k}")) for k, ss in enumerate(seed_sets)])
        wall = time.time() - t_start
        total = sum(r["episodes"] for r in res)
        summary = {name: {"processes": p, "batch": b, "episodes": total, "wall_s": wall,
                          "episodes_per_hour_machine": total * 3600.0 / wall, "per_process": res,
                          "exploded": sum(r["exploded"] for r in res), "success": sum(r["success"] for r in res)}}
        print(f"== throughput {name}: {p} x {b} = {total} episodes in {wall:.1f} s: {total * 3600.0 / wall:.0f} episodes/h "
              f"(exploded {summary[name]['exploded']})", flush=True)
        processes = p
        seeds = [s0, s0 + p * b]
    wall = time.perf_counter() - t0
    power["end"] = power_state()
    cfg = {
        "stage": args.stage,
        "candidates": {c: candidate_record(c) for c in configs},
        "seeds": [seeds[0], seeds[-1] + 1] if args.stage != "throughput" else seeds,
        "tuck": not args.no_tuck,
        "grasp_noise": {"mode": "zero"},
        "tier1_zone": {"pos_range_m": TIER1_POS_RANGE_M, "yaw_range_rad": TIER1_YAW_RANGE_RAD, "decision": "020"},
        "garment": "training.garment.randomize.sample_garment (decision 027), placed world-frame garment files",
        "processes": processes,
        **({"batch": args.batch} if args.stage == "throughput" else {}),
        "backend": "robot-sim xpbd-serve v1 (GPU executor, floating grippers)",
        "material_priors": priors.SOURCE,
    }
    (out / "summary.json").write_text(json.dumps({"run_id": run_id, "config": cfg, "summary": summary, "wall_s": wall,
                                                  "power": power}, indent=1, default=float) + "\n")
    if args.no_record:
        return 0
    line = {
        "run_id": run_id, "date": now.isoformat(timespec="seconds"), "kind": "study", "phase": "B", "gate": None, **rec,
        "config_hash": config_hash(cfg), "config": cfg,
        "seeds": {"range": cfg["seeds"]} if args.stage != "throughput" else {"range": seeds},
        "wall_time_s": round(wall, 1), "power": power,
        "metrics": {c: {k: v for k, v in s.items() if k not in ("layering_after_fold", "per_process")} | (
            {"layering_after_fold": {f: {k: q for k, q in v.items() if k != "per_episode"} for f, v in s["layering_after_fold"].items()}}
            if "layering_after_fold" in s else {}) for c, s in summary.items()},
        "logs": [f"runs/{run_id}/summary.json", *([f"runs/{run_id}/episodes.jsonl"] if args.stage != "throughput" else []),
                 f"../bimanual-fold-raw/runs/{run_id}/"],
        "media": [],
        **({"supersedes": args.supersedes} if args.supersedes else {}),
        "notes": (f"XPBD feasibility {args.stage} (decision 030): robot-sim xpbd-serve, scripted three-step fold with floating "
                  f"grippers on the flex grid's starts, {len(configs)} config(s), one lockstep GPU batch per config. Not a Gate B run."
                  if args.stage != "throughput" else
                  f"XPBD throughput (decision 030): {configs[0]} in {processes} processes x {args.batch} envs started together; "
                  f"episodes/h = all episodes x 3600 / wall. Not a Gate B run."),
    }
    with (REPO_ROOT / "experiments" / "registry.jsonl").open("a") as f:
        f.write(json.dumps(line, separators=(",", ":"), default=float) + "\n")
    raw = _raw_root()
    if raw is not None:
        shutil.copytree(out, raw / "runs" / run_id, ignore=shutil.ignore_patterns("work", "garments"))
    print(f"wrote runs/{run_id}/, registry line {run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
