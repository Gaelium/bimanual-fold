"""IK round-trip study (decision 006): success rate and accuracy on random reachable targets.

Targets are the FK poses (TCP position + gripper-frame rotation) of joint
vectors drawn uniformly inside the planning limits (models/joint-limits.json)
from a training-range seed. Each target is solved from the default restart
sequence (box centre first), never from the joint vector that produced it.
Both arms run in one two-arm rig at placeholder base poses (the placement
study, spec 5.4, picks the real ones); identical arms (decision 002) should
give identical numbers.

Usage:
    python -m training.kinematics.ik_study                 # run, write runs/<run_id>/ and a registry line
    python -m training.kinematics.ik_study --no-record     # print only
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import time
from dataclasses import asdict

import numpy as np

from tools import robot_sim
from tools.arm_model import REPO_ROOT
from training.kinematics.ik import ArmIK, IKConfig
from training.kinematics.rig import ArmPlacement, compose_rig
from training.seeds import training_rng, training_seed

SEED = 20261201
N_TARGETS = 2000
ARMS = (ArmPlacement("left", (-0.35, 0.0, 0.0), 0.0), ArmPlacement("right", (0.35, 0.0, 0.0), 0.0))


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score interval (decision 001)."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (centre - half, centre + half)


def run(n: int, seed: int, collision: str = "box") -> dict:
    rig = compose_rig(ARMS, collision)
    out: dict[str, dict] = {}
    for arm in ARMS:
        ik = ArmIK(rig.model, arm.name_prefix)
        rng = training_rng(seed)
        pos, rot, its, starts, times = [], [], [], [], []
        ok = 0
        above_table = above_ok = 0
        fails = []
        for i in range(n):
            q = ik.lo + rng.random(6) * (ik.hi - ik.lo)
            p, r = ik.fk(q)
            t0 = time.perf_counter()
            res = ik.solve(p, r)
            times.append(time.perf_counter() - t0)
            its.append(res.total_iterations)
            starts.append(res.start_index)
            if p[2] > 0:
                above_table += 1
                above_ok += res.success
            if res.success:
                ok += 1
                pos.append(res.pos_err)
                rot.append(res.rot_err)
            else:
                fails.append({"i": i, "q_target": [round(float(x), 4) for x in q]})
        lo, hi = wilson(ok, n)
        alo, ahi = wilson(above_ok, above_table)
        pos_a, rot_a = np.array(pos), np.array(rot)
        hist = np.bincount(np.array(starts) + 1, minlength=IKConfig().n_restarts + 2)
        out[arm.name_prefix.rstrip("_")] = {
            "n": n,
            "success": ok,
            "success_rate": round(ok / n, 4),
            "success_rate_wilson95": [round(lo, 4), round(hi, 4)],
            "tcp_above_table_n": above_table,
            "tcp_above_table_success_rate": round(above_ok / max(above_table, 1), 4),
            "tcp_above_table_wilson95": [round(alo, 4), round(ahi, 4)],
            "pos_err_mm_p50_p95_max": [round(float(np.percentile(pos_a, q_)) * 1e3, 4) for q_ in (50, 95)]
            + [round(float(pos_a.max()) * 1e3, 4)],
            "rot_err_mrad_p50_p95_max": [round(float(np.percentile(rot_a, q_)) * 1e3, 4) for q_ in (50, 95)]
            + [round(float(rot_a.max()) * 1e3, 4)],
            "iterations_mean_max": [round(float(np.mean(its)), 1), int(np.max(its))],
            "solve_ms_mean_p95": [round(float(np.mean(times)) * 1e3, 2), round(float(np.percentile(times, 95)) * 1e3, 2)],
            "start_index_hist": {"none": int(hist[0]), **{str(k): int(c) for k, c in enumerate(hist[1:]) if c}},
            "failures": fails,
        }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="IK round-trip study (decision 006).")
    ap.add_argument("--n", type=int, default=N_TARGETS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--no-record", action="store_true")
    args = ap.parse_args(argv)
    seed = training_seed(args.seed)
    cfg = {
        "ik_config": asdict(IKConfig()),
        "n_targets_per_arm": args.n,
        "seed": seed,
        "collision": "box",
        "arms": [asdict(a) for a in ARMS],
        "targets": "FK of uniform joint vectors inside models/joint-limits.json planning limits; solved from the default restart sequence",
        "tcp_fixed_jaw_m": [-0.003, 0.0, 0.093],
    }
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + "-A-ik-round-trip"
    rec = robot_sim.run_record_fields(REPO_ROOT)
    t0 = time.time()
    metrics = run(args.n, seed)
    wall = time.time() - t0
    summary = {k: {kk: vv for kk, vv in v.items() if kk != "failures"} for k, v in metrics.items()}
    print(json.dumps(summary, indent=2))
    if args.no_record:
        return 0
    log_dir = REPO_ROOT / "runs" / run_id
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "result.json").write_text(json.dumps({"config": cfg, "metrics": metrics}, indent=2) + "\n")
    line = {
        "run_id": run_id,
        "date": now.isoformat(timespec="seconds"),
        "kind": "study",
        "phase": "A",
        "gate": None,
        **rec,
        "config_hash": hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "config": cfg,
        "seeds": [seed],
        "wall_time_s": round(wall, 1),
        "metrics": summary,
        "logs": [f"runs/{run_id}/result.json"],
        "media": [],
        "notes": "DLS IK round trip on random reachable targets, both arms (decision 006).",
    }
    with (REPO_ROOT / "experiments" / "registry.jsonl").open("a") as f:
        f.write(json.dumps(line, separators=(",", ":")) + "\n")
    print(f"wrote runs/{run_id}/result.json and registry line {run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
