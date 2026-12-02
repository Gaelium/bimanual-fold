"""IK round-trip study (decision 006): success rate and accuracy on random reachable targets.

Targets are the FK poses (TCP position + gripper-frame rotation) of joint
vectors drawn uniformly inside the planning limits (models/joint-limits.json)
from a training-range seed. Each target is solved from the default restart
sequence (box centre first), never from the joint vector that produced it.
Both arms run in one two-arm rig at placeholder base poses (the placement
study, spec 5.4, picks the real ones); identical arms (decision 002) should
give identical numbers.

A second mode, --reach-profile, solves top-down and scoop grasps along one
arm's forward axis (base frame -y) at fixed TCP heights and reports, per
radius, whether IK converges and the arm-table check passes (scoop: with the
lower fingertip allowed). It is evidence for decision 006 and input to the
placement study; it does not pick placements.

Usage:
    python -m training.kinematics.ik_study                    # round trip: runs/<run_id>/ + registry line
    python -m training.kinematics.ik_study --reach-profile    # reach profile: runs/<run_id>/ + registry line
    python -m training.kinematics.ik_study --no-record        # print only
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
from training.kinematics import grasp
from training.kinematics.collision import ARM_TABLE_MARGIN_M, CollisionChecker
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


REACH_RADII_M = tuple(round(0.10 + 0.01 * i, 2) for i in range(51))  # 0.10 ... 0.60
REACH_HEIGHTS_M = (0.01, 0.03, 0.05)
SCOOP_TILT_DEG = 30.0


def reach_profile(collision: str = "box") -> dict:
    """Per TCP height and radius along base -y: top-down (all yaws on a 15 deg grid) and scoop success."""
    rig = compose_rig([ArmPlacement("left")], collision)
    ik = ArmIK(rig.model, "left_")
    cc = CollisionChecker(rig)
    fin = grasp.lower_fingertip_geom(rig.model, "left_")
    yaws = [math.radians(a) for a in range(-180, 180, 15)]
    out: dict[str, dict] = {}
    for z in REACH_HEIGHTS_M:
        td_frac, td_any, sc_ok = [], [], []
        for r in REACH_RADII_M:
            p = np.array([0.0, -r, z])
            n_ok = 0
            for yaw in yaws:
                res = ik.solve(p, grasp.top_down(yaw))
                n_ok += bool(res.success and cc.arm_table({"left_": res.q}).ok)
            td_frac.append(round(n_ok / len(yaws), 3))
            td_any.append(n_ok > 0)
            res = ik.solve(p, grasp.scoop(-math.pi / 2, math.radians(SCOOP_TILT_DEG)))
            sc_ok.append(bool(res.success and cc.arm_table({"left_": res.q}, allowed={"left_": [fin]}).ok))
        td_r = [r for r, a in zip(REACH_RADII_M, td_any) if a]
        sc_r = [r for r, a in zip(REACH_RADII_M, sc_ok) if a]
        out[f"tcp_z_{z:.2f}"] = {
            "radii_m": list(REACH_RADII_M),
            "top_down_yaw_fraction_ok": td_frac,
            "scoop_ok": sc_ok,
            "top_down_radius_range_m": [min(td_r), max(td_r)] if td_r else None,
            "scoop_radius_range_m": [min(sc_r), max(sc_r)] if sc_r else None,
        }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="IK round-trip study (decision 006).")
    ap.add_argument("--n", type=int, default=N_TARGETS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--reach-profile", action="store_true", help="run the reach profile instead of the round trip")
    args = ap.parse_args(argv)
    if args.reach_profile:
        return main_reach(args.no_record)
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


def main_reach(no_record: bool) -> int:
    cfg = {
        "ik_config": asdict(IKConfig()),
        "collision": "box",
        "arm": "left at the origin, forward = base -y",
        "radii_m": list(REACH_RADII_M),
        "tcp_heights_m": list(REACH_HEIGHTS_M),
        "top_down_yaws_deg": list(range(-180, 180, 15)),
        "scoop": {"tilt_deg": SCOOP_TILT_DEG, "heading": "radial outward", "allowed_table_contact": "lower fingertip (fin) geom"},
        "arm_table_margin_m": ARM_TABLE_MARGIN_M,
        "tcp_fixed_jaw_m": [-0.003, 0.0, 0.093],
    }
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + "-A-ik-reach-profile"
    rec = robot_sim.run_record_fields(REPO_ROOT)
    t0 = time.time()
    metrics = reach_profile()
    wall = time.time() - t0
    summary = {
        k: {"top_down_radius_range_m": v["top_down_radius_range_m"], "scoop_radius_range_m": v["scoop_radius_range_m"]}
        for k, v in metrics.items()
    }
    print(json.dumps(summary, indent=2))
    if no_record:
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
        "seeds": [],
        "wall_time_s": round(wall, 1),
        "metrics": summary,
        "logs": [f"runs/{run_id}/result.json"],
        "media": [],
        "notes": "Top-down and scoop IK + arm-table reach along one arm's forward axis (decision 006); deterministic, no RNG.",
    }
    with (REPO_ROOT / "experiments" / "registry.jsonl").open("a") as f:
        f.write(json.dumps(line, separators=(",", ":")) + "\n")
    print(f"wrote runs/{run_id}/result.json and registry line {run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
