"""IK round-trip study (decision 006): success rate and accuracy on random reachable targets.

Targets are the FK poses (TCP position + gripper-frame rotation) of joint
vectors drawn uniformly inside the planning limits (models/joint-limits.json)
from a training-range seed. Each target is solved from the default restart
sequence (box centre first), never from the joint vector that produced it.
Both arms run in one two-arm rig at placeholder base poses (the placement
study, spec 5.4, picks the real ones); identical arms (decision 002) should
give identical numbers.

A second mode, --reach-profile, solves top-down and scoop grasps along one
arm's forward axis (base frame -y) and reports, per radius, whether IK
converges and the arm-table check passes. Top-down grasps are tried at fixed
TCP heights, from the lowest legal one (fin tip ARM_TABLE_MARGIN above the
table) up. A scoop puts the fin's lowest point SCOOP_FIN_Z_M (1 mm) into the
table, inside the ALLOWED_TABLE_MIN_M bound, with the fin allowed. It is
evidence for decision 006 and input to the placement study; it does not pick
placements.

A third mode, --tuning, re-runs the sweep behind the frozen IK constants:
the frozen IKConfig and one-at-a-time variants of max_step, max_iters and
n_restarts, on round-trip targets from training-range seeds 12345 and 777.

Usage:
    python -m training.kinematics.ik_study                    # round trip: runs/<run_id>/ + registry line
    python -m training.kinematics.ik_study --reach-profile    # reach profile: runs/<run_id>/ + registry line
    python -m training.kinematics.ik_study --tuning           # IK constant sweep: runs/<run_id>/ + registry line
    python -m training.kinematics.ik_study --no-record        # print only (any mode)
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import time
from dataclasses import asdict, replace

import numpy as np

from tools import robot_sim
from tools.arm_model import REPO_ROOT
from training.kinematics import grasp
from training.kinematics.collision import ALLOWED_TABLE_MIN_M, ARM_TABLE_MARGIN_M, CollisionChecker, plane_distance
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
# Top-down TCP heights: 0.016 m puts the fin tip exactly ARM_TABLE_MARGIN (5 mm) above the table (the lowest
# legal height); 0.0165 adds the IK position tolerance (0.5 mm), so every converged solution clears the margin.
TOP_DOWN_HEIGHTS_M = (0.016, 0.0165, 0.03, 0.05)
SCOOP_TILT_DEG = 30.0
SCOOP_FIN_Z_M = -0.001  # fin's lowest point 1 mm into the table: touching despite IK error, inside ALLOWED_TABLE_MIN_M
SUPERSEDED_SCOOP_TCP_HEIGHTS_M = (0.01, 0.03, 0.05)  # what run 20261201-202217 called scoops


def _fin_grip_edge_offset(rig, prefix: str, rot: np.ndarray) -> float:
    """World-z of the fin's grip-face tip edge (x_F = grip face, z_F = fingertip plane) minus the TCP's."""
    import mujoco

    m = rig.model
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    fj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, prefix + "Fixed_Jaw")
    corners = grasp.geom_corners_in(d, m, grasp.lower_fingertip_geom(m, prefix), fj)
    hi = corners.max(axis=0)
    edge = corners[(np.abs(corners[:, 0] - hi[0]) < 1e-9) & (np.abs(corners[:, 2] - hi[2]) < 1e-9)]
    return float(((edge - np.asarray(grasp.TCP_FIXED_JAW)) @ rot.T)[:, 2].min())


def reach_profile(collision: str = "box") -> dict:
    """Per radius along base -y: top-down success (all yaws on a 15 deg grid) per TCP height, and scoop success."""
    rig = compose_rig([ArmPlacement("left")], collision)
    ik = ArmIK(rig.model, "left_")
    cc = CollisionChecker(rig)
    fin = grasp.lower_fingertip_geom(rig.model, "left_")
    yaws = [math.radians(a) for a in range(-180, 180, 15)]
    out: dict[str, dict] = {}
    for z in TOP_DOWN_HEIGHTS_M:
        frac, fin_mm = [], []
        for r in REACH_RADII_M:
            n_ok, fins = 0, []
            for yaw in yaws:
                res = ik.solve([0.0, -r, z], grasp.top_down(yaw))
                if res.success:
                    ok = cc.arm_table({"left_": res.q}).ok
                    n_ok += ok
                    fins.append(plane_distance(rig.model, cc.data, fin))
            frac.append(round(n_ok / len(yaws), 3))
            fin_mm.append([round(min(fins) * 1e3, 2), round(max(fins) * 1e3, 2)] if fins else None)
        ok_r = [r for r, f in zip(REACH_RADII_M, frac) if f > 0]
        out[f"top_down_tcp_z_{z * 1e3:g}mm"] = {
            "radii_m": list(REACH_RADII_M),
            "yaw_fraction_ok": frac,
            "fin_height_mm_min_max_over_converged_yaws": fin_mm,
            "radius_range_m_any_yaw": [min(ok_r), max(ok_r)] if ok_r else None,
            "radius_range_m_half_the_yaws": _range(REACH_RADII_M, [f >= 0.5 for f in frac]),
        }
    rot = grasp.scoop(-math.pi / 2, math.radians(SCOOP_TILT_DEG))
    z = grasp.tcp_height_for_fin(rig.model, "left_", rot, fin_z=SCOOP_FIN_Z_M)
    off = grasp.fin_lowest_offset(rig.model, "left_", rot)
    ok_list, fin_mm = [], []
    for r in REACH_RADII_M:
        res = ik.solve([0.0, -r, z], rot)
        ok = bool(res.success and cc.arm_table({"left_": res.q}, allowed={"left_": [fin]}).ok)
        ok_list.append(ok)
        fin_mm.append(round(plane_distance(rig.model, cc.data, fin) * 1e3, 2) if res.success else None)
    out["scoop"] = {
        "tilt_deg": SCOOP_TILT_DEG,
        "fin_target_z_mm": SCOOP_FIN_Z_M * 1e3,
        "tcp_z_mm": round(z * 1e3, 2),
        "fin_lowest_offset_below_tcp_mm": round(-off * 1e3, 2),
        "fin_grip_edge_above_fin_low_mm": round((_fin_grip_edge_offset(rig, "left_", rot) - off) * 1e3, 2),
        "radii_m": list(REACH_RADII_M),
        "ok": ok_list,
        "fin_z_mm": fin_mm,
        "radius_range_m": _range(REACH_RADII_M, ok_list),
        "superseded_run_fin_z_mm_at_tcp_z": {f"{h * 1e3:g}mm": round((h + off) * 1e3, 1) for h in SUPERSEDED_SCOOP_TCP_HEIGHTS_M},
    }
    return out


def _range(radii, flags) -> list[float] | None:
    sel = [r for r, f in zip(radii, flags) if f]
    return [min(sel), max(sel)] if sel else None


TUNING_SEEDS = (12345, 777)
TUNING_N = 1000
TUNING_VARIANTS = (
    ("frozen", {}),
    ("max_step=0.1", {"max_step": 0.1}),
    ("max_step=0.4", {"max_step": 0.4}),
    ("max_iters=200", {"max_iters": 200}),
    ("n_restarts=15", {"n_restarts": 15}),
    ("n_restarts=63", {"n_restarts": 63}),
)


def tuning(n: int = TUNING_N, seeds: tuple[int, ...] = TUNING_SEEDS) -> dict:
    """Round-trip success of the frozen IKConfig and one-at-a-time variants (one arm, n targets per seed)."""
    rig = compose_rig([ArmPlacement("left")], "box")
    base = ArmIK(rig.model, "left_")
    targets = []
    for seed in seeds:
        rng = training_rng(seed)
        for _ in range(n):
            targets.append((seed, base.fk(base.lo + rng.random(6) * (base.hi - base.lo))))
    out: dict[str, dict] = {}
    for name, over in TUNING_VARIANTS:
        ik = ArmIK(rig.model, "left_", config=replace(IKConfig(), **over))
        ok = {s: 0 for s in seeds}
        t0 = time.perf_counter()
        for seed, (p, r) in targets:
            ok[seed] += ik.solve(p, r).success
        wall = time.perf_counter() - t0
        k = sum(ok.values())
        lo, hi = wilson(k, len(targets))
        out[name] = {
            "config": over or "frozen",
            "success": k,
            "n": len(targets),
            "success_rate": round(k / len(targets), 4),
            "success_rate_wilson95": [round(lo, 4), round(hi, 4)],
            "success_per_seed": {str(s): ok[s] for s in seeds},
            "solve_ms_mean": round(wall / len(targets) * 1e3, 2),
        }
    return out


def _record(run_id: str, now: dt.datetime, rec: dict, cfg: dict, seeds: list, wall: float, metrics: dict, summary: dict, notes: str, **extra) -> None:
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
        "seeds": seeds,
        "wall_time_s": round(wall, 1),
        "metrics": summary,
        "logs": [f"runs/{run_id}/result.json"],
        "media": [],
        "notes": notes,
        **extra,
    }
    with (REPO_ROOT / "experiments" / "registry.jsonl").open("a") as f:
        f.write(json.dumps(line, separators=(",", ":")) + "\n")
    print(f"wrote runs/{run_id}/result.json and registry line {run_id}")


REACH_SUPERSEDES = "20261201-202217-A-ik-reach-profile"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="IK round-trip study (decision 006).")
    ap.add_argument("--n", type=int, default=N_TARGETS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--no-record", action="store_true")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--reach-profile", action="store_true", help="run the reach profile instead of the round trip")
    mode.add_argument("--tuning", action="store_true", help="run the IK constant sweep instead of the round trip")
    ap.add_argument(
        "--supersedes",
        default=None,
        help=f"run_id this registry line supersedes (any mode; the reach profile defaults to {REACH_SUPERSEDES})",
    )
    args = ap.parse_args(argv)
    if args.reach_profile:
        return main_reach(args.no_record, args.supersedes or REACH_SUPERSEDES)
    extra = {"supersedes": args.supersedes} if args.supersedes else {}
    if args.tuning:
        return main_tuning(args.no_record, **extra)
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
    _record(run_id, now, rec, cfg, [seed], wall, metrics, summary, "DLS IK round trip on random reachable targets, both arms (decision 006).", **extra)
    return 0


def main_reach(no_record: bool, supersedes: str = REACH_SUPERSEDES) -> int:
    cfg = {
        "ik_config": asdict(IKConfig()),
        "collision": "box",
        "arm": "left at the origin, forward = base -y",
        "radii_m": list(REACH_RADII_M),
        "top_down_tcp_heights_m": list(TOP_DOWN_HEIGHTS_M),
        "top_down_yaws_deg": list(range(-180, 180, 15)),
        "scoop": {
            "tilt_deg": SCOOP_TILT_DEG,
            "heading": "radial outward",
            "fin_target_z_m": SCOOP_FIN_Z_M,
            "tcp_height": "grasp.tcp_height_for_fin(fin_z=fin_target_z_m)",
            "allowed_table_contact": "lower fingertip (fin) geom, signed distance >= allowed_table_min_m",
        },
        "arm_table_margin_m": ARM_TABLE_MARGIN_M,
        "allowed_table_min_m": ALLOWED_TABLE_MIN_M,
        "tcp_fixed_jaw_m": [-0.003, 0.0, 0.093],
    }
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + "-A-ik-reach-profile"
    rec = robot_sim.run_record_fields(REPO_ROOT)
    t0 = time.time()
    metrics = reach_profile()
    wall = time.time() - t0
    summary = {}
    for k, v in metrics.items():
        if k == "scoop":
            summary[k] = {kk: vv for kk, vv in v.items() if kk not in ("radii_m", "ok", "fin_z_mm")}
            fins = [f for f, ok in zip(v["fin_z_mm"], v["ok"]) if ok]
            summary[k]["fin_z_mm_min_max_where_ok"] = [min(fins), max(fins)] if fins else None
        else:
            summary[k] = {kk: v[kk] for kk in ("radius_range_m_any_yaw", "radius_range_m_half_the_yaws")}
    print(json.dumps(summary, indent=2))
    if no_record:
        return 0
    _record(
        run_id, now, rec, cfg, [], wall, metrics, summary,
        "Top-down and scoop IK + arm-table reach along one arm's forward axis (decision 006); scoop fin depth bounded; "
        "deterministic, no RNG. Supersedes 20261201-202217, whose scoop rows let the fin sink up to 22.7 mm into the table.",
        supersedes=supersedes,
    )
    return 0


def main_tuning(no_record: bool, **extra) -> int:
    seeds = [training_seed(s) for s in TUNING_SEEDS]
    cfg = {
        "ik_config_frozen": asdict(IKConfig()),
        "variants": {name: over for name, over in TUNING_VARIANTS},
        "n_targets_per_seed": TUNING_N,
        "seeds": seeds,
        "collision": "box",
        "arm": "left at the origin",
        "targets": "FK of uniform joint vectors inside models/joint-limits.json planning limits; solved from the default restart sequence",
        "tcp_fixed_jaw_m": [-0.003, 0.0, 0.093],
    }
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + "-A-ik-tuning"
    rec = robot_sim.run_record_fields(REPO_ROOT)
    t0 = time.time()
    metrics = tuning(TUNING_N, tuple(seeds))
    wall = time.time() - t0
    print(json.dumps(metrics, indent=2))
    if no_record:
        return 0
    _record(
        run_id, now, rec, cfg, seeds, wall, metrics, metrics,
        "IK constant sweep behind decision 006's frozen max_step, max_iters and n_restarts (one-at-a-time variants).",
        **extra,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
