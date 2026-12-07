"""Expert v1 through the full-arm executor on training seeds (decision 045). No gate is claimed.

    python -m training.executor.run sim --seeds 1000:1001 --noise off --slug executor-smoke --processes 1
    python -m training.executor.run sim --seeds 1000:1050 --noise off --slug executor-v1 --paired 20261206-065817-D-expert-dev
    python -m training.executor.run sim --seeds 1000:1050 --noise on --slug executor-v1 --paired 20261206-082625-D-expert-dev
    python -m training.executor.run sim --seeds 1000:1010 --noise off --slug executor-exercise --exercise
    python -m training.executor.run audit --runs 20261206-065817-D-expert-dev,20261206-082625-D-expert-dev
    python -m training.executor.run audit --runs 20261206-065817-D-expert-dev --seeds 1000:1020 --labels hem_up \
        --yaw-probe 45,-45,90,-90,180 --slug executor-yaw-probe
    python -m training.executor.run render --seed 1000 --exercise --clip-name ... --what "..."

`sim` runs `training.executor.episode.run_full_arm_episode` for each seed: the seed's garment, tuck, wrinkles and
Tier-1 start, spec 6's grasp miss and slip randomization off or on (the same per-episode draws as
training.expert.run: `sf.sample_noise` on `sf.episode_rng(seed)`), expert v1 (`PlannerConfig()` at ea36b97, unchanged)
on the training cloth `sweep.TRAINING_CLOTH` with both rig-cloth arms. `--paired` adds the paired comparison with a
floating-gripper run of expert v1 on the same seeds. `--exercise` runs decision 045's executor exercise instead (the
planner's first step cut to the arms the executor can plan, run once, unscored).

`audit` plans (no cloth, no physics) every step expert v1 took in floating-gripper runs, arm by arm, with the full-arm
executor's grasp-pose search and IK paths: which parts of v1's steps the arms can do. `--yaw-probe` adds, for each arm
part whose pick has no pose at v1's yaw, the pick search (`Executor._pick_candidates`, the same tilts and checks) at
v1's yaw turned by each given offset (deg): is the pick reachable with the jaw turned? `--seeds` and `--labels` (the
step label before any ':') restrict which steps are planned.

Seeds: training range only. `check_seeds` refuses, before anything runs, every seed outside the training range (the
reserved range >= 2.0e9 and the held-out sets in it), Gate B's paired seeds 20000-21999 (training.expert.run.check_seeds)
and expert v1's confirmation seeds 7000-7199 (V1_CONFIRMATION_RANGE; added after review of PR #32: the recorded runs
used seeds 1000-1049 only). At most 10 worker processes. Every array is sized by the mesh, the model or the step
limit.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import multiprocessing as mp
import os
import time
import traceback
from pathlib import Path

import numpy as np

from training.cloth import fold_rate as fr
from training.cloth import scripted_fold as sf
from training.cloth import sweep
from training.cloth.grasp import MISS_RATE_RANGE, SLIP_RATE_RANGE, GraspNoise
from training.eval import fold_metric
from training.executor import motion as MO
from training.executor.episode import FAILURE_REASONS, run_full_arm_episode
from training.expert import run as xr
from training.expert.planner import PlannerConfig
from training.expert.primitive import MAX_STEPS

REPO_ROOT = Path(__file__).resolve().parents[2]
CLOTH = sweep.TRAINING_CLOTH
V1_COMMIT = "ea36b97"
WRIST_GRIPPER = ("wrist_flex", "wrist_yaw_joint", "wrist_roll", "gripper")
V1_CONFIRMATION_RANGE = (7000, 7200)  # expert v1's confirmation seeds (decision 042): never run through the executor


def check_seeds(seeds: list[int]) -> list[int]:
    """training.expert.run.check_seeds (training range only, never Gate B's 20000-21999), and never expert v1's
    confirmation seeds 7000-7199; raises before a run starts."""
    out = xr.check_seeds(seeds)
    lo, hi = V1_CONFIRMATION_RANGE
    bad = [s for s in out if lo <= s < hi]
    if bad:
        raise ValueError(f"seed {bad[0]} is one of expert v1's confirmation seeds {lo}-{hi - 1}: not here")
    return out


def parse_seeds(text: str) -> list[int]:
    """training.expert.run.parse_seeds ('1000:1050' -> 1000..1049), checked by check_seeds."""
    return check_seeds(xr.parse_seeds(text))


# git blob ids of the planner's two files at ea36b97 (expert v1, decision 042). At this item's base, primitive.py is the
# same blob and planner.py differs from it only in its module docstring (85fb70a added a paragraph; `git diff ea36b97
# HEAD -- training/expert/planner.py`), so the logic that runs is ea36b97's (decision 045).
V1_BLOBS = {"training/expert/planner.py": "d5538b010a4a5772dcc0da142fd1111d8ef92a4c",
            "training/expert/primitive.py": "a73d57396fcebbcd585b04afd71fb70e40bdbfb0"}


def planner_blobs() -> dict:
    """git blob ids of the planner's files as run, next to ea36b97's."""
    out = {}
    for rel in V1_BLOBS:
        data = (REPO_ROOT / rel).read_bytes()
        out[rel] = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    return {"as_run": out, "ea36b97": V1_BLOBS}


def episode(seed: int, noise: str, exercise: bool = False, recorder: sf.EpisodeRecorder | None = None,
            kin: MO.Kinematics | None = None, cad_visuals: bool = False) -> dict:
    check_seeds([seed])
    cfg, script = sweep.candidate(CLOTH)
    mesh = sf.seeded_garment(seed, mesh_config=sweep.candidate_mesh(CLOTH))
    rng = sf.episode_rng(seed)
    gn = sf.sample_noise(rng, MISS_RATE_RANGE, SLIP_RATE_RANGE) if noise == "on" else GraspNoise()
    r = run_full_arm_episode(mesh, cfg, PlannerConfig(), script, gn, rng, recorder=recorder, kin=kin, exercise=exercise,
                             cad_visuals=cad_visuals)
    r.update({"seed": int(seed), "tuck": mesh.meta.get("tuck"), "tier1": mesh.meta["tier1"],
              "size_scale": mesh.meta.get("size_scale"), "n_vertices": mesh.n_vertices})
    return r


_KIN: dict = {}


def _task(args: tuple) -> dict:
    seed, noise, exercise = args
    t0 = time.perf_counter()
    try:
        if "kin" not in _KIN:
            _KIN["kin"] = MO.Kinematics()
        r = episode(seed, noise, exercise, kin=_KIN["kin"])
        r.pop("grasp_log", None)
        r["error"] = None
    except Exception as e:  # a crash is a result too (kept and counted)
        r = {"seed": seed, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-2000:], "ok": False,
             "finite": False, "metric": {"success": False}, "steps": [], "failure": "sim_error"}
    r["task_wall_s"] = time.perf_counter() - t0
    r["pid"] = os.getpid()
    return r


def run(seeds: list[int], noise: str, exercise: bool, processes: int, out: Path) -> tuple[list[dict], float]:
    if not 1 <= int(processes) <= sweep.MAX_PROCESSES:
        raise ValueError(f"processes must be 1 to {sweep.MAX_PROCESSES}, got {processes}")
    seeds = check_seeds(seeds)
    out.mkdir(parents=True, exist_ok=True)
    tasks = [(s, noise, exercise) for s in seeds]
    t0 = time.perf_counter()
    rs: list[dict] = []
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=processes, maxtasksperchild=8) as pool, (out / "episodes.jsonl").open("w") as f:
        for r in pool.imap_unordered(_task, tasks, chunksize=1):
            rs.append(r)
            f.write(json.dumps(r, default=float, separators=(",", ":")) + "\n")
            f.flush()
            m = r.get("metric", {})
            print(f"[{len(rs)}/{len(tasks)}] seed {r['seed']} success={m.get('success')} failure={r.get('failure')} "
                  f"steps={r.get('steps_taken')} infeasible={(r.get('infeasible') or {}).get('arms')} err={r.get('error')} "
                  f"wall={r['task_wall_s']:.0f}s rss={r.get('maxrss_mb', 0):.0f}MB", flush=True)
    return sorted(rs, key=lambda r: r["seed"]), time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

def servo_summary(rs: list[dict]) -> dict:
    """Per arm and joint: the largest torque as a fraction of stall over the episodes, the episodes whose largest
    reaches 0.60 of stall, the steps at the force cap, and the episodes with any failed step (at the cap, over 60% of
    stall, past the stop). The wrist and gripper servos' force cap is 0.59993 of stall (hardware/gripper/servo_load.py,
    decision 031), so their torque never reads 0.60: for them the at-cap and failed-step counts are the test, and
    `wrist_gripper_episodes_failed` counts the episodes with a failed step on any wrist or gripper joint."""
    out: dict = {}
    for side in MO.SIDES:
        per: dict = {}
        for r in rs:
            sl = (r.get("servo_load") or {}).get(side)
            if not sl:
                continue
            for j, v in sl["joints"].items():
                e = per.setdefault(j, {"max_frac_stall": 0.0, "max_demand_frac_stall": 0.0, "episodes_ge_0p60": 0,
                                       "episodes_with_failed_steps": 0, "steps_failed": 0, "steps_at_cap": 0,
                                       "episodes": 0})
                e["episodes"] += 1
                e["max_frac_stall"] = max(e["max_frac_stall"], v["max_frac_stall"])
                e["max_demand_frac_stall"] = max(e["max_demand_frac_stall"], v["max_demand_frac_stall"])
                e["episodes_ge_0p60"] += int(v["max_frac_stall"] >= 0.60)
                e["episodes_with_failed_steps"] += int(v["steps_failed"] > 0)
                e["steps_failed"] += int(v["steps_failed"])
                e["steps_at_cap"] += int(v.get("steps_at_cap", 0))
        out[side] = per
    out["wrist_gripper_episodes_ge_0p60"] = sum(
        1 for r in rs if any((r.get("servo_load") or {}).get(s, {}).get("joints", {}).get(j, {}).get("max_frac_stall", 0) >= 0.60
                             for s in MO.SIDES for j in WRIST_GRIPPER))
    out["wrist_gripper_episodes_failed"] = sum(
        1 for r in rs if any((r.get("servo_load") or {}).get(s, {}).get("joints", {}).get(j, {}).get("steps_failed", 0) > 0
                             for s in MO.SIDES for j in WRIST_GRIPPER))
    out["control_steps_accounted"] = int(sum((r.get("servo_load") or {}).get("left", {}).get("steps", 0) for r in rs))
    return out


def infeasible_summary(rs: list[dict]) -> dict:
    by: dict[str, int] = {}
    for r in rs:
        inf = r.get("infeasible")
        if not inf:
            continue
        arms = inf.get("arms") or ({inf.get("arm"): inf.get("stage")} if inf.get("arm") else {})
        key = f"step {inf['step']} {inf['label']}: {inf['reason']}" + (
            " " + ", ".join(f"{a} {s}" for a, s in sorted(arms.items())) if arms else f" {inf.get('segment')}")
        by[key] = by.get(key, 0) + 1
    return dict(sorted(by.items(), key=lambda kv: -kv[1]))


def self_contact_summary(rs: list[dict]) -> dict:
    """The runtime self-contact count over the episodes (selfcheck.SelfContactMonitor): contact steps per arm, per
    segment and per geom pair, the episodes with any, the smallest distance and the largest per-step sweep; the
    contact-only pairs (option (e), decision 048): how many per arm and their smallest distance."""
    sc = [r["self_contacts"] for r in rs if r.get("self_contacts")]
    out: dict = {"episodes": len(sc), "steps": sum(int(x["steps"]) for x in sc),
                 "contact_steps": {s: sum(int(x["contact_steps"][s]) for x in sc) for s in MO.SIDES},
                 "episodes_with_contact": sum(1 for x in sc if any(x["contact_steps"].values())),
                 "by_segment": {}, "by_pair": {}, "min_distance_m": {}, "max_step_sweep_m": {},
                 "pairs_checked": sc[0]["pairs_checked"] if sc else None,
                 "contact_only_pairs_checked": sc[0].get("contact_only_pairs_checked") if sc else None,
                 "min_contact_only_distance_m": {}}
    for x in sc:
        for seg, v in x["contact_steps_by_segment"].items():
            e = out["by_segment"].setdefault(seg, {s: 0 for s in MO.SIDES})
            for s in MO.SIDES:
                e[s] += int(v.get(s, 0))
        for k, v in x["contact_steps_by_pair"].items():
            out["by_pair"][k] = out["by_pair"].get(k, 0) + int(v)
    for s in MO.SIDES:
        d = [x["min_distance_m"][s] for x in sc if x["min_distance_m"].get(s) is not None]
        out["min_distance_m"][s] = min(d) if d else None
        out["max_step_sweep_m"][s] = max([x["max_step_sweep_m"][s] for x in sc] or [0.0])
        c = [x["min_contact_only_distance_m"][s] for x in sc
             if (x.get("min_contact_only_distance_m") or {}).get(s) is not None]
        out["min_contact_only_distance_m"][s] = min(c) if c else None
    return out


def pinch_summary(rs: list[dict]) -> dict:
    """Connor's pinch rule over the episodes (pinch.PinchRuleMonitor, decision 048): per finger and segment the steps
    with a tip contact, those allowed (inside the window, within 3 mm and 5 mm) and each violation kind, summed over
    arms, steps and episodes (between steps too); per acting arm and step the window, the largest depth and drift (the
    moving finger's across its closing direction, Connor's answer A) and stroke, and which violation kinds it had;
    the grasps that caught cloth; the jaw's planned close and release times and its commanded and executed speeds."""
    from training.executor import pinch as PR

    pr = [r["pinch_rule"] for r in rs if r.get("pinch_rule")]
    out: dict = {"episodes": len(pr), "episodes_ok": sum(1 for x in pr if x["ok"]),
                 "violation_steps": sum(int(x["violation_steps"]) for x in pr),
                 "kinds": {k: sum(int(x["kinds"][k]) for x in pr) for k in PR.KINDS}, "by_finger_segment": {},
                 "by_side_finger_segment": {}, "arm_steps": 0, "arm_steps_ok": 0, "windows_opened": 0,
                 "lifted_off": 0, "max_depth_m": {f: None for f in PR.FINGERS}, "max_drift_m": {f: 0.0 for f in PR.FINGERS},
                 "drift_m": {f: [] for f in PR.FINGERS}, "depth_m": {f: [] for f in PR.FINGERS},
                 "max_stroke_m": {PR.MOVING_FINGER: 0.0}, "stroke_m": {PR.MOVING_FINGER: []},
                 "arm_steps_with_kind": {k: 0 for k in PR.KINDS}, "retouches": 0, "arm_steps_with_retouch": 0}

    def add(dst: dict, src: dict) -> None:
        for k, v in src.items():
            dst[k] = dst.get(k, 0) + int(v)

    for x in pr:
        for blk in [*x["steps"], x["between_steps"]]:
            for side, fingers in blk["by_finger_segment"].items():
                for f, segs in fingers.items():
                    for seg, c in segs.items():
                        add(out["by_finger_segment"].setdefault(f, {}).setdefault(seg, {}), c)
                        add(out["by_side_finger_segment"].setdefault(side, {}).setdefault(f, {}).setdefault(seg, {}), c)
        for blk in x["steps"]:
            for side, a in blk["arms"].items():
                if not a["acting"]:
                    continue
                out["arm_steps"] += 1
                out["arm_steps_ok"] += int(a["violation_steps"] == 0)
                for k in PR.KINDS:
                    out["arm_steps_with_kind"][k] += int(a["kinds"][k] > 0)
                st = (a.get("max_stroke_m") or {}).get(PR.MOVING_FINGER)
                if st is not None and a["finger_touchdown"][PR.MOVING_FINGER] is not None:
                    out["stroke_m"][PR.MOVING_FINGER].append(st)
                    out["max_stroke_m"][PR.MOVING_FINGER] = max(out["max_stroke_m"][PR.MOVING_FINGER], st)
                out["windows_opened"] += int(a["touchdown"] is not None)
                out["lifted_off"] += int(a["liftoff"] is not None)
                out["retouches"] += int(a.get("retouches", 0))  # decision 051's lift-off reading
                out["arm_steps_with_retouch"] += int(a.get("retouches", 0) > 0)
                for f in PR.FINGERS:
                    d, dr = a["max_depth_m"][f], a["max_drift_m"][f]
                    if d is not None:
                        out["depth_m"][f].append(d)
                        out["max_depth_m"][f] = d if out["max_depth_m"][f] is None else max(out["max_depth_m"][f], d)
                    if a["finger_touchdown"][f] is not None:
                        out["drift_m"][f].append(dr)
                    out["max_drift_m"][f] = max(out["max_drift_m"][f], dr)
    held = [(h, s) for r in rs for st in r.get("steps", []) for s, h in st.get("held", {}).items()]
    out["grasps"] = {"closed": len(held), "caught_cloth": sum(1 for h, _ in held if h > 0),
                     "by_arm": {s: {"closed": sum(1 for _, x in held if x == s),
                                    "caught_cloth": sum(1 for h, x in held if x == s and h > 0)} for s in MO.SIDES}}
    segs = [sg for r in rs for st in r.get("steps", []) for sg in st.get("plan", {}).get("segments", [])]
    step_s = rs[0].get("scene_info", {}).get("timestep", 0.005) if rs else 0.005
    out["jaw"] = {"cap_m_s": MO.grip_speed_m_s(),
                  "close_planned_s": sorted({sg["duration_s"] for sg in segs if sg["name"] == "close"}),
                  "release_planned_s": sorted({sg["duration_s"] for sg in segs if sg["name"] == "release"}),
                  "close_run_s": sorted({round(math.ceil(sg["duration_s"] / step_s - 1e-9) * step_s, 4) for sg in segs
                                         if sg["name"] == "close"}),
                  "commanded_max_m_s": {}, "executed_max_m_s": {}}
    for r in rs:
        js = r.get("jaw_speed") or {}
        for key in ("commanded_max_m_s", "executed_max_m_s"):
            for seg, v in (js.get(key) or {}).items():
                e = out["jaw"][key].setdefault(seg, 0.0)
                out["jaw"][key][seg] = max(e, *v.values())
    return out


def summarize(rs: list[dict], wall_s: float, processes: int) -> dict:
    out = xr.summarize(rs, wall_s, processes)
    fails = {k: 0 for k in FAILURE_REASONS}
    for r in rs:
        f = r.get("failure")
        if f:
            fails[f] = fails.get(f, 0) + 1
    rss = [float(r["maxrss_mb"]) for r in rs if "maxrss_mb" in r]
    walls = [float(r["task_wall_s"]) for r in rs if "task_wall_s" in r]
    out.update({
        "failure_reasons": fails, "infeasible": infeasible_summary(rs), "servo_load": servo_summary(rs),
        "self_contacts": self_contact_summary(rs), "pinch_rule": pinch_summary(rs),
        # decision 051's re-count: the same contacts under the earlier lift-off reading (decision 048's answer A)
        "pinch_rule_answer_a_liftoff": pinch_summary([{**r, "pinch_rule": r["pinch_rule_answer_a_liftoff"]} for r in rs
                                                      if r.get("pinch_rule_answer_a_liftoff")]),
        "contacts": {k: sum(int((r.get("contacts") or {}).get(k, 0)) for r in rs)
                     for k in ("arm_arm_steps", "arm_table_nonfinger_steps", "finger_table_steps", "arm_platform_steps")},
        "contact_episodes": {k: sum(1 for r in rs if (r.get("contacts") or {}).get(k, 0) > 0)
                             for k in ("arm_arm_steps", "arm_table_nonfinger_steps", "arm_platform_steps")},
        "joint_limit_hit_episodes": sum(1 for r in rs if any((r.get("joint_limit_hit_steps") or {}).values())),
        "arm_cloth_passthrough_max_vertices": max([int((r.get("arm_cloth_passthrough") or {}).get("max_vertices", 0))
                                                   for r in rs] or [0]),
        "wall_per_episode_s": {"mean": float(np.mean(walls)) if walls else None, "max": max(walls) if walls else None},
        "plan_wall_s_mean": float(np.mean([r["plan_wall_s"] for r in rs if "plan_wall_s" in r])) if rs else None,
        "maxrss_mb": {"max": max(rss) if rss else None, "mean": float(np.mean(rss)) if rss else None},
        "sim_time_s_mean": float(np.mean([r["sim_time_s"] for r in rs if "sim_time_s" in r])) if rs else None,
        "executed_steps": sum(len(r.get("steps", [])) for r in rs),
        "held_vertices": [h for r in rs for s in r.get("steps", []) for h in s.get("held", {}).values()],
    })
    return out


def _load_episodes(run_id: str) -> list[dict]:
    for base in (REPO_ROOT / "runs" / run_id, fr.raw_runs() / run_id):
        p = base / "episodes.jsonl"
        if p.exists():
            return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    raise FileNotFoundError(f"no episodes.jsonl for run {run_id}")


def paired(rs: list[dict], floating_run: str) -> dict:
    """Seed-by-seed against a floating-gripper run of expert v1 (success both, floating only, full-arm only, neither)."""
    fl = {int(r["seed"]): r for r in _load_episodes(floating_run)}
    both = fo = ao = nei = 0
    rows = []
    for r in rs:
        f = fl.get(int(r["seed"]))
        if f is None:
            continue
        a_ok, f_ok = bool(r["metric"].get("success")), bool(f["metric"].get("success"))
        both += a_ok and f_ok
        fo += f_ok and not a_ok
        ao += a_ok and not f_ok
        nei += not (a_ok or f_ok)
        rows.append({"seed": int(r["seed"]), "floating": f_ok, "full_arm": a_ok, "failure": r.get("failure"),
                     "floating_steps": f.get("steps_taken"), "full_arm_steps": r.get("steps_taken")})
    n = len(rows)
    diff = (both + ao - (both + fo)) / n if n else None
    return {"floating_run": floating_run, "pairs": n, "both": both, "floating_only": fo, "full_arm_only": ao,
            "neither": nei, "floating_success": both + fo, "full_arm_success": both + ao, "difference": diff,
            "difference_note": "full-arm minus floating success rate on the same seeds", "rows": rows}


def _line(rec0: dict, *a) -> dict:
    """xr._registry_line with the commit fields taken when the run started (the code that ran), not when it ended."""
    line = xr._registry_line(*a)
    line.update(rec0)
    return line


def scene_record(timestep: float) -> dict:
    """The full-arm scene's own parameters (decision 045, option 9), in every run's config so its hash tracks them."""
    from training.executor import scene as S

    return {"flex_omega_dt": S.FLEX_OMEGA_DT,
            "flexure_params": {st: S.flexure_params(st, timestep) for _, st, _ in S.FLEXURES}}


def cmd_sim(args) -> int:
    seeds = parse_seeds(args.seeds)
    rec0 = fr.record_fields()
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + f"-D-{args.slug}"
    out = REPO_ROOT / "runs" / run_id
    import mujoco

    from training.executor import jaw as J

    cfg = {"stage": "executor-exercise" if args.exercise else "executor-v1", "cloth": CLOTH,
           "cloth_record": sweep.candidate_record(CLOTH), "planner": PlannerConfig().to_dict(), "planner_commit": V1_COMMIT,
           "planner_blobs": planner_blobs(), "seeds": xr.spans(seeds), "tuck": True,
           "grasp_noise": args.noise, "grasp_noise_ranges": {"miss": list(MISS_RATE_RANGE), "slip": list(SLIP_RATE_RANGE)}
           if args.noise == "on" else None, "material": "nominal",
           "tier1_zone": {"pos_range_m": sf.TIER1_POS_RANGE_M, "yaw_range_rad": sf.TIER1_YAW_RANGE_RAD, "decision": "020"},
           "rig": "models/rig-cloth/rig.json (decision 031's cloth gripper)", "jaw_volume": J.cloth_jaw().to_dict(),
           "motion": MO.config(), "grasp_check": "stub (spec 7 TODO, not claimed)", "max_steps": MAX_STEPS,
           "metric": fold_metric.MetricParams().to_dict(), "processes": args.processes, "mujoco": mujoco.__version__,
           "exercise": bool(args.exercise), "scene": scene_record(sweep.candidate(CLOTH)[0].timestep)}
    power = {"start": sweep.power_state()}
    rs, wall = run(seeds, args.noise, args.exercise, args.processes, out)
    power["end"] = sweep.power_state()
    summary = summarize(rs, wall, args.processes)
    if args.paired:
        summary["paired"] = paired(rs, args.paired)
    (out / "summary.json").write_text(json.dumps({"run_id": run_id, "config": cfg, "summary": summary, "wall_s": wall,
                                                  "power": power}, indent=1, default=float) + "\n")
    print(json.dumps({k: summary.get(k) for k in ("success", "success_wilson95", "failure_reasons", "infeasible",
                                                  "wall_per_episode_s", "episodes_per_hour_measured", "maxrss_mb")},
                     indent=1, default=float))
    if args.no_record:
        return 0
    what = "executor exercise (unscored)" if args.exercise else "expert v1 through the full-arm executor"
    notes = args.notes or (f"Decision 045: {what}, training cloth {CLOTH}, rig-cloth arms, {len(seeds)} training seeds, "
                           f"grasp noise {args.noise}, {args.processes} processes. Not a gate run. Planner unchanged "
                           f"(ea36b97). No robot-sim code runs; robot_sim_commit is the lock's.")
    fr._append_registry(_line(rec0, run_id, now, cfg, seeds, wall, power, summary,
                              [f"runs/{run_id}/episodes.jsonl", f"runs/{run_id}/summary.json",
                               f"../bimanual-fold-raw/runs/{run_id}/"], notes, args.supersedes))
    fr._copy_raw(out, run_id)
    print(f"wrote runs/{run_id}/, registry line {run_id}")
    return 0


# ---------------------------------------------------------------------------
# Audit: v1's floating-run steps, arm by arm, through the executor's planning (no cloth)
# ---------------------------------------------------------------------------

def _role(label: str, side: str, action: dict) -> str:
    base = label.split(":")[0]
    if base in ("left_side", "right_side"):
        own = "left" if base == "left_side" else "right"
        return "own (sleeve)" if side == own else "other (hem corner)"
    if base == "hem_up":
        return "hem corner (own side)"
    return base


def _base_xy(side: str) -> np.ndarray:
    from training.executor.scene import load_manifest

    return np.array(next(r["basePosition"] for r in load_manifest()["robots"] if r["id"] == side)[:2])


def _audit_task(args: tuple) -> list[dict]:
    run_id, seed, steps, yaw_probe = args if len(args) == 4 else (*args, ())
    if "ex" not in _KIN:
        cfg, script = sweep.candidate(CLOTH)
        from training.executor.scene import park_q

        _KIN["ex"] = MO.Executor(script, park_q(), sf.max_carry_distance(cfg, script))
    ex = _KIN["ex"]
    out = []
    for k, st in enumerate(steps):
        a = st["action"]
        if a is None:  # a step the --labels filter left out
            continue
        for side, arm in a["arms"].items():
            if not arm["act"]:
                continue
            t = time.perf_counter()
            n_self = ex.self_rejections
            res = ex.arm_plan(side, arm["pick"], arm["place"], arm["yaw"], arm["lift"])
            n_self = ex.self_rejections - n_self
            ok = not isinstance(res, dict)
            base = _base_xy(side)
            probe = None
            if yaw_probe and not ok and res["stage"] == "pick":
                probe = {str(o): bool(ex._pick_candidates(side, arm["pick"], arm["yaw"] + math.radians(o))[0])
                         for o in yaw_probe}
            out.append({"run": run_id, "seed": seed, "step": k + 1, "label": a["label"], "arm": side,
                        "role": _role(a["label"], side, a), "ok": ok, "stage": None if ok else res["stage"],
                        "reason": None if ok else res["reason"], "pinch_kind": None if ok else res.get("kind"),
                        "pick_from_base_m": float(np.linalg.norm(np.asarray(arm["pick"]) - base)),
                        "place_from_base_m": float(np.linalg.norm(np.asarray(arm["place"]) - base)),
                        "lift_m": float(arm["lift"]), "pick_tilt_deg": res.tilt_deg if ok else None,
                        "place_tilt_deg": res.place_tilt_deg if ok else None,
                        "place_yaw_offset_deg": res.place_yaw_offset_deg if ok else None,
                        "carry_via": res.carry_via if ok else None, "wall_s": time.perf_counter() - t,
                        **({"yaw_probe": probe} if yaw_probe else {}), "self_rejections": n_self})
    return out


def _yaw_probe_summary(rows: list[dict], offsets: list[float]) -> dict:
    """The arm parts that fail at the pick at v1's yaw, and how many have a pick at each turned yaw (and at any)."""
    probed = [r for r in rows if r.get("yaw_probe") is not None]
    out = {"offsets_deg": offsets, "failing_at_pick": len(probed),
           "feasible_at_some_offset": sum(any(r["yaw_probe"].values()) for r in probed),
           "feasible_by_offset_deg": {str(o): sum(r["yaw_probe"][str(o)] for r in probed) for o in offsets},
           "by_label": {}}
    for r in probed:
        e = out["by_label"].setdefault(r["label"].split(":")[0], {"failing_at_pick": 0, "feasible_at_some_offset": 0})
        e["failing_at_pick"] += 1
        e["feasible_at_some_offset"] += int(any(r["yaw_probe"].values()))
    return out


def cmd_audit(args) -> int:
    runs = args.runs.split(",")
    rec0 = fr.record_fields()
    only = set(parse_seeds(args.seeds)) if args.seeds else None
    labels = set(args.labels.split(",")) if args.labels else None
    yaw_probe = [float(x) for x in args.yaw_probe.split(",")] if args.yaw_probe else []
    tasks = []
    for rid in runs:
        for r in _load_episodes(rid):
            if only is not None and int(r["seed"]) not in only:
                continue
            if check_seeds([int(r["seed"])]) and r.get("steps"):
                acts = [{"action": s["action"] if labels is None or s["action"]["label"].split(":")[0] in labels
                         else None} for s in r["steps"]]
                tasks.append((rid, int(r["seed"]), acts, tuple(yaw_probe)))
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + f"-D-{args.slug}"
    out = REPO_ROOT / "runs" / run_id
    out.mkdir(parents=True, exist_ok=True)
    power = {"start": sweep.power_state()}
    t0 = time.perf_counter()
    rows: list[dict] = []
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.processes, maxtasksperchild=20) as pool:
        for k, part in enumerate(pool.imap_unordered(_audit_task, tasks, chunksize=1)):
            rows += part
            print(f"[{k + 1}/{len(tasks)}] {part[0]['run'] if part else ''} seed {part[0]['seed'] if part else ''}", flush=True)
    wall = time.perf_counter() - t0
    power["end"] = sweep.power_state()
    rows.sort(key=lambda r: (r["run"], r["seed"], r["step"], r["arm"]))
    (out / "arms.jsonl").write_text("".join(json.dumps(r, default=float) + "\n" for r in rows))
    summ: dict = {"arm_parts": len(rows), "ok": sum(r["ok"] for r in rows), "by_role": {}, "first_steps": {},
                  "self_check": {"parts_failing_at_stage_self": sum(1 for r in rows if r.get("stage") == "self"),
                                 "parts_with_a_self_rejection": sum(1 for r in rows if r.get("self_rejections")),
                                 "planned_parts_with_a_self_rejection": sum(1 for r in rows
                                                                            if r["ok"] and r.get("self_rejections")),
                                 "paths_rejected_for_self": sum(int(r.get("self_rejections", 0)) for r in rows)}}
    for r in rows:
        e = summ["by_role"].setdefault(f"{r['label'].split(':')[0]} / {r['role']} / {r['arm']}",
                                       {"n": 0, "ok": 0, "stage": {}, "pick_from_base_m": [], "place_from_base_m": []})
        e["n"] += 1
        e["ok"] += int(r["ok"])
        if not r["ok"]:
            key = f"pinch_rule:{r['stage']}" if r.get("reason") == "pinch_rule" else r["stage"]
            e["stage"][key] = e["stage"].get(key, 0) + 1
        e["pick_from_base_m"].append(r["pick_from_base_m"])
        e["place_from_base_m"].append(r["place_from_base_m"])
    for e in summ["by_role"].values():
        for k in ("pick_from_base_m", "place_from_base_m"):
            v = np.array(e[k])
            e[k] = {"min": float(v.min()), "median": float(np.median(v)), "max": float(v.max())}
    refused = [r for r in rows if r.get("reason") == "pinch_rule"]
    summ["pinch_rule"] = {"parts_refused": len(refused),
                          "by_stage_kind": {k: sum(1 for r in refused if f"{r['stage']} {r['pinch_kind']}" == k)
                                            for k in sorted({f"{r['stage']} {r['pinch_kind']}" for r in refused})},
                          "planned_pick_tilt_deg": {str(t): sum(1 for r in rows if r["ok"] and r["pick_tilt_deg"] == t)
                                                    for t in sorted({r["pick_tilt_deg"] for r in rows if r["ok"]})}}
    steps: dict = {}
    for r in rows:
        steps.setdefault((r["run"], r["seed"], r["step"]), []).append(r["ok"])
    summ["steps"] = len(steps)
    summ["steps_all_arms_ok"] = sum(all(v) for v in steps.values())
    first = {(k[0], k[1]): all(v) for k, v in steps.items() if k[2] == 1}
    summ["first_steps"] = {"n": len(first), "all_arms_ok": sum(first.values())}
    if yaw_probe:
        summ["yaw_probe"] = _yaw_probe_summary(rows, yaw_probe)
    cfg = {"stage": "executor-audit", "runs": runs, "planner_commit": V1_COMMIT, "planner_blobs": planner_blobs(),
           "motion": MO.config(), "processes": args.processes,
           **({"seeds_only": xr.spans(sorted(only))} if only is not None else {}),
           **({"labels": sorted(labels)} if labels else {}), **({"yaw_probe_deg": yaw_probe} if yaw_probe else {})}
    (out / "summary.json").write_text(json.dumps({"run_id": run_id, "config": cfg, "summary": summ, "wall_s": wall,
                                                  "power": power}, indent=1, default=float) + "\n")
    print(json.dumps(summ, indent=1, default=float))
    if args.no_record:
        return 0
    seeds = sorted({r["seed"] for r in rows})
    notes = args.notes or (
        f"Decision 045: every step expert v1 took in floating-gripper runs {', '.join(runs)} planned arm by arm by the "
        "full-arm executor (grasp-pose search, IK paths, single-arm table and self check; no cloth, no physics, no "
        "two-arm check). Not a gate run.")
    if only is not None or labels or yaw_probe:
        notes += (f" Restricted to seeds {xr.spans(sorted(only)) if only is not None else 'all'}, labels "
                  f"{sorted(labels) if labels else 'all'}; yaw probe {yaw_probe or 'off'} (deg): each arm part failing at "
                  "the pick at v1's yaw is searched again at v1's yaw plus each offset.")
    fr._append_registry(_line(rec0, run_id, now, cfg, seeds, wall, power, summ,
                              [f"runs/{run_id}/arms.jsonl", f"runs/{run_id}/summary.json",
                               f"../bimanual-fold-raw/runs/{run_id}/"], notes, args.supersedes))
    fr._copy_raw(out, run_id)
    print(f"wrote runs/{run_id}/, registry line {run_id}")
    return 0


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------

# Two free cameras that show both arms whole (training/cloth/render.py's top view looks down through the camera
# platform's boom and its 3/4 view cuts the parked arms): (lookat, distance, azimuth, elevation), chosen for this item.
ARM_VIEWS = {"front": ((0.0, 0.05, 0.22), 1.75, 90.0, -32.0), "threequarter": ((0.0, 0.0, 0.2), 1.6, 60.0, -38.0)}
ARM_VIEW_CAPTIONS = {"front": "Front view, both arms", "threequarter": "3/4 view, both arms"}


def cmd_render(args) -> int:
    """Re-run one episode (or exercise) with a frame recorder and render it from training/cloth/render.py's two views
    with the arms' CAD meshes: raw frames and MP4s to ../bimanual-fold-raw/runs/<run_id>/, curated 640 x 480 MP4s and
    final stills to media/clips/ with manifest rows, one registry line. With --source-run the episode must reproduce
    that run's record for the seed (failure, steps, infeasible step)."""
    import csv

    os.environ.setdefault("MUJOCO_GL", "cgl")
    from training.cloth import render as rd
    from training.executor.scene import build_arm_scene

    [seed] = check_seeds([args.seed])
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + f"-D-{args.slug}"
    rec = rec0 = fr.record_fields()
    raw_root = fr._raw_root()
    raw = (raw_root / "runs" / run_id) if raw_root is not None else REPO_ROOT / "runs" / run_id
    recorder = sf.EpisodeRecorder(every=args.every)
    power = {"start": sweep.power_state()}
    t0 = time.perf_counter()
    r = episode(seed, args.noise, args.exercise, recorder=recorder)
    cfg, _ = sweep.candidate(CLOTH)
    mesh = sf.seeded_garment(seed, mesh_config=sweep.candidate_mesh(CLOTH))
    scene = build_arm_scene(mesh, cfg, cad_visuals=True)
    fps = 1.0 / (args.every * cfg.timestep)
    source = None
    if args.source_run:
        src = next((e for e in _load_episodes(args.source_run) if int(e["seed"]) == seed), None)
        if src is None:
            raise SystemExit(f"seed {seed} is not in run {args.source_run}")
        same = (src.get("failure") == r.get("failure") and src.get("steps_taken") == r.get("steps_taken")
                and (src.get("infeasible") or {}).get("arms") == (r.get("infeasible") or {}).get("arms")
                and [len(s.get("held", {})) for s in src["steps"]] == [len(s.get("held", {})) for s in r["steps"]])
        source = {"run": args.source_run, "failure": src.get("failure"), "steps_taken": src.get("steps_taken"),
                  "reproduced": same}
        print(json.dumps({"source": source}))
    held = [h for s in r["steps"] for h in s.get("held", {}).values()]
    verdict = (f"seed {seed}: executor exercise, arms {r.get('exercise_arms')}, held {held} vertices" if args.exercise else
               f"seed {seed}: {'success' if r['metric'].get('success') else 'fail'} ({r.get('failure')}), "
               f"{r.get('steps_taken')} steps executed")
    title = ("Executor exercise, full arms, training cloth" if args.exercise else
             "Expert v1 through the full-arm executor, training cloth")
    clips = REPO_ROOT / "media" / "clips"
    media = []
    for view, cam in ARM_VIEWS.items():  # registered in this process only; training/cloth/render.py is not changed
        rd.VIEWS.setdefault(view, cam)
        rd.CAPTION.setdefault(view, ARM_VIEW_CAPTIONS[view])
    for view in ARM_VIEWS:
        n = rd.write_view(scene.cloth, recorder.frames, view, title, fps, raw, clips, name=args.clip_name)
        media += [(f"../bimanual-fold-raw/runs/{run_id}/{args.clip_name}-{view}.mp4", view,
                   f"{rd.CAPTION[view]}: {args.what}, {verdict} (raw 1280x960, {fps:.1f} fps, real time)"),
                  (f"../bimanual-fold-raw/runs/{run_id}/frames/{view}/", view,
                   f"{rd.CAPTION[view]}: raw PNG frames of the {args.what} ({n} frames)"),
                  (f"media/clips/{args.clip_name}-{view}.mp4", view,
                   f"{rd.CAPTION[view]}: {args.what}, {verdict} (640x480, {fps:.1f} fps, real time)"),
                  (f"media/clips/{args.clip_name}-{view}-final.png", view,
                   f"{rd.CAPTION[view]}: final state of the {args.what}, {verdict} (640x480 still)")]
    wall = time.perf_counter() - t0
    power["end"] = sweep.power_state()
    r.pop("grasp_log", None)
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "episode.json").write_text(json.dumps({"seed": seed, "result": r}, indent=1, default=float) + "\n")
    with (REPO_ROOT / "media" / "manifest.csv").open("a", newline="") as f:
        w = csv.writer(f)
        for path, view, caption in media:
            cam = f"native {ARM_VIEW_CAPTIONS[view]} (lookat, distance, azimuth, elevation = {ARM_VIEWS[view]})"
            w.writerow([path, now.date().isoformat(), run_id, rec["bimanual_fold_commit"], rec["robot_sim_commit"],
                        f"full-arm executor (decision 045), rig-cloth arms, training cloth {CLOTH}", cam, caption])
    conf = {"stage": "executor-render", "cloth": CLOTH, "planner_commit": V1_COMMIT, "seed": seed, "grasp_noise": args.noise,
            "exercise": bool(args.exercise), "every": args.every, "fps": fps, "source_run": args.source_run,
            "clip_name": args.clip_name, "what": args.what, "source": source, "scene": scene_record(cfg.timestep)}
    metrics = {"metric": r["metric"], "failure": r.get("failure"), "steps_taken": r.get("steps_taken"),
               "infeasible": r.get("infeasible"), "exercise_arms": r.get("exercise_arms"), "held": held,
               "frames": len(recorder.frames)}
    line = _line(rec0, run_id, now, conf, [seed], wall, power, metrics,
                 [f"../bimanual-fold-raw/runs/{run_id}/episode.json"],
                 f"Decision 045: native renders of the {args.what} (seed {seed}). No robot-sim code runs; "
                 "robot_sim_commit is the lock's.", args.supersedes)
    line["media"] = [p for p, *_ in media]
    fr._append_registry(line)
    print(f"wrote {raw}, media/clips/{args.clip_name}-*, registry line {run_id}: {verdict}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m training.executor.run")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sim")
    s.add_argument("--seeds", required=True)
    s.add_argument("--noise", choices=("off", "on"), default="off")
    s.add_argument("--slug", default="executor-v1")
    s.add_argument("--processes", type=int, default=10)
    s.add_argument("--exercise", action="store_true")
    s.add_argument("--paired", default=None)
    s.add_argument("--notes", default=None)
    s.add_argument("--no-record", action="store_true")
    s.add_argument("--supersedes", default=None)
    a = sub.add_parser("audit")
    a.add_argument("--runs", required=True)
    a.add_argument("--seeds", default=None, help="only these training seeds (as for sim)")
    a.add_argument("--labels", default=None, help="only steps with these labels (before any ':'), comma-separated")
    a.add_argument("--yaw-probe", default=None, help="yaw offsets (deg) to retry failing picks at, comma-separated")
    a.add_argument("--slug", default="executor-audit")
    a.add_argument("--no-record", action="store_true")
    a.add_argument("--processes", type=int, default=10)
    a.add_argument("--supersedes", default=None)
    a.add_argument("--notes", default=None)
    r = sub.add_parser("render")
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--noise", choices=("off", "on"), default="off")
    r.add_argument("--exercise", action="store_true")
    r.add_argument("--slug", default="executor-render")
    r.add_argument("--clip-name", required=True)
    r.add_argument("--what", required=True)
    r.add_argument("--source-run", default=None)
    r.add_argument("--every", type=int, default=6)
    r.add_argument("--supersedes", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "audit" and not 1 <= args.processes <= sweep.MAX_PROCESSES:
        raise SystemExit(f"processes must be 1 to {sweep.MAX_PROCESSES}")
    return {"sim": cmd_sim, "audit": cmd_audit, "render": cmd_render}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
