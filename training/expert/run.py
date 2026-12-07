"""Expert v1 runs on training seeds: ideal kinematic folds of the fold-sequence candidates, and simulated episodes.

    python -m training.expert.run ideal --seeds 1000:1050,7000:7200          # every candidate, no physics
    python -m training.expert.run sim --sequence band --seeds 1000:1050 --slug expert-dev
    python -m training.expert.run sim --sequence band --seeds 7000:7200 --noise on --slug expert-confirm

`sim` runs the expert (training/expert/planner.py) with floating grippers on the training cloth
(`sweep.TRAINING_CLOTH`, emp256_m0.5_2k_mu_mem256, Connor's 5 Dec 2026 choice, decision 037) for each seed: the
seed's garment, tuck, wrinkles and Tier-1 start (decision 027, decision 020's zone), decision 028's gripper timing,
spec 6's grasp miss and slip randomization off or on (`--noise on`: per-episode rates drawn from grasp.py's PRIOR
ranges, as sweep.py's final stage draws them), and nominal material or decision 026's per-seed draws
(`--material randomized`: gate_b.sample_material, the Gate B sampler). Each run writes runs/<run_id>/episodes.jsonl,
summary.json and traj/<seed>.npz (the cloth after the start settle, after every step and after the final settle),
copies them to ../bimanual-fold-raw/runs/<run_id>/ and appends one registry line (kind "study", phase D, no gate).

Seeds: training-range only (training.seeds.training_seed), and never Gate B's 20000-21999, which the Gate B re-run on
this cloth uses (`GATE_B_RANGE`): both are refused before anything runs.

Memory: every array is sized by the mesh (about 2,000 vertices), the step limit (12) or fold_metric's raster (sized by
the table, the flat footprint and the target). At most 10 worker processes (sweep.MAX_PROCESSES).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import multiprocessing as mp
import os
import shutil
import time
import traceback
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from training.cloth import fold_rate as fr
from training.cloth import scripted_fold as sf
from training.cloth import sweep
from training.cloth.grasp import MISS_RATE_RANGE, SLIP_RATE_RANGE, GraspNoise
from training.cloth.scene import SceneConfig, config_hash, with_overrides
from training.eval import fold_metric
from training.expert.episode import FOLD_NAMES, run_expert_episode
from training.expert.planner import SEQUENCES, PlannerConfig
from training.expert.primitive import MAX_STEPS
from training.seeds import training_seed

REPO_ROOT = Path(__file__).resolve().parents[2]
CLOTH = sweep.TRAINING_CLOTH  # Connor, 5 Dec 2026 (decision 037)
GATE_B_RANGE = (20000, 22000)  # Gate B's paired seeds, in use by the Gate B re-run on this cloth: never run here
RULED = {"sleeves": 0.01, "left_side": 0.01, "right_side": 0.01, "hem_up": 0.02, "final": 0.02}  # Connor, 5 Dec 2026
FABRIC_THICKNESS_M = fr.FABRIC_THICKNESS_M


def check_seeds(seeds: list[int]) -> list[int]:
    """Training-range seeds outside Gate B's paired range, as ints; anything else raises before a run starts."""
    out = []
    for s in seeds:
        s = training_seed(s)
        if GATE_B_RANGE[0] <= s < GATE_B_RANGE[1]:
            raise ValueError(f"seed {s} is one of Gate B's paired seeds {GATE_B_RANGE[0]}-{GATE_B_RANGE[1] - 1}: not here")
        out.append(s)
    return out


def parse_seeds(text: str) -> list[int]:
    """'1000:1050,7000:7200' -> [1000, ..., 1049, 7000, ..., 7199] (half-open spans), checked."""
    seeds: list[int] = []
    for part in text.split(","):
        a, b = (int(v) for v in part.split(":"))
        seeds.extend(range(a, b))
    return check_seeds(seeds)


def spans(seeds: list[int]) -> list[list[int]]:
    """Seeds as half-open [lo, hi) spans, for the registry's seeds field."""
    out: list[list[int]] = []
    for s in sorted(seeds):
        if out and s == out[-1][1]:
            out[-1][1] = s + 1
        else:
            out.append([s, s + 1])
    return out


def registry_seeds(seeds: list[int]) -> dict | list[int]:
    """The registry's seeds field: {"range": [lo, hi]} for one span, else the explicit sorted list (the two forms
    experiments/README.md names, and the ones tests/test_gate_b.py's freshness check reads)."""
    sp = spans(seeds)
    return {"range": sp[0]} if len(sp) == 1 else sorted(int(s) for s in seeds)


def planner_config(sequence: str, overrides: str | None) -> PlannerConfig:
    """PlannerConfig for a sequence, with 'key=value,...' overrides (typed by the field's default)."""
    p = PlannerConfig(sequence=sequence)
    if overrides:
        kw = {}
        for item in overrides.split(","):
            k, v = item.split("=")
            cur = getattr(p, k)
            kw[k] = (v.lower() in ("1", "true", "yes")) if isinstance(cur, bool) else type(cur)(v)
        p = replace(p, **kw)
    p.validate()
    return p


def episode_scene(seed: int, material: str) -> tuple[SceneConfig, dict | None]:
    cfg, _ = sweep.candidate(CLOTH)
    if material == "nominal":
        return cfg, None
    if material == "randomized":
        from training.cloth import gate_b

        mat = gate_b.sample_material(seed)
        return with_overrides(cfg, **{gate_b.MATERIAL_KEYS[k]: v for k, v in mat.items()}), mat
    raise ValueError(f"material must be nominal or randomized, got {material!r}")


def expert_episode(seed: int, pcfg: PlannerConfig, noise: str = "off", material: str = "nominal",
                   boundaries: list | None = None, recorder: sf.EpisodeRecorder | None = None) -> dict:
    """One expert episode on the training cloth for a training seed (garment, start, noise draws from the seed)."""
    check_seeds([seed])
    cfg, mat = episode_scene(seed, material)
    _, script = sweep.candidate(CLOTH)
    mesh = sf.seeded_garment(seed, mesh_config=sweep.candidate_mesh(CLOTH))
    rng = sf.episode_rng(seed)
    gn = sf.sample_noise(rng, MISS_RATE_RANGE, SLIP_RATE_RANGE) if noise == "on" else GraspNoise()
    r = run_expert_episode(mesh, cfg, pcfg, script, gn, rng, recorder=recorder, boundaries=boundaries)
    r.update({"seed": int(seed), "tuck": mesh.meta.get("tuck"), "tier1": mesh.meta["tier1"],
              "size_scale": mesh.meta.get("size_scale"), "n_vertices": mesh.n_vertices, "material": mat})
    return r


def _task(args: tuple) -> dict:
    seed, pdict, noise, material, out = args
    pcfg = PlannerConfig(**pdict)
    t0 = time.perf_counter()
    b: list = []
    try:
        r = expert_episode(seed, pcfg, noise, material, boundaries=b)
        r.pop("grasp_log", None)
        r["error"] = None
        d = Path(out) / "traj"
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / f"{seed}.npz", labels=np.array([n for n, _ in b]),
                            positions=np.stack([p for _, p in b]) if b else np.zeros((0, 0, 3), np.float32))
    except Exception as e:  # a crash is a result too (kept and counted)
        r = {"seed": seed, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-2000:], "ok": False,
             "finite": False, "metric": {"success": False}, "steps": []}
    r["task_wall_s"] = time.perf_counter() - t0
    r["pid"] = os.getpid()
    return r


def run(seeds: list[int], pcfg: PlannerConfig, noise: str, material: str, processes: int, out: Path) -> tuple[list[dict], float]:
    if not 1 <= int(processes) <= sweep.MAX_PROCESSES:
        raise ValueError(f"processes must be 1 to {sweep.MAX_PROCESSES} (memory rule since 2 Dec 2026), got {processes}")
    seeds = check_seeds(seeds)
    out.mkdir(parents=True, exist_ok=True)
    tasks = [(s, pcfg.to_dict(), noise, material, str(out)) for s in seeds]
    t0 = time.perf_counter()
    rs: list[dict] = []
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=processes, maxtasksperchild=8) as pool, (out / "episodes.jsonl").open("w") as f:
        for r in pool.imap_unordered(_task, tasks, chunksize=1):
            rs.append(r)
            f.write(json.dumps(r, default=float, separators=(",", ":")) + "\n")
            f.flush()
            m = r.get("metric", {})
            print(f"[{len(rs)}/{len(tasks)}] seed {r['seed']} success={m.get('success')} iou={m.get('iou')} "
                  f"steps={r.get('steps_taken')} done={r.get('done')} err={r.get('error')} wall={r['task_wall_s']:.0f}s", flush=True)
    return sorted(rs, key=lambda r: r["seed"]), time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

def _tuck_target(r: dict) -> str | None:
    t = r.get("tuck")
    return t.get("target") if isinstance(t, dict) else None


def layering_summary(rs: list[dict]) -> dict:
    """After each fold (the state when the planner moved past it) and at the end: the mean fraction of vertices inside
    another layer, the episodes at or over 1% and 2%, and whether the mean meets Connor's 5 Dec ruling."""
    out = {}
    for name in (*FOLD_NAMES, "final"):
        if name == "final":
            v = [r["layering_final"]["fraction"] for r in rs if r.get("layering_final")]
        else:
            v = [r["layering_after_fold"][name]["fraction"] for r in rs if name in r.get("layering_after_fold", {})]
        if v:
            a = np.array(v)
            out[name] = {"mean": float(a.mean()), "max": float(a.max()), "measured": len(v),
                         "episodes_at_or_over_1pct": int((a >= 0.01).sum()), "episodes_at_or_over_2pct": int((a >= 0.02).sum()),
                         "ruled_bar": RULED[name], "within_ruling": bool(a.mean() < RULED[name])}
    return out


def summarize(rs: list[dict], wall_s: float | None = None, processes: int | None = None) -> dict:
    n = len(rs)
    succ = sum(1 for r in rs if r.get("metric", {}).get("success"))
    lo, hi = sweep.wilson(succ, n)
    steps = [int(r.get("steps_taken", 0)) for r in rs if not r.get("error")]
    by_tuck: dict[str, list[int]] = {}
    for r in rs:
        k = _tuck_target(r) or "untucked"
        by_tuck.setdefault(k, [0, 0])
        by_tuck[k][0] += int(bool(r.get("metric", {}).get("success")))
        by_tuck[k][1] += 1
    done: dict[str, int] = {}
    for r in rs:
        done[str(r.get("done"))] = done.get(str(r.get("done")), 0) + 1
    labels: dict[str, int] = {}
    misses = slips = 0
    for r in rs:
        for s in r.get("steps", []):
            lab = s["step"]
            labels[lab] = labels.get(lab, 0) + 1
            misses += len(s.get("missed", []))
            slips += len(s.get("slipped", []))
    after = [r["metric_after_folds"] for r in rs if r.get("metric_after_folds")]
    warn: dict[str, int] = {}
    for r in rs:
        for k, v in (r.get("warnings") or {}).items():
            warn[k] = warn.get(k, 0) + int(v)
    iou = [float(r["metric"]["iou"]) for r in rs if "iou" in r.get("metric", {})]
    rest = [float(r["rest_stretch_worst"]) for r in rs if isinstance(r.get("rest_stretch_worst"), (int, float))
            and math.isfinite(float(r["rest_stretch_worst"]))]
    task = [float(r["task_wall_s"]) for r in rs if "task_wall_s" in r]
    out = {
        "episodes": n, "success": succ, "success_rate": succ / n if n else None, "success_wilson95": [lo, hi],
        "conditions": fr.condition_table(rs),
        "success_by_tuck": by_tuck,
        "success_untucked": by_tuck.get("untucked", [0, 0]),
        "success_tucked": [sum(v[0] for k, v in by_tuck.items() if k != "untucked"),
                           sum(v[1] for k, v in by_tuck.items() if k != "untucked")],
        "success_after_folds_before_corrections": [sum(1 for m in after if m["success"]), len(after)],
        "iou_median": float(np.median(iou)) if iou else None, "iou_min": float(np.min(iou)) if iou else None,
        "steps_mean": float(np.mean(steps)) if steps else None, "steps_max": max(steps) if steps else None,
        "steps_hist": {str(k): steps.count(k) for k in sorted(set(steps))},
        "step_labels": labels, "done_reasons": done, "grasp_misses": misses, "grasp_slips": slips,
        "layering": layering_summary(rs),
        "errors": sum(1 for r in rs if r.get("error")), "not_ok": sum(1 for r in rs if not r.get("ok")),
        "nan": sum(1 for r in rs if r.get("finite") is False and not r.get("error")),
        "explosions": sum(1 for r in rs if r.get("exploded")), "mujoco_warnings": warn,
        "rest_stretch_worst_max": max(rest) if rest else None,
        "off_table_episodes": sum(1 for r in rs if r.get("metric", {}).get("vertices_off_table", 0) > 0),
        "wall_per_episode_s_mean": float(np.mean(task)) if task else None,
        "solver_iter_mean": float(np.mean([r["solver_iter_mean"] for r in rs if "solver_iter_mean" in r])) if rs else None,
    }
    if processes:
        out["processes"] = int(processes)
        if wall_s:
            out["episodes_per_hour_measured"] = n / wall_s * 3600.0
            out["wall_s"] = wall_s
    return out


# ---------------------------------------------------------------------------
# Ideal kinematic folds of the sequence candidates
# ---------------------------------------------------------------------------

def ideal_sequence(mesh, start: np.ndarray | None, sequence: str) -> list[np.ndarray]:
    """World states after each step of a sequence, folded rigidly along its lines with no physics (fold_rate.fold_once:
    the moving side mirrored and stacked one fabric thickness above the stack). `band`: side folds fold any overhang
    past [-W/4, W/4] back into it (flat_shirt.fold_map); `sleeves_first`: each sleeve first folded over its side seam
    line x = -/+W/2, then the band folds."""
    p = mesh.params
    rect = fr.fs.target_rect(p)
    x = fr.to_shirt(mesh, mesh.rest if start is None else start)
    steps: list[list[tuple[int, float, float, bool]]] = []  # one entry per step; a step may fold several lines
    if sequence == "sleeves_first":
        steps.append([(0, -p.body_width / 2, -1.0, False), (0, p.body_width / 2, 1.0, False)])  # both arms at once
    band = sequence in ("band", "sleeves_first")
    steps += [[(0, -p.body_width / 4, -1.0, band)], [(0, p.body_width / 4, 1.0, band)], [(1, 0.0, -1.0, False)]]
    out = []
    for step in steps:
        for axis, value, side, bnd in step:
            x = fr.fold_once(x, axis, value, side, FABRIC_THICKNESS_M, band=(rect.xmin, rect.xmax) if bnd else None)
        out.append(fr.to_world(mesh, x))
    return out


def _ideal_task(seed: int) -> dict:
    cfg, _ = sweep.candidate(CLOTH)
    mesh = sf.seeded_garment(seed, mesh_config=sweep.candidate_mesh(CLOTH))
    out = {"seed": seed, "tuck": (mesh.meta.get("tuck") or {}).get("target"), "variants": {}}
    for start_name, start in (("rest", None), ("initial", mesh.initial)):
        for seq in SEQUENCES:
            fin = ideal_sequence(mesh, start, seq)[-1]
            n_steps = 4 if seq == "sleeves_first" else 3
            m = fr.score(mesh, fin, cfg, n_steps)
            loss = fr.iou_loss(mesh, fin, cfg)
            out["variants"][f"{start_name}_{seq}"] = {"metric": m, "loss": loss["loss"], "reach_max_m": loss["reach_max_m"]}
    return out


def ideal_summary(records: list[dict]) -> dict:
    out = {}
    for v in records[0]["variants"]:
        ms = [r["variants"][v]["metric"] for r in records]
        iou = np.array([m["iou"] for m in ms])
        out[v] = {"episodes": len(ms), "success": sum(1 for m in ms if m["success"]), "iou_median": float(np.median(iou)),
                  "iou_min": float(iou.min()), "iou_p10": float(np.percentile(iou, 10)),
                  "area_ratio_max": float(max(m["area_ratio"] for m in ms)),
                  "loss_mean": {e: float(np.mean([r["variants"][v]["loss"][e] for r in records])) for e in fr.EDGES}}
    return out


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

def _registry_line(run_id: str, now: dt.datetime, cfg: dict, seeds: list[int], wall: float, power: dict, metrics: dict,
                   logs: list[str], notes: str, supersedes: str | None, fields: dict | None = None) -> dict:
    """One registry line. fields: the commit fields (`fr.record_fields()`) read before the run; a command that writes
    into the repo (cmd_render's clips and manifest rows) must pass them, or its line reads its own outputs as dirty."""
    return {"run_id": run_id, "date": now.isoformat(timespec="seconds"), "kind": "study", "phase": "D", "gate": None,
            **(fields if fields is not None else fr.record_fields()), "config_hash": config_hash(cfg), "config": cfg, "seeds": registry_seeds(seeds), "wall_time_s": round(wall, 1), "power": power,
            "metrics": metrics, "logs": logs, "media": [], **({"supersedes": supersedes} if supersedes else {}),
            "notes": notes}


def cmd_sim(args) -> int:
    seeds = parse_seeds(args.seeds)
    pcfg = planner_config(args.sequence, args.planner)
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + f"-D-{args.slug}"
    out = REPO_ROOT / "runs" / run_id
    import mujoco

    cloth = sweep.candidate_record(CLOTH)
    cfg = {"stage": "expert-v1", "cloth": CLOTH, "cloth_record": cloth, "planner": pcfg.to_dict(),
           "seeds": spans(seeds), "seed_set": args.seed_set, "tuck": True, "grasp_noise": args.noise,
           "grasp_noise_ranges": {"miss": list(MISS_RATE_RANGE), "slip": list(SLIP_RATE_RANGE)} if args.noise == "on" else None,
           "material": args.material, "tier1_zone": {"pos_range_m": sf.TIER1_POS_RANGE_M, "yaw_range_rad": sf.TIER1_YAW_RANGE_RAD,
                                                     "decision": "020"},
           "garment": "training.garment.randomize.sample_garment (decision 027)", "max_steps": MAX_STEPS,
           "metric": fold_metric.MetricParams().to_dict(), "processes": args.processes, "mujoco": mujoco.__version__}
    power = {"start": sweep.power_state()}
    rs, wall = run(seeds, pcfg, args.noise, args.material, args.processes, out)
    power["end"] = sweep.power_state()
    summary = summarize(rs, wall, args.processes)
    (out / "summary.json").write_text(json.dumps({"run_id": run_id, "config": cfg, "summary": summary, "wall_s": wall,
                                                  "power": power}, indent=1, default=float) + "\n")
    print(json.dumps({k: summary[k] for k in ("success", "success_wilson95", "success_by_tuck", "steps_mean", "layering",
                                              "done_reasons", "episodes_per_hour_measured")}, indent=1, default=float))
    if args.no_record:
        return 0
    notes = args.notes or (f"Expert v1 (decision 042): re-planning keypoint planner, sequence {args.sequence}, floating grippers, "
                           f"training cloth {CLOTH}, {len(seeds)} training seeds ({args.seed_set}), grasp noise {args.noise}, "
                           f"{args.material} material, {args.processes} processes. Not a gate run (the expert's >= 90% gate is "
                           "measured in full-arm sim later). No robot-sim code runs; robot_sim_commit is the lock's.")
    fr._append_registry(_registry_line(run_id, now, cfg, seeds, wall, power, summary,
                                       [f"runs/{run_id}/episodes.jsonl", f"runs/{run_id}/summary.json", f"runs/{run_id}/traj/",
                                        f"../bimanual-fold-raw/runs/{run_id}/"], notes, args.supersedes))
    fr._copy_raw(out, run_id)
    print(f"wrote runs/{run_id}/, registry line {run_id}")
    return 0


def cmd_ideal(args) -> int:
    seeds = parse_seeds(args.seeds)
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + "-D-expert-ideal"
    out = REPO_ROOT / "runs" / run_id
    out.mkdir(parents=True, exist_ok=True)
    cfg = {"stage": "expert-ideal", "cloth": CLOTH, "sequences": list(SEQUENCES), "seeds": spans(seeds),
           "starts": {"rest": "flat rest shape", "initial": "the start state (wrinkles, any tuck)"},
           "layer_offset_m": FABRIC_THICKNESS_M, "metric": fold_metric.MetricParams().to_dict(), "processes": args.processes}
    power = {"start": sweep.power_state()}
    t0 = time.perf_counter()
    records = []
    with mp.get_context("spawn").Pool(processes=min(args.processes, sweep.MAX_PROCESSES)) as pool, \
            (out / "episodes.jsonl").open("w") as f:
        for r in pool.imap_unordered(_ideal_task, seeds, chunksize=1):
            records.append(r)
            f.write(json.dumps(r, default=float, separators=(",", ":")) + "\n")
    wall = time.perf_counter() - t0
    power["end"] = sweep.power_state()
    records.sort(key=lambda r: r["seed"])
    summary = {"all": ideal_summary(records)}
    for name, a, b in args.sets:
        sub = [r for r in records if a <= r["seed"] < b]
        if sub:
            summary[name] = ideal_summary(sub)
    (out / "summary.json").write_text(json.dumps({"run_id": run_id, "config": cfg, "summary": summary, "wall_s": wall,
                                                  "power": power}, indent=1, default=float) + "\n")
    print(json.dumps(summary, indent=1, default=float))
    if args.no_record:
        return 0
    fr._append_registry(_registry_line(run_id, now, cfg, seeds, wall, power, summary,
                                       [f"runs/{run_id}/episodes.jsonl", f"runs/{run_id}/summary.json",
                                        f"../bimanual-fold-raw/runs/{run_id}/"],
                                       "Expert v1 (decision 042): ideal kinematic folds of the fold-sequence candidates (mirror, "
                                       "band = Connor's sleeves folded back into the band, sleeves_first), no physics, scored by "
                                       "spec 1's metric. Not a gate run. No robot-sim code runs; robot_sim_commit is the lock's.",
                                       args.supersedes))
    fr._copy_raw(out, run_id)
    print(f"wrote runs/{run_id}/, registry line {run_id}")
    return 0


# ---------------------------------------------------------------------------
# Clips (spec 10): native renders of one expert episode
# ---------------------------------------------------------------------------

def cmd_render(args) -> int:
    """Re-run one episode with a frame recorder and render it from training/cloth/render.py's two views: raw frames and
    MP4s to ../bimanual-fold-raw/runs/<run_id>/, curated 640 x 480 MP4s and final stills to media/clips/ with manifest
    rows, one registry line. The episode is the run's own: it must reproduce the source run's record for the seed."""
    import csv

    os.environ.setdefault("MUJOCO_GL", "cgl")
    from training.cloth import render as rd
    from training.cloth.scene import build_scene

    [seed] = check_seeds([args.seed])
    pcfg = planner_config(args.sequence, args.planner)
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + "-D-expert-render"
    rec = fr.record_fields()
    raw_root = fr._raw_root()
    raw = (raw_root / "runs" / run_id) if raw_root is not None else REPO_ROOT / "runs" / run_id
    recorder = sf.EpisodeRecorder(every=args.every)
    power = {"start": sweep.power_state()}
    t0 = time.perf_counter()
    r = expert_episode(seed, pcfg, args.noise, args.material, recorder=recorder)
    cfg, _ = episode_scene(seed, args.material)
    mesh = sf.seeded_garment(seed, mesh_config=sweep.candidate_mesh(CLOTH))
    scene = build_scene(mesh, cfg)
    fps = 1.0 / (args.every * cfg.timestep)
    m = r["metric"]
    source = None
    if args.source_run:  # the clip must be the source run's episode: same IoU, steps and step labels
        src = next((e for e in fr.load_episodes(args.source_run) if int(e["seed"]) == seed), None)
        if src is None:
            raise SystemExit(f"seed {seed} is not in run {args.source_run}")
        same = (src["metric"]["iou"] == m["iou"] and src["steps_taken"] == r["steps_taken"]
                and [s["step"] for s in src["steps"]] == [s["step"] for s in r["steps"]])
        source = {"run": args.source_run, "iou": src["metric"]["iou"], "steps_taken": src["steps_taken"], "reproduced": same}
        print(json.dumps({"source": source}))
    verdict = (f"seed {seed}: IoU {m['iou']:.2f}, {r['steps_taken']} steps, "
               f"{'success' if m['success'] else 'fail'} under spec 1's metric")
    title = f"Expert v1 ({args.sequence}), floating grippers, training cloth"
    clips = REPO_ROOT / "media" / "clips"
    media = []
    for view in rd.VIEWS:
        n = rd.write_view(scene, recorder.frames, view, title, fps, None if args.no_record else raw,
                          None if args.no_record else clips, name=args.clip_name)
        if not args.no_record:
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
    print(json.dumps({"metric": m, "steps": r["steps_taken"], "done": r["done"]}))
    if args.no_record:
        return 0
    r.pop("grasp_log", None)
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "episode.json").write_text(json.dumps({"seed": seed, "result": r}, indent=1, default=float) + "\n")
    with (REPO_ROOT / "media" / "manifest.csv").open("a", newline="") as f:
        w = csv.writer(f)
        for path, view, caption in media:
            cam = "native top (perspective)" if view == "top" else "native 3/4 perspective"
            w.writerow([path, now.date().isoformat(), run_id, rec["bimanual_fold_commit"], rec["robot_sim_commit"],
                        f"expert v1 (decision 042), sequence {args.sequence}, training cloth {CLOTH}, floating grippers",
                        cam, caption])
    conf = {"stage": "expert-render", "cloth": CLOTH, "planner": pcfg.to_dict(), "seed": seed, "grasp_noise": args.noise,
            "material": args.material, "every": args.every, "fps": fps, "source_run": args.source_run,
            "clip_name": args.clip_name, "what": args.what, "source": source}
    line = _registry_line(run_id, now, conf, [seed], wall, power,
                          {"metric": m, "steps_taken": r["steps_taken"], "done": r["done"],
                           "layering_after_fold": r["layering_after_fold"], "frames": len(recorder.frames)},
                          [f"../bimanual-fold-raw/runs/{run_id}/episode.json"],
                          f"Expert v1 (decision 042): native renders of the {args.what} (seed {seed}, from run "
                          f"{args.source_run}). No robot-sim code runs; robot_sim_commit is the lock's.", args.supersedes,
                          fields=rec)  # read before the clips and manifest rows were written
    line["media"] = [p for p, *_ in media]
    fr._append_registry(line)
    print(f"wrote {raw}, media/clips/{args.clip_name}-*, registry line {run_id}: {verdict}")
    return 0


def _sets(text: str) -> list[tuple[str, int, int]]:
    out = []
    for item in text.split(","):
        if item:
            name, rng = item.split("=")
            a, b = (int(v) for v in rng.split(":"))
            out.append((name, a, b))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sim")
    s.add_argument("--sequence", choices=SEQUENCES, default="band")
    s.add_argument("--planner", default=None, help="PlannerConfig overrides, key=value,...")
    s.add_argument("--seeds", required=True, help="half-open spans, e.g. 1000:1050")
    s.add_argument("--seed-set", default="development", help="what the seeds are (recorded): development | confirmation")
    s.add_argument("--noise", choices=("off", "on"), default="off")
    s.add_argument("--material", choices=("nominal", "randomized"), default="nominal")
    s.add_argument("--processes", type=sweep.process_count, default=sweep.PROCESSES)
    s.add_argument("--slug", default="expert-dev")
    s.add_argument("--notes", default=None)
    s.add_argument("--no-record", action="store_true")
    s.add_argument("--supersedes", default=None)
    i = sub.add_parser("ideal")
    i.add_argument("--seeds", required=True)
    i.add_argument("--sets", type=_sets, default=[], help="named subsets to summarize, e.g. dev=1000:1050,confirm=7000:7200")
    i.add_argument("--processes", type=sweep.process_count, default=sweep.PROCESSES)
    i.add_argument("--no-record", action="store_true")
    i.add_argument("--supersedes", default=None)
    r = sub.add_parser("render")
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--sequence", choices=SEQUENCES, default="band")
    r.add_argument("--planner", default=None)
    r.add_argument("--noise", choices=("off", "on"), default="off")
    r.add_argument("--material", choices=("nominal", "randomized"), default="nominal")
    r.add_argument("--every", type=int, default=6)
    r.add_argument("--source-run", required=True, help="the run this seed was chosen from")
    r.add_argument("--clip-name", required=True)
    r.add_argument("--what", required=True, help="what the clip shows, for captions")
    r.add_argument("--no-record", action="store_true")
    r.add_argument("--supersedes", default=None)
    args = ap.parse_args(argv)
    return {"sim": cmd_sim, "ideal": cmd_ideal, "render": cmd_render}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
