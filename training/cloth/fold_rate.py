"""Why the flex patch configurations fold less often than `elliptic_margin` (Connor, 4 Dec 2026).

    python -m training.cloth.fold_rate run --configs emp256_m0.5_2k_mu      # episodes with step-boundary states
    python -m training.cloth.fold_rate ideal                                # ideal kinematic folds, no physics
    python -m training.cloth.fold_rate facts                                # step 0: the records, no new runs

Connor's instruction (4 Dec 2026, decision 036): "Before Phase D, find out why the patch configurations fold less
often (35% vs elliptic_margin's 78%, always on footprint IoU). Test first: emp256_m0.5_2k with elliptic cones and
decision 026's cloth-cloth friction (0.404) on 50 seeds. Then score ideal kinematic folds with the metric to rule it
out. The expert's >= 90% gate stands."

- `run` re-runs decision 028's scripted fold (training/cloth/scripted_fold.py, unchanged) for sweep candidates on
  training seeds (default 1000-1049, decision 028's grid seeds, so every episode pairs with its recorded grid episode
  on the same start) and keeps, per episode, the cloth's vertex positions at the end of every phase
  (`BoundaryRecorder`: start settle; per fold the descend, close, carry, release, rise and settle; final settle) in
  traj/<config>/<seed>.npz. The recorder only reads the state, so an episode's outcome is the sweep's.
- `ideal` folds each start kinematically along the scripted fold's three lines (x = -W/4, x = +W/4, y = 0 in the
  shirt's starting frame; `ideal_fold`), with no physics, and scores the result with training/eval/fold_metric.py
  exactly as `run_episode` scores an episode.
- `facts` reads recorded runs (decision 028's grid and its addendum, Gate B's fold run) and writes which of spec 1's
  success conditions fail, per run; it runs nothing.

Analysis (`iou_loss`, `landing`, `paired`): where the footprint IoU is lost relative to the target rectangle
(per edge of the rectangle: cloth outside it, and target left uncovered), how far each picked vertex lands from its
place, and the paired exact test between two configurations on the same seeds.

Memory: every array is sized by the mesh (at most a few thousand vertices), the fixed phase list, or the metric's
raster, which fold_metric sizes by the table, the flat footprint and the target (never by the simulated state). At
most 10 worker processes (`sweep.MAX_PROCESSES`).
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
from dataclasses import asdict
from pathlib import Path

import numpy as np

from training.cloth import scripted_fold as sf
from training.cloth import sweep
from training.cloth.grasp import GraspNoise
from training.cloth.scene import SceneConfig, config_hash
from training.eval import fold_metric
from training.garment import flat_shirt as fs
from training.garment.mesh import GarmentMesh, MeshConfig
from training.seeds import training_seed

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_RUNS = REPO_ROOT.parent / "bimanual-fold-raw" / "runs"  # overridden by the main checkout's sibling (`_raw_root`)
SEEDS = (1000, 50)  # decision 028's grid seeds: every episode pairs with the grid's (and its addendum's) on the same start
CONDITIONS = ("iou_ok", "area_ok", "on_table_ok", "steps_ok")  # spec 1's four, as fold_metric.evaluate names them
FOLDS = ("left_side", "right_side", "hem_up")
PHASES_PER_FOLD = ("descend", "close", "carry", "release", "rise", "settle")
# every phase a scripted-fold episode passes through, in order (scripted_fold.run_episode / Episode.fold_step)
PHASES = ("start_settle", *(f"{f}:{p}" for f in FOLDS for p in PHASES_PER_FOLD), "final_settle")
EDGES = ("left", "right", "bottom", "top")  # the target rectangle's edges: x = -W/4, x = +W/4, y = 0 (fold line), y = L/2
FABRIC_THICKNESS_M = 0.0008345  # decision 026's nominal (training/cloth/layering.py's threshold): ideal folds' layer offset
# The recorded runs step 0 reads: (run id, config) -> what it is. Raw logs under ../bimanual-fold-raw/runs/.
RECORDED = {
    ("20261202-182144-B-flex-grid", "elliptic_margin"): "decision 028 grid (review round 2), nominal material",
    ("20261202-182144-B-flex-grid", "base"): "decision 028 grid (review round 2), nominal material",
    ("20261202-145554-B-flex-grid", "elliptic_friction"): "decision 028 grid part 1: base + elliptic cones + cloth-cloth "
                                                          "friction 0.404 (condim 3), no margin, no patches",
    ("20261203-040258-B-flex-layer-grid", "emp256"): "decision 028 addendum grid, 1,500 vertices",
    ("20261203-040747-B-flex-layer-grid", "emp256_m0.5_2k"): "decision 028 addendum grid: the Gate B cloth",
    ("20261203-052359-B-flex-layer-replicate", "elliptic_margin"): "addendum replicate, seeds 6000-6049",
    ("20261203-051216-B-flex-layer-replicate", "emp256_m0.5_2k"): "addendum replicate, seeds 6000-6049",
    ("20261203-094338-B-gate-fold", "emp256_m0.5_2k"): "Gate B fold run (decision 029, PR #17): seeds 20000-20999, "
                                                        "material randomized per episode",
}


# ---------------------------------------------------------------------------
# Success conditions and the paired test
# ---------------------------------------------------------------------------

def failing_conditions(metric: dict) -> tuple[str, ...]:
    """Which of spec 1's four conditions an episode's metric fails, in CONDITIONS order (empty: a success)."""
    return tuple(c for c in CONDITIONS if not metric.get(c, False))


def condition_table(records: list[dict]) -> dict:
    """Counts of each failing-condition combination, and how many episodes fail each condition (episodes that did not
    run to the end count under `not_ok` as well: run_episode marks them unsuccessful whatever their metric says)."""
    combos: dict[str, int] = {}
    each = {c: 0 for c in CONDITIONS}
    not_ok = 0
    for r in records:
        f = failing_conditions(r.get("metric", {}))
        key = "+".join(f) if f else "success"
        if not r.get("ok", True):
            not_ok += 1
            key = (key + "+not_ok") if f else "not_ok"
        combos[key] = combos.get(key, 0) + 1
        for c in f:
            each[c] += 1
    succ = sum(1 for r in records if r.get("metric", {}).get("success"))
    failed = len(records) - succ
    return {"episodes": len(records), "success": succ, "combinations": dict(sorted(combos.items(), key=lambda kv: -kv[1])),
            "failing": each, "not_ok": not_ok,
            "every_failure_fails_iou": bool(failed == 0 or all(not r.get("metric", {}).get("iou_ok", False)
                                                                for r in records if not r.get("metric", {}).get("success")))}


def paired(new: dict[int, bool], ref: dict[int, bool]) -> dict:
    """Paired comparison of two configurations' successes on the same seeds: seeds gained (new succeeds, ref fails),
    lost, and the exact two-sided binomial (sign / exact McNemar) test on the discordant seeds."""
    from scipy.stats import binomtest

    seeds = sorted(set(new) & set(ref))
    if set(new) != set(ref):
        raise ValueError(f"the two sets of seeds differ: {sorted(set(new) ^ set(ref))[:10]}")
    gained = [s for s in seeds if new[s] and not ref[s]]
    lost = [s for s in seeds if ref[s] and not new[s]]
    k, n = len(gained), len(gained) + len(lost)
    p = float(binomtest(k, n, 0.5).pvalue) if n else 1.0
    return {"seeds": len(seeds), "new_success": sum(new[s] for s in seeds), "ref_success": sum(ref[s] for s in seeds),
            "gained": len(gained), "lost": len(lost), "p_exact": p, "gained_seeds": gained, "lost_seeds": lost}


def successes(records: list[dict]) -> dict[int, bool]:
    return {int(r["seed"]): bool(r.get("metric", {}).get("success")) for r in records}


# ---------------------------------------------------------------------------
# Frames: the shirt's starting frame
# ---------------------------------------------------------------------------

def to_shirt(mesh: GarmentMesh, pts: np.ndarray) -> np.ndarray:
    """World (N, 3) -> the shirt's starting frame (x, y turned by the placement; z kept)."""
    pose = sf.start_pose(mesh)
    p = np.asarray(pts, dtype=float)
    return np.column_stack([pose.world_to_frame(p), p[:, 2]])


def to_world(mesh: GarmentMesh, pts: np.ndarray) -> np.ndarray:
    pose = sf.start_pose(mesh)
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    p = np.asarray(pts, dtype=float)
    return np.column_stack([pose.x + c * p[:, 0] - s * p[:, 1], pose.y + s * p[:, 0] + c * p[:, 1], p[:, 2]])


def rest_shirt(mesh: GarmentMesh) -> np.ndarray:
    """The flat rest shape in the shirt frame, as run_episode computes it for the metric."""
    return to_shirt(mesh, mesh.rest)


def table_bounds(cfg: SceneConfig) -> tuple[float, float, float, float]:
    hx, hy = cfg.table_half
    cx, cy = cfg.table_center
    return (cx - hx, cx + hx, cy - hy, cy + hy)


def score(mesh: GarmentMesh, positions: np.ndarray, cfg: SceneConfig, steps: int = 3) -> dict:
    """fold_metric.evaluate exactly as run_episode calls it (same rest shape, start pose, table, steps)."""
    return fold_metric.evaluate(np.asarray(positions, dtype=float), mesh.triangles, rest_shirt(mesh), mesh.params,
                                sf.start_pose(mesh), table_bounds(cfg), steps)


# ---------------------------------------------------------------------------
# Ideal kinematic folds
# ---------------------------------------------------------------------------

def fold_lines(p: fs.ShirtParams) -> list[tuple[int, float, float]]:
    """The scripted fold's three lines as (axis, value, moving side) in the shirt frame: decision 005's fold plan
    (flat_shirt.fold_lines), which scripted_fold.plan_steps picks and places across. Moving side -1: the part below the
    value moves (left side x < -W/4; hem y < 0); +1: above it (right side x > +W/4)."""
    q = p.body_width / 4
    return [(0, -q, -1.0), (0, q, 1.0), (1, 0.0, -1.0)]


def fold_once(x: np.ndarray, axis: int, value: float, side: float, thickness: float = FABRIC_THICKNESS_M,
              band: tuple[float, float] | None = None) -> np.ndarray:
    """One rigid fold of a stack (shirt frame, (N, 3)): every vertex on the moving side of the line is mirrored across
    it and turned over on top of the stack (z -> 2 z_top + thickness - z: the moving layers' order reverses, one fabric
    thickness above the highest layer). `band` (xmin, xmax): after a side fold, mirror anything past the band back into
    it (flat_shirt.fold_map's sleeve fold-back)."""
    out = np.array(x, dtype=float, copy=True)
    mv = (out[:, axis] - value) * side > 0
    if not mv.any():
        return out
    top = float(out[:, 2].max())
    out[mv, axis] = 2.0 * value - out[mv, axis]
    out[mv, 2] = 2.0 * top + thickness - out[mv, 2]
    if band is not None and axis == 0:
        lo, hi = band
        out[mv, 0] = [fs._fold_into_band(float(v), lo, hi) for v in out[mv, 0]]
    return out


def ideal_states(mesh: GarmentMesh, start: np.ndarray | None = None, band: bool = False,
                 thickness: float = FABRIC_THICKNESS_M) -> list[np.ndarray]:
    """World positions after each of the three ideal folds of `start` (world (N, 3); default the flat rest shape)."""
    p = mesh.params
    rect = fs.target_rect(p)
    x = to_shirt(mesh, mesh.rest if start is None else start)
    out = []
    for axis, value, side in fold_lines(p):
        x = fold_once(x, axis, value, side, thickness, band=(rect.xmin, rect.xmax) if band else None)
        out.append(to_world(mesh, x))
    return out


def ideal_fold(mesh: GarmentMesh, start: np.ndarray | None = None, band: bool = False) -> np.ndarray:
    return ideal_states(mesh, start, band)[-1]


# ---------------------------------------------------------------------------
# Where the IoU is lost
# ---------------------------------------------------------------------------

def _rasters(mesh: GarmentMesh, positions: np.ndarray, cfg: SceneConfig):
    """fold_metric's own rasters (same grid, cell and target) and the cell centres, in the shirt frame."""
    prm = fold_metric.MetricParams()
    pose = sf.start_pose(mesh)
    rect = fs.target_rect(mesh.params)
    rest_xy = rest_shirt(mesh)[:, :2]
    origin, shape = fold_metric._grid_for(fold_metric._table_in_frame(pose, table_bounds(cfg)), rest_xy, rect.polygon(),
                                          cell=prm.cell)
    local = pose.world_to_frame(np.asarray(positions, dtype=float))
    fold = fold_metric.raster(local, mesh.triangles, origin, shape, prm.cell)
    target = fold_metric.rect_mask(rect, origin, shape, prm.cell)
    xs = origin[0] + (np.arange(shape[1]) + 0.5) * prm.cell
    ys = origin[1] + (np.arange(shape[0]) + 0.5) * prm.cell
    return fold, target, xs, ys, rect, prm.cell


def iou_loss(mesh: GarmentMesh, positions: np.ndarray, cfg: SceneConfig) -> dict:
    """Where a final state's footprint IoU is lost, per edge of the target rectangle.

    1 - IoU = (extra + missed) / union, where extra = footprint cells outside the target and missed = target cells the
    footprint leaves uncovered. Each such cell is charged to one edge of the rectangle: an extra cell to the edge it lies
    farthest beyond, a missed cell to the edge it lies nearest inside. `loss[edge]` sums to 1 - IoU. Distances: the
    95th percentile and the maximum of how far extra cloth reaches beyond each edge, in metres. Edges: left x = -W/4,
    right x = +W/4, bottom y = 0 (the hem fold's line), top y = L/2 (the collar line)."""
    fold, target, xs, ys, rect, cell = _rasters(mesh, positions, cfg)
    X, Y = np.meshgrid(xs, ys)
    # signed distance beyond each edge (positive outside)
    beyond = np.stack([rect.xmin - X, X - rect.xmax, rect.ymin - Y, Y - rect.ymax])
    extra = fold & ~target
    missed = target & ~fold
    union = int((fold | target).sum())
    inter = int((fold & target).sum())
    out_edge = np.argmax(beyond, axis=0)  # extra cells: the edge they are farthest beyond
    in_edge = np.argmax(beyond, axis=0)  # missed cells (all beyond <= 0): the nearest edge has the largest (least negative)
    res: dict = {"iou": inter / union if union else 0.0, "union_m2": union * cell * cell,
                 "extra_m2": float(extra.sum()) * cell * cell, "missed_m2": float(missed.sum()) * cell * cell,
                 "loss": {}, "extra_by_edge_m2": {}, "missed_by_edge_m2": {}, "reach_p95_m": {}, "reach_max_m": {}}
    for k, e in enumerate(EDGES):
        ex = extra & (out_edge == k)
        mi = missed & (in_edge == k)
        res["extra_by_edge_m2"][e] = float(ex.sum()) * cell * cell
        res["missed_by_edge_m2"][e] = float(mi.sum()) * cell * cell
        res["loss"][e] = (int(ex.sum()) + int(mi.sum())) / union if union else 0.0
        d = beyond[k][ex]
        res["reach_p95_m"][e] = float(np.percentile(d, 95)) if d.size else 0.0
        res["reach_max_m"][e] = float(d.max()) if d.size else 0.0
    return res


def side_overflow(mesh: GarmentMesh, positions: np.ndarray, cfg: SceneConfig) -> dict[str, float]:
    """Cloth past each side line of the target (x < -W/4 or x > +W/4 in the shirt frame), split at the hem-fold line
    y = 0: area (m², `<half>_<side>_m2`) and 95th-percentile distance past the line (m, `<half>_<side>_p95_m`), for
    half in (lower, upper) and side in (left, right). Before the hem fold the lower half counts as much as the upper: the
    hem fold lays one onto the other. On fold_metric's own raster (`_rasters`), so sized by the table, not by the state."""
    fold, _, xs, ys, rect, cell = _rasters(mesh, positions, cfg)
    X, Y = np.meshgrid(xs, ys)
    out: dict[str, float] = {}
    for half, ym in (("lower", Y < rect.ymin), ("upper", Y >= rect.ymin)):
        for side, xm, dist in (("left", X < rect.xmin, rect.xmin - X), ("right", X > rect.xmax, X - rect.xmax)):
            m = fold & ym & xm
            out[f"{half}_{side}_m2"] = float(m.sum()) * cell * cell
            out[f"{half}_{side}_p95_m"] = float(np.percentile(dist[m], 95)) if m.any() else 0.0
    return out


def footprint_shirt(mesh: GarmentMesh, positions: np.ndarray, cfg: SceneConfig):
    """(mask, extent) of a state's footprint in the shirt frame on fold_metric's raster, for figures (extent for imshow)."""
    fold, target, xs, ys, rect, cell = _rasters(mesh, positions, cfg)
    return fold, (xs[0] - cell / 2, xs[-1] + cell / 2, ys[0] - cell / 2, ys[-1] + cell / 2)


def landing(mesh: GarmentMesh, states: dict[str, np.ndarray], script: sf.FoldScript = sf.FoldScript()) -> dict:
    """How far each fold's picked vertices land from their places (shirt frame), at the end of the carry (where the
    gripper let go) and after the fold's settle. `along_m` is the error along the pick-to-place direction (negative:
    short of the place, toward the pick; positive: past it); `across_m` the signed error across it; `slide_m` how far the
    vertex moved between release and the end of the settle. `states` maps PHASES names to world positions."""
    rs = rest_shirt(mesh)
    out = {}
    for name, picks, places in sf.plan_steps(mesh, rs, script):
        carry, settle = states.get(f"{name}:carry"), states.get(f"{name}:settle")
        before = states.get("start_settle") if name == FOLDS[0] else states.get(f"{FOLDS[FOLDS.index(name) - 1]}:settle")
        if carry is None or settle is None or before is None:
            continue
        rec = {}
        for g, v in picks.items():
            pick = to_shirt(mesh, before[[v]])[0, :2]
            place = np.asarray(places[g], dtype=float)
            u = place - pick
            u = u / (np.linalg.norm(u) or 1.0)
            n = np.array([-u[1], u[0]])
            pc = to_shirt(mesh, carry[[v]])[0, :2]
            ps = to_shirt(mesh, settle[[v]])[0, :2]
            rec[g] = {"vertex": int(v), "carry_along_m": float((pc - place) @ u), "carry_across_m": float((pc - place) @ n),
                      "along_m": float((ps - place) @ u), "across_m": float((ps - place) @ n),
                      "slide_m": float(np.linalg.norm(ps - pc))}
        out[name] = rec
    return out


# ---------------------------------------------------------------------------
# Episodes with step-boundary states
# ---------------------------------------------------------------------------

class BoundaryRecorder(sf.EpisodeRecorder):
    """An EpisodeRecorder that keeps, per phase, only the cloth's vertex positions at the phase's last physics step
    (float32). Bounded by the fixed phase list and the mesh; it reads the state and changes nothing."""

    def __init__(self) -> None:
        super().__init__(every=1)
        self.last: dict[str, np.ndarray] = {}

    def capture(self, scene, phase: str) -> None:
        if phase not in PHASES:
            raise ValueError(f"unexpected phase {phase!r}")
        self.last[phase] = scene.positions().astype(np.float32)

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        names = [p for p in PHASES if p in self.last]
        return np.array(names), (np.stack([self.last[p] for p in names]) if names else np.zeros((0, 0, 3), np.float32))


def load_traj(path: Path) -> dict[str, np.ndarray]:
    z = np.load(path, allow_pickle=False)
    return {str(p): z["positions"][i].astype(float) for i, p in enumerate(z["phases"])}


def _task(args: tuple) -> dict:
    name, seed, out = args
    cfg, script = sweep.candidate(name)
    rec = BoundaryRecorder()
    t0 = time.perf_counter()
    try:
        r = sf.seeded_episode(seed, cfg, script, noise=GraspNoise(), tuck=True, recorder=rec,
                              mesh_config=sweep.candidate_mesh(name))
        r["config"] = name
        r["error"] = None
        phases, pos = rec.arrays()
        d = Path(out) / "traj" / name
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / f"{seed}.npz", phases=phases, positions=pos)
    except Exception as e:  # a crash is a result too (kept and counted)
        r = {"config": name, "seed": seed, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-2000:],
             "ok": False, "finite": False, "metric": {"success": False}}
    r["task_wall_s"] = time.perf_counter() - t0
    r["pid"] = os.getpid()
    return r


def run(configs: list[str], seeds: list[int], processes: int, out: Path) -> tuple[dict[str, list[dict]], float]:
    if not 1 <= int(processes) <= sweep.MAX_PROCESSES:
        raise ValueError(f"processes must be 1 to {sweep.MAX_PROCESSES} (memory rule since 2 Dec 2026), got {processes}")
    tasks = []
    for name in configs:
        for s in seeds:
            training_seed(s)
            tasks.append((name, int(s), str(out)))
    out.mkdir(parents=True, exist_ok=True)
    results: dict[str, list[dict]] = {c: [] for c in configs}
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=processes, maxtasksperchild=8) as pool, (out / "episodes.jsonl").open("w") as f:
        for r in pool.imap_unordered(_task, tasks, chunksize=1):
            results[r["config"]].append(r)
            f.write(json.dumps(r, default=float, separators=(",", ":")) + "\n")
            f.flush()
            done = sum(len(v) for v in results.values())
            print(f"[{done}/{len(tasks)}] {r['config']} seed {r['seed']} success={r.get('metric', {}).get('success')} "
                  f"iou={r.get('metric', {}).get('iou')} err={r.get('error')} wall={r['task_wall_s']:.0f}s", flush=True)
    return results, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

def _raw_root() -> Path | None:
    from tools.robot_sim import _main_checkout_root

    main = _main_checkout_root(REPO_ROOT) or REPO_ROOT
    raw = main.parent / "bimanual-fold-raw"
    return raw if raw.exists() else None


def raw_runs() -> Path:
    r = _raw_root()
    return (r / "runs") if r is not None else RAW_RUNS


def load_episodes(run_id: str, config: str | None = None, root: Path | None = None) -> list[dict]:
    path = (root or raw_runs()) / run_id / "episodes.jsonl"
    out = []
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            if config is None or r.get("config", config) == config:
                out.append(r)
    return sorted(out, key=lambda r: int(r["seed"]))


def record_fields() -> dict:
    """The registry's commit fields; robot_sim_commit is the lock's (no robot-sim code runs here), the checkout's HEAD
    kept beside it, as real/depth/e1_sim.py records it."""
    from tools.robot_sim import run_record_fields

    rec = run_record_fields(REPO_ROOT)
    rec["robot_sim_checkout_head"] = rec["robot_sim_commit"]
    rec["robot_sim_commit"] = json.loads((REPO_ROOT / "robot_sim.lock.json").read_text())["commit"]
    return rec


def _append_registry(line: dict) -> None:
    with (REPO_ROOT / "experiments" / "registry.jsonl").open("a") as f:
        f.write(json.dumps(line, separators=(",", ":"), default=float) + "\n")


def _copy_raw(out: Path, run_id: str) -> None:
    raw = _raw_root()
    if raw is not None:
        shutil.copytree(out, raw / "runs" / run_id)


def episode_extras(records: list[dict]) -> dict:
    """Per configuration: the failing-condition table and the layering after each fold (mean, episodes at or over 1%)."""
    lay = {}
    for i, fold in enumerate(FOLDS):
        v = [r["steps"][i]["layering"]["fraction"] for r in records
             if len(r.get("steps", [])) > i and r["steps"][i].get("layering")]
        if v:
            lay[fold] = {"mean": float(np.mean(v)), "episodes_at_or_over_1pct": int(np.sum(np.array(v) >= sweep.GATE_B_LAYERING)),
                         "measured": len(v)}
    return {"conditions": condition_table(records), "layering_after_fold": lay,
            "rest_stretch_worst_max": max((float(r["rest_stretch_worst"]) for r in records
                                           if isinstance(r.get("rest_stretch_worst"), (int, float))
                                           and math.isfinite(float(r["rest_stretch_worst"]))), default=None)}


def cmd_run(args) -> int:
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    configs = args.configs.split(",")
    for c in configs:
        if c not in sweep.CANDIDATES:
            raise SystemExit(f"unknown candidate {c!r}")
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + "-B-flex-fold-rate"
    rec = record_fields()
    out = REPO_ROOT / "runs" / run_id
    import mujoco

    cfg = {"stage": "fold-rate", "candidates": {c: sweep.candidate_record(c) for c in configs},
           "seeds": [seeds[0], seeds[-1] + 1], "tuck": True, "grasp_noise": "none (decision 028's grid)",
           "tier1_zone": {"pos_range_m": sf.TIER1_POS_RANGE_M, "yaw_range_rad": sf.TIER1_YAW_RANGE_RAD, "decision": "020"},
           "garment": "training.garment.randomize.sample_garment (decision 027)", "material": "decision 026 nominal",
           "processes": args.processes, "traj_phases": list(PHASES), "mujoco": mujoco.__version__}
    power = {"start": sweep.power_state()}
    results, wall = run(configs, seeds, args.processes, out)
    power["end"] = sweep.power_state()
    summary = sweep.summaries(results, wall, args.processes)
    for c, rs in results.items():
        summary[c].update(episode_extras(rs))
    (out / "summary.json").write_text(json.dumps({"run_id": run_id, "config": cfg, "summary": summary, "wall_s": wall,
                                                  "power": power}, indent=1, default=float) + "\n")
    print(json.dumps({c: {k: summary[c].get(k) for k in ("success", "conditions", "layering_after_fold",
                                                          "episodes_per_hour_measured")} for c in summary}, indent=1, default=float))
    if args.no_record:
        return 0
    _append_registry({
        "run_id": run_id, "date": now.isoformat(timespec="seconds"), "kind": "study", "phase": "B", "gate": None, **rec,
        "config_hash": config_hash(cfg), "config": cfg, "seeds": {"range": [seeds[0], seeds[-1] + 1]},
        "wall_time_s": round(wall, 1), "power": power, "metrics": summary,
        "logs": [f"runs/{run_id}/episodes.jsonl", f"runs/{run_id}/summary.json", f"runs/{run_id}/traj/",
                 f"../bimanual-fold-raw/runs/{run_id}/"],
        "media": [],
        **({"supersedes": args.supersedes} if args.supersedes else {}),
        "notes": (f"Flex fold rate (Connor, 4 Dec 2026): decision 028's scripted fold, {', '.join(configs)} x "
                  f"{len(seeds)} training seeds (decision 028's grid seeds, paired with its recorded episodes), nominal "
                  f"material, no grasp noise, {args.processes} processes, step-boundary states kept. Not a gate run. No "
                  "robot-sim code runs; robot_sim_commit is the lock's."),
    })
    _copy_raw(out, run_id)
    print(f"wrote runs/{run_id}/, registry line {run_id}")
    return 0


def ideal_episode(seed: int, mesh_config: MeshConfig | None, cfg: SceneConfig) -> dict:
    """Ideal kinematic folds of one seed's start: of the flat rest shape and of the start state (wrinkles and any tuck),
    each along the scripted fold's lines (`lines`) and with flat_shirt.fold_map's sleeve fold-back (`band`)."""
    mesh = sf.seeded_garment(seed, mesh_config=mesh_config)
    out = {"seed": int(seed), "n_vertices": mesh.n_vertices, "tuck": (mesh.meta.get("tuck") or {}).get("target"),
           "size_scale": mesh.meta.get("size_scale"), "variants": {}}
    for start_name, start in (("rest", None), ("initial", mesh.initial)):
        for band in (False, True):
            fin = ideal_fold(mesh, start, band)
            m = score(mesh, fin, cfg)
            loss = iou_loss(mesh, fin, cfg)
            out["variants"][f"{start_name}_{'band' if band else 'lines'}"] = {
                "metric": m, "failing": list(failing_conditions(m)), "loss": loss["loss"], "reach_max_m": loss["reach_max_m"],
                "extra_m2": loss["extra_m2"], "missed_m2": loss["missed_m2"]}
    return out


def _ideal_task(args: tuple) -> dict:
    seed, mesh_name = args
    mc = MeshConfig(target_vertices=2000) if mesh_name == "2k" else None
    r = ideal_episode(seed, mc, SceneConfig())
    r["mesh"] = mesh_name
    return r


def ideal_summary(records: list[dict]) -> dict:
    out = {}
    for mesh_name in sorted({r["mesh"] for r in records}):
        rs = [r for r in records if r["mesh"] == mesh_name]
        for v in rs[0]["variants"]:
            ms = [r["variants"][v]["metric"] for r in rs]
            iou = np.array([m["iou"] for m in ms])
            ar = np.array([m["area_ratio"] for m in ms])
            fails = {c: sum(1 for r in rs if c in r["variants"][v]["failing"]) for c in CONDITIONS}
            out[f"{mesh_name}/{v}"] = {"episodes": len(rs), "success": sum(1 for m in ms if m["success"]), "failing": fails,
                                       "iou_median": float(np.median(iou)), "iou_min": float(iou.min()),
                                       "iou_max": float(iou.max()), "area_ratio_median": float(np.median(ar)),
                                       "area_ratio_max": float(ar.max()),
                                       "loss_mean": {e: float(np.mean([r["variants"][v]["loss"][e] for r in rs])) for e in EDGES}}
    return out


def cmd_ideal(args) -> int:
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    meshes = args.meshes.split(",")
    for s in seeds:
        training_seed(s)
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + "-B-flex-ideal-fold"
    rec = record_fields()
    out = REPO_ROOT / "runs" / run_id
    out.mkdir(parents=True, exist_ok=True)
    cfg = {"stage": "ideal-fold", "seeds": [seeds[0], seeds[-1] + 1], "meshes": meshes, "tuck": True,
           "fold_lines": "flat_shirt.fold_lines: x = -W/4, x = +W/4, y = 0 (shirt frame), as scripted_fold.plan_steps",
           "variants": {"rest_lines": "flat rest shape, mirrored across each line (the scripted fold's sleeve_place='mirror')",
                        "rest_band": "flat rest shape, flat_shirt.fold_map's sleeve fold-back into [-W/4, W/4]",
                        "initial_lines": "the start state (wrinkles, any tuck), mirrored across each line",
                        "initial_band": "the start state, with the sleeve fold-back"},
           "layer_offset_m": FABRIC_THICKNESS_M, "metric": fold_metric.MetricParams().to_dict(),
           "table_bounds": list(table_bounds(SceneConfig())), "processes": args.processes}
    tasks = [(s, m) for m in meshes for s in seeds]
    power = {"start": sweep.power_state()}  # a timed run: its wall time depends on it
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    records = []
    with ctx.Pool(processes=min(args.processes, sweep.MAX_PROCESSES)) as pool, (out / "episodes.jsonl").open("w") as f:
        for r in pool.imap_unordered(_ideal_task, tasks, chunksize=1):
            records.append(r)
            f.write(json.dumps(r, default=float, separators=(",", ":")) + "\n")
    wall = time.perf_counter() - t0
    power["end"] = sweep.power_state()
    summary = ideal_summary(records)
    (out / "summary.json").write_text(json.dumps({"run_id": run_id, "config": cfg, "summary": summary, "wall_s": wall,
                                                  "power": power}, indent=1, default=float) + "\n")
    print(json.dumps(summary, indent=1, default=float))
    if args.no_record:
        return 0
    _append_registry({
        "run_id": run_id, "date": now.isoformat(timespec="seconds"), "kind": "study", "phase": "B", "gate": None, **rec,
        "config_hash": config_hash(cfg), "config": cfg, "seeds": {"range": [seeds[0], seeds[-1] + 1]},
        "wall_time_s": round(wall, 1), "power": power, "metrics": summary,
        "logs": [f"runs/{run_id}/episodes.jsonl", f"runs/{run_id}/summary.json", f"../bimanual-fold-raw/runs/{run_id}/"],
        "media": [], **({"supersedes": args.supersedes} if args.supersedes else {}),
        "notes": ("Ideal kinematic folds (Connor, 4 Dec 2026): each start folded along the scripted fold's three lines "
                  "with no physics and scored by training/eval/fold_metric.py as the runs are. Not a gate run. No robot-sim "
                  "code runs; robot_sim_commit is the lock's."),
    })
    _copy_raw(out, run_id)
    print(f"wrote runs/{run_id}/, registry line {run_id}")
    return 0


def facts() -> dict:
    """Step 0, from the records only: each recorded run's failing conditions, IoU and footprint area ratio."""
    out = {}
    for (run_id, config), what in RECORDED.items():
        rs = load_episodes(run_id, config)
        iou = [float(r["metric"]["iou"]) for r in rs]
        ar = [float(r["metric"]["area_ratio"]) for r in rs]
        out[f"{run_id}/{config}"] = {"what": what, **condition_table(rs), "seeds": [min(int(r["seed"]) for r in rs),
                                                                                   max(int(r["seed"]) for r in rs) + 1],
                                     "iou_median": float(np.median(iou)), "area_ratio_median": float(np.median(ar)),
                                     "area_ratio_max": float(np.max(ar))}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="scripted-fold episodes with step-boundary states")
    r.add_argument("--configs", required=True, help="comma-separated sweep candidate names")
    i = sub.add_parser("ideal", help="ideal kinematic folds, scored by the metric")
    i.add_argument("--meshes", default="1.5k,2k", help="garment resolutions: 1.5k (decision 027's default), 2k (V2K)")
    for p in (r, i):
        p.add_argument("--seed-start", type=int, default=SEEDS[0])
        p.add_argument("--seeds", type=int, default=SEEDS[1])
        p.add_argument("--processes", type=sweep.process_count, default=sweep.PROCESSES)
        p.add_argument("--no-record", action="store_true")
        p.add_argument("--supersedes", default=None)
    sub.add_parser("facts", help="step 0: failing conditions in the recorded runs (no new runs)")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        return cmd_run(args)
    if args.cmd == "ideal":
        return cmd_ideal(args)
    print(json.dumps(facts(), indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
