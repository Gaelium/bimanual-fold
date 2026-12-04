"""E1 in simulation: rendered ZED Mini pairs through the depth pipeline, against ground truth (decision 034).

    MUJOCO_GL=cgl python -m real.depth.e1_sim tune [--processes 6]
    MUJOCO_GL=cgl python -m real.depth.e1_sim eval [--processes 6]
    MUJOCO_GL=cgl python -m real.depth.e1_sim time

Run each under the memory guard (.agent/bin/heavylock). Protocol (decision 034; written before the runs):

Frames. Each seed is a training-range seed of Gate B's fold run (real/stereo_render/cloth_logs.py) and gives seven
captures with one randomized appearance and camera pose (real/stereo_render/appearance.py): the empty table, a
200 x 200 x 10 mm step on it, and the shirt at the run's five logged step boundaries (start_settle = flat; left_side,
right_side, hem_up; final_settle = folded). Tuning seeds TUNE_SEEDS and evaluation seeds EVAL_SEEDS do not overlap;
no reserved-range seed is ever touched (training.seeds.training_seed).

Measures, per capture (simulator ground truth only for scoring):
- plane (empty table): table pixels (ground-truth height within 0.5 mm of the table, inside the grid's rectangle) with a
  valid SGBM depth; least-squares plane through their measured points; RMS of the residuals. Sim bar: <= 2 mm RMS
  (E1's real bar). Reported beside it: valid share, the same RMS over the grid's cell medians. Supplementary, added
  after the tuning run and before the evaluation run (decision 034): the same plane fit over the table pixels inside
  decision 008's fold region only (the flat shirt's reach over the zone, grown by 20 mm), which the parked arms stay out
  of view of; the grid's rectangle also holds table pixels beside the parked grippers.
- step: the block's top (ground truth 10 mm, 25 mm in from its edges) against a plane fitted to the table pixels more
  than 20 mm from the block; median signed distance of the top's measured points minus 10 mm. Sim bar: within +-2 mm.
- cloth: the grid from SGBM against the grid built the same way from the ground-truth depth (same mask, same
  aggregation), on cells that both grids mark as cloth: error in height (mm). Grouped by phase (flat = start_settle,
  folded = final_settle, and every phase), by the mesh's layer count at the cell centre (1..8, 9+), interior cells
  (count constant over 3 x 3 cells). Also per pixel: the share of cloth pixels with a valid depth and their height error.
- time: render, rectify, match, grid (s).

Tuning (stage `tune`). Candidates CANDIDATES, each a change from decision 008's matcher (sgbm.BASELINE), run on every
tuning capture. Rule: among candidates that meet both sim bars on every tuning capture and whose median pipeline time is
at most MAX_PIPELINE_S, the lowest pooled cloth-cell mean absolute error; a candidate within TIE_MM of the best and faster
wins the tie. If none meets every bar, the most captures passing, then the lowest error. Round 2 starts from round 1's
choice and tries each single change that beat it in round 1, and their pairwise combinations; the overall rule picks.
The chosen parameters become sgbm.FROZEN, pinned by tests/test_depth_frozen.py.

Evaluation (stage `eval`): FROZEN and BASELINE on every evaluation capture, plus a texture ablation: the flat and folded
captures re-rendered with a perfectly solid shirt (shirt_texture 0) and with the most textured one (SHIRT_TEXTURE_MAX),
everything else equal, FROZEN only. Timing (stage `time`): one process, OpenCV's default threads, FROZEN, every capture
of the first TIME_SEEDS evaluation seeds (all seven kinds: empty, step and the five cloth phases); the Mac's power state is
recorded.

Writes runs/<run_id>/ (frames.jsonl, summary.json, figure arrays) and copies it to ../bimanual-fold-raw/runs/<run_id>/;
one registry line per run. Every array is sized by the image, the grid or the mesh.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "cgl")

import numpy as np  # noqa: E402

from real.depth import sgbm  # noqa: E402
from real.depth.calibration import ideal_calibration, make_rectifier  # noqa: E402
from real.depth.geometry import backproject, fit_plane  # noqa: E402
from real.depth.grid import DEFAULT_GRID, build_grid  # noqa: E402
from real.depth.pipeline import DepthPipeline  # noqa: E402
from training.seeds import training_seed  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
TUNE_SEEDS = tuple(range(20100, 20116))  # 16 seeds x 7 captures
EVAL_SEEDS = tuple(range(20600, 20650))  # 50 seeds x 7 captures
TIME_SEEDS = 4
MAX_PROCESSES = 10  # the memory rule since 2 Dec 2026
PLANE_BAR_MM = 2.0
STEP_BAR_MM = 2.0
MAX_PIPELINE_S = 1.0  # spec 9's bound for a learned matcher, used as the per-capture budget
TIE_MM = 0.05
TABLE_TOL_M = 0.0005
STEP_INSET_M = 0.025
STEP_CLEAR_M = 0.02
LAYER_BINS = 9  # 1..8 and 9+
STEP_STREAM = 341
ERR_EDGES_MM = np.arange(-30.0, 30.01, 0.25)

B = sgbm.BASELINE
S4 = B.with_(shifts=4)
CANDIDATES: dict[str, sgbm.SGBMParams] = {
    "baseline": B,
    "shifts2": B.with_(shifts=2),
    "shifts4": S4,
    "lk": B.with_(refine="lk"),
    "shifts4_lk": S4.with_(refine="lk"),
    "shifts4_block3": S4.with_(block_size=3),
    "shifts4_block7": S4.with_(block_size=7),
    "shifts4_block9": S4.with_(block_size=9),
    "shifts4_HH": S4.with_(mode="HH"),
    "shifts4_3way": S4.with_(mode="SGBM_3WAY"),
    "shifts4_uniq5": S4.with_(uniqueness_ratio=5),
    "shifts4_uniq15": S4.with_(uniqueness_ratio=15),
    "shifts4_P4_16": S4.with_(p1_factor=4, p2_factor=16),
    "shifts4_P8_96": S4.with_(p2_factor=96),
    "shifts4_speckle0": S4.with_(speckle_window=0),
    "shifts4_speckle200": S4.with_(speckle_window=200),
    "shifts4_lr_off": S4.with_(disp12_max_diff=-1),
    "shifts4_cap31": S4.with_(pre_filter_cap=31),
    "shifts4_cap63": S4.with_(pre_filter_cap=63),
    "shifts4_colour": S4.with_(colour=True),
}


def step_pose(seed: int) -> tuple[float, float, float]:
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(training_seed(seed), spawn_key=(STEP_STREAM,))))
    return float(rng.uniform(-0.2, 0.2)), float(rng.uniform(-0.15, 0.15)), float(rng.uniform(0.0, np.pi / 2))


def _rot2(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


_REGION = None


def fold_region_contains(xy: np.ndarray) -> np.ndarray:
    """True where a table point lies in decision 008's fold region (every point the flat shirt can cover over the Tier-1
    zone, grown by 20 mm: training/studies/camera/coverage.py), the region the parked arms stay out of view of."""
    global _REGION
    from training.studies.camera import coverage as cov

    if _REGION is None:
        pl = json.loads((REPO_ROOT / "models" / "rig" / "placement.json").read_text())
        _REGION = cov.region_raster(pl, cov.REGION_MARGIN_M)
    flat = np.asarray(xy, np.float64).reshape(-1, 2)
    return cov.raster_contains(_REGION, flat).reshape(np.shape(xy)[:-1])


def truth(kind: str, out: dict, rig, pipe: DepthPipeline, V=None, F=None, step=None) -> dict:
    """Config-independent ground truth of one capture over the pipeline's grid crop."""
    from real.stereo_render.cloth_logs import interior_cells, layer_count_grid

    u0, v0, u1, v1 = pipe.grid_roi
    gt = out["depth"][v0:v1, u0:u1].astype(np.float32)
    gt = np.where(gt < 5.0, gt, np.nan).astype(np.float32)  # the far plane (no surface) is not ground truth
    m = out["mask"][v0:v1, u0:u1]
    P = backproject(gt, rig.K, rig.pose, (u0, v0))
    spec = pipe.grid
    in_rect = (P[..., 0] >= spec.x_min) & (P[..., 0] < spec.x_max) & (P[..., 1] > spec.y_min) & (P[..., 1] <= spec.y_max)
    t = {"gt_depth": gt, "mask": m, "P": P, "in_rect": in_rect}
    table = np.isfinite(gt) & ~m & (np.abs(P[..., 2]) < TABLE_TOL_M) & in_rect
    if kind == "step":
        x, y, yaw = step
        q = (P[..., :2] - np.array([x, y], np.float32)) @ _rot2(yaw).astype(np.float32)  # block frame
        half = 0.1
        top = np.isfinite(gt) & (np.abs(q[..., 0]) <= half - STEP_INSET_M) & (np.abs(q[..., 1]) <= half - STEP_INSET_M) \
            & (np.abs(P[..., 2] - 0.010) < TABLE_TOL_M)
        far = (np.abs(q[..., 0]) > half + STEP_CLEAR_M) | (np.abs(q[..., 1]) > half + STEP_CLEAR_M)
        t["step_top"] = top
        table = table & far
    t["table"] = table
    if kind == "empty":
        t["table_region"] = table & fold_region_contains(np.nan_to_num(P[..., :2], nan=9.0))
    if kind == "cloth":
        g = build_grid(gt, m, rig.K, rig.pose, spec, (u0, v0))
        lc = layer_count_grid(V, F, spec)
        t.update(gt_grid=g, layers=lc, interior=interior_cells(lc))
    return t


def _plane_stats(P: np.ndarray) -> tuple[float, object]:
    plane, res = fit_plane(P)
    return float(np.sqrt(np.mean(res ** 2)) * 1000.0), plane


def frame_metrics(kind: str, t: dict, res, rig) -> dict:
    """Metrics of one capture for one configuration (module docstring)."""
    u0, v0 = res.roi[:2]
    z = res.depth
    valid = np.isfinite(z)
    Pm = backproject(np.where(valid, z, np.float32(1.0)), rig.K, rig.pose, (u0, v0))
    out: dict = {"time_s": {k: round(float(v), 4) for k, v in res.timings_s.items()}}
    if kind in ("empty", "step"):
        tab = t["table"] & valid
        out["table_valid_share"] = float(tab.sum() / max(int(t["table"].sum()), 1))
        if tab.sum() > 100:
            rms, plane = _plane_stats(Pm[tab])
            if kind == "empty":
                out["plane_rms_mm"] = rms
                reg = t["table_region"] & valid
                out["table_region_valid_share"] = float(reg.sum() / max(int(t["table_region"].sum()), 1))
                if reg.sum() > 100:
                    out["plane_region_rms_mm"] = _plane_stats(Pm[reg])[0]
                g = build_grid(np.where(tab, z, np.nan), tab, rig.K, rig.pose, DEFAULT_GRID, (u0, v0))
                cells = g.mask > 0
                hc = g.height_unclipped[cells]
                if hc.size > 10:
                    Xc, Yc = DEFAULT_GRID.centres()
                    _, r = fit_plane(np.column_stack([Xc[cells], Yc[cells], hc]))
                    out["plane_grid_rms_mm"] = float(np.sqrt(np.mean(r ** 2)) * 1000.0)
            else:
                top = t["step_top"] & valid
                out["step_top_valid_share"] = float(top.sum() / max(int(t["step_top"].sum()), 1))
                if top.sum() > 50:
                    h = plane.height(Pm[top].astype(np.float64))
                    out["step_mm"] = float(np.median(h) * 1000.0)
                    out["step_error_mm"] = out["step_mm"] - 10.0
        return out
    m = t["mask"]
    gtP = t["P"]
    cp = m & np.isfinite(t["gt_depth"]) & t["in_rect"]
    out["cloth_pixels"] = int(cp.sum())
    out["cloth_valid_share"] = float((cp & valid).sum() / max(int(cp.sum()), 1))
    e_px = (Pm[..., 2] - gtP[..., 2])[cp & valid] * 1000.0
    out["px_hist"] = np.histogram(np.clip(e_px, ERR_EDGES_MM[0], ERR_EDGES_MM[-1]), ERR_EDGES_MM)[0].astype(np.int64)
    if e_px.size:
        out["px_mae_mm"] = float(np.mean(np.abs(e_px)))
        out["px_median_mm"] = float(np.median(e_px))
    g, gg = res.grid, t["gt_grid"]
    both = (g.mask > 0) & (gg.mask > 0)
    union = (g.mask > 0) | (gg.mask > 0)
    out["mask_iou"] = float(both.sum() / max(int(union.sum()), 1))
    out["filled_share"] = float((g.filled & (g.mask > 0)).sum() / max(int((g.mask > 0).sum()), 1))
    e = ((g.height_unclipped - gg.height_unclipped) * 1000.0)[both].astype(np.float32)
    lc = np.minimum(t["layers"][both], LAYER_BINS).astype(np.uint8)
    out["_cells"] = (e, lc, t["interior"][both])
    out["cell_mae_mm"] = float(np.mean(np.abs(e))) if e.size else None
    return out


def _seed_task(task: tuple) -> list[dict]:
    """Render one seed's captures and score every configuration on each (a worker)."""
    import cv2

    from real.stereo_render import appearance as ap
    from real.stereo_render import renderer as rr
    from real.stereo_render.cloth_logs import PHASES, load_fold_states

    seed, configs, ablation, keep_fig, threads = task
    cv2.setNumThreads(threads)
    cs = load_fold_states(seed)
    app = ap.sample_appearance(seed)
    frames = [("empty", None, None), ("step", None, None)] + [("cloth", p, None) for p in PHASES]
    if ablation:
        frames += [("cloth", p, a) for p in ("start_settle", "final_settle") for a in (0.0, ap.SHIRT_TEXTURE_MAX)]
    out = []
    with rr.RigStereoRenderer(cs.triangles, cs.uv, cs.state(PHASES[0])) as R:
        rig = R.rig0.perturbed(app.pose_dpos_m, app.pose_drot_deg)
        R.set_camera(rig)
        rect = make_rectifier(ideal_calibration("HD2K", rig.fx, rig.fx, rig.cx, rig.cy, rig.baseline_m))
        pipes = {name: DepthPipeline(rect, rig.pose, params=p) for name, p in configs.items()}
        anyp = next(iter(pipes.values()))
        for kind, phase, tex in frames:
            a = app if tex is None else app.with_shirt_texture(tex)
            R.set_appearance(a)
            step = step_pose(seed) if kind == "step" else None
            R.set_step(step)
            V = cs.state(phase) if kind == "cloth" else None
            R.set_cloth(V)
            o = R.render()
            t = truth(kind, o, rig, anyp, V, cs.triangles, step)
            for name, pipe in pipes.items():
                if tex is not None and name != "frozen":
                    continue
                res = pipe.process(o["left"], o["right"], o["mask"])
                fm = frame_metrics(kind, t, res, rig)
                fm.update(seed=seed, kind=kind, phase=phase, config=name, render_s=round(o["render_s"], 4),
                          shirt_texture=a.shirt_texture, table_kind=a.table_kind, table_contrast=a.table_contrast,
                          ablation_texture=tex)
                if keep_fig and name == "frozen" and kind == "cloth" and tex is None:  # all five phases: the figure and the clip
                    u0, v0, u1, v1 = res.roi
                    fm["_fig"] = {"left": o["left"], "right": o["right"], "gt_depth": o["depth"], "mask": o["mask"],
                                  "roi": np.array(res.roi), "depth": res.depth, "grid_mask": res.grid.mask,
                                  "grid_height": res.grid.height, "gt_grid_height": t["gt_grid"].height,
                                  "layers": t["layers"], "K": rig.K, "R": rig.pose.R, "t": rig.pose.t}
                out.append(fm)
    return out


def _q(x: np.ndarray, q: float) -> float | None:
    return float(np.percentile(x, q)) if x.size else None


def _cell_stats(e: np.ndarray) -> dict:
    if not e.size:
        return {"cells": 0}
    a = np.abs(e)
    return {"cells": int(e.size), "mae_mm": float(a.mean()), "rms_mm": float(np.sqrt(np.mean(e ** 2))),
            "median_mm": float(np.median(e)), "p95_abs_mm": _q(a, 95), "within_2mm": float((a <= 2.0).mean())}


def summarize(frames: list[dict]) -> dict:
    """Per configuration: the sim bars, cloth-cell errors (by phase class and layer count), pixel stats and times."""
    out = {}
    for name in sorted({f["config"] for f in frames}):
        F = [f for f in frames if f["config"] == name and f.get("ablation_texture") is None]
        s: dict = {}
        pl = [f["plane_rms_mm"] for f in F if f["kind"] == "empty" and "plane_rms_mm" in f]
        n_empty = sum(f["kind"] == "empty" for f in F)
        s["plane"] = {"captures": n_empty, "scored": len(pl), "pass": int(sum(x <= PLANE_BAR_MM for x in pl)),
                      "median_rms_mm": _q(np.array(pl), 50), "p90_rms_mm": _q(np.array(pl), 90),
                      "max_rms_mm": max(pl) if pl else None,
                      "grid_median_rms_mm": _q(np.array([f["plane_grid_rms_mm"] for f in F if "plane_grid_rms_mm" in f]), 50),
                      "valid_share_median": _q(np.array([f["table_valid_share"] for f in F if f["kind"] == "empty"]), 50)}
        rg = [f["plane_region_rms_mm"] for f in F if f["kind"] == "empty" and "plane_region_rms_mm" in f]
        if rg:  # supplementary (added after the tuning run, before the evaluation; decision 034)
            s["plane"]["fold_region"] = {"scored": len(rg), "pass": int(sum(x <= PLANE_BAR_MM for x in rg)),
                                         "median_rms_mm": _q(np.array(rg), 50), "p90_rms_mm": _q(np.array(rg), 90),
                                         "max_rms_mm": max(rg)}
        st = [f["step_error_mm"] for f in F if f["kind"] == "step" and "step_error_mm" in f]
        s["step"] = {"captures": sum(f["kind"] == "step" for f in F), "scored": len(st),
                     "pass": int(sum(abs(x) <= STEP_BAR_MM for x in st)), "median_error_mm": _q(np.array(st), 50),
                     "max_abs_error_mm": max(abs(x) for x in st) if st else None}
        cl = [f for f in F if f["kind"] == "cloth"]
        groups = {"all": cl, "flat": [f for f in cl if f["phase"] == "start_settle"],
                  "folded": [f for f in cl if f["phase"] == "final_settle"]}
        cells = {}
        for gname, G in groups.items():
            e = np.concatenate([f["_cells"][0] for f in G]) if G else np.zeros(0, np.float32)
            lc = np.concatenate([f["_cells"][1] for f in G]) if G else np.zeros(0, np.uint8)
            it = np.concatenate([f["_cells"][2] for f in G]) if G else np.zeros(0, bool)
            cg = {**_cell_stats(e), "interior": _cell_stats(e[it]), "by_layers": {}}
            for k in range(1, LAYER_BINS + 1):
                cg["by_layers"][f"{k}+" if k == LAYER_BINS else str(k)] = _cell_stats(e[it & (lc == k)])
            cells[gname] = cg
        s["cloth_cells"] = cells
        hist = np.sum([f["px_hist"] for f in cl], axis=0) if cl else np.zeros(len(ERR_EDGES_MM) - 1, np.int64)
        s["cloth_pixels"] = {"valid_share_median": _q(np.array([f["cloth_valid_share"] for f in cl]), 50) if cl else None,
                             "valid_share_min": min((f["cloth_valid_share"] for f in cl), default=None),
                             "mae_mm_median_capture": _q(np.array([f["px_mae_mm"] for f in cl if "px_mae_mm" in f]), 50),
                             "hist_edges_mm": [float(ERR_EDGES_MM[0]), float(ERR_EDGES_MM[-1]), 0.25], "hist": hist.tolist()}
        s["mask_iou_median"] = _q(np.array([f["mask_iou"] for f in cl]), 50) if cl else None
        s["filled_share_mean"] = float(np.mean([f["filled_share"] for f in cl])) if cl else None
        tt = {k: _q(np.array([f["time_s"][k] for f in F]), 50) for k in ("rectify", "match", "grid", "total")}
        tt["render"] = _q(np.array([f["render_s"] for f in F]), 50)
        s["time_median_s"] = tt
        ab = [f for f in frames if f["config"] == name and f.get("ablation_texture") is not None]
        if ab:
            s["texture_ablation"] = {}
            for tex in sorted({f["ablation_texture"] for f in ab}):
                A = [f for f in ab if f["ablation_texture"] == tex]
                out_t = {}
                for ph in ("start_settle", "final_settle"):
                    G = [f for f in A if f["phase"] == ph]
                    e = np.concatenate([f["_cells"][0] for f in G]) if G else np.zeros(0, np.float32)
                    out_t[ph] = {**_cell_stats(e), "pixel_valid_share_mean": float(np.mean([f["cloth_valid_share"] for f in G])) if G else None,
                                 "pixel_mae_mm_median": _q(np.array([f["px_mae_mm"] for f in G if "px_mae_mm" in f]), 50)}
                s["texture_ablation"][f"{tex:g}"] = out_t
        bins = [(0.0, 0.02), (0.02, 0.05), (0.05, 0.0801)]
        s["by_shirt_texture"] = {}
        for lo, hi in bins:
            G = [f for f in cl if lo <= f["shirt_texture"] < hi]
            e = np.concatenate([f["_cells"][0] for f in G]) if G else np.zeros(0, np.float32)
            s["by_shirt_texture"][f"{lo:g}-{min(hi, 0.08):g}"] = {**_cell_stats(e), "captures": len(G),
                                                                   "pixel_valid_share_mean": float(np.mean([f["cloth_valid_share"] for f in G])) if G else None}
        s["by_table_kind"] = {k: {"plane_median_rms_mm": _q(np.array([f["plane_rms_mm"] for f in F if f["kind"] == "empty" and f["table_kind"] == k and "plane_rms_mm" in f]), 50),
                                  "plane_region_median_rms_mm": _q(np.array([f["plane_region_rms_mm"] for f in F if f["kind"] == "empty" and f["table_kind"] == k and "plane_region_rms_mm" in f]), 50),
                                  "plane_region_pass": int(sum(f.get("plane_region_rms_mm", 1e9) <= PLANE_BAR_MM for f in F if f["kind"] == "empty" and f["table_kind"] == k)),
                                  "plane_pass": int(sum(f.get("plane_rms_mm", 1e9) <= PLANE_BAR_MM for f in F if f["kind"] == "empty" and f["table_kind"] == k)),
                                  "captures": sum(f["kind"] == "empty" and f["table_kind"] == k for f in F)}
                              for k in ("speckle", "grain", "plain")}
        out[name] = s
    return out


def bars_passed(s: dict) -> int:
    return s["plane"]["pass"] + s["step"]["pass"]


def bars_total(s: dict) -> int:
    return s["plane"]["captures"] + s["step"]["captures"]


def choose(summary: dict) -> tuple[str, dict]:
    """Decision 034's tuning rule (module docstring)."""
    rows = []
    for name, s in summary.items():
        rows.append({"name": name, "all_bars": bars_passed(s) == bars_total(s), "passes": bars_passed(s),
                     "fast": (s["time_median_s"]["total"] or 1e9) <= MAX_PIPELINE_S,
                     "mae": s["cloth_cells"]["all"].get("mae_mm", 1e9), "time": s["time_median_s"]["total"] or 1e9})
    ok = [r for r in rows if r["all_bars"] and r["fast"]]
    if ok:
        best = min(ok, key=lambda r: r["mae"])
        tie = [r for r in ok if r["mae"] <= best["mae"] + TIE_MM]
        pick = min(tie, key=lambda r: r["time"])
        why = "meets both sim bars on every tuning capture, within the time budget; lowest cloth-cell MAE (ties by time)"
    else:
        fast = [r for r in rows if r["fast"]] or rows
        top = max(r["passes"] for r in fast)
        pick = min([r for r in fast if r["passes"] == top], key=lambda r: r["mae"])
        why = "no candidate meets both sim bars on every tuning capture: most captures passing, then lowest MAE"
    return pick["name"], {"rule": why, "table": sorted(rows, key=lambda r: (-r["passes"], r["mae"]))}


def round2_candidates(round1: dict, winner: str) -> dict[str, sgbm.SGBMParams]:
    """Single changes that beat the round-1 winner's reference, applied to the winner, and their pairs."""
    base = CANDIDATES[winner]
    ref = round1[winner]["cloth_cells"]["all"]["mae_mm"]
    diffs = {}
    for name, p in CANDIDATES.items():
        if name == winner:
            continue
        s = round1[name]
        if s["cloth_cells"]["all"].get("mae_mm", 1e9) < ref and bars_passed(s) >= bars_passed(round1[winner]):
            d = {k: v for k, v in p.to_dict().items() if v != S4.to_dict()[k] and k != "shifts"}
            if d:
                diffs[name] = d
    out = {}
    for name, d in diffs.items():
        out[f"r2_{winner}+{name}"] = base.with_(**d)
    names = list(diffs)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            d = {**diffs[names[i]], **diffs[names[j]]}
            if len(d) == len(diffs[names[i]]) + len(diffs[names[j]]):
                out[f"r2_{winner}+{names[i]}+{names[j]}"] = base.with_(**d)
    return out


def power_state() -> str | None:
    from training.cloth.sweep import power_state as ps

    return ps()


def run_tasks(seeds, configs, ablation, processes, fig_seed=None, threads=1) -> list[dict]:
    tasks = [(int(s), configs, ablation, s == fig_seed, threads) for s in seeds]
    frames: list[dict] = []
    if processes == 1:
        for t in tasks:
            frames += _seed_task(t)
            print(f"seed {t[0]} done ({len(frames)} rows)", flush=True)
        return frames
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=processes, maxtasksperchild=4) as pool:
        for rows in pool.imap_unordered(_seed_task, tasks, chunksize=1):
            frames += rows
            print(f"seed {rows[0]['seed']} done ({len(frames)} rows)", flush=True)
    return frames


def _jsonable(f: dict) -> dict:
    g = {k: v for k, v in f.items() if not k.startswith("_")}
    if "px_hist" in g:
        g["px_hist"] = None
    return g


def main(argv: list[str] | None = None) -> int:
    from tools.robot_sim import _main_checkout_root, run_record_fields

    ap_ = argparse.ArgumentParser(description="E1 in simulation (decision 034).")
    ap_.add_argument("stage", choices=("tune", "eval", "time"))
    ap_.add_argument("--processes", type=int, default=6)
    ap_.add_argument("--seeds", type=int, default=None, help="use only the first N seeds of the stage's set (a smoke run)")
    ap_.add_argument("--no-record", action="store_true")
    args = ap_.parse_args(argv)
    if not 1 <= args.processes <= MAX_PROCESSES:
        raise SystemExit(f"--processes must be 1 to {MAX_PROCESSES}")
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + f"-E-depth-{args.stage}"
    rec = run_record_fields(REPO_ROOT)
    # E1 runs no robot-sim code: the line pins the lock's commit (the commit this repo is checked against) and keeps the
    # checkout's own HEAD beside it.
    rec["robot_sim_checkout_head"] = rec["robot_sim_commit"]
    rec["robot_sim_commit"] = json.loads((REPO_ROOT / "robot_sim.lock.json").read_text())["commit"]
    out = REPO_ROOT / "runs" / run_id
    out.mkdir(parents=True, exist_ok=True)
    power = {"start": power_state()}
    t0 = time.perf_counter()
    if args.stage == "tune":
        seeds = TUNE_SEEDS[: args.seeds] if args.seeds else TUNE_SEEDS
        frames = run_tasks(seeds, CANDIDATES, False, args.processes)
        round1 = summarize(frames)
        w1, why1 = choose(round1)
        cand2 = round2_candidates(round1, w1)
        frames2 = run_tasks(seeds, cand2, False, args.processes) if cand2 else []
        round2 = summarize(frames2) if frames2 else {}
        allsum = {**round1, **round2}
        allp = {**CANDIDATES, **cand2}
        w, why = choose(allsum)
        summary = {"round1_winner": w1, "round1_choice": why1, "round2_candidates": {k: v.to_dict() for k, v in cand2.items()},
                   "winner": w, "winner_params": allp[w].to_dict(), "winner_digest": allp[w].digest(), "choice": why,
                   "configs": allsum}
        frames += frames2
        seeds_rec = list(seeds)
        configs_rec = {k: v.to_dict() for k, v in allp.items()}
    elif args.stage == "eval":
        seeds = EVAL_SEEDS[: args.seeds] if args.seeds else EVAL_SEEDS
        cfg = {"frozen": sgbm.FROZEN, "baseline": sgbm.BASELINE}
        frames = run_tasks(seeds, cfg, True, args.processes, fig_seed=seeds[0])
        summary = {"configs": summarize(frames), "frozen_params": sgbm.FROZEN.to_dict(), "frozen_digest": sgbm.FROZEN.digest()}
        seeds_rec = list(seeds)
        configs_rec = {k: v.to_dict() for k, v in cfg.items()}
    else:
        seeds = EVAL_SEEDS[: (args.seeds or TIME_SEEDS)]
        cfg = {"frozen": sgbm.FROZEN}
        frames = run_tasks(seeds, cfg, False, 1, threads=-1)
        summary = {"configs": summarize(frames), "frozen_digest": sgbm.FROZEN.digest(),
                   "per_capture_s": [{"seed": f["seed"], "kind": f["kind"], "phase": f["phase"], "render_s": f["render_s"],
                                      **f["time_s"]} for f in frames]}
        seeds_rec = list(seeds)
        configs_rec = {"frozen": sgbm.FROZEN.to_dict()}
    wall = time.perf_counter() - t0
    power["end"] = power_state()
    figs = [f for f in frames if "_fig" in f]
    fig_files = []
    for f in figs:
        p = out / f"figure_{f['seed']}_{f['phase']}.npz"
        np.savez_compressed(p, **f["_fig"])
        fig_files.append(p.name)
    with (out / "frames.jsonl").open("w") as fh:
        for f in frames:
            fh.write(json.dumps(_jsonable(f), default=float, separators=(",", ":")) + "\n")
    import mujoco

    config = {"stage": args.stage, "configs": configs_rec, "grid": DEFAULT_GRID.to_dict(),
              "pipeline": {"h_lo_m": -0.02, "h_hi_m": 0.15}, "processes": args.processes,
              "cloth_source": "20261203-094338-B-gate-fold (flex emp256_m0.5_2k, decision 029)", "mujoco": mujoco.__version__,
              "bars": {"plane_rms_mm": PLANE_BAR_MM, "step_abs_mm": STEP_BAR_MM, "max_pipeline_s": MAX_PIPELINE_S}}
    (out / "summary.json").write_text(json.dumps({"run_id": run_id, "config": config, "summary": summary, "wall_s": wall,
                                                  "power": power, "figures": fig_files}, indent=1, default=float) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "configs"}, indent=1, default=float)[:4000])
    main_root = _main_checkout_root(REPO_ROOT) or REPO_ROOT
    raw = main_root.parent / "bimanual-fold-raw" / "runs" / run_id
    if raw.parent.exists():
        shutil.copytree(out, raw, dirs_exist_ok=True)
    if args.no_record:
        return 0
    chash = hashlib.sha256(json.dumps(config, sort_keys=True, default=float).encode()).hexdigest()
    metrics = summary if args.stage != "time" else {"configs": summary["configs"]}
    slim = json.loads(json.dumps(metrics, default=float))
    for s in slim.get("configs", {}).values():
        s.get("cloth_pixels", {}).pop("hist", None)
    line = {"run_id": run_id, "date": now.isoformat(timespec="seconds"), "kind": {"tune": "study", "eval": "eval", "time": "bench"}[args.stage],
            "phase": "E", "gate": None, **rec, "config_hash": chash, "config": config, "seeds": {"range": [seeds_rec[0], seeds_rec[-1] + 1]},
            "wall_time_s": round(wall, 1), "power": power, "metrics": slim,
            "logs": [f"../bimanual-fold-raw/runs/{run_id}/frames.jsonl", f"../bimanual-fold-raw/runs/{run_id}/summary.json"],
            "media": [],
            "notes": f"E1 sim pre-check, stage {args.stage} (decision 034): rendered ZED Mini pairs (MuJoCo native) of the rig "
                     f"with Gate B's logged flex cloth, OpenCV SGBM, the observation grid; {len(seeds_rec)} training seeds. "
                     "Not a gate (E1's bars apply to real captures). No robot-sim code runs; robot_sim_commit is the lock's."}
    with (REPO_ROOT / "experiments" / "registry.jsonl").open("a") as fh:
        fh.write(json.dumps(line, separators=(",", ":"), default=float) + "\n")
    print(f"wrote runs/{run_id}/ and registry line {run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
