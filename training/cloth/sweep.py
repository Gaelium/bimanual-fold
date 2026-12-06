"""Flex feasibility sweeps: candidate configurations x randomized Tier-1 starts, one registry line per run (decision 028).

    python -m training.cloth.sweep screen          # every candidate on a few seeds (full scripted fold)
    python -m training.cloth.sweep full --configs A,B,...   # chosen candidates on >= 50 seeds
    python -m training.cloth.sweep grid [--exclude A,B]     # every candidate on the full run's 50 seeds
    python -m training.cloth.sweep final --configs A        # one config, randomized miss/slip, measured throughput
    python -m training.cloth.sweep layer-screen             # decision 028 addendum: layering attempts, grid seeds 1000-1004
    python -m training.cloth.sweep layer-grid --configs A,B # the attempts worth it on the grid's 50 seeds
    python -m training.cloth.sweep layer-replicate --configs A,B  # the ones that pass, on fresh seeds 6000-6049

Every stage runs on `--processes` worker processes: 10 by default and at
most 10 (`MAX_PROCESSES`). Since the crash of 2 Dec 2026 (decision 028,
study section 3.6) no multi-process job may run more than 10, and heavy
runs go through the machine's heavy lock and memory guard. The runs before
the crash used 14.

Each run writes runs/<run_id>/episodes.jsonl (one line per episode) and
summary.json, copies them to ../bimanual-fold-raw/runs/<run_id>/, and
appends one line to experiments/registry.jsonl. Seeds are training-range
seeds only (training.seeds.training_seed); every episode draws its garment
(decision 027's randomization, tucks included unless --no-tuck), its Tier-1
start (decision 020's zone) and its grasp noise from its seed.

The candidate grid is `CANDIDATES` below: a base configuration and
one-at-a-time variations of the solver, integrator, timestep, iterations,
elasticity mode, young (through the bending rigidity's prior range),
poisson, thickness, damping, edge constraint, collision mode, contact
margin and radius, friction, grasp mechanism and the fold script, plus the
combinations decision 028 recommends and that recommendation at the
table-friction prior's ends. Stage `grid` runs every candidate on the
`full` stage's seeds, so the two pair episode by episode. The sweep
needs no robot-sim code; the registry line records the robot-sim checkout's
commit anyway (experiments/README.md).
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

from training.cloth import priors
from training.cloth.scene import SceneConfig, config_hash, with_overrides
from training.garment.mesh import MeshConfig
from training.cloth.scripted_fold import TIER1_POS_RANGE_M, TIER1_YAW_RANGE_RAD, FoldScript, seeded_episode
from training.cloth.grasp import MISS_RATE_RANGE, SLIP_RATE_RANGE, GraspNoise
from training.seeds import training_seed

REPO_ROOT = Path(__file__).resolve().parents[2]
GATE_B_EPISODES_PER_HOUR = 500  # spec 6, Gate B: ">= 500 floating-gripper Tier-1 episodes per hour across all cores"
GATE_B_STRETCH_AT_REST = 1.3  # spec 6, Gate B: "worst edge stretch < 1.3x at rest"
GATE_B_LAYERING = 0.01  # spec 6, Gate B: "< 1% of vertices inside another layer"
MAX_PROCESSES = 10  # the memory rule since the crash of 2 Dec 2026: no multi-process job above 10 processes
PROCESSES = 10  # default worker count (the runs before the crash used 14)
# stage -> (first seed, number of seeds); grid uses the full run's seeds so the two pair episode by episode.
# layer-screen and layer-grid (decision 028 addendum, the last flex layering attempts) use the grid's seeds too: the
# screen its first five (two untucked, three tucked), the grid all 50, so every result pairs with the grid seed by seed.
# layer-replicate repeats the configurations that pass on 50 fresh training seeds no flex run has used.
STAGE_SEEDS = {"screen": (100, 4), "full": (1000, 50), "grid": (1000, 50), "final": (5000, 112),
               "layer-screen": (1000, 5), "layer-grid": (1000, 50), "layer-replicate": (6000, 50)}
LAYER_STAGES = ("layer-screen", "layer-grid", "layer-replicate")

B_LO, B_HI = priors.prior_range("bending_rigidity")
T_LO, T_HI = priors.prior_range("thickness")
NU_LO, NU_HI = priors.prior_range("poisson_ratio")
MU_CS_LO, MU_CS_HI = priors.prior_range("friction_cloth_surface")

# name -> (SceneConfig overrides, FoldScript overrides[, garment MeshConfig overrides])
CANDIDATES: dict[str, tuple[dict, ...]] = {
    "base": ({}, {}),
    # integration
    "implicit": ({"integrator": "implicit"}, {}),
    "dt2.5ms": ({"timestep": 0.0025}, {}),
    "dt10ms": ({"timestep": 0.01}, {}),
    "iter50": ({"iterations": 50}, {}),
    "iter200": ({"iterations": 200}, {}),
    # material within decision 026's priors
    "young_lo": ({"bending_rigidity": B_LO}, {}),
    "young_hi": ({"bending_rigidity": B_HI}, {}),
    "poisson_lo": ({"poisson": NU_LO}, {}),
    "poisson_hi": ({"poisson": NU_HI}, {}),
    "thick_lo_fixed_young": ({"thickness": T_LO, "young": priors.NOMINAL_YOUNG}, {}),
    "thick_hi_fixed_young": ({"thickness": T_HI, "young": priors.NOMINAL_YOUNG}, {}),
    "vertex_damping": ({"vertex_damping": 4e-4}, {}),
    "rayleigh_damping": ({"elastic_damping": 0.01}, {}),
    # elasticity and edge constraint modes
    "no_bending": ({"elastic2d": "none"}, {}),
    # MuJoCo's spec compiler refuses a flex with no edge equality and no damping ("not rigid and has no
    # equality constraints or passive forces"), so the stretch candidate carries a small Rayleigh damping
    "stretch_elastic": ({"elastic2d": "both", "edge_equality": "false", "timestep": 0.001, "elastic_damping": 0.001}, {}),
    "seams_keep": ({"seams": "keep"}, {}),
    "seams_band": ({"seams": "band"}, {}),
    "no_stencil_fix": ({"stencil_fix": False, "seams": "keep"}, {}),
    # contact
    "elliptic_friction": ({"cone": "elliptic", "cloth_condim": 3}, {}),
    "spheres_plus_flexself": ({"sphere_selfcollide": "auto"}, {}),
    "flex_self_only": ({"collision": "flex_self", "selfcollide": "auto"}, {}),
    "margin0.3mm": ({"margin": 0.0003}, {}),  # 0.5 mm would start the back layer in contact with the table
    "sphere_r1.0mm": ({"sphere_radius": 0.0010}, {}),
    "sphere_r1.9mm": ({"sphere_radius": 0.0019, "flex_radius": 0.0005}, {}),
    "soft_contact": ({"contact_solref_timeconst": 0.02}, {}),
    "table_mu_lo": ({"friction_table": MU_CS_LO}, {}),
    "table_mu_hi": ({"friction_table": MU_CS_HI}, {}),
    "table_mu_lo_elliptic": ({"friction_table": MU_CS_LO, "cone": "elliptic"}, {}),
    # combinations of the screen's best variations (decision 028, section 13)
    "elliptic_margin": ({"cone": "elliptic", "margin": 0.0003}, {}),
    "elliptic_margin_flexself": ({"cone": "elliptic", "margin": 0.0003, "sphere_selfcollide": "auto"}, {}),
    # the recommended configuration at the table-friction prior's ends (decision 028 section 13's claim)
    "elliptic_margin_mu_lo": ({"cone": "elliptic", "margin": 0.0003, "friction_table": MU_CS_LO}, {}),
    "elliptic_margin_mu_hi": ({"cone": "elliptic", "margin": 0.0003, "friction_table": MU_CS_HI}, {}),
    # grasp mechanism
    "kinematic_grasp": ({"attach": "kinematic"}, {}),
    # fold script
    "script_arc0.6": ({}, {"arc_height_ratio": 0.6}),
    "script_arc1.0": ({}, {"arc_height_ratio": 1.0}),
    "script_sleeve_in_target": ({}, {"sleeve_place": "in_target"}),
    "script_no_gather": ({}, {"gather": False}),
    "script_no_independent": ({}, {"independent": False}),
}

# Decision 028 addendum: the last bounded attempts to get flex under Gate B's layering bar, from elliptic_margin (EM)
# and elliptic_margin_flexself (EMF): (a) spec 6's upper vertex budget, (b) slower and higher hem-fold carries,
# (c) collision patches (MuJoCo's 50-contact cap per patch pair; the elastic flex untouched unless border0),
# (d) combinations. The layer stages run these (and EM, EMF as reproduction controls).
EM = {"cone": "elliptic", "margin": 0.0003}
EMF = {**EM, "sphere_selfcollide": "auto"}
V2K = {"target_vertices": 2000}  # 1,946-1,998 vertices on the grid's 50 shirts, mean edge 16.8 mm (spec 6: 1,000-2,000)
HEM_SLOW = {"hem_carry_speed": 0.15}  # half decision 028's 0.3 m/s
HEM_HIGH = {"hem_arc_height_ratio": 1.2}  # decision 028: 0.8; 1.0 is a semicircle
LAYER_CANDIDATES: dict[str, tuple[dict, ...]] = {
    # (a) vertex budget
    "em_2k": (EM, {}, V2K),
    "emf_2k": (EMF, {}, V2K),
    # (b) hem-fold carries
    "em_hem_slow_high": (EM, {**HEM_SLOW, **HEM_HIGH}),
    "emf_hem_slow": (EMF, HEM_SLOW),
    "emf_hem_high": (EMF, HEM_HIGH),
    "emf_hem_slow_high": (EMF, {**HEM_SLOW, **HEM_HIGH}),
    "emf_hem_slower_high": (EMF, {"hem_carry_speed": 0.075, **HEM_HIGH}),
    # (c) collision patches: (columns, rows) per panel, so 2 x columns x rows patches before empty cells are dropped
    "emp8": ({**EM, "patch_grid": (2, 2)}, {}),
    "emp16": ({**EM, "patch_grid": (4, 2)}, {}),
    "emp32": ({**EM, "patch_grid": (4, 4)}, {}),
    "emp64": ({**EM, "patch_grid": (8, 4)}, {}),
    "emp32_r0.8": ({**EM, "patch_grid": (4, 4), "patch_radius": 0.0008}, {}),
    "emp32_border0": ({**EM, "patch_grid": (4, 4), "patch_border_bending": "zero"}, {}),
    # (d) combinations
    "emp32_hem_slow_high": ({**EM, "patch_grid": (4, 4)}, {**HEM_SLOW, **HEM_HIGH}),
    "emp32_2k": ({**EM, "patch_grid": (4, 4)}, {}, V2K),
    "emp32_2k_hem_slow_high": ({**EM, "patch_grid": (4, 4)}, {**HEM_SLOW, **HEM_HIGH}, V2K),
    # screen round 2 (after 20261203-025952-B-flex-layer-screen: 64 patches still at the cap in 20% of hem-fold steps)
    "emp128": ({**EM, "patch_grid": (8, 8)}, {}),
    "emp256": ({**EM, "patch_grid": (16, 8)}, {}),
    "emp128_m0.5": ({**EM, "patch_grid": (8, 8), "patch_margin": 0.0005}, {}),
    "emp128_r0.8": ({**EM, "patch_grid": (8, 8), "patch_radius": 0.0008}, {}),
    "emp64_hem_slow_high": ({**EM, "patch_grid": (8, 4)}, {**HEM_SLOW, **HEM_HIGH}),
    "emp128_hem_slow_high": ({**EM, "patch_grid": (8, 8)}, {**HEM_SLOW, **HEM_HIGH}),
    "emp128_2k": ({**EM, "patch_grid": (8, 8)}, {}, V2K),
    "emp128_2k_hem_slow_high": ({**EM, "patch_grid": (8, 8)}, {**HEM_SLOW, **HEM_HIGH}, V2K),
    # screen round 3 (after 20261203-032546-B-flex-layer-screen: at 196-202 patches the cap no longer bound on the screen's
    # five seeds (on 50 seeds it still binds in some hem folds: 0.5% of emp256's hem-fold steps on the grid's), a 0.5 mm
    # patch margin helped at 108, and a probe of emp256 seed 1001 had CG at its 100 iterations through the whole hem carry)
    "emp256_m0.5": ({**EM, "patch_grid": (16, 8), "patch_margin": 0.0005}, {}),
    "emp256_iter200": ({**EM, "patch_grid": (16, 8), "iterations": 200}, {}),
    "emp256_m0.5_iter200": ({**EM, "patch_grid": (16, 8), "patch_margin": 0.0005, "iterations": 200}, {}),
    "emp256_m0.5_2k": ({**EM, "patch_grid": (16, 8), "patch_margin": 0.0005}, {}, V2K),
    # what splitting the elastic flex itself into 64 patches would cost, paired with emp64 on the grid's 50 seeds
    "emp64_border0": ({**EM, "patch_grid": (8, 4), "patch_border_bending": "zero"}, {}),
}
assert not set(LAYER_CANDIDATES) & set(CANDIDATES)
GRID_CANDIDATES = tuple(CANDIDATES)  # decision 028's grid, as its runs had it (the `screen` and `grid` stages' default)
CANDIDATES.update(LAYER_CANDIDATES)

# Connor, 4 Dec 2026 (the flex fold-rate item, training/cloth/fold_rate.py): why the patch configurations fold less
# often. His test first: the Gate B cloth (emp256_m0.5_2k) with elliptic cones (already in it, from EM) and decision
# 026's cloth-cloth friction 0.404 (in its record, but inactive at condim 1): cloth-cloth contacts at condim 3. Run by
# training.cloth.fold_rate, not by this module's stages (none of them runs these by default).
EMP256_M05 = {**EM, "patch_grid": (16, 8), "patch_margin": 0.0005}
FOLD_RATE_CANDIDATES: dict[str, tuple[dict, ...]] = {
    "emp256_m0.5_2k_mu": ({**EMP256_M05, "cloth_condim": 3}, {}, V2K),
    # The same with a 256 MB MuJoCo arena (<size memory>): at 64 MB, 39 of the first test's 50 episodes overflowed the
    # arena (mjWARN_CNSTRFULL) in the start settle, on 111 steps. On such a step MuJoCo clears every constraint row
    # (arenaAllocEfc calls mj_clearEfc: nefc = 0), so the table contacts, the cloth-cloth contacts and the edge equalities
    # all vanish for that step, and the layers fell through each other (run 20261204-192313-B-flex-fold-rate;
    # tests/test_flex_fold_rate.py shows the mechanism on a toy scene). The variant changes the arena size and nothing else.
    "emp256_m0.5_2k_mu_mem256": ({**EMP256_M05, "cloth_condim": 3, "memory_mb": 256}, {}, V2K),
    # Script-only variants of the Gate B cloth (the cloth unchanged): the hem fold's arc lowered from 0.8 to 0.4 and 0.2 of
    # half the pick-place distance. In the Gate B cloth part of the cloth that ends outside the target gets there during
    # the hem carry, which spreads the right side and the collar (docs/studies/flex-fold-rate.md, section 3; the left
    # side's overflow arises earlier, in the right side fold); decision 028 tried only higher and slower hem carries.
    "emp256_m0.5_2k_hem_arc0.4": (EMP256_M05, {"hem_arc_height_ratio": 0.4}, V2K),
    "emp256_m0.5_2k_hem_arc0.2": (EMP256_M05, {"hem_arc_height_ratio": 0.2}, V2K),
}
assert not set(FOLD_RATE_CANDIDATES) & set(CANDIDATES)
CANDIDATES.update(FOLD_RATE_CANDIDATES)

# Connor, 5 Dec 2026 (decision 037): emp256_m0.5_2k_mu_mem256 is the training cloth (condim-3 cloth contacts, so decision
# 026's mu 0.404 acts, elliptic cones, a 256 MB arena), and Gate B is re-run on it. Before that re-run, one check on the
# 50 study seeds 1000-1049: the same cloth with the solver's iteration cap at 200 (it averages 91 against a cap of 100).
# A check, not a config change: the training cloth keeps 100 iterations (and ls_iterations 50); the variant changes
# `iterations` and nothing else. Run by training.cloth.fold_rate, not by this module's stages.
TRAINING_CLOTH = "emp256_m0.5_2k_mu_mem256"
FRICTION_CHECK_CANDIDATES: dict[str, tuple[dict, ...]] = {
    "emp256_m0.5_2k_mu_mem256_it200": ({**EMP256_M05, "cloth_condim": 3, "memory_mb": 256, "iterations": 200}, {}, V2K),
}
assert not set(FRICTION_CHECK_CANDIDATES) & set(CANDIDATES)
CANDIDATES.update(FRICTION_CHECK_CANDIDATES)


def candidate(name: str) -> tuple[SceneConfig, FoldScript]:
    sc, fs_ = CANDIDATES[name][:2]
    return with_overrides(SceneConfig(), **sc), FoldScript(**fs_)


def candidate_mesh(name: str) -> MeshConfig | None:
    """The candidate's garment mesh configuration, or None for decision 027's default."""
    parts = CANDIDATES[name]
    return MeshConfig(**parts[2]) if len(parts) > 2 and parts[2] else None


def candidate_record(name: str) -> dict:
    """What the registry line records of a candidate; the garment key only when the candidate sets one."""
    cfg, script = candidate(name)
    out = {"scene": cfg.to_dict(), "script": script.to_dict(), "scene_hash": cfg.hash()}
    mc = candidate_mesh(name)
    if mc is not None:
        out["garment_mesh"] = asdict(mc)
    return out


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score interval (decision 001)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def _task(args: tuple) -> dict:
    name, seed, tuck, noise, also_tau = args
    cfg, script = candidate(name)
    t0 = time.perf_counter()
    try:
        r = seeded_episode(seed, cfg, script, noise=noise, tuck=tuck, layering_also_tau=also_tau, mesh_config=candidate_mesh(name))
        r.pop("grasp_log", None)
        r["config"] = name
        r["error"] = None
    except Exception as e:  # a crash is a result too (kept and counted)
        r = {"config": name, "seed": seed, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-2000:],
             "ok": False, "finite": False, "metric": {"success": False}}
    r["task_wall_s"] = time.perf_counter() - t0
    r["pid"] = os.getpid()
    return r


def _num(rs: list[dict], key: str) -> list[float]:
    return [float(r[key]) for r in rs if r.get(key) is not None and isinstance(r.get(key), (int, float)) and math.isfinite(float(r[key]))]


def _folded_rest_stretch(r: dict) -> float | None:
    """An episode's worst edge stretch at rest after its folds: the largest over each fold's settle and the final settle."""
    v = [st.get("rest_stretch") for st in r.get("steps", [])] + [r.get("final_rest_stretch")]
    v = [float(x) for x in v if isinstance(x, (int, float)) and math.isfinite(float(x))]
    return max(v) if v else None


def summarize(rs: list[dict], wall_s: float | None = None, processes: int | None = None) -> dict:
    """One configuration's metrics. With `processes`, the episodes-per-hour estimate is at that count, under a key that
    names it; with `wall_s` too (a single-configuration run), the measured rate as well."""
    n = len(rs)
    succ = sum(1 for r in rs if r.get("metric", {}).get("success"))
    lo, hi = wilson(succ, n)
    steps_lay = [[s.get("layering", {}).get("fraction") for s in r.get("steps", [])] for r in rs]
    lay_all = [v for row in steps_lay for v in row if v is not None]
    per_fold = {}
    for i, nm in enumerate(("left_side", "right_side", "hem_up")):
        v = [row[i] for row in steps_lay if len(row) > i and row[i] is not None]
        if v:
            per_fold[nm] = {"mean": float(np.mean(v)), "max": float(np.max(v)), "frac_below_1pct": float(np.mean(np.array(v) < GATE_B_LAYERING))}
    warn: dict[str, int] = {}
    for r in rs:
        for k, v in (r.get("warnings") or {}).items():
            warn[k] = warn.get(k, 0) + int(v)
    rest = _num(rs, "rest_stretch")
    folded = [v for v in (_folded_rest_stretch(r) for r in rs) if v is not None]
    peak = _num(rs, "peak_stretch")
    rtf = _num(rs, "rtf")
    sim = _num(rs, "sim_time_s")
    task = _num(rs, "task_wall_s")
    iou = [float(r["metric"]["iou"]) for r in rs if "iou" in r.get("metric", {})]
    tucked = [r for r in rs if r.get("tuck")]
    untucked = [r for r in rs if not r.get("tuck")]
    also: dict[str, dict] = {}
    for r in rs:
        for i, st in enumerate(r.get("steps", [])[:3]):
            for a in st.get("layering_also", []):
                if a.get("fraction") is not None:
                    also.setdefault(f"{a['tau_m']:g}", {}).setdefault(("left_side", "right_side", "hem_up")[i], []).append(a["fraction"])
    out = {
        "episodes": n,
        "errors": sum(1 for r in rs if r.get("error")),
        "nan": sum(1 for r in rs if r.get("finite") is False and not r.get("error")),
        "explosions": sum(1 for r in rs if r.get("exploded")),
        "not_ok": sum(1 for r in rs if not r.get("ok")),
        "mujoco_warnings": warn,
        "rest_stretch_max": max(rest) if rest else None,
        "rest_stretch_p95": float(np.percentile(rest, 95)) if rest else None,
        "rest_stretch_over_1.3": sum(1 for v in rest if v >= GATE_B_STRETCH_AT_REST),
        # after each fold's settle and the final settle (per episode, the worst of them)
        "rest_stretch_folded_max": max(folded) if folded else None,
        "rest_stretch_folded_p95": float(np.percentile(folded, 95)) if folded else None,
        "rest_stretch_folded_over_1.3": sum(1 for v in folded if v >= GATE_B_STRETCH_AT_REST),
        "peak_stretch_max": max(peak) if peak else None,
        "peak_stretch_median": float(np.median(peak)) if peak else None,
        "layering_per_fold": per_fold,
        "layering_all_folds_max": max(lay_all) if lay_all else None,
        "layering_folds_below_1pct": float(np.mean(np.array(lay_all) < GATE_B_LAYERING)) if lay_all else None,
        **({"layering_per_fold_also": {tau: {fold: {"mean": float(np.mean(v)), "max": float(np.max(v)),
                                                     "frac_below_1pct": float(np.mean(np.array(v) < GATE_B_LAYERING))}
                                              for fold, v in folds.items()} for tau, folds in also.items()}} if also else {}),
        "success": succ,
        "success_rate": succ / n if n else None,
        "success_wilson95": [lo, hi],
        "success_untucked": [sum(1 for r in untucked if r.get("metric", {}).get("success")), len(untucked)],
        "success_tucked": [sum(1 for r in tucked if r.get("metric", {}).get("success")), len(tucked)],
        "iou_median": float(np.median(iou)) if iou else None,
        "iou_min": float(np.min(iou)) if iou else None,
        "area_ratio_median": float(np.median([r["metric"]["area_ratio"] for r in rs if "area_ratio" in r.get("metric", {})])) if iou else None,
        "off_table_episodes": sum(1 for r in rs if r.get("metric", {}).get("vertices_off_table", 0) > 0),
        "rtf_per_process_mean": float(np.mean(rtf)) if rtf else None,
        "sim_time_per_episode_s": float(np.mean(sim)) if sim else None,
        "wall_per_episode_s_mean": float(np.mean(task)) if task else None,
        "solver_iter_mean": float(np.mean(_num(rs, "solver_iter_mean"))) if _num(rs, "solver_iter_mean") else None,
        "solver_iter_max": max(_num(rs, "solver_iter_max")) if _num(rs, "solver_iter_max") else None,
        "ncon_max": max(_num(rs, "ncon_max")) if _num(rs, "ncon_max") else None,
    }
    if processes:
        out["processes"] = int(processes)
        if task:
            out[f"episodes_per_hour_at_{int(processes)}_processes_est"] = int(processes) * 3600.0 / float(np.mean(task))
        if wall_s:
            out["episodes_per_hour_measured"] = n / wall_s * 3600.0
            out["wall_s"] = wall_s
    return out


def summaries(results: dict[str, list[dict]], wall_s: float, processes: int) -> dict[str, dict]:
    """Per-configuration summaries of one run: every estimate at the run's process count; the measured rate only when
    the run holds one configuration (its wall time is then that configuration's)."""
    if len(results) == 1:
        return {c: summarize(v, wall_s, processes) for c, v in results.items()}
    return {c: summarize(v, processes=processes) for c, v in results.items()}


def thresholds(text: str) -> tuple[float, ...]:
    """argparse type for --layering-also-tau: comma-separated positive thresholds in metres."""
    try:
        v = tuple(float(x) for x in text.split(","))
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"--layering-also-tau takes metres, comma-separated: {text!r}") from e
    if not all(math.isfinite(t) and t > 0 for t in v):
        raise argparse.ArgumentTypeError(f"--layering-also-tau thresholds must be positive: {text!r}")
    return v


def power_state() -> str | None:
    """`pmset -g batt` in one line ("AC Power; 100%; charged"), or None where pmset is missing. Timed runs record it:
    on battery power the same episodes ran 15-17% slower (study section 3.9)."""
    import re
    import subprocess

    try:
        out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    src = re.search(r"drawing from '([^']+)'", out)
    bat = re.search(r"\t(\d+%);\s*([^;]+);", out)
    parts = [src.group(1) if src else None, *(bat.groups() if bat else ())]
    return "; ".join(x.strip() for x in parts if x) or None


def process_count(text: str) -> int:
    """argparse type for --processes: 1 to MAX_PROCESSES (the memory rule), else a usage error before anything runs."""
    n = int(text)
    if not 1 <= n <= MAX_PROCESSES:
        raise argparse.ArgumentTypeError(f"--processes must be 1 to {MAX_PROCESSES} (memory rule since 2 Dec 2026), got {n}")
    return n


def run(stage: str, configs: list[str], seeds: list[int], tuck: bool, noise_mode: str, processes: int, out: Path,
        layering_also_tau: tuple[float, ...] = ()) -> tuple[dict, float]:
    if not 1 <= int(processes) <= MAX_PROCESSES:
        raise ValueError(f"processes must be 1 to {MAX_PROCESSES} (memory rule since 2 Dec 2026), got {processes}")
    tasks = []
    for name in configs:
        for s in seeds:
            training_seed(s)
            noise = (MISS_RATE_RANGE, SLIP_RATE_RANGE) if noise_mode == "randomized" else GraspNoise()
            tasks.append((name, int(s), tuck, noise, tuple(layering_also_tau)))
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    results: dict[str, list[dict]] = {c: [] for c in configs}
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=processes, maxtasksperchild=8) as pool, (out / "episodes.jsonl").open("w") as f:
        for r in pool.imap_unordered(_task, tasks, chunksize=1):
            results[r["config"]].append(r)
            f.write(json.dumps(r, default=float, separators=(",", ":")) + "\n")
            f.flush()
            done = sum(len(v) for v in results.values())
            print(f"[{done}/{len(tasks)}] {r['config']} seed {r['seed']} success={r.get('metric', {}).get('success')} "
                  f"iou={r.get('metric', {}).get('iou')} err={r.get('error')} wall={r['task_wall_s']:.0f}s", flush=True)
    wall = time.perf_counter() - t0
    return summaries(results, wall, processes), wall


def main(argv: list[str] | None = None) -> int:
    from tools.robot_sim import run_record_fields

    ap = argparse.ArgumentParser(description="Flex feasibility sweeps (decision 028).")
    ap.add_argument("stage", choices=list(STAGE_SEEDS))
    ap.add_argument("--configs", default=None, help="comma-separated candidate names (default: all for screen and grid)")
    ap.add_argument("--exclude", default=None, help="comma-separated candidate names to leave out (screen and grid)")
    ap.add_argument("--seed-start", type=int, default=None)
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--no-tuck", action="store_true", help="drop decision 027's tucked starts (probability 0)")
    ap.add_argument("--processes", type=process_count, default=PROCESSES,
                    help=f"worker processes, 1 to {MAX_PROCESSES} (default {PROCESSES})")
    ap.add_argument("--layering-also-tau", type=thresholds, default=(),
                    help="extra layering thresholds in metres, reported next to the default (decision 026's nominal thickness)")
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--supersedes", default=None, help="run_id this run corrects (experiments/README.md, Corrections)")
    args = ap.parse_args(argv)
    s0, n = STAGE_SEEDS[args.stage]
    s0 = args.seed_start if args.seed_start is not None else s0
    n = args.seeds if args.seeds is not None else n
    if args.configs:
        configs = args.configs.split(",")
    elif args.stage in ("screen", "grid"):
        configs = list(GRID_CANDIDATES)  # decision 028's grid, as its runs had it
    elif args.stage in LAYER_STAGES:
        configs = ["elliptic_margin", "elliptic_margin_flexself", *LAYER_CANDIDATES]
    else:
        configs = ["base"]
    excluded = args.exclude.split(",") if args.exclude else []
    for c in configs + excluded:
        if c not in CANDIDATES:
            raise SystemExit(f"unknown candidate {c!r}")
    configs = [c for c in configs if c not in excluded]
    seeds = list(range(s0, s0 + n))
    noise_mode = "randomized" if args.stage == "final" else "zero"
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + f"-B-flex-{args.stage}"
    rec = run_record_fields(REPO_ROOT)
    out = REPO_ROOT / "runs" / run_id
    cfg = {
        "stage": args.stage,
        "candidates": {c: candidate_record(c) for c in configs},
        "seeds": [seeds[0], seeds[-1] + 1],
        "tuck": not args.no_tuck,
        "grasp_noise": {"mode": noise_mode, "miss_range": MISS_RATE_RANGE, "slip_range": SLIP_RATE_RANGE},
        "tier1_zone": {"pos_range_m": TIER1_POS_RANGE_M, "yaw_range_rad": TIER1_YAW_RANGE_RAD, "decision": "020"},
        "garment": "training.garment.randomize.sample_garment (decision 027)",
        "processes": args.processes,
        "material_priors": priors.SOURCE,
        **({"layering_also_tau_m": list(args.layering_also_tau)} if args.layering_also_tau else {}),
        **({"excluded": excluded} if excluded else {}),
    }
    import mujoco

    cfg["mujoco"] = mujoco.__version__
    power = {"start": power_state()}
    summary, wall = run(args.stage, configs, seeds, not args.no_tuck, noise_mode, args.processes, out,
                        layering_also_tau=args.layering_also_tau)
    power["end"] = power_state()
    (out / "summary.json").write_text(json.dumps({"run_id": run_id, "config": cfg, "summary": summary, "wall_s": wall, "power": power},
                                                 indent=1, default=float) + "\n")
    print(json.dumps(summary, indent=1, default=float)[:6000])
    if args.no_record:
        return 0
    line = {
        "run_id": run_id,
        "date": now.isoformat(timespec="seconds"),
        "kind": "study",
        "phase": "B",
        "gate": None,
        **rec,
        "config_hash": config_hash(cfg),
        "config": cfg,
        "seeds": {"range": [seeds[0], seeds[-1] + 1]},
        "wall_time_s": round(wall, 1),
        "power": power,
        "metrics": summary,
        "logs": [f"runs/{run_id}/episodes.jsonl", f"runs/{run_id}/summary.json", f"../bimanual-fold-raw/runs/{run_id}/"],
        "media": [],
        **({"supersedes": args.supersedes} if args.supersedes else {}),
        "notes": (f"Flex layering attempts {args.stage} (decision 028 addendum): vertex budget, hem-fold carries, collision patches "
                  f"and combinations from elliptic_margin and elliptic_margin_flexself, "
                  + ("on fresh training seeds (replicate), " if args.stage == "layer-replicate" else "on the grid's starts, ")
                  if args.stage in LAYER_STAGES else
                  f"Flex feasibility {args.stage} (decision 028): MuJoCo 3.7.0 flex garment, floating grippers, scripted three-step fold, ")
                 + f"{len(configs)} config(s) x {len(seeds)} training seeds on {args.processes} processes. Not a Gate B run.",
    }
    with (REPO_ROOT / "experiments" / "registry.jsonl").open("a") as f:
        f.write(json.dumps(line, separators=(",", ":"), default=float) + "\n")
    raw_root = _raw_root()
    if raw_root is not None:
        shutil.copytree(out, raw_root / "runs" / run_id)
    print(f"wrote runs/{run_id}/, registry line {run_id}")
    return 0


def _raw_root() -> Path | None:
    from tools.robot_sim import _main_checkout_root

    main = _main_checkout_root(REPO_ROOT) or REPO_ROOT
    raw = main.parent / "bimanual-fold-raw"
    return raw if raw.exists() else None


if __name__ == "__main__":
    raise SystemExit(main())
