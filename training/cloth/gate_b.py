"""Gate B on the training cloth: the stability, layering and throughput runs (spec 6; decision 029).

    python -m training.cloth.gate_b fold      # 1,000 floating-gripper Tier-1 fold episodes, seeds 20000-20999
    python -m training.cloth.gate_b stress    # 500 pick-and-place and 500 drop episodes, seeds 21000-21999
    python -m training.cloth.gate_b throughput --processes 14   # the fold run's 1,000 episodes on up to 14 processes

Spec 6, Gate B (M5 Pro):
- Stability: "2,000 randomized episodes (drops, pick-and-place, all three folds) with no NaN, explosion or solver
  halt; worst edge stretch < 1.3x at rest";
- Layering: "After each fold, < 1% of vertices inside another layer; a depth render of the folded shirt shows the
  expected layer count" (the depth render: training/cloth/gate_b_depth.py);
- Headless throughput: ">= 500 floating-gripper Tier-1 episodes per hour across all cores".

Protocol (written before any Gate B episode ran; decision 029 records it):
- **Backend and configuration.** Spec 6 runs the bake-off "in this order; take the first that passes Gate B": MuJoCo
  flex first. The configuration is the decision 028 addendum's `emp256_m0.5_2k` (training.cloth.sweep), the one
  flex configuration that passed the layering pre-check on two 50-seed sets. Nothing in it is tuned here.
- **Seeds.** Training-range seeds no earlier run used (experiments/heldout_seeds.json; `training_seed` refuses the
  reserved range): `fold` 20000-20999, `stress` 21000-21999 (21000-21499 pick-and-place, 21500-21999 drops).
- **Randomization, every episode, from its seed.** The garment (decision 027: size x0.9-1.1, proportions, wrinkles,
  at most one tuck) at spec 6's 2,000-vertex budget, its Tier-1 start (decision 020's zone), and its material from
  decision 026's ranges with their own sampling laws (`MATERIAL_KEYS`: areal density, bending rigidity, Poisson
  ratio, cloth-on-table friction; the flex's shell thickness is a free knob in this bend-only mode and cloth-cloth
  contacts are frictionless in this configuration, so those two are not drawn).
- **Episode kinds.**
  - `fold`: decision 028's scripted three-step fold (left side, right side, hem up with both grippers at once), no
    grasp noise, so that every fold is executed and the layering after it is the cloth's, not the grasp noise's.
  - `pick_place`: grasp noise (miss and slip rates each drawn per episode from decision 028's U(0, 0.3)); one to three
    random pick-and-place primitives, each with one gripper or both (`random_pick_place`).
  - `drop`: grasp noise as above; one gripper picks a random keypoint, lifts it to 0.15-0.35 m above the table and
    lets go; the cloth falls and settles for 2 s (`DROP`).
- **Floating grippers only.** Spec 6 asks for full arms for every gate; this episode runner has no full-arm mode
  (decision 028's scene carries two mocap grippers and no arms), so every Gate B episode here is a floating-gripper
  episode, and the records say so.
- **Checks.** Stability: every one of the 2,000 episodes `stable()` (the decision 028 addendum's definition). Layering:
  over the 1,000 `fold` episodes, the mean fraction inside another layer after each of the three folds below 1%
  (training/cloth/layering.py at decision 026's 0.8345 mm, unchanged); the share of episodes at or over 1% after each
  fold is reported next to it. Throughput: the `fold` run's measured rate, episodes / run wall time, on 10 worker
  processes (the memory rule's cap since 2 Dec 2026; the Mac has 15 cores).

Connor's answer 1 (3 Dec 2026, decision 029): Gate B's throughput may be measured on more than 10 processes, still
under the memory guard. The `throughput` stage runs the `fold` stage's 1,000 episodes (the same seeds, so its records
pair with the fold run's episode by episode) on up to `THROUGHPUT_MAX_PROCESSES` (14 of the 15 cores); its measured
rate is Gate B's throughput. Every other stage keeps the 10-process cap.

Outputs per run: runs/<run_id>/episodes.jsonl, summary.json and traj/<seed>.npz (the cloth's vertex positions at every
step boundary, float32, spec 10's trajectory log), copied to ../bimanual-fold-raw/runs/<run_id>/, and one registry
line. At most 10 processes (`MAX_PROCESSES`; the `throughput` stage up to 14); every array is sized by the mesh, never by the simulated state.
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

from training.cloth import priors, sweep
from training.cloth.grasp import MISS_RATE_RANGE, SLIP_RATE_RANGE, GraspNoise, JawVolume
from training.cloth.scene import GRIPPER_CLOSED_RAD, GRIPPER_OPEN_RAD, SceneConfig, build_scene, config_hash, with_overrides
from training.cloth.scripted_fold import (TIER1_POS_RANGE_M, TIER1_YAW_RANGE_RAD, Episode, EpisodeRecorder, FoldScript,
                                          _layering_record, episode_rng, run_episode, sample_noise, seeded_garment,
                                          start_pose)
from training.eval import fold_metric
from training.kinematics import grasp as kgrasp
from training.seeds import training_seed

REPO_ROOT = Path(__file__).resolve().parents[2]
GATE_CONFIG = "emp256_m0.5_2k"  # decision 028 addendum: the flex configuration that passed the layering pre-check twice
MAX_PROCESSES = sweep.MAX_PROCESSES  # 10: the memory rule since 2 Dec 2026
# Connor's answer 1 (3 Dec 2026): the throughput measurement only may use more than 10 processes, under the memory guard
THROUGHPUT_STAGE = "throughput"
THROUGHPUT_MAX_PROCESSES = 14  # of the M5 Pro's 15 cores
GATE_B_EPISODES = 2000  # spec 6: "2,000 randomized episodes"
GATE_B_EPISODES_PER_HOUR = sweep.GATE_B_EPISODES_PER_HOUR  # 500
GATE_B_STRETCH_AT_REST = sweep.GATE_B_STRETCH_AT_REST  # 1.3
GATE_B_LAYERING = sweep.GATE_B_LAYERING  # 0.01
FOLDS = ("left_side", "right_side", "hem_up")
# stage -> (first seed, number of seeds); fresh training-range seeds (no earlier registry run used 20000-21999)
STAGES = {"fold": (20000, 1000), "stress": (21000, 1000)}
STRESS_DROP_FROM = 21500  # stress seeds below: pick_place; from here: drop
# decision 026 parameters drawn per episode -> the SceneConfig field each sets
MATERIAL_KEYS = {"areal_density": "areal_density", "bending_rigidity": "bending_rigidity", "poisson_ratio": "poisson",
                 "friction_cloth_surface": "friction_table"}
MATERIAL_STREAM_KEY = (29, 1)  # SeedSequence spawn keys (the decision number): material draws
ACTION_STREAM_KEY = (29, 2)  # pick-and-place and drop draws
PICK_PLACE = {"primitives": (1, 3), "p_bimanual": 0.5, "distance_m": (0.05, 0.25), "jitter_m": 0.02, "table_inset_m": 0.05}
DROP = {"tip_height_m": (0.15, 0.35), "offset_m": (0.0, 0.10), "lift_speed_m_s": 0.3, "hold_s": 0.3, "fall_settle_s": 2.0,
        "table_inset_m": 0.05}


# ---------------------------------------------------------------------------
# Episode definitions
# ---------------------------------------------------------------------------

def episode_kind(seed: int) -> str:
    """The kind of a Gate B episode, from its seed's stage range."""
    s = training_seed(seed)
    lo, n = STAGES["fold"]
    if lo <= s < lo + n:
        return "fold"
    lo, n = STAGES["stress"]
    if lo <= s < lo + n:
        return "pick_place" if s < STRESS_DROP_FROM else "drop"
    raise ValueError(f"seed {s} is not a Gate B seed ({STAGES})")


def _stream(seed: int, key: tuple[int, ...]) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(training_seed(seed), spawn_key=key)))


def sample_material(seed: int) -> dict[str, float]:
    """Decision 026's material for an episode: each of MATERIAL_KEYS from its prior range with the prior's own law."""
    rng = _stream(seed, MATERIAL_STREAM_KEY)
    out = {}
    for name in MATERIAL_KEYS:
        _, (lo, hi), law = priors.PRIORS[name]
        u = float(rng.uniform())
        if law == "log-uniform":
            out[name] = float(math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo))))
        elif law == "uniform":
            out[name] = float(lo + u * (hi - lo))
        else:
            raise ValueError(f"{name}: sampling law {law!r}")
    return out


def gate_scene(seed: int, name: str = GATE_CONFIG) -> tuple[SceneConfig, FoldScript, dict[str, float]]:
    """The configuration's scene with the episode's material, its fold script, and the material drawn."""
    cfg, script = sweep.candidate(name)
    mat = sample_material(seed)
    return with_overrides(cfg, **{MATERIAL_KEYS[k]: v for k, v in mat.items()}), script, mat


def _table_box(cfg: SceneConfig, inset: float) -> tuple[float, float, float, float]:
    hx, hy = cfg.table_half
    cx, cy = cfg.table_center
    return (cx - hx + inset, cx + hx - inset, cy - hy + inset, cy + hy - inset)


def _clip_xy(p: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    return np.array([min(max(float(p[0]), box[0]), box[1]), min(max(float(p[1]), box[2]), box[3])])


def keypoint_vertex(keypoints: dict, name: str) -> int:
    """A labelled keypoint's front-layer vertex, or its back-layer one where the front panel has none (collar_back)."""
    kp = keypoints[name]
    return int(kp["front"] if kp.get("front") is not None else kp["back"])


def random_pick_place(rng: np.random.Generator, keypoints: dict, x_now: np.ndarray, cfg: SceneConfig
                      ) -> tuple[dict[str, int], dict[str, np.ndarray]]:
    """One random pick-and-place primitive: ({gripper: vertex}, {gripper: place xy (world)}).

    One gripper or both (probability PICK_PLACE["p_bimanual"]) take distinct labelled keypoints (`keypoint_vertex`); both move by one random displacement (length U(0.05, 0.25) m, direction uniform) plus their own jitter
    (U(-2, 2) cm per axis), so two grippers carry the cloth rather than pull it apart. The left gripper takes the pick
    with the smaller x. Places are clipped to the table top inset by 5 cm. The draws come in a fixed order, so the
    episode's action stream does not depend on the state; only the gripper assignment and the place do.
    """
    names = sorted(keypoints)
    two = bool(rng.uniform() < PICK_PLACE["p_bimanual"])
    idx = rng.choice(len(names), size=2 if two else 1, replace=False)
    r = float(rng.uniform(*PICK_PLACE["distance_m"]))
    th = float(rng.uniform(0.0, 2.0 * math.pi))
    jit = rng.uniform(-PICK_PLACE["jitter_m"], PICK_PLACE["jitter_m"], size=(2, 2))
    verts = [keypoint_vertex(keypoints, names[int(i)]) for i in idx]
    d = r * np.array([math.cos(th), math.sin(th)])
    box = _table_box(cfg, PICK_PLACE["table_inset_m"])
    if two:
        verts.sort(key=lambda v: float(x_now[v, 0]))
        grippers = ["left", "right"]
    else:
        grippers = ["left" if float(x_now[verts[0], 0]) < 0.0 else "right"]
    picks = {g: v for g, v in zip(grippers, verts)}
    places = {g: _clip_xy(x_now[v, :2] + d + jit[k], box) for k, (g, v) in enumerate(picks.items())}
    return picks, places


def drop_step(ep: Episode, rng: np.random.Generator, keypoints: dict) -> dict:
    """One gripper picks a random keypoint, lifts it to DROP["tip_height_m"] above the table at a random horizontal
    offset, holds, lets go in the air, rises away; the cloth falls and settles for DROP["fall_settle_s"]."""
    sc, sp = ep.scene, ep.script
    cap0, phys0 = ep.stats.get("cap_steps"), ep.stats["physics_steps"]
    log_start = len(ep.grasp.log)
    names = sorted(keypoints)
    v = keypoint_vertex(keypoints, names[int(rng.integers(len(names)))])
    tip_h = float(rng.uniform(*DROP["tip_height_m"]))
    r = float(rng.uniform(*DROP["offset_m"]))
    th = float(rng.uniform(0.0, 2.0 * math.pi))
    x = sc.positions()
    g = "left" if float(x[v, 0]) < 0.0 else "right"
    tip = JawVolume().tip_below_tcp
    pxy = x[v, :2]
    inward = x[:, :2].mean(axis=0) - pxy
    ep.rot[g] = kgrasp.top_down(math.atan2(inward[1], inward[0]) if np.linalg.norm(inward) > 1e-6 else 0.0)
    pick = np.array([pxy[0], pxy[1], sp.grasp_tip_height + tip])
    approach = pick + np.array([0.0, 0.0, sp.approach_height])
    top_xy = _clip_xy(pxy + r * np.array([math.cos(th), math.sin(th)]), _table_box(sc.config, DROP["table_inset_m"]))
    top = np.array([top_xy[0], top_xy[1], tip_h + tip])
    for k in ep.angle:
        ep.angle[k] = GRIPPER_OPEN_RAD
    ep._set_all({g: approach})
    ok = ep._move({g: approach}, {g: pick}, sp.approach_height / sp.descend_speed, "drop:descend")
    held = 0
    if ok:
        held = int(len(ep.grasp.close(g).vertices))
        ok = ep._jaws(GRIPPER_CLOSED_RAD, sp.close_time, "drop:close", gather=sp.gather)
    lift_t = max(float(np.linalg.norm(top - pick)) / DROP["lift_speed_m_s"], 0.2)
    if ok:
        ok = ep._move({g: pick}, {g: top}, lift_t, "drop:lift", slip=True)
    if ok:
        ok = ep._hold(DROP["hold_s"], "drop:hold")
    slipped = [g] if any(e["event"] == "slip" and e["gripper"] == g for e in ep.grasp.log[log_start:]) else []
    ep.grasp.release(g)
    if ok:
        ok = ep._jaws(GRIPPER_OPEN_RAD, sp.release_time, "drop:release")
    if ok:
        ok = ep._move({g: top}, {g: top + np.array([0.0, 0.0, sp.approach_height])}, sp.rise_time, "drop:rise")
    if ok:
        ok = ep._hold(DROP["fall_settle_s"], "drop:settle")
    ep.n_steps += 1
    ep.stats["steps_taken"] = ep.n_steps
    out = {"step": "drop", "ok": ok, "held": {g: held}, "slipped": slipped, "pick": {g: v},
           "lift_to": [float(c) for c in top], "tip_height_m": tip_h}
    if cap0 is not None:
        out["cap_steps"] = ep.stats["cap_steps"] - cap0
        out["physics_steps"] = ep.stats["physics_steps"] - phys0
    if ok:
        out["rest_stretch"] = ep.stretch()
        out["layering"], _ = ep.layering()
    return out


def run_stress_episode(seed: int, kind: str, boundaries: list | None = None, name: str = GATE_CONFIG,
                       recorder: EpisodeRecorder | None = None) -> dict:
    """One pick-and-place or drop episode for a Gate B seed. The record has run_episode's fields (stretch at rest after
    the start settle, each primitive and the final settle; stability; the spec 1 metric, which here only reports
    whether the cloth stayed on the table)."""
    if kind not in ("pick_place", "drop"):
        raise ValueError(f"kind {kind!r}")
    cfg, script, mat = gate_scene(seed, name)
    mesh = seeded_garment(seed, mesh_config=sweep.candidate_mesh(name))
    rng = episode_rng(seed)
    noise = sample_noise(rng, MISS_RATE_RANGE, SLIP_RATE_RANGE)
    act = _stream(seed, ACTION_STREAM_KEY)
    t_build = time.perf_counter()
    scene = build_scene(mesh, cfg)
    build_s = time.perf_counter() - t_build
    pose = start_pose(mesh)
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    d = mesh.rest[:, :2] - np.array([pose.x, pose.y])
    rest_shirt = np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], mesh.rest[:, 2]])
    ep = Episode(scene, script, noise, rng, recorder)
    t0 = time.perf_counter()
    result: dict = {"steps": []}
    ok = ep.step_physics(max(1, int(round(script.start_settle / cfg.timestep))), "start_settle")
    result["rest_stretch"] = ep.stretch() if ok else float("nan")
    if ok:
        result["layering_start"], _ = ep.layering()
        if boundaries is not None:
            boundaries.append(("start_settle", scene.positions().astype(np.float32)))
    if ok and kind == "pick_place":
        lo, hi = PICK_PLACE["primitives"]
        for k in range(int(act.integers(lo, hi + 1))):
            picks, places = random_pick_place(act, mesh.keypoints, scene.positions(), cfg)
            st = ep.fold_step(f"pick_place_{k}", picks, places)
            st["pick"] = {g: int(v) for g, v in picks.items()}
            st["place"] = {g: [float(p[0]), float(p[1])] for g, p in places.items()}
            result["steps"].append(st)
            if not st["ok"]:
                ok = False
                break
            if boundaries is not None:
                boundaries.append((st["step"], scene.positions().astype(np.float32)))
    elif ok:
        st = drop_step(ep, act, mesh.keypoints)
        result["steps"].append(st)
        ok = bool(st["ok"])
        if ok and boundaries is not None:
            boundaries.append(("drop", scene.positions().astype(np.float32)))
    if ok:
        ok = ep._hold(script.final_settle, "final_settle")
    result["final_rest_stretch"] = ep.stretch() if ok else float("nan")
    if ok and boundaries is not None:
        boundaries.append(("final_settle", scene.positions().astype(np.float32)))
    wall = time.perf_counter() - t0
    hx, hy = cfg.table_half
    cx, cy = cfg.table_center
    result["metric"] = fold_metric.evaluate(scene.positions(), mesh.triangles, rest_shirt, mesh.params, pose,
                                            (cx - hx, cx + hx, cy - hy, cy + hy), ep.n_steps)
    if not ok:
        result["metric"]["success"] = False
    st = ep.stats
    result.update({
        "ok": ok, "finite": st["finite"], "exploded": st["exploded"], "warnings": scene.warnings(),
        "peak_stretch": st["peak_stretch"], "max_speed_m_s": st["max_speed_m_s"], "sim_time_s": float(scene.data.time),
        "wall_s": wall, "build_s": build_s, "rtf": float(scene.data.time) / wall if wall > 0 else float("nan"),
        "physics_steps": st["physics_steps"], "solver_iter_mean": st["solver_iter_sum"] / max(st["physics_steps"], 1),
        "solver_iter_max": st["solver_iter_max"], "ncon_max": st["ncon_max"], "nefc_max": st["nefc_max"],
        **({"cap_steps": st["cap_steps"], "ee_contacts_max": st["ee_contacts_max"]} if "cap_steps" in st else {}),
        "grasp_log": ep.grasp.log,
        "build_info": {k: (float(v) if isinstance(v, np.floating) else v) for k, v in scene.build_info.items()},
    })
    rest = [result["rest_stretch"], *(x["rest_stretch"] for x in result["steps"] if "rest_stretch" in x), result["final_rest_stretch"]]
    rest = [v for v in rest if math.isfinite(v)]
    result["rest_stretch_worst"] = max(rest) if rest else float("nan")
    result.update({"seed": int(seed), "noise": asdict(noise), "tuck": mesh.meta.get("tuck"), "tier1": mesh.meta["tier1"],
                   "size_scale": mesh.meta.get("size_scale"), "n_vertices": mesh.n_vertices})
    return result


def run_gate_episode(seed: int, boundaries: list | None = None, name: str = GATE_CONFIG,
                     recorder: EpisodeRecorder | None = None) -> dict:
    """One Gate B episode of the seed's kind, with its material; the record names the kind and the material.
    `recorder` (optional, for the clips of training/cloth/gate_b_render.py) only captures frames: physics unchanged."""
    kind = episode_kind(seed)
    if kind == "fold":
        cfg, script, mat = gate_scene(seed, name)
        from training.cloth.scripted_fold import seeded_episode

        r = seeded_episode(seed, cfg, script, noise=GraspNoise(), mesh_config=sweep.candidate_mesh(name), boundaries=boundaries, recorder=recorder)
    else:
        mat = sample_material(seed)
        r = run_stress_episode(seed, kind, boundaries, name, recorder)
    r["kind"] = kind
    r["material"] = mat
    r["config"] = name
    return r


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _finite_max(v) -> float:
    v = [float(x) for x in v if isinstance(x, (int, float)) and math.isfinite(float(x))]
    return max(v) if v else float("nan")


def rest_worst(r: dict) -> float:
    """Worst edge stretch at rest anywhere in the episode: the start settle, each step's settle and the final settle."""
    return _finite_max([r.get("rest_stretch"), r.get("final_rest_stretch")] + [s.get("rest_stretch") for s in r.get("steps", [])])


def stable(r: dict) -> bool:
    """Gate B's stability for one episode (the decision 028 addendum's definition, figures/flex_layering.py): it ran to
    the end with no NaN, explosion, MuJoCo warning or error, and its worst edge stretch at rest stayed below 1.3x."""
    return (bool(r.get("ok")) and r.get("finite") is not False and not r.get("exploded") and not r.get("error")
            and not any((r.get("warnings") or {}).values()) and rest_worst(r) < GATE_B_STRETCH_AT_REST)


def fold_layering(r: dict, i: int) -> float:
    """Fraction inside another layer after fold i of a fold episode (nan if that fold did not run to its end)."""
    st = r.get("steps", [])
    if len(st) <= i or not st[i].get("ok") or "layering" not in st[i]:
        return float("nan")
    return float(st[i]["layering"]["fraction"])


def bootstrap_mean_ci(v: np.ndarray, n_boot: int = 4000, seed: int = 0, chunk: int = 500) -> tuple[float, float]:
    """95% percentile bootstrap interval of the mean, in chunks (memory: chunk x len(v) at most)."""
    v = np.asarray(v, dtype=float)
    if v.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = []
    for k in range(0, n_boot, chunk):
        m = min(chunk, n_boot - k)
        means.append(v[rng.integers(0, v.size, size=(m, v.size))].mean(axis=1))
    means = np.concatenate(means)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def summarize(rs: list[dict], wall_s: float | None = None, processes: int | None = None) -> dict:
    """Per kind and overall: stability counts, stretch, layering per fold (fold episodes), speed and the checks."""
    out: dict = {"episodes": len(rs), "by_kind": {}}
    for kind in ("fold", "pick_place", "drop"):
        k = [r for r in rs if r.get("kind") == kind]
        if not k:
            continue
        warn: dict[str, int] = {}
        for r in k:
            for key, val in (r.get("warnings") or {}).items():
                warn[key] = warn.get(key, 0) + int(val)
        rw = [rest_worst(r) for r in k]
        rw = [v for v in rw if math.isfinite(v)]
        rec = {
            "episodes": len(k), "stable": sum(stable(r) for r in k),
            "errors": sum(1 for r in k if r.get("error")), "not_ok": sum(1 for r in k if not r.get("ok")),
            "nan": sum(1 for r in k if r.get("finite") is False), "explosions": sum(1 for r in k if r.get("exploded")),
            "mujoco_warnings": warn,
            "rest_stretch_worst_max": max(rw) if rw else None,
            "rest_stretch_worst_p99": float(np.percentile(rw, 99)) if rw else None,
            "rest_stretch_over_1.3": sum(1 for v in rw if v >= GATE_B_STRETCH_AT_REST),
            "peak_stretch_max": _finite_max(r.get("peak_stretch") for r in k),
            "max_speed_m_s_max": _finite_max(r.get("max_speed_m_s") for r in k),
            "solver_iter_max": _finite_max(r.get("solver_iter_max") for r in k),
            "ncon_max": _finite_max(r.get("ncon_max") for r in k),
            "off_table_episodes": sum(1 for r in k if r.get("metric", {}).get("vertices_off_table", 0) > 0),
            "rtf_per_process_mean": float(np.mean([r["rtf"] for r in k if isinstance(r.get("rtf"), (int, float)) and math.isfinite(r["rtf"])] or [np.nan])),
            "wall_per_episode_s_mean": float(np.mean([r["task_wall_s"] for r in k if isinstance(r.get("task_wall_s"), (int, float))] or [np.nan])),
            "sim_time_per_episode_s": float(np.mean([r["sim_time_s"] for r in k if isinstance(r.get("sim_time_s"), (int, float))] or [np.nan])),
        }
        if kind == "fold":
            per = {}
            for i, f in enumerate(FOLDS):
                v = np.array([fold_layering(r, i) for r in k])
                ok = v[np.isfinite(v)]
                lo, hi = bootstrap_mean_ci(ok)
                per[f] = {"measured": int(ok.size), "mean": float(ok.mean()) if ok.size else None,
                          "mean_ci95": [lo, hi], "median": float(np.median(ok)) if ok.size else None,
                          "max": float(ok.max()) if ok.size else None,
                          "episodes_at_or_over_1pct": int((ok >= GATE_B_LAYERING).sum()),
                          "share_at_or_over_1pct": float((ok >= GATE_B_LAYERING).mean()) if ok.size else None}
            rec["layering_per_fold"] = per
            succ = sum(1 for r in k if r.get("metric", {}).get("success"))
            rec["fold_success"] = [succ, len(k), list(sweep.wilson(succ, len(k)))]
        else:
            rec["grasp_misses"] = sum(1 for r in k for e in (r.get("grasp_log") or []) if e.get("event") == "close" and e.get("missed"))
            rec["grasp_slips"] = sum(1 for r in k for e in (r.get("grasp_log") or []) if e.get("event") == "slip")
            rec["primitives"] = sum(len(r.get("steps", [])) for r in k)
        out["by_kind"][kind] = rec
    out["stable"] = sum(stable(r) for r in rs)
    out["unstable_seeds"] = sorted(int(r["seed"]) for r in rs if not stable(r))[:200]
    if processes:
        out["processes"] = int(processes)
        walls = [r["task_wall_s"] for r in rs if isinstance(r.get("task_wall_s"), (int, float))]
        if walls:
            out[f"episodes_per_hour_at_{int(processes)}_processes_est"] = int(processes) * 3600.0 / float(np.mean(walls))
        if wall_s:
            out["wall_s"] = wall_s
            out["episodes_per_hour_measured"] = len(rs) / wall_s * 3600.0
    checks: dict = {"stability_all_stable": out["stable"] == len(rs)}
    fold = out["by_kind"].get("fold")
    if fold:
        checks["layering_mean_below_1pct_each_fold"] = all(
            (fold["layering_per_fold"][f]["mean"] is not None and fold["layering_per_fold"][f]["mean"] < GATE_B_LAYERING
             and fold["layering_per_fold"][f]["measured"] == fold["episodes"]) for f in FOLDS)
        if wall_s and all(r.get("kind") == "fold" for r in rs):
            checks["throughput_measured_at_least_500_per_hour"] = out["episodes_per_hour_measured"] >= GATE_B_EPISODES_PER_HOUR
    out["checks"] = checks
    return out


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def _task(args: tuple) -> dict:
    seed, traj_dir = args
    t0 = time.perf_counter()
    bnd: list = []
    try:
        r = run_gate_episode(seed, boundaries=bnd)
        r["error"] = None
    except Exception as e:  # a crash is a result too (kept and counted)
        r = {"seed": seed, "kind": episode_kind(seed), "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-2000:],
             "ok": False, "finite": False, "metric": {"success": False}}
    if bnd and traj_dir:
        np.savez_compressed(Path(traj_dir) / f"{seed}.npz", phases=np.array([b[0] for b in bnd]),
                            positions=np.stack([b[1] for b in bnd]))
    r["task_wall_s"] = time.perf_counter() - t0
    r["pid"] = os.getpid()
    return r


def run(seeds: list[int], processes: int, out: Path, max_processes: int = MAX_PROCESSES) -> tuple[list[dict], float]:
    if int(max_processes) not in (MAX_PROCESSES, THROUGHPUT_MAX_PROCESSES):
        raise ValueError(f"max_processes is {MAX_PROCESSES} (the memory rule) or {THROUGHPUT_MAX_PROCESSES} (the throughput "
                         f"stage only, Connor's answer 1), got {max_processes}")
    if not 1 <= int(processes) <= int(max_processes):
        raise ValueError(f"processes must be 1 to {max_processes} (memory rule since 2 Dec 2026), got {processes}")
    for s in seeds:
        episode_kind(s)  # refuses reserved-range and non-Gate-B seeds before anything runs
    out.mkdir(parents=True, exist_ok=True)
    (out / "traj").mkdir(exist_ok=True)
    rs: list[dict] = []
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=processes, maxtasksperchild=8) as pool, (out / "episodes.jsonl").open("w") as f:
        for r in pool.imap_unordered(_task, [(int(s), str(out / "traj")) for s in seeds], chunksize=1):
            rs.append(r)
            f.write(json.dumps(r, default=float, separators=(",", ":")) + "\n")
            f.flush()
            print(f"[{len(rs)}/{len(seeds)}] {r.get('kind')} seed {r['seed']} stable={stable(r)} "
                  f"lay={[round(fold_layering(r, i), 4) for i in range(3)] if r.get('kind') == 'fold' else '-'} "
                  f"err={r.get('error')} wall={r['task_wall_s']:.0f}s", flush=True)
    return rs, time.perf_counter() - t0


def stage_seeds(stage: str) -> tuple[int, int]:
    """(first seed, number of seeds) of a stage: the `throughput` stage runs the `fold` stage's episodes."""
    return STAGES["fold"] if stage == THROUGHPUT_STAGE else STAGES[stage]


def stage_max_processes(stage: str) -> int:
    """The process cap of a stage: 10 (the memory rule), 14 for the throughput measurement (Connor's answer 1)."""
    if stage == THROUGHPUT_STAGE:
        return THROUGHPUT_MAX_PROCESSES
    if stage in STAGES:
        return MAX_PROCESSES
    raise ValueError(f"stage {stage!r}")


def protocol_record(stage: str, seeds: list[int], processes: int) -> dict:
    return {
        "stage": stage,
        "backend": "MuJoCo flex (spec 6 bake-off candidate 1)",
        "candidate": GATE_CONFIG,
        "candidate_record": sweep.candidate_record(GATE_CONFIG),
        "seeds": [seeds[0], seeds[-1] + 1],
        "kinds": {"fold": STAGES["fold"], "pick_place": [STAGES["stress"][0], STRESS_DROP_FROM],
                  "drop": [STRESS_DROP_FROM, STAGES["stress"][0] + STAGES["stress"][1]]},
        "mode": "floating grippers (the flex episode runner has no full-arm mode)",
        "material": {k: {"range": list(priors.PRIORS[k][1]), "law": priors.PRIORS[k][2], "scene_field": v} for k, v in MATERIAL_KEYS.items()},
        "material_priors": priors.SOURCE,
        "grasp_noise": {"fold": "none", "pick_place": {"miss_range": MISS_RATE_RANGE, "slip_range": SLIP_RATE_RANGE},
                        "drop": {"miss_range": MISS_RATE_RANGE, "slip_range": SLIP_RATE_RANGE}},
        "pick_place": PICK_PLACE, "drop": DROP,
        "tier1_zone": {"pos_range_m": TIER1_POS_RANGE_M, "yaw_range_rad": TIER1_YAW_RANGE_RAD, "decision": "020"},
        "garment": "training.garment.randomize.sample_garment (decision 027), tucks included",
        "bars": {"episodes": GATE_B_EPISODES, "stretch_at_rest": GATE_B_STRETCH_AT_REST, "layering": GATE_B_LAYERING,
                 "episodes_per_hour": GATE_B_EPISODES_PER_HOUR},
        "processes": processes,
        "max_processes": stage_max_processes(stage),
        **({"throughput": "Connor's answer 1 (3 Dec 2026, decision 029): measured on more than 10 processes under the "
                          "memory guard; the fold stage's 1,000 episodes"} if stage == THROUGHPUT_STAGE else {}),
    }


def main(argv: list[str] | None = None) -> int:
    from tools.robot_sim import run_record_fields

    ap = argparse.ArgumentParser(description="Gate B runs on the flex training cloth (decision 029).")
    ap.add_argument("stage", choices=[*STAGES, THROUGHPUT_STAGE])
    ap.add_argument("--processes", type=int, default=None,
                    help=f"worker processes: 1 to {MAX_PROCESSES}; the throughput stage 1 to {THROUGHPUT_MAX_PROCESSES} (default: the cap)")
    ap.add_argument("--seeds", type=int, default=None, help="only the first N seeds of the stage (smoke runs; not a gate run)")
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--supersedes", default=None)
    args = ap.parse_args(argv)
    cap = stage_max_processes(args.stage)
    if args.processes is None:
        args.processes = cap
    if not 1 <= args.processes <= cap:
        ap.error(f"--processes must be 1 to {cap} for the {args.stage} stage (memory rule since 2 Dec 2026; Connor's answer 1 "
                 f"lifts it to {THROUGHPUT_MAX_PROCESSES} for the throughput stage only), got {args.processes}")
    s0, n = stage_seeds(args.stage)
    if args.seeds is not None:
        n = min(n, int(args.seeds))
    seeds = list(range(s0, s0 + n))
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + f"-B-gate-{args.stage}"
    rec = run_record_fields(REPO_ROOT)
    cfg = protocol_record(args.stage, seeds, args.processes)
    import mujoco

    cfg["mujoco"] = mujoco.__version__
    out = REPO_ROOT / "runs" / run_id
    power = {"start": sweep.power_state()}
    rs, wall = run(seeds, args.processes, out, max_processes=cap)
    power["end"] = sweep.power_state()
    summary = summarize(rs, wall, args.processes)
    (out / "summary.json").write_text(json.dumps({"run_id": run_id, "config": cfg, "summary": summary, "wall_s": wall,
                                                  "power": power}, indent=1, default=float) + "\n")
    print(json.dumps(summary, indent=1, default=float)[:8000])
    if args.no_record:
        return 0
    full = args.seeds is None
    line = {
        "run_id": run_id, "date": now.isoformat(timespec="seconds"), "kind": "eval", "phase": "B",
        "gate": ({"fold": "B-stability,B-layering,B-throughput", "stress": "B-stability", THROUGHPUT_STAGE: "B-throughput"}[args.stage]
                 if full and not rec["dirty"] else None),
        **rec, "config_hash": config_hash(cfg), "config": cfg, "seeds": {"range": [seeds[0], seeds[-1] + 1]},
        "wall_time_s": round(wall, 1), "power": power, "metrics": summary,
        "logs": [f"runs/{run_id}/episodes.jsonl", f"runs/{run_id}/summary.json", f"runs/{run_id}/traj/",
                 f"../bimanual-fold-raw/runs/{run_id}/"],
        "media": [],
        **({"supersedes": args.supersedes} if args.supersedes else {}),
        "notes": (f"Gate B {args.stage} run (decision 029): MuJoCo flex {GATE_CONFIG}, floating grippers, "
                  + {"fold": "1,000 Tier-1 scripted fold episodes, no grasp noise (stability, layering, measured throughput)",
                     "stress": "500 random pick-and-place and 500 drop episodes with grasp noise (stability)",
                     THROUGHPUT_STAGE: ("the fold stage's 1,000 Tier-1 scripted fold episodes, no grasp noise, on more than 10 "
                                        "processes under the memory guard (Connor's answer 1): Gate B's measured throughput")}[args.stage]
                  + f", garment, Tier-1 start and decision 026 material randomized per seed, {len(seeds)} seeds on {args.processes} processes"
                  + ("" if full else "; partial (smoke), decides nothing") + "."),
    }
    with (REPO_ROOT / "experiments" / "registry.jsonl").open("a") as f:
        f.write(json.dumps(line, separators=(",", ":"), default=float) + "\n")
    raw = sweep._raw_root()
    if raw is not None:
        shutil.copytree(out, raw / "runs" / run_id)
    print(f"wrote runs/{run_id}/, registry line {run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
