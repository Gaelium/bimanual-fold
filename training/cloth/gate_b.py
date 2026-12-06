"""Gate B on the training cloth: the stability, layering and throughput runs (spec 6; decision 029).

    python -m training.cloth.gate_b fold      # 1,000 floating-gripper Tier-1 fold episodes, seeds 20000-20999
    python -m training.cloth.gate_b stress    # 500 pick-and-place and 500 drop episodes, seeds 21000-21999
    python -m training.cloth.gate_b throughput --processes 14   # the fold run's 1,000 episodes on up to 14 processes
    python -m training.cloth.gate_b score FOLD_RUN STRESS_RUN [--throughput RUN]   # decision 029's readings
    python -m training.cloth.gate_b fold --cloth emp256_m0.5_2k_mu_mem256 --seed-range 20000:20100   # one chunk
    python -m training.cloth.gate_b score --cloth emp256_m0.5_2k_mu_mem256 CHUNK_RUN [CHUNK_RUN ...]   # decision 037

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

Readings (decision 029: Connor's answers to the Gate B stop, 3 Dec 2026; `readings`, the `score` command). They were
fixed after flex's runs and change none of their measured numbers:
- **Stability (answer 4).** A shirt that leaves the table is not an explosion and not a stability failure; it is
  reported separately as an off-table outcome. NaN, explosion, solver halt (a MuJoCo warning or error) and a worst edge
  stretch at rest of 1.3x or more stay failures. The off-table test: every cloth vertex by spec 1's on-table test
  (`off_table_mask`, fold_metric's own) at the episode's last state, where it ended or where the runner stopped it;
  outcomes on the table, partly off, left the table. This scene has no floor, so a shirt that leaves the table falls
  until the runner's position bound stops it; `is_fall` tells that apart from a numerical explosion, strictly (every
  condition must hold, else it stays an explosion).
- **Layering (answer 2).** The bar is read on the mean over the fold episodes after each fold, as the protocol above
  read it; the episodes at or over 1% are reported too.
- **What a `score` line decides** (PR #17's fourth and fifth reviews). B-stability and B-layering only when its
  episodes are exactly seeds 20000-21999, each record of its seed's kind; B-throughput only when its throughput run is
  exactly the fold seeds 20000-20999 and reproduces the fold run's records (`episode_set`, `score_gate`). And only
  when every source run has a registry line from a clean tree at the reading's robot-sim commit, recording the
  candidate as it reads now (`source_provenance`). A reading of smoke, dirty or unrecorded runs decides nothing, as
  the runner records those runs themselves.

Connor's answer 1 (3 Dec 2026, decision 029): Gate B's throughput may be measured on more than 10 processes, still
under the memory guard. The `throughput` stage runs the `fold` stage's 1,000 episodes (the same seeds, so its records
pair with the fold run's episode by episode) on up to `THROUGHPUT_MAX_PROCESSES` (14 of the 15 cores); its measured
rate is Gate B's throughput. Every other stage keeps the 10-process cap.

**The training cloth (Connor, 5 Dec 2026; decision 037).** `--cloth emp256_m0.5_2k_mu_mem256` (`FRICTION_CLOTH`: the
Gate B cloth with cloth-cloth contacts at contact dimension 3, so decision 026's mu 0.404 acts, elliptic cones, and a
256 MB MuJoCo arena; training/cloth/sweep.py) re-runs Gate B on the training cloth, as amended on 4 Dec (decision
036): the same seeds, episode kinds, material sampler, randomization and runner; only the cloth differs. The default
(`GATE_CONFIG`) and every recorded run are unchanged. On the training cloth:
- **Layering reading** (Connor's 5 Dec ruling, `READING_5DEC`): the mean over the fold episodes below 1% after each side
  fold and below 2% after the hem fold ("a 2% mean", read as a mean under 2%: decision 037, made in Connor's place);
  the episodes at or over 1% (and at or over the fold's bar) are reported. The 3 Dec reading (`READING_3DEC`: 1% after
  each fold) stays for the recorded runs on `GATE_CONFIG`, and its output is unchanged.
- **Chunks.** A stage runs in seed sub-ranges (`--seed-range LO:HI`), each its own run and registry line with gate
  None, so that no heavy-job hold lasts much longer than half an hour (about 5 h of fold episodes at ~190 per hour on
  10 processes). `score --cloth ... RUN [RUN ...]` reads every chunk and decides only when the chunks cover Gate B's
  2,000 seeds exactly once (`episode_set`; a seed in two runs is refused), every chunk registered clean at the
  reading's robot-sim commit as this cloth (`source_provenance`).
- **No throughput stage, no depth gate, no browser bound** (decision 036, amendments 1-3): the data budget is measured
  with Phase D's plan; the score reports each chunk's measured rate, power state and per-episode CPU time, which are
  not the data budget. Runs on this cloth never decide a gate themselves: the `score` line does.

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
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np

from training.cloth import priors, sweep
from training.cloth import scripted_fold as sf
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
# Connor, 5 Dec 2026 (decision 037): the training cloth, emp256_m0.5_2k with condim-3 cloth contacts (mu 0.404 acts),
# elliptic cones and a 256 MB arena; Gate B is re-run on it as amended on 4 Dec (decision 036)
FRICTION_CLOTH = "emp256_m0.5_2k_mu_mem256"
CLOTHS = (GATE_CONFIG, FRICTION_CLOTH)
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
# [first, end) of the seeds a reading must cover exactly to decide a gate (`episode_set`, `score_gate`)
GATE_B_SEEDS = (STAGES["fold"][0], STAGES["stress"][0] + STAGES["stress"][1])  # 20000-21999: the 2,000 episodes
THROUGHPUT_SEEDS = (STAGES["fold"][0], STAGES["fold"][0] + STAGES["fold"][1])  # 20000-20999: the fold stage's 1,000
# The layering readings. 3 Dec (decision 029, Connor's answer 2): the mean below 1% after each fold; the recorded runs'.
# 5 Dec (decision 037, Connor's ruling): "< 1% after each side fold, as written. After the hem fold, a 2% mean."
READING_3DEC = "3 Dec 2026 (decision 029)"
READING_5DEC = "5 Dec 2026 (decision 037)"
LAYERING_BARS = {READING_3DEC: {"left_side": GATE_B_LAYERING, "right_side": GATE_B_LAYERING, "hem_up": GATE_B_LAYERING},
                 READING_5DEC: {"left_side": 0.01, "right_side": 0.01, "hem_up": 0.02}}
CLOTH_READING = {GATE_CONFIG: READING_3DEC, FRICTION_CLOTH: READING_5DEC}
CNSTRFULL = "mjWARN_CNSTRFULL"  # the arena overflow (flex fold-rate study): any one makes an episode invalid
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


def summarize(rs: list[dict], wall_s: float | None = None, processes: int | None = None,
              reading: str = READING_3DEC) -> dict:
    """Per kind and overall: stability counts, stretch, layering per fold (fold episodes), speed and the checks.

    `reading` READING_3DEC (the default, every recorded run's): the 1% layering check on every fold and the 500 per
    hour throughput check. READING_5DEC (the training cloth, decision 037): the layering check at its bars per fold,
    no throughput check (decision 036, amendment 1: the data budget replaces it), and per kind the episodes with a
    MuJoCo warning by type and the mean CPU time per episode (`_speed_and_warnings`)."""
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
        if reading != READING_3DEC:
            rec.update(_speed_and_warnings(k))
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
    if fold and reading == READING_3DEC:
        checks["layering_mean_below_1pct_each_fold"] = all(
            (fold["layering_per_fold"][f]["mean"] is not None and fold["layering_per_fold"][f]["mean"] < GATE_B_LAYERING
             and fold["layering_per_fold"][f]["measured"] == fold["episodes"]) for f in FOLDS)
        if wall_s and all(r.get("kind") == "fold" for r in rs):
            checks["throughput_measured_at_least_500_per_hour"] = out["episodes_per_hour_measured"] >= GATE_B_EPISODES_PER_HOUR
    elif fold:
        checks["layering_mean_below_bar_each_fold"] = layering_check(fold, LAYERING_BARS[reading])
    if reading != READING_3DEC:
        out["reading"] = reading
        out["layering_bars"] = dict(LAYERING_BARS[reading])
    out["checks"] = checks
    return out


def layering_check(fold: dict, bars: dict[str, float]) -> bool:
    """The layering bar on a fold summary (`summarize` or `readings`): after each fold, every fold episode measured and
    the mean over them below that fold's bar."""
    per = fold["layering_per_fold"]
    return all(per[f]["mean"] is not None and per[f]["mean"] < bars[f] and per[f]["measured"] == fold["episodes"]
               for f in FOLDS)


def _speed_and_warnings(k: list[dict]) -> dict:
    """Per kind, for the training cloth's records: the episodes with a MuJoCo warning, by warning type (any
    mjWARN_CNSTRFULL makes an episode invalid, as in the flex fold-rate study; every warning fails `stable`), and
    each episode's wall and CPU time in its worker (`task_wall_s`, `task_cpu_s`; the CPU time is the worker's own,
    so it does not depend on how many other jobs shared the machine)."""
    by_type: dict[str, int] = {}
    for r in k:
        for key, val in (r.get("warnings") or {}).items():
            if val:
                by_type[key] = by_type.get(key, 0) + 1
    cpu = [r["task_cpu_s"] for r in k if isinstance(r.get("task_cpu_s"), (int, float))]
    wall = [r["task_wall_s"] for r in k if isinstance(r.get("task_wall_s"), (int, float))]
    return {"episodes_with_warning": sum(1 for r in k if any((r.get("warnings") or {}).values())),
            "episodes_with_warning_by_type": dict(sorted(by_type.items())),
            "cnstrfull_episodes": by_type.get(CNSTRFULL, 0),
            "task_cpu_s_mean": float(np.mean(cpu)) if cpu else None, "task_cpu_s_sum": float(np.sum(cpu)) if cpu else None,
            "task_wall_s_mean": float(np.mean(wall)) if wall else None, "task_wall_s_sum": float(np.sum(wall)) if wall else None,
            "episodes_timed": len(cpu)}


# ---------------------------------------------------------------------------
# Decision 029's readings (Connor's answers to the Gate B stop, 3 Dec 2026)
# ---------------------------------------------------------------------------
#
# Stability (answer 4): a shirt that leaves the table is not an explosion and not a stability failure; it is reported
# separately as an off-table outcome. NaN, explosion, solver halt (a MuJoCo warning or error) and a worst edge stretch
# at rest of 1.3x or more stay failures. Layering (answer 2): the bar is read on the mean over the fold episodes after
# each fold; the episodes at or over 1% are reported too. The depth render's reading: training/cloth/gate_b_depth.py.

GRAVITY_M_S2 = 9.81
OFF_TABLE_BELOW_M = fold_metric.MetricParams().below_table_tol  # 0.01 m: spec 1's on-table test, as fold_metric counts it


def table_bounds(cfg: SceneConfig) -> tuple[float, float, float, float]:
    """The table top's footprint (xmin, xmax, ymin, ymax), world frame, as the episodes pass it to fold_metric; top z = 0."""
    return _table_box(cfg, 0.0)


def off_table_mask(x: np.ndarray, bounds: tuple[float, float, float, float], top_z: float = 0.0,
                   below_m: float = OFF_TABLE_BELOW_M) -> np.ndarray:
    """Spec 1's on-table test per vertex, exactly as training/eval/fold_metric.py counts `vertices_off_table`: a vertex is
    off the table if its x or y lies outside the table top's footprint or it lies more than `below_m` below the top. A
    non-finite vertex is off. One bool per vertex (sized by the mesh)."""
    x = np.asarray(x, dtype=float)
    xmin, xmax, ymin, ymax = bounds
    with np.errstate(invalid="ignore"):
        off = (x[:, 0] < xmin) | (x[:, 0] > xmax) | (x[:, 1] < ymin) | (x[:, 1] > ymax) | (x[:, 2] < top_z - below_m)
    return off | ~np.isfinite(x).all(axis=1)


def off_table_record(r: dict, logged: np.ndarray | None, bounds: tuple[float, float, float, float]) -> dict:
    """Where one episode's cloth ended relative to the table.

    The test (decision 029): every cloth vertex, by spec 1's on-table test (`off_table_mask`), at the episode's last
    state, where it ended or where the runner stopped it. That count is the record's `metric.vertices_off_table`, which
    the runner computes with fold_metric on that state. The outcome is "on_table" (no vertex off), "partly_off" (some
    but not all), "left_table" (every vertex off) or "unknown" (no last state was measured). `logged` (the trajectory
    log's positions at the step boundaries, (states, N, 3), or None) adds the count at each logged boundary, reported
    next to the outcome; the log holds step boundaries only, not every physics step."""
    n = r.get("n_vertices")
    if not n and logged is not None and np.ndim(logged) == 3:
        n = np.shape(logged)[1]
    n = int(n) if n else None
    last = (r.get("metric") or {}).get("vertices_off_table")
    last = int(last) if last is not None else None
    per = [int(off_table_mask(p, bounds).sum()) for p in (logged if logged is not None else [])]
    if last is None or n is None:
        outcome = "unknown"
    elif last == 0:
        outcome = "on_table"
    elif last >= n:
        outcome = "left_table"
    else:
        outcome = "partly_off"
    counts = ([last] if last is not None else []) + per
    return {"n_vertices": n, "last": last, "logged": per, "outcome": outcome,
            "max_off": max(counts) if counts else None, "any_off_last_or_logged": any(c > 0 for c in counts)}


def release_height_m(r: dict) -> float | None:
    """The highest a drop episode held the shirt before letting go: its lift point (the gripper's TCP height above the
    table top, at or above every vertex it held). None for any other episode: nothing in its record bounds how high a
    shirt it lost could have fallen from."""
    for st in r.get("steps") or []:
        if st.get("step") == "drop" and st.get("lift_to") is not None:
            return float(st["lift_to"][2])
    return None


def fall_speed_limit_m_s(release_m: float, check_interval_s: float) -> float:
    """The fastest a vertex falling freely from `release_m` above the table top can move before the runner's position
    bound (sf.EXPLOSION_BOUND_M below the top) stops it, plus what gravity adds in one interval of the runner's check."""
    return math.sqrt(2.0 * GRAVITY_M_S2 * (release_m + sf.EXPLOSION_BOUND_M)) + GRAVITY_M_S2 * check_interval_s


def _num(v) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) else None


def is_fall(r: dict, off: dict, stable_peak_max: float | None, check_interval_s: float) -> bool:
    """Decision 029 (Connor's answer 4): the runner's explosion test stopped this episode, and what it stopped was a
    shirt falling off the table, not a numerical explosion. Every one of these must hold, else it stays an explosion:
    - the runner's explosion test stopped it (`exploded`), and its state stayed finite, with no MuJoCo warning and no
      error;
    - every cloth vertex was off the table at the stop (`off["outcome"] == "left_table"`): a shirt partly on the table
      cannot reach the position bound without tearing apart;
    - its largest vertex velocity component stayed within free fall from where it was let go (`fall_speed_limit_m_s`,
      below the runner's own 20 m/s speed test), so the position bound, not the speed test, stopped it. An episode with
      no logged release point (anything but a drop) cannot show this and stays an explosion;
    - its peak edge stretch stayed within the largest that the run's stable, on-table episodes of its kind reached
      (`stable_peak_max`): the shirt kept its shape while it fell;
    - every rest state it measured stayed below the 1.3x stretch bar.
    """
    if not r.get("exploded") or off.get("outcome") != "left_table":
        return False
    if r.get("finite") is not True or r.get("error") or any((r.get("warnings") or {}).values()):
        return False
    v, peak, h = _num(r.get("max_speed_m_s")), _num(r.get("peak_stretch")), release_height_m(r)
    if v is None or h is None or v > min(sf.EXPLOSION_SPEED_M_S, fall_speed_limit_m_s(h, check_interval_s)):
        return False
    if peak is None or stable_peak_max is None or peak > stable_peak_max:
        return False
    rw = rest_worst(r)
    return not (math.isfinite(rw) and rw >= GATE_B_STRETCH_AT_REST)


def fall_detail(r: dict, off: dict, stable_peak_max: float | None, check_interval_s: float) -> dict:
    """The numbers `is_fall` compared, for the record."""
    h = release_height_m(r)
    return {"seed": int(r["seed"]), "kind": r.get("kind"), "finite": r.get("finite"), "exploded": r.get("exploded"),
            "warnings": sum(int(v) for v in (r.get("warnings") or {}).values()), "error": r.get("error"),
            "vertices_off_last": off.get("last"), "n_vertices": off.get("n_vertices"), "release_height_m": h,
            "max_speed_m_s": _num(r.get("max_speed_m_s")),
            "fall_speed_limit_m_s": fall_speed_limit_m_s(h, check_interval_s) if h is not None else None,
            "peak_stretch": _num(r.get("peak_stretch")), "stable_on_table_peak_stretch_max": stable_peak_max,
            "rest_stretch_worst": rest_worst(r)}


def stability_outcome(r: dict, off: dict, stable_peak_max: float | None, check_interval_s: float) -> str:
    """Decision 029's stability for one episode: "stable" (`stable`: decision 028's definition), "fell" (the runner
    stopped a shirt that fell off the table, `is_fall`: an off-table outcome, not a stability failure) or "numerical"
    (a failure: NaN, explosion, solver halt, a MuJoCo warning or error, or a worst edge stretch at rest of 1.3x or more)."""
    if stable(r):
        return "stable"
    return "fell" if is_fall(r, off, stable_peak_max, check_interval_s) else "numerical"


def readings(rs: list[dict], logged, bounds: tuple[float, float, float, float], check_interval_s: float,
             reading: str = READING_3DEC) -> dict:
    """Decision 029's readings of Gate B runs' episode records (`logged.get(seed)`: the episode's trajectory log
    positions, or None; a dict or `TrajLogs`): stability under Connor's answer 4 with its failures by kind, the off-table
    outcomes reported beside it, and the layering bar on the mean over the fold episodes (answer 2), with the episodes
    at or over 1% reported too.

    `reading`: READING_3DEC (the default; the recorded runs', its output unchanged) reads the layering bar as 1% after
    each fold. READING_5DEC (the training cloth; Connor's 5 Dec ruling, decision 037) reads it per fold at
    `LAYERING_BARS[READING_5DEC]` (1%, 1%, 2%), under the check `layering_mean_below_bar_each_fold`, and adds per fold
    the bar, the episodes at or over it, the median and the largest, and per kind the warnings by type and the CPU
    time per episode (`_speed_and_warnings`). Stability and the off-table outcomes are read the same way under both."""
    if reading not in LAYERING_BARS:
        raise ValueError(f"reading {reading!r}")
    bars = LAYERING_BARS[reading]
    off = {int(r["seed"]): off_table_record(r, logged.get(int(r["seed"])), bounds) for r in rs}
    out: dict = {"episodes": len(rs), "by_kind": {}, "check_interval_s": check_interval_s, "table_bounds_m": list(bounds),
                 "off_table_below_m": OFF_TABLE_BELOW_M}
    n_numerical, fell = 0, []
    for kind in ("fold", "pick_place", "drop"):
        k = [r for r in rs if r.get("kind") == kind]
        if not k:
            continue
        on = [_num(r.get("peak_stretch")) for r in k if stable(r) and off[int(r["seed"])]["outcome"] == "on_table"]
        peak = max((v for v in on if v is not None), default=None)
        outc = {int(r["seed"]): stability_outcome(r, off[int(r["seed"])], peak, check_interval_s) for r in k}
        o = [off[int(r["seed"])] for r in k]
        rw = [v for v in (rest_worst(r) for r in k) if math.isfinite(v)]
        rec = {
            "episodes": len(k),
            "stable": sum(1 for v in outc.values() if v != "numerical"),
            "numerical_failures": sum(1 for v in outc.values() if v == "numerical"),
            "numerical_seeds": sorted(s for s, v in outc.items() if v == "numerical")[:200],
            "fell_stopped_by_runner": sorted(s for s, v in outc.items() if v == "fell"),
            "fell_count": sum(1 for v in outc.values() if v == "fell"),  # every one; the detail list stops at 50
            "fell_detail": [fall_detail(r, off[int(r["seed"])], peak, check_interval_s) for r in k
                            if outc[int(r["seed"])] == "fell"][:50],
            # the runner's stops the fall test did not pass, with its numbers: a real fall that stretched more than the
            # stable on-table episodes reads as an explosion here (decision 029, condition 4's caveat)
            "runner_stops_read_as_explosions_count": sum(1 for r in k if r.get("exploded")
                                                         and outc[int(r["seed"])] == "numerical"),
            "runner_stops_read_as_explosions": [fall_detail(r, off[int(r["seed"])], peak, check_interval_s) for r in k
                                                if r.get("exploded") and outc[int(r["seed"])] == "numerical"][:50],
            "nan": sum(1 for r in k if r.get("finite") is False),
            "mujoco_warnings": sum(1 for r in k if any((r.get("warnings") or {}).values())),
            "errors": sum(1 for r in k if r.get("error")),
            "rest_stretch_worst_max": max(rw) if rw else None,
            "rest_stretch_at_or_over_1.3": sum(1 for v in rw if v >= GATE_B_STRETCH_AT_REST),
            "stable_on_table_peak_stretch_max": peak,
            "off_table": {
                "on_table": sum(1 for x in o if x["outcome"] == "on_table"),
                "partly_off": sum(1 for x in o if x["outcome"] == "partly_off"),
                "left_table": sum(1 for x in o if x["outcome"] == "left_table"),
                "unknown": sum(1 for x in o if x["outcome"] == "unknown"),
                "left_table_seeds": sorted(int(r["seed"]) for r, x in zip(k, o) if x["outcome"] == "left_table")[:200],
                "partly_off_max_vertices": max((x["last"] for x in o if x["outcome"] == "partly_off"), default=0),
                "any_vertex_off_last_or_logged": sum(1 for x in o if x["any_off_last_or_logged"]),
                "logged_states": sum(len(x["logged"]) for x in o),
            },
        }
        if kind == "fold":
            per, over_any = {}, set()
            for i, f in enumerate(FOLDS):
                v = np.array([fold_layering(r, i) for r in k])
                ok = v[np.isfinite(v)]
                over = {int(r["seed"]) for r, x in zip(k, v) if math.isfinite(x) and x >= GATE_B_LAYERING}
                over_any |= over
                lo, hi = bootstrap_mean_ci(ok)
                per[f] = {"measured": int(ok.size), "mean": float(ok.mean()) if ok.size else None, "mean_ci95": [lo, hi],
                          "episodes_at_or_over_1pct": len(over)}
                if reading != READING_3DEC:
                    per[f].update({"bar": bars[f], "episodes_at_or_over_bar": int((ok >= bars[f]).sum()),
                                   "median": float(np.median(ok)) if ok.size else None,
                                   "max": float(ok.max()) if ok.size else None})
            rec["layering_per_fold"] = per
            rec["layering_episodes_at_or_over_1pct_any_fold"] = len(over_any)
        if reading != READING_3DEC:
            rec.update(_speed_and_warnings(k))
        n_numerical += rec["numerical_failures"]  # the counts, never the capped seed lists
        fell += rec["fell_stopped_by_runner"]
        out["by_kind"][kind] = rec
    out["stable"] = sum(b["stable"] for b in out["by_kind"].values())
    out["numerical_failures"] = n_numerical
    out["episodes_of_no_gate_b_kind"] = len(rs) - sum(b["episodes"] for b in out["by_kind"].values())  # unread: not stable
    out["fell_stopped_by_runner"] = sorted(fell)
    out["off_table"] = {key: sum(b["off_table"][key] for b in out["by_kind"].values())
                        for key in ("on_table", "partly_off", "left_table", "unknown", "any_vertex_off_last_or_logged")}
    checks = {"stability_no_numerical_failure": n_numerical == 0 and out["episodes_of_no_gate_b_kind"] == 0}
    fold = out["by_kind"].get("fold")
    if fold and reading == READING_3DEC:
        checks["layering_mean_below_1pct_each_fold"] = all(
            fold["layering_per_fold"][f]["mean"] is not None and fold["layering_per_fold"][f]["mean"] < GATE_B_LAYERING
            and fold["layering_per_fold"][f]["measured"] == fold["episodes"] for f in FOLDS)
    elif fold:
        checks["layering_mean_below_bar_each_fold"] = layering_check(fold, bars)
    if reading != READING_3DEC:
        out["reading"] = reading
        out["layering_bars"] = dict(bars)
        out["cnstrfull_episodes"] = sum(b["cnstrfull_episodes"] for b in out["by_kind"].values())
    out["checks"] = checks
    return out


def episode_set(rs: list[dict], first: int = GATE_B_SEEDS[0], end: int = GATE_B_SEEDS[1]) -> dict:
    """Whether episode records are exactly one episode per seed first..end-1, each of its seed's kind (`episode_kind`:
    folds 20000-20999, pick-and-place 21000-21499, drops 21500-21999). Spec 6's stability bar is over "2,000 randomized
    episodes", so a reading decides Gate B's stability and layering only over `GATE_B_SEEDS`, and its throughput only
    over the fold stage's `THROUGHPUT_SEEDS` (`score_gate`); `readings` and its checks read whatever they are given."""
    seeds = [int(r["seed"]) for r in rs]
    inside = [s for s in seeds if first <= s < end]
    wrong = sorted(int(r["seed"]) for r in rs if first <= int(r["seed"]) < end and r.get("kind") != episode_kind(int(r["seed"])))
    rec = {"seeds": [int(first), int(end)], "episodes": len(rs), "missing": len(set(range(first, end)) - set(inside)),
           "outside": len(seeds) - len(inside), "duplicates": len(inside) - len(set(inside)), "wrong_kind": len(wrong),
           "wrong_kind_seeds": wrong[:50]}
    rec["complete"] = rec["missing"] == rec["outside"] == rec["duplicates"] == rec["wrong_kind"] == 0
    return rec


def source_provenance(run_ids: list[str], robot_sim_commit: str, registry: Path, cloth: str = GATE_CONFIG) -> dict:
    """Whether finished runs can stand behind a reading's gate (PR #17's fifth review). A reading simulates nothing, so
    its gate rests on its source runs: each must have a line in `registry` (experiments/registry.jsonl), every line of
    it from a clean tree ("dirty runs never decide a gate", experiments/README; a `--no-record` run has no line and no
    tag), at the reading's own robot-sim commit, and recording the candidate exactly as `cloth` (default `GATE_CONFIG`;
    the training cloth: `FRICTION_CLOTH`) reads now (its `candidate_record`: the table bounds and check interval the
    reading uses). `ok` only when every run passes and there is at least one; `problems` says which run failed which
    condition."""
    want = set(run_ids)
    lines: dict[str, list[dict]] = {r: [] for r in run_ids}
    for x in Path(registry).read_text().splitlines():
        if x.strip():
            d = json.loads(x)
            if d.get("run_id") in want:
                lines[d["run_id"]].append(d)
    cand = json.loads(json.dumps(sweep.candidate_record(cloth), default=float))
    runs, problems = {}, []
    for rid in run_ids:
        ls, p = lines[rid], []
        if not ls:
            p.append(f"source run {rid} unregistered")
        if any(d.get("dirty") is not False for d in ls):
            p.append(f"source run {rid} dirty")
        other = sorted({str(d.get("robot_sim_commit")) for d in ls} - {robot_sim_commit})
        if other:
            p.append(f"source run {rid} at robot-sim {', '.join(c[:7] for c in other)}, not {robot_sim_commit[:7]}")
        if any(d.get("config", {}).get("candidate") != cloth or d.get("config", {}).get("candidate_record") != cand
               for d in ls):
            p.append(f"source run {rid} not candidate {cloth} as this reading reads it")
        runs[rid] = {"lines": len(ls), "problems": p}
        problems += p
    return {"runs": runs, "robot_sim_commit": robot_sim_commit, "problems": problems,
            "ok": bool(run_ids) and not problems}


def score_gate(summary: dict, dirty: bool) -> str | None:
    """The gates a `score` reading decides (experiments/README: "gate this run decides"): B-stability and B-layering
    when its episodes are exactly Gate B's 2,000 (`summary["episode_set"]`), B-throughput when its throughput run is
    exactly the fold stage's 1,000 (`summary["throughput"]["episode_set"]`) and reproduces the fold run's records
    (`paired_with_fold_run`: none differ, none unpaired); None for a dirty tree, for source runs that cannot stand behind
    a gate (`summary["source_runs"]`, `source_provenance`: dirty, unregistered, another robot-sim commit or candidate),
    or neither set. A reading of smoke, dirty or unrecorded runs decides nothing, as the runner records them."""
    if dirty or not summary.get("source_runs", {}).get("ok"):
        return None
    gates = []
    if summary.get("episode_set", {}).get("complete"):
        gates += ["B-stability", "B-layering"]
    tp = summary.get("throughput", {})
    pair = tp.get("paired_with_fold_run", {})
    if (tp.get("episode_set", {}).get("complete")
            and pair.get("differ") == 0 and pair.get("only_first") == 0 and pair.get("only_second") == 0):
        gates.append("B-throughput")
    return ",".join(gates) if gates else None


def score_decides(gate: str | None, dirty: bool, summary: dict) -> str:
    """The notes' clause on what a reading decides; when nothing, the first reason: the tree, the source runs, the sets."""
    if gate:
        return f"; decides {gate}"
    if dirty:
        why = "dirty tree"
    elif not summary.get("source_runs", {}).get("ok"):
        why = "; ".join(summary.get("source_runs", {}).get("problems") or ["no source run"])
    else:
        why = "not Gate B's episode sets: partial or smoke runs"
    return f"; decides nothing ({why})"


class TrajLogs:
    """seed -> an episode's trajectory log, positions (states, N, 3) float32 at its step boundaries, read from its run's
    traj/<seed>.npz when asked: one episode in memory at a time, each sized by the mesh and the episode's boundaries."""

    def __init__(self) -> None:
        self.dirs: dict[int, Path] = {}

    def add(self, seeds, traj_dir: Path) -> None:
        for s in seeds:
            if int(s) in self.dirs:
                raise ValueError(f"seed {int(s)} is in two runs")
            self.dirs[int(s)] = Path(traj_dir)

    def get(self, seed: int, default=None):
        d = self.dirs.get(int(seed))
        f = d / f"{int(seed)}.npz" if d is not None else None
        if f is None or not f.exists():
            return default
        with np.load(f) as z:
            return z["positions"]


def load_run(run_id: str) -> tuple[Path, list[dict]]:
    """A finished Gate B run's directory (runs/<run_id>/, else its raw copy) and its episode records."""
    src = REPO_ROOT / "runs" / run_id
    if not (src / "episodes.jsonl").exists():
        raw = sweep._raw_root()
        src = raw / "runs" / run_id if raw else src
    return src, [json.loads(x) for x in (src / "episodes.jsonl").read_text().splitlines() if x.strip()]


PAIRED_FIELDS = ("ok", "finite", "exploded", "physics_steps", "peak_stretch", "max_speed_m_s", "rest_stretch_worst")


def paired_differences(a: list[dict], b: list[dict], fields: tuple[str, ...] = PAIRED_FIELDS) -> dict:
    """Seed by seed, the episodes two runs of the same seeds disagree on: in `fields`, the spec 1 metric, or the
    layering after each fold (a rerun on another process count should reproduce every record)."""
    ia, ib = {int(r["seed"]): r for r in a}, {int(r["seed"]): r for r in b}
    common = sorted(set(ia) & set(ib))

    def key(r):
        return ([r.get(f) for f in fields], r.get("metric"), [fold_layering(r, i) for i in range(len(FOLDS))]
                if r.get("kind") == "fold" else None)

    differ = [s for s in common if json.dumps(key(ia[s]), default=float) != json.dumps(key(ib[s]), default=float)]
    return {"paired": len(common), "only_first": len(set(ia) - set(ib)), "only_second": len(set(ib) - set(ia)),
            "differ": len(differ), "differ_seeds": differ[:50], "fields": list(fields) + ["metric", "layering_per_fold"]}


def chunk_record(run_id: str, src: Path, rs: list[dict]) -> dict:
    """One source run's speed, from its records and summary.json: its seeds, kinds, process count, measured wall time
    and rate, power state, and its episodes' mean wall and CPU time in their workers. Reported only; chunks share the
    Mac with other jobs, so their rates are not the data budget (decision 036, amendment 1)."""
    sp = src / "summary.json"
    summ = json.loads(sp.read_text()) if sp.exists() else {}
    seeds = sorted(int(r["seed"]) for r in rs)
    wall = summ.get("wall_s")
    cpu = [r["task_cpu_s"] for r in rs if isinstance(r.get("task_cpu_s"), (int, float))]
    tw = [r["task_wall_s"] for r in rs if isinstance(r.get("task_wall_s"), (int, float))]
    kinds: dict[str, int] = {}
    for r in rs:
        kinds[str(r.get("kind"))] = kinds.get(str(r.get("kind")), 0) + 1
    return {"run": run_id, "episodes": len(rs), "seeds": [seeds[0], seeds[-1] + 1] if seeds else None,
            "kinds": dict(sorted(kinds.items())), "processes": (summ.get("summary") or {}).get("processes"),
            "wall_s": wall, "episodes_per_hour_measured": len(rs) / wall * 3600.0 if wall else None,
            "power": summ.get("power"), "task_wall_s_mean": float(np.mean(tw)) if tw else None,
            "task_cpu_s_mean": float(np.mean(cpu)) if cpu else None}


def score_summary(run_ids: list[str], throughput: str | None = None, cloth: str = GATE_CONFIG
                  ) -> tuple[dict, list[dict], tuple[float, float, float, float], float]:
    """The readings `score` records, before the source runs' provenance: `cloth`'s reading (`CLOTH_READING`) of the
    runs' records and trajectory logs, their episode set over Gate B's 2,000 seeds, the throughput run's pairing (the
    default cloth only), and for the training cloth each run's speed (`chunk_record`). Simulates nothing. Refuses a
    seed in two runs (`TrajLogs.add`) before anything is read. Returns (summary, records, table bounds, check interval)."""
    if cloth not in CLOTH_READING:
        raise ValueError(f"cloth {cloth!r}: one of {sorted(CLOTH_READING)}")
    reading = CLOTH_READING[cloth]
    if throughput and reading != READING_3DEC:
        raise ValueError("no throughput run on the training cloth: decision 036's amendment 1 replaced the bar")
    cfg0, _ = sweep.candidate(cloth)
    bounds = table_bounds(cfg0)
    check_s = cfg0.timestep * sf.STRETCH_EVERY
    rs: list[dict] = []
    logged = TrajLogs()
    chunks = []
    for rid in run_ids:
        src, r1 = load_run(rid)
        logged.add([r["seed"] for r in r1], src / "traj")
        rs += r1
        if reading != READING_3DEC:
            chunks.append(chunk_record(rid, src, r1))
    summary = readings(rs, logged, bounds, check_s, reading)
    summary["episode_set"] = episode_set(rs, *GATE_B_SEEDS)
    if chunks:
        summary["chunks"] = chunks
    if throughput:
        tsrc, trs = load_run(throughput)
        tsum = json.loads((tsrc / "summary.json").read_text())
        eph = tsum["summary"].get("episodes_per_hour_measured")
        summary["throughput"] = {"run": throughput, "processes": tsum["summary"].get("processes"),
                                 "episodes": len(trs), "wall_s": tsum.get("wall_s"), "episodes_per_hour_measured": eph,
                                 "power": tsum.get("power"),
                                 "paired_with_fold_run": paired_differences([r for r in rs if r.get("kind") == "fold"], trs),
                                 "episode_set": episode_set(trs, *THROUGHPUT_SEEDS)}
        summary["checks"]["throughput_measured_at_least_500_per_hour"] = bool(eph is not None and eph >= GATE_B_EPISODES_PER_HOUR)
    return summary, rs, bounds, check_s


def score_main(argv: list[str]) -> int:
    """`score FOLD_RUN STRESS_RUN [--throughput RUN]`: decision 029's readings of finished Gate B runs, as one registry
    line. It re-reads their records and trajectory logs and simulates nothing. The line's gate is `score_gate`'s: none
    unless the runs hold Gate B's episode set (and the throughput run the fold seeds, reproducing the fold run), the
    tree is clean, and every source run is registered clean at the same robot-sim commit and candidate.

    `score --cloth emp256_m0.5_2k_mu_mem256 RUN [RUN ...]`: the training cloth's chunks under Connor's 5 Dec layering
    reading (decision 037), with every chunk's speed reported; no throughput run (decision 036, amendment 1)."""
    from tools.robot_sim import run_record_fields

    ap = argparse.ArgumentParser(prog="gate_b score", description="Decision 029's readings of finished Gate B runs.")
    ap.add_argument("runs", nargs="+", help="the Gate B fold and stress runs (their 2,000 episodes), or every chunk of them")
    ap.add_argument("--cloth", choices=CLOTHS, default=GATE_CONFIG,
                    help=f"the cloth the runs ran (default {GATE_CONFIG}; the training cloth: {FRICTION_CLOTH})")
    ap.add_argument("--throughput", default=None, help="the throughput run (its measured rate; paired with the fold run)")
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--supersedes", default=None)
    args = ap.parse_args(argv)
    cloth = args.cloth
    reading = CLOTH_READING[cloth]
    if args.throughput and reading != READING_3DEC:
        ap.error("--throughput: the training cloth has no throughput stage (decision 036, amendment 1: the data budget)")
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + "-B-gate-score"
    rec = run_record_fields(REPO_ROOT)
    t0 = time.perf_counter()
    summary, rs, bounds, check_s = score_summary(args.runs, args.throughput, cloth)
    summary["source_runs"] = source_provenance([*args.runs, *([args.throughput] if args.throughput else [])],
                                               rec["robot_sim_commit"], REPO_ROOT / "experiments" / "registry.jsonl",
                                               cloth)
    gate = score_gate(summary, rec["dirty"])
    wall = time.perf_counter() - t0
    cfg = {"source_runs": list(args.runs), "throughput_run": args.throughput, "candidate": cloth,
           "readings": "decision 029: Connor's answers to the Gate B stop (3 Dec 2026)",
           "table_bounds_m": list(bounds), "off_table_below_m": OFF_TABLE_BELOW_M, "layering_bar": GATE_B_LAYERING,
           "stretch_at_rest_bar": GATE_B_STRETCH_AT_REST, "explosion_speed_m_s": sf.EXPLOSION_SPEED_M_S,
           "explosion_bound_m": sf.EXPLOSION_BOUND_M, "check_interval_s": check_s, "gravity_m_s2": GRAVITY_M_S2}
    if reading != READING_3DEC:
        cfg["readings"] = ("decision 029's stability reading (Connor's answers, 3 Dec 2026) and Connor's 5 Dec 2026 "
                           "layering ruling (decision 037), on the training cloth as amended on 4 Dec (decision 036)")
        cfg["layering_bar"] = dict(LAYERING_BARS[reading])
    out = REPO_ROOT / "runs" / run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"run_id": run_id, "config": cfg, "summary": summary, "wall_s": wall},
                                                 indent=1, default=float) + "\n")
    print(json.dumps(summary, indent=1, default=float)[:8000])
    print(json.dumps({"gate": gate, "gate_on_a_clean_tree": score_gate(summary, False), "dirty": rec["dirty"],
                      "source_runs": summary["source_runs"]["problems"] or "ok"}))
    if args.no_record:
        return 0
    seeds = sorted(int(r["seed"]) for r in rs)
    decided = score_decides(gate, rec["dirty"], summary)
    if reading == READING_3DEC:
        notes = (f"Decision 029's readings (Connor's answers, 3 Dec 2026) of {', '.join(args.runs)} ({len(rs)} episodes)"
                 + (f" and the throughput run {args.throughput}" if args.throughput else "")
                 + ": stability with a shirt off the table reported apart (answer 4; the runner's stops tested for a "
                   "fall), the off-table outcomes, layering on the mean (answer 2). Re-reads the runs' records and "
                   "trajectory logs; simulates nothing" + decided + ".")
    else:
        notes = (f"Gate B on the training cloth {cloth} (Connor, 5 Dec 2026; decision 037), as amended on 4 Dec "
                 f"(decision 036): {len(args.runs)} chunk runs ({len(rs)} episodes) read with decision 029's stability "
                 "reading (a shirt off the table reported apart) and Connor's 5 Dec layering ruling (the mean below 1% "
                 "after each side fold and below 2% after the hem fold). Re-reads the runs' records and trajectory "
                 "logs; simulates nothing" + decided + ".")
    line = {
        "run_id": run_id, "date": now.isoformat(timespec="seconds"), "kind": "eval", "phase": "B",
        "gate": gate, **rec, "config_hash": config_hash(cfg), "config": cfg,
        "seeds": {"range": [seeds[0], seeds[-1] + 1]} if seeds == list(range(seeds[0], seeds[-1] + 1)) else seeds,
        "wall_time_s": round(wall, 1), "metrics": summary,
        "logs": [f"runs/{run_id}/summary.json", f"../bimanual-fold-raw/runs/{run_id}/"]
                + [f"../bimanual-fold-raw/runs/{x}/" for x in [*args.runs, *([args.throughput] if args.throughput else [])]],
        "media": [],
        **({"supersedes": args.supersedes} if args.supersedes else {}),
        "notes": notes,
    }
    with (REPO_ROOT / "experiments" / "registry.jsonl").open("a") as f:
        f.write(json.dumps(line, separators=(",", ":"), default=float) + "\n")
    raw = sweep._raw_root()
    if raw is not None:
        shutil.copytree(out, raw / "runs" / run_id)
    print(f"wrote runs/{run_id}/, registry line {run_id}")
    return 0


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def _task(args: tuple) -> dict:
    """One episode in a worker: (seed, trajectory directory[, cloth]); the record gains its wall and CPU time there."""
    seed, traj_dir = args[:2]
    name = args[2] if len(args) > 2 else GATE_CONFIG
    t0 = time.perf_counter()
    c0 = time.process_time()
    bnd: list = []
    try:
        r = run_gate_episode(seed, boundaries=bnd, name=name)
        r["error"] = None
    except Exception as e:  # a crash is a result too (kept and counted)
        r = {"seed": seed, "kind": episode_kind(seed), "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-2000:],
             "ok": False, "finite": False, "metric": {"success": False}}
    if bnd and traj_dir:
        np.savez_compressed(Path(traj_dir) / f"{seed}.npz", phases=np.array([b[0] for b in bnd]),
                            positions=np.stack([b[1] for b in bnd]))
    r["task_wall_s"] = time.perf_counter() - t0
    r["task_cpu_s"] = time.process_time() - c0
    r["pid"] = os.getpid()
    return r


def _pool(processes: int):
    """The worker pool `run` maps episodes over (spawned processes, at most 8 episodes each)."""
    return mp.get_context("spawn").Pool(processes=processes, maxtasksperchild=8)


def run(seeds: list[int], processes: int, out: Path, max_processes: int = MAX_PROCESSES,
        cloth: str = GATE_CONFIG) -> tuple[list[dict], float]:
    if int(max_processes) not in (MAX_PROCESSES, THROUGHPUT_MAX_PROCESSES):
        raise ValueError(f"max_processes is {MAX_PROCESSES} (the memory rule) or {THROUGHPUT_MAX_PROCESSES} (the throughput "
                         f"stage only, Connor's answer 1), got {max_processes}")
    if not 1 <= int(processes) <= int(max_processes):
        raise ValueError(f"processes must be 1 to {max_processes} (memory rule since 2 Dec 2026), got {processes}")
    if cloth not in CLOTHS:
        raise ValueError(f"cloth {cloth!r}: one of {CLOTHS}")
    for s in seeds:
        episode_kind(s)  # refuses reserved-range and non-Gate-B seeds before anything runs
    out.mkdir(parents=True, exist_ok=True)
    (out / "traj").mkdir(exist_ok=True)
    rs: list[dict] = []
    t0 = time.perf_counter()
    # the default cloth's task tuples are as they were; the training cloth's name its cloth
    tasks = [(int(s), str(out / "traj")) + ((cloth,) if cloth != GATE_CONFIG else ()) for s in seeds]
    with _pool(processes) as pool, (out / "episodes.jsonl").open("w") as f:
        for r in pool.imap_unordered(_task, tasks, chunksize=1):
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


def parse_seed_range(text: str, stage: str) -> tuple[int, int]:
    """`--seed-range LO:HI`: a chunk of the stage's seeds, LO inclusive, HI exclusive, inside the stage."""
    try:
        lo, hi = (int(x) for x in text.split(":"))
    except ValueError as e:
        raise ValueError(f"--seed-range takes LO:HI, got {text!r}") from e
    s0, n = stage_seeds(stage)
    if not s0 <= lo < hi <= s0 + n:
        raise ValueError(f"--seed-range {lo}:{hi} is not inside the {stage} stage's seeds {s0}-{s0 + n - 1}")
    return lo, hi


def protocol_record(stage: str, seeds: list[int], processes: int, cloth: str = GATE_CONFIG,
                    chunk: tuple[int, int] | None = None) -> dict:
    """The protocol a run records. The default cloth's record is as it was; the training cloth's adds its reading and
    amendments (decisions 036, 037) and, for a chunk, the chunk and its stage's seeds."""
    extra: dict = {}
    if cloth != GATE_CONFIG:
        extra = {"cloth": ("the training cloth (Connor, 5 Dec 2026, decision 037): Gate B re-run on it as amended on "
                           "4 Dec (decision 036)"),
                 "reading": CLOTH_READING[cloth], "layering_bars": dict(LAYERING_BARS[CLOTH_READING[cloth]]),
                 "amendments": "decision 036: no throughput bar (data budget), no browser bar, no depth gate; parity apart"}
    if cloth != GATE_CONFIG or chunk is not None:
        s0, n = stage_seeds(stage)
        extra.update({"stage_seeds": [s0, s0 + n], "chunk": list(chunk) if chunk else None})
    return {
        "stage": stage,
        "backend": "MuJoCo flex (spec 6 bake-off candidate 1)",
        "candidate": cloth,
        "candidate_record": sweep.candidate_record(cloth),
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
        **extra,
    }


def main(argv: list[str] | None = None) -> int:
    from tools.robot_sim import run_record_fields

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["score"]:
        return score_main(argv[1:])
    ap = argparse.ArgumentParser(description="Gate B runs on the flex training cloth (decision 029).")
    ap.add_argument("stage", choices=[*STAGES, THROUGHPUT_STAGE])
    ap.add_argument("--cloth", choices=CLOTHS, default=GATE_CONFIG,
                    help=f"the cloth (default {GATE_CONFIG}; the training cloth, decision 037: {FRICTION_CLOTH})")
    ap.add_argument("--processes", type=int, default=None,
                    help=f"worker processes: 1 to {MAX_PROCESSES}; the throughput stage 1 to {THROUGHPUT_MAX_PROCESSES} (default: the cap)")
    seed_opts = ap.add_mutually_exclusive_group()
    seed_opts.add_argument("--seeds", type=int, default=None, help="only the first N seeds of the stage (smoke runs; not a gate run)")
    seed_opts.add_argument("--seed-range", default=None, metavar="LO:HI",
                           help="one chunk of the stage: seeds LO to HI-1 (its own run and registry line, gate None; "
                                "`score` reads the chunks)")
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--supersedes", default=None)
    args = ap.parse_args(argv)
    cloth = args.cloth
    if cloth != GATE_CONFIG and args.stage == THROUGHPUT_STAGE:
        ap.error("the training cloth has no throughput stage: Connor's amendment 1 (4 Dec 2026, decision 036) replaced "
                 "Gate B's throughput bar with the data budget, measured with Phase D's plan")
    cap = stage_max_processes(args.stage)
    if args.processes is None:
        args.processes = cap
    if not 1 <= args.processes <= cap:
        ap.error(f"--processes must be 1 to {cap} for the {args.stage} stage (memory rule since 2 Dec 2026; Connor's answer 1 "
                 f"lifts it to {THROUGHPUT_MAX_PROCESSES} for the throughput stage only), got {args.processes}")
    s0, n = stage_seeds(args.stage)
    chunk = None
    if args.seed_range is not None:
        try:
            chunk = parse_seed_range(args.seed_range, args.stage)
        except ValueError as e:
            ap.error(str(e))
        s0, n = chunk[0], chunk[1] - chunk[0]
    elif args.seeds is not None:
        n = min(n, int(args.seeds))
    seeds = list(range(s0, s0 + n))
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + f"-B-gate-{args.stage}"
    rec = run_record_fields(REPO_ROOT)
    cfg = protocol_record(args.stage, seeds, args.processes, cloth, chunk)
    import mujoco

    cfg["mujoco"] = mujoco.__version__
    out = REPO_ROOT / "runs" / run_id
    power = {"start": sweep.power_state()}
    rs, wall = run(seeds, args.processes, out, max_processes=cap, cloth=cloth)
    power["end"] = sweep.power_state()
    summary = summarize(rs, wall, args.processes, CLOTH_READING[cloth])
    (out / "summary.json").write_text(json.dumps({"run_id": run_id, "config": cfg, "summary": summary, "wall_s": wall,
                                                  "power": power}, indent=1, default=float) + "\n")
    print(json.dumps(summary, indent=1, default=float)[:8000])
    if args.no_record:
        return 0
    full = args.seeds is None and chunk is None
    # a chunk decides nothing alone, and on the training cloth only `score` decides (its layering reading is the score's)
    decides = full and not rec["dirty"] and cloth == GATE_CONFIG
    if cloth == GATE_CONFIG and chunk is None:
        notes = (f"Gate B {args.stage} run (decision 029): MuJoCo flex {GATE_CONFIG}, floating grippers, "
                 + {"fold": "1,000 Tier-1 scripted fold episodes, no grasp noise (stability, layering, measured throughput)",
                    "stress": "500 random pick-and-place and 500 drop episodes with grasp noise (stability)",
                    THROUGHPUT_STAGE: ("the fold stage's 1,000 Tier-1 scripted fold episodes, no grasp noise, on more than 10 "
                                       "processes under the memory guard (Connor's answer 1): Gate B's measured throughput")}[args.stage]
                 + f", garment, Tier-1 start and decision 026 material randomized per seed, {len(seeds)} seeds on {args.processes} processes"
                 + ("" if full else "; partial (smoke), decides nothing") + ".")
    else:
        what = {"fold": "Tier-1 scripted fold episodes, no grasp noise",
                "stress": "random pick-and-place (seeds below 21500) and drop episodes with grasp noise",
                THROUGHPUT_STAGE: "Tier-1 scripted fold episodes, no grasp noise"}[args.stage]
        whose = (f"the training cloth {cloth} (Connor, 5 Dec 2026; decision 037), as amended on 4 Dec (decision 036)"
                 if cloth != GATE_CONFIG else f"MuJoCo flex {cloth} (decision 029)")
        part = (f"chunk {chunk[0]}-{chunk[1] - 1} of the {args.stage} stage" if chunk
                else ("the whole" if full else "partial (smoke):") + f" {args.stage} stage")
        notes = (f"Gate B {part} on {whose}, floating grippers: {len(seeds)} {what}; garment, Tier-1 start and decision "
                 f"026 material randomized per seed, on {args.processes} processes; decides nothing alone: "
                 f"`gate_b score{' --cloth ' + cloth if cloth != GATE_CONFIG else ''}` reads the runs and decides only "
                 "over Gate B's 2,000 seeds, each exactly once.")
    line = {
        "run_id": run_id, "date": now.isoformat(timespec="seconds"), "kind": "eval", "phase": "B",
        "gate": ({"fold": "B-stability,B-layering,B-throughput", "stress": "B-stability", THROUGHPUT_STAGE: "B-throughput"}[args.stage]
                 if decides else None),
        **rec, "config_hash": config_hash(cfg), "config": cfg, "seeds": {"range": [seeds[0], seeds[-1] + 1]},
        "wall_time_s": round(wall, 1), "power": power, "metrics": summary,
        "logs": [f"runs/{run_id}/episodes.jsonl", f"runs/{run_id}/summary.json", f"runs/{run_id}/traj/",
                 f"../bimanual-fold-raw/runs/{run_id}/"],
        "media": [],
        **({"supersedes": args.supersedes} if args.supersedes else {}),
        "notes": notes,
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
