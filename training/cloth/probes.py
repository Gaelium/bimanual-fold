"""Single-process probes behind decision 028's contact, friction, solver and bending choices.

    python -m training.cloth.probes            # runs/<run_id>/probes.json and one registry line
    python -m training.cloth.probes --no-record

Decision 028 first chose its contact softness, cloth-cloth friction, solver and
bending repairs from scratch probes. This module repeats those probes as one
registered run so every number the decision relies on traces to a run ID.

Every probe uses decision 027's nominal garment (youth XS x1.0, no wrinkles,
no tuck) laid flat at the zone origin, in the `base` scene unless it says
otherwise, and steps it with nothing touching it (a "flat settle", 0.5 s like
the episodes' start settle). One process, timed with nothing else running
under the machine-wide heavy lock: the milliseconds per step are idle-machine
figures, not the multi-process figures of the sweeps (14 processes before
the crash of 2 Dec 2026, at most 10 since).

- `softness`: MuJoCo's default contact time constant (0.02 s) against the
  scene's 2 x timestep, at 1, 2 and 5 ms steps. Reports the fraction of
  front-panel vertices that end below their back-panel twin (the vertex with
  the same rest xy), i.e. the front layer fallen through the back.
- `friction`: cloth-cloth contacts with decision 026's friction 0.404
  (condim 3) under pyramidal and elliptic cones, friction 1.0 under pyramidal
  cones, and the scene's frictionless cloth-cloth contacts (condim 1), at the
  5 ms step: milliseconds per step, CG iterations, the share of steps at the
  100-iteration cap, and the front-below-back fraction.
- `newton`: the Newton solver with the scene's 64 MB arena and with 600 MB,
  three steps each from the garment after a flat settle under CG (layers
  resting on each other and on the table, as in every fold): the error MuJoCo
  raises, or seconds per step, with the contact and constraint counts.
  (The first probe run stepped Newton from the stacked start, where nothing
  touches yet; that measures the edge constraints alone.)
- `rest_force`: the largest bending force on any vertex at the rest shape,
  as compiled, after the stencil-order fix, after the fix without negating
  the curved-reference coefficient (decision 026's permutation only), with
  seam hinges and with the seam band (training/cloth/bending.py), against
  one vertex's weight.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import time
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import cKDTree

from training.cloth import bending
from training.cloth.scene import SceneConfig, build_scene, config_hash, with_overrides
from training.garment.mesh import BACK, FRONT, GarmentMesh

REPO_ROOT = Path(__file__).resolve().parents[2]
SETTLE_S = 0.5
MUJOCO_DEFAULT_TIMECONST_S = 0.02  # MuJoCo's default solref[0]
SOFTNESS_STEPS_S = (0.001, 0.002, 0.005)
FRICTION_CASES = {
    "cloth_mu0.404_pyramidal": {"cloth_condim": 3, "cone": "pyramidal"},
    "cloth_mu1.0_pyramidal": {"cloth_condim": 3, "cone": "pyramidal", "friction_cloth": 1.0},
    "cloth_mu0.404_elliptic": {"cloth_condim": 3, "cone": "elliptic"},
    "cloth_frictionless": {"cloth_condim": 1},
}
NEWTON_ARENAS_MB = (64, 600)
NEWTON_STEPS = 3


def probe_mesh() -> GarmentMesh:
    from training.garment.randomize import nominal_garment

    return nominal_garment(1.0).placed(0.0, 0.0, 0.0)


def twin_pairs(mesh: GarmentMesh) -> tuple[np.ndarray, np.ndarray]:
    """(front ids, back ids): every front-panel vertex and the back-panel vertex with the same rest xy."""
    front = np.where(mesh.vertex_panel == FRONT)[0]
    back = np.where(mesh.vertex_panel == BACK)[0]
    d, j = cKDTree(mesh.rest[back, :2]).query(mesh.rest[front, :2])
    keep = d < 1e-9
    return front[keep], back[j[keep]]


def front_below_back(x: np.ndarray, front: np.ndarray, back: np.ndarray) -> float:
    """Fraction of front-panel vertices lower than their back-panel twin."""
    return float(np.mean(x[front, 2] < x[back, 2]))


def settle(mesh: GarmentMesh, cfg: SceneConfig, seconds: float = SETTLE_S) -> dict:
    """Step the flat garment for `seconds` with nothing touching it; timing, solver effort and layer order."""
    sc = build_scene(mesh, cfg)
    m, d = sc.model, sc.data
    front, back = twin_pairs(mesh)
    n = max(1, int(round(seconds / cfg.timestep)))
    iters = np.zeros(n, dtype=int)
    finite = True
    k = 0
    t0 = time.perf_counter()
    for k in range(n):
        mujoco.mj_step(m, d)
        iters[k] = int(d.solver_niter[0])
        if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
            finite = False
            break
    wall = time.perf_counter() - t0
    done = k + 1
    x = sc.positions()
    return {
        "timestep_s": cfg.timestep,
        "steps": done,
        "ms_per_step": 1000.0 * wall / done,
        "rtf": done * cfg.timestep / wall if wall > 0 else None,
        "solver_iter_mean": float(iters[:done].mean()),
        "solver_iter_at_cap_frac": float(np.mean(iters[:done] >= cfg.iterations)),
        "front_below_back": front_below_back(x, front, back) if finite else None,
        "twins": int(len(front)),
        "finite": finite,
        "warnings": sc.warnings(),
    }


def softness_probe(mesh: GarmentMesh) -> dict:
    out = {}
    for h in SOFTNESS_STEPS_S:
        for name, tc in (("default_0.02s", MUJOCO_DEFAULT_TIMECONST_S), ("scene_2x_step", 0.0)):
            cfg = with_overrides(SceneConfig(), timestep=h, contact_solref_timeconst=tc)
            out[f"{name}@{h * 1000:g}ms"] = settle(mesh, cfg)
    return out


def friction_probe(mesh: GarmentMesh) -> dict:
    return {name: settle(mesh, with_overrides(SceneConfig(), **kw)) for name, kw in FRICTION_CASES.items()}


def settled(mesh: GarmentMesh, cfg: SceneConfig, seconds: float = SETTLE_S):
    """The scene after a flat settle under CG whatever `cfg.solver` says, handed back with cfg's solver."""
    sc = build_scene(mesh, cfg)
    solver = sc.model.opt.solver
    sc.model.opt.solver = mujoco.mjtSolver.mjSOL_CG
    for _ in range(max(1, int(round(seconds / cfg.timestep)))):
        mujoco.mj_step(sc.model, sc.data)
    sc.model.opt.solver = solver
    return sc


def newton_probe(mesh: GarmentMesh) -> dict:
    out = {}
    for mb in NEWTON_ARENAS_MB:
        cfg = with_overrides(SceneConfig(), solver="Newton", memory_mb=mb)
        sc = settled(mesh, cfg)
        r: dict = {"memory_mb": mb, "steps_requested": NEWTON_STEPS, "steps_done": 0, "error": None, "start": "flat settle under CG",
                   "ncon_at_start": int(sc.data.ncon), "nefc_at_start": int(sc.data.nefc), "dofs": int(sc.model.nv)}
        t0 = time.perf_counter()
        try:
            for _ in range(NEWTON_STEPS):
                mujoco.mj_step(sc.model, sc.data)
                r["steps_done"] += 1
        except mujoco.FatalError as e:  # MuJoCo's mju_error, e.g. the arena running out
            r["error"] = str(e)
        wall = time.perf_counter() - t0
        r["s_per_step"] = wall / r["steps_done"] if r["steps_done"] else None
        r["solver_iter_last"] = int(sc.data.solver_niter[0]) if r["steps_done"] else None
        r["warnings"] = sc.warnings()
        out[f"{mb}MB"] = r
    return out


def rest_force_probe(mesh: GarmentMesh) -> dict:
    cases = {
        "as_compiled": {"stencil_fix": False, "seams": "keep"},
        "stencil_fix": {"stencil_fix": True, "seams": "keep"},
        "stencil_fix_seam_hinges": {"stencil_fix": True, "seams": "hinge"},
        "stencil_fix_seam_band": {"stencil_fix": True, "seams": "band"},
    }
    out: dict = {}
    for name, kw in cases.items():
        sc = build_scene(mesh, with_overrides(SceneConfig(), **kw))
        out[name] = {"rest_force_n": float(sc.build_info["rest_force_n"]), "stencil_swapped": int(sc.build_info.get("stencil_swapped", 0)),
                     "edges_zeroed": int(sc.build_info.get("seam_edges_zeroed", 0))}
        out["vertex_weight_n"] = float(sc.build_info["vertex_mass_kg"] * 9.81)
    # decision 026's fix permutes K only; this module's also negates b: the permutation alone, for comparison
    sc = build_scene(mesh, with_overrides(SceneConfig(), stencil_fix=False, seams="keep"))
    ids = bending.misordered_edges(sc.model, sc.flex_id)
    bending.fix_stencil_order(sc.model, sc.flex_id)
    bend = np.array(sc.model.flex_bending).reshape(-1, 17)
    bend[ids, 16] = -bend[ids, 16]  # undo the negation
    sc.model.flex_bending[:] = bend.reshape(sc.model.flex_bending.shape)
    out["stencil_permute_only"] = {"rest_force_n": bending.max_rest_force(sc.model, sc.flex_id), "stencil_swapped": int(ids.size), "edges_zeroed": 0}
    return out


def run_all() -> dict:
    mesh = probe_mesh()
    return {
        "garment": {"n_vertices": mesh.n_vertices, "size_scale": 1.0, "twins": int(len(twin_pairs(mesh)[0]))},
        "rest_force": rest_force_probe(mesh),
        "softness": softness_probe(mesh),
        "friction": friction_probe(mesh),
        "newton": newton_probe(mesh),
    }


def main(argv: list[str] | None = None) -> int:
    from tools.robot_sim import _main_checkout_root, run_record_fields

    ap = argparse.ArgumentParser(description="Flex probes behind decision 028's contact, friction, solver and bending choices.")
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--supersedes", default=None, help="run_id this run corrects (experiments/README.md, Corrections)")
    args = ap.parse_args(argv)
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + "-B-flex-probes"
    rec = run_record_fields(REPO_ROOT)
    conf = {
        "garment": "training.garment.randomize.nominal_garment(1.0) placed at the zone origin (decision 027)",
        "settle_s": SETTLE_S,
        "base_scene": SceneConfig().to_dict(),
        "base_scene_hash": SceneConfig().hash(),
        "softness": {"steps_s": list(SOFTNESS_STEPS_S), "timeconst_s": {"default": MUJOCO_DEFAULT_TIMECONST_S, "scene": "2 x timestep"}},
        "friction": FRICTION_CASES,
        "newton": {"arenas_mb": list(NEWTON_ARENAS_MB), "steps": NEWTON_STEPS, "start": f"after a {SETTLE_S:g} s flat settle under CG"},
        "processes": 1,
        "mujoco": mujoco.__version__,
    }
    t0 = time.perf_counter()
    res = run_all()
    wall = time.perf_counter() - t0
    print(json.dumps(res, indent=1, default=float))
    if args.no_record:
        return 0
    out = REPO_ROOT / "runs" / run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "probes.json").write_text(json.dumps({"run_id": run_id, "config": conf, "results": res, "wall_s": wall}, indent=1, default=float) + "\n")
    line = {
        "run_id": run_id, "date": now.isoformat(timespec="seconds"), "kind": "study", "phase": "B", "gate": None, **rec,
        "config_hash": config_hash(conf), "config": conf, "seeds": [], "wall_time_s": round(wall, 1), "metrics": res,
        "logs": [f"runs/{run_id}/probes.json", f"../bimanual-fold-raw/runs/{run_id}/"], "media": [],
        **({"supersedes": args.supersedes} if args.supersedes else {}),
        "notes": "Flex probes (decision 028): contact softness, cloth-cloth friction cones, Newton and bending rest force on the "
                 "nominal flat garment, one process. Registers the numbers decision 028 first took from scratch probes.",
    }
    with (REPO_ROOT / "experiments" / "registry.jsonl").open("a") as f:
        f.write(json.dumps(line, separators=(",", ":"), default=float) + "\n")
    raw = (_main_checkout_root(REPO_ROOT) or REPO_ROOT).parent / "bimanual-fold-raw"
    if raw.exists():
        shutil.copytree(out, raw / "runs" / run_id)
    print(f"wrote runs/{run_id}/probes.json, registry line {run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
