"""Garment mesh study (decision 027): counts, quality, perturbation strain, start contacts, settle smoke.

    python -m training.garment.mesh_study                 # runs/<run_id>/ + registry line
    python -m training.garment.mesh_study --no-record     # print only

For the target shirt (youth XS) at sizes x0.9 / x1.0 / x1.1 and every size
candidate (nominal proportions, flat), and for training seeds [0, N) of the
full randomization (size, proportions, wrinkles, tuck): vertex counts, rest
edge lengths, triangle quality, the strain the perturbation leaves, and the
MuJoCo contacts at t = 0 with the placeholder flex (one plane table). Then the
0.5 s settle smoke for three starts (flat nominal, a wrinkled seed, a tucked
seed) on one plane and on a table of 4 cm tiles that are separate bodies.

The run uses no robot-sim code; the registry line records the robot-sim
checkout anyway, as every line does (experiments/README.md). Raw outputs go to
runs/<run_id>/ and are copied to ../bimanual-fold-raw/runs/<run_id>/.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np

from tools.robot_sim import _main_checkout_root, run_record_fields
from training.garment import export as ex
from training.garment import flat_shirt as fs
from training.garment import mesh as gm
from training.garment import randomize as rz

REPO_ROOT = Path(__file__).resolve().parents[2]
# ../bimanual-fold-raw/ next to the MAIN checkout, also when this runs from a git worktree
# (run 20261202-084952-B-garment-mesh copied into the worktree's sibling; moved by hand).
RAW_ROOT = (_main_checkout_root(REPO_ROOT) or REPO_ROOT).parent / "bimanual-fold-raw"
N_SEEDS = 200
SETTLE_SECONDS = 0.5
TILE_M = 0.04


def _stats_row(m: gm.GarmentMesh) -> dict:
    st = gm.mesh_stats(m)
    s = gm.strain(m)
    return {
        "n_vertices": st["n_vertices"],
        "n_triangles": st["n_triangles"],
        "euler_characteristic": st["euler_characteristic"],
        "n_boundary_loops": st["n_boundary_loops"],
        "edge_length_target_m": st["edge_length_target_m"],
        "edge_length_m": st["edge_length_m"],
        "min_angle_deg": st["min_angle_deg"]["min"],
        "radius_ratio_min": st["radius_ratio"]["min"],
        "radius_ratio_mean": st["radius_ratio"]["mean"],
        "strain_min": s["min"],
        "strain_max": s["max"],
    }


def _start_contacts(m: gm.GarmentMesh, flex: ex.FlexParams) -> dict:
    model = mujoco.MjModel.from_xml_string(ex.smoke_model_xml(m, flex))
    data = mujoco.MjData(model)
    ex.set_initial_state(model, data, m)
    return ex._pair_counts(data)


def _agg(values: list[float]) -> dict:
    a = np.asarray(values, dtype=float)
    return {"min": float(a.min()), "p50": float(np.median(a)), "p95": float(np.percentile(a, 95)), "max": float(a.max())}


def study(n_seeds: int, out: Path | None) -> tuple[dict, dict]:
    flex = ex.placeholder_flex_params()
    rnd = rz.load_randomization()
    base = rz.target_params(rnd=rnd)
    result: dict = {"nominal": {}, "candidates": {}, "seeds": [], "settle": []}
    meshes_dir = out / "meshes" if out else None
    if meshes_dir:
        meshes_dir.mkdir(parents=True, exist_ok=True)
    for s in (0.9, 1.0, 1.1):
        m = rz.nominal_garment(s, base)
        row = _stats_row(m)
        row["start_contacts"] = _start_contacts(m, flex)
        result["nominal"][f"x{s:.1f}"] = row
        if meshes_dir:
            ex.write_json(m, meshes_dir / f"nominal_x{s:.1f}.json")
    if out:
        (out / "flex_nominal_x1.0.xml").write_text(ex.flex_mjcf(rz.nominal_garment(1.0, base), flex))
    for name, c in sorted(fs.size_candidates().items()):
        result["candidates"][name] = _stats_row(gm.build_mesh(c.params))
    build_s = []
    for seed in range(n_seeds):
        t0 = time.perf_counter()
        m = rz.sample_garment(seed, base, rnd=rnd)
        build_s.append(time.perf_counter() - t0)
        row = {"seed": seed, "size_scale": m.meta["size_scale"], "tuck": (m.meta["tuck"] or {}).get("target"),
               "n_ridges": len(m.meta["wrinkles"]), "sleeve_angle_deg": float(np.degrees(fs.sleeve_angle(m.params))),
               **_stats_row(m), "start_contacts": _start_contacts(m, flex), "build_s": build_s[-1]}
        result["seeds"].append(row)
        if meshes_dir and seed < 8:
            ex.write_json(m, meshes_dir / f"seed_{seed}.json")
        print(f"seed {seed}: {row['n_vertices']} v, tuck {row['tuck']}, strain [{row['strain_min']:.3f}, {row['strain_max']:.3f}],"
              f" start self-contacts {row['start_contacts']['flex_self_total']}", flush=True)
    rows = result["seeds"]
    flat_seed = next(r["seed"] for r in rows if r["tuck"] is None)
    tuck_seed = next(r["seed"] for r in rows if r["tuck"] is not None)
    cases = (("nominal x1.0 flat", rz.nominal_garment(1.0, base)), (f"seed {flat_seed} (wrinkles)", rz.sample_garment(flat_seed, base, rnd=rnd)),
             (f"seed {tuck_seed} (wrinkles + {rows[tuck_seed]['tuck']} tuck)", rz.sample_garment(tuck_seed, base, rnd=rnd)))
    for label, m in cases:
        for table in ("plane", "tiles"):
            r = ex.settle(m, flex, seconds=SETTLE_SECONDS, table=table, tile=TILE_M)
            r.pop("flex")
            r["case"] = label
            result["settle"].append(r)
            print(f"settle {label} on {table}: finite {r['finite']}, warnings {r['warnings']}, z_min {r['z_min_m'] * 1e3:.1f} mm,"
                  f" below 1 cm {r['vertices_below_table_1cm']}, front under back {r['front_below_back_fraction']:.3f},"
                  f" cap reached {r['pair_cap_reached']}, {r['ms_per_step']} ms/step", flush=True)
    untucked = [r for r in rows if r["tuck"] is None]
    tucked = [r for r in rows if r["tuck"] is not None]
    nominal = result["nominal"]
    summary = {
        "n_seeds": len(rows),
        "vertices_nominal": {k: v["n_vertices"] for k, v in nominal.items()},
        "vertices_random": _agg([r["n_vertices"] for r in rows]),
        "vertices_candidates": _agg([v["n_vertices"] for v in result["candidates"].values()]),
        "edge_length_nominal_x1.0_m": nominal["x1.0"]["edge_length_m"],
        "edge_over_target_random": {
            "min": min(r["edge_length_m"]["min"] / r["edge_length_target_m"] for r in rows),
            "mean_of_means": float(np.mean([r["edge_length_m"]["mean"] / r["edge_length_target_m"] for r in rows])),
            "max": max(r["edge_length_m"]["max"] / r["edge_length_target_m"] for r in rows),
        },
        "min_angle_deg_min": min(r["min_angle_deg"] for r in rows + list(result["candidates"].values())),
        "radius_ratio_min": min(r["radius_ratio_min"] for r in rows),
        "radius_ratio_mean": float(np.mean([r["radius_ratio_mean"] for r in rows])),
        "topology_ok_all": all(r["euler_characteristic"] == -2 and r["n_boundary_loops"] == 4
                               for r in rows + list(result["candidates"].values()) + list(nominal.values())),
        "sleeve_angle_deg": _agg([r["sleeve_angle_deg"] for r in rows]),
        "tuck_fraction": len(tucked) / len(rows),
        "tuck_targets": {t: sum(r["tuck"] == t for r in tucked) for t in sorted({r["tuck"] for r in tucked})},
        "strain_untucked": {"min": min(r["strain_min"] for r in untucked), "max": max(r["strain_max"] for r in untucked)},
        "strain_tucked": {"min": min(r["strain_min"] for r in tucked), "max": max(r["strain_max"] for r in tucked),
                          "max_p50": float(np.median([r["strain_max"] for r in tucked]))},
        "start_contacts_untucked_seeds_with_any": sum(r["start_contacts"]["flex_self_total"] + r["start_contacts"]["flex_geom_total"] > 0
                                                     for r in untucked),
        "start_contacts_tucked_seeds_with_any": sum(r["start_contacts"]["flex_self_total"] > 0 for r in tucked),
        "start_self_contacts_tucked": _agg([r["start_contacts"]["flex_self_total"] for r in tucked]),
        "build_s": _agg(build_s),
        "settle": [{k: r[k] for k in ("case", "table", "finite", "warnings", "z_min_m", "vertices_below_table_1cm",
                                      "front_below_back_fraction", "pair_contact_max", "pair_cap_reached", "edge_ratio_max",
                                      "ms_per_step")} for r in result["settle"]],
    }
    return result, summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--no-record", action="store_true")
    args = ap.parse_args(argv)
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + "-B-garment-mesh"
    rec = run_record_fields(REPO_ROOT)
    out = None if args.no_record else REPO_ROOT / "runs" / run_id
    if out:
        out.mkdir(parents=True, exist_ok=False)
    cfg = {
        "target": rz.load_randomization()["target_size"]["candidate"],
        "mesh_config": asdict(gm.MeshConfig()),
        "randomization": rz.load_randomization(),
        "randomization_sha256": hashlib.sha256(rz.RANDOMIZATION_PATH.read_bytes()).hexdigest(),
        "flex": asdict(ex.placeholder_flex_params()),
        "settle": {"seconds": SETTLE_SECONDS, "timestep_s": 0.001, "integrator": "implicitfast", "solver": "CG",
                   "tables": ["plane", f"tiles {TILE_M} m, one static body each"], "autoreset": "disabled"},
        "seeds": [0, args.seeds],
        "mujoco": mujoco.__version__,
    }
    t0 = time.perf_counter()
    result, summary = study(args.seeds, out)
    wall = time.perf_counter() - t0
    print(json.dumps(summary, indent=2))
    if not out:
        return 0
    (out / "result.json").write_text(json.dumps({"config": cfg, "summary": summary, **result}, indent=1) + "\n")
    line = {
        "run_id": run_id,
        "date": now.isoformat(timespec="seconds"),
        "kind": "study",
        "phase": "B",
        "gate": None,
        **rec,
        "config_hash": hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "config": cfg,
        "seeds": {"range": [0, args.seeds]},
        "wall_time_s": round(wall, 1),
        "metrics": summary,
        "logs": [f"runs/{run_id}/result.json", f"runs/{run_id}/meshes/", f"runs/{run_id}/flex_nominal_x1.0.xml",
                 f"../bimanual-fold-raw/runs/{run_id}/"],
        "media": [],
        "notes": "Garment mesh generator (decision 027): counts, quality, perturbation strain, start contacts, 0.5 s MuJoCo settle smoke with PLACEHOLDER flex values. Uses no robot-sim code.",
    }
    with (REPO_ROOT / "experiments" / "registry.jsonl").open("a") as f:
        f.write(json.dumps(line, separators=(",", ":")) + "\n")
    raw = RAW_ROOT / "runs" / run_id
    shutil.copytree(out, raw)
    print(f"wrote runs/{run_id}/, raw copy {raw}, registry line {run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
