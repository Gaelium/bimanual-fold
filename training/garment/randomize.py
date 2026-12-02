"""Seeded garment sampler: size, proportions, wrinkles and a tuck around the target shirt (decision 027).

    sample_garment(seed) -> GarmentMesh

Deterministic per seed. The seed must be a TRAINING-range seed
(training.seeds.training_seed; reserved held-out seeds raise ReservedSeedError).

Draw order
----------
1. The size scale s: the first draw of training_rng(seed), exactly as
   training/garment/tier1.py draws it, so a seed gives the same shirt size in
   the Tier-1 start and in the garment.
2. Everything else comes from child streams of
   numpy.random.SeedSequence(seed, spawn_key=(GARMENT_STREAM_KEY,)), spawned
   into three: proportions, wrinkles, tuck. Each stream always draws the same
   number of values whatever the options, so turning the perturbation off
   leaves the proportions of a seed unchanged.

Ranges are in garment_randomization.json (priors, UNVERIFIED; decision 027).
The Tier-1 pose (position, yaw) is not drawn here: use
tier1.sample_tier1_start(seed, base) and GarmentMesh.placed(start.x, start.y, start.yaw).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from training.garment import flat_shirt as fs
from training.garment.mesh import FRONT, GarmentMesh, MeshConfig, build_mesh, params_dict
from training.garment.perturb import TUCK_TARGETS, Ridge, Tuck, perturb, ridge_dict, tuck_dict
from training.seeds import training_rng, training_seed

RANDOMIZATION_PATH = Path(__file__).with_name("garment_randomization.json")
GARMENT_STREAM_KEY = 27  # SeedSequence spawn key of the garment streams (the decision number)
MAX_RIDGES = 8  # wrinkle draws per seed are fixed at this many sets; the count picks a prefix
PROPORTION_FIELDS = (
    "body_length", "shoulder_width", "sleeve_length", "sleeve_opening",
    "armhole_depth", "collar_width", "collar_depth", "back_collar_depth",
)


def load_randomization(path: Path = RANDOMIZATION_PATH) -> dict:
    data = json.loads(path.read_text())
    factors = data["proportions"]["factors"]
    if tuple(sorted(factors)) != tuple(sorted(PROPORTION_FIELDS)):
        raise ValueError(f"proportion factors must be exactly {PROPORTION_FIELDS}")
    for k, (lo, hi) in factors.items():
        if not 0 < lo <= 1 <= hi:
            raise ValueError(f"proportion range {k} = {(lo, hi)} must contain 1")
    w = data["wrinkles"]
    if not 0 <= w["count"][0] <= w["count"][1] <= MAX_RIDGES:
        raise ValueError(f"wrinkle count {w['count']} outside [0, {MAX_RIDGES}]")
    if not 0 < w["max_slope"] < 1:
        raise ValueError("max_slope must be in (0, 1)")
    t = data["tuck"]
    if not 0 <= t["probability"] <= 1 or not set(t["targets"]) <= set(TUCK_TARGETS) or not t["targets"]:
        raise ValueError("bad tuck block")
    return data


def target_params(candidate: str | None = None, rnd: dict | None = None) -> fs.ShirtParams:
    """The target shirt's ShirtParams (default: garment_randomization.json target_size, youth XS)."""
    rnd = rnd or load_randomization()
    name = candidate or rnd["target_size"]["candidate"]
    return fs.size_candidates()[name].params


def _streams(seed: int) -> tuple[np.random.Generator, np.random.Generator, np.random.Generator]:
    ss = np.random.SeedSequence(seed, spawn_key=(GARMENT_STREAM_KEY,))
    return tuple(np.random.Generator(np.random.PCG64(c)) for c in ss.spawn(3))  # type: ignore[return-value]


def sample_proportions(rng: np.random.Generator, rnd: dict) -> dict[str, float]:
    f = rnd["proportions"]["factors"]
    return {k: float(rng.uniform(*f[k])) for k in PROPORTION_FIELDS}


def apply_proportions(p: fs.ShirtParams, factors: dict[str, float]) -> fs.ShirtParams:
    d = asdict(p)
    for k, v in factors.items():
        d[k] = d[k] * v
    q = fs.ShirtParams(**d)
    q.validate()
    return q


def sample_ridges(rng: np.random.Generator, mesh: GarmentMesh, rnd: dict) -> list[Ridge]:
    """Wrinkle ridges; centres uniform over the front panel's area. Draws a fixed number of values."""
    w = rnd["wrinkles"]
    count = int(rng.integers(w["count"][0], w["count"][1] + 1))
    tri = mesh.triangles[mesh.triangle_panel == FRONT]
    xy = mesh.rest[:, :2]
    a, b, c = xy[tri[:, 0]], xy[tri[:, 1]], xy[tri[:, 2]]
    area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    cdf = np.cumsum(area) / area.sum()
    out = []
    for i in range(MAX_RIDGES):
        k = int(min(np.searchsorted(cdf, rng.uniform(0.0, 1.0)), len(tri) - 1))
        r1, r2 = rng.uniform(0.0, 1.0), rng.uniform(0.0, 1.0)
        if r1 + r2 > 1:
            r1, r2 = 1 - r1, 1 - r2
        centre = a[k] + r1 * (b[k] - a[k]) + r2 * (c[k] - a[k])
        angle = float(rng.uniform(0.0, math.pi))
        width = float(rng.uniform(*w["width_m"]))
        length = float(rng.uniform(*w["length_m"]))
        amp = float(rng.uniform(*w["amplitude_m"]))
        amp = min(amp, w["max_slope"] * width / math.pi)
        if i < count:
            out.append(Ridge((float(centre[0]), float(centre[1])), angle, width, length, amp))
    return out


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _rot(v: np.ndarray, ang: float) -> np.ndarray:
    c, s = math.cos(ang), math.sin(ang)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def sample_tuck(rng: np.random.Generator, mesh: GarmentMesh, rnd: dict) -> Tuck | None:
    """At most one tucked sleeve or hem corner. Draws a fixed number of values."""
    t = rnd["tuck"]
    u_on = float(rng.uniform(0.0, 1.0))
    u_target = float(rng.uniform(0.0, 1.0))
    f = float(rng.uniform(*t["sleeve_fold_fraction"]))
    sj = math.radians(float(rng.uniform(*t["sleeve_jitter_deg"])))
    depth = float(rng.uniform(*t["corner_depth_m"]))
    cj = math.radians(float(rng.uniform(*t["corner_jitter_deg"])))
    if u_on >= t["probability"]:
        return None
    targets = list(t["targets"])
    target = targets[min(int(u_target * len(targets)), len(targets) - 1)]
    k = {name: mesh.rest[ids["front"], :2] for name, ids in mesh.keypoints.items() if ids["front"] is not None}
    side = target.split("_")[1]
    if target.startswith("sleeve"):
        p1 = k[f"shoulder_{side}"] + f * (k[f"sleeve_hem_top_{side}"] - k[f"shoulder_{side}"])
        p2 = k[f"armpit_{side}"] + f * (k[f"sleeve_hem_bottom_{side}"] - k[f"armpit_{side}"])
        mid = 0.5 * (p1 + p2)
        d = _rot(_unit(p2 - p1), sj)
        n = np.array([-d[1], d[0]])
        if (k[f"sleeve_tip_{side}"] - mid) @ n < 0:
            n = -n
        return Tuck(target, (float(mid[0]), float(mid[1])), (float(n[0]), float(n[1])), float(t["ramp_edges"]))
    corner = k[f"hem_{side}"]
    sx = -1.0 if side == "right" else 1.0  # inward along x from this corner
    inward = _unit(np.array([sx, 1.0]))
    point = corner + depth * inward
    n = _rot(-inward, cj)
    return Tuck(target, (float(point[0]), float(point[1])), (float(n[0]), float(n[1])), float(t["ramp_edges"]))


def sample_garment(
    seed: object,
    base: fs.ShirtParams | None = None,
    config: MeshConfig = MeshConfig(),
    perturbation: bool = True,
    rnd: dict | None = None,
) -> GarmentMesh:
    """One randomized shirt for a TRAINING-range seed (see the module docstring)."""
    s_int = training_seed(seed)
    rnd = rnd or load_randomization()
    base = base or target_params(rnd=rnd)
    sized, scale = fs.sample_size(base, training_rng(s_int))
    prop_rng, wr_rng, tuck_rng = _streams(s_int)
    factors = sample_proportions(prop_rng, rnd)
    params = apply_proportions(sized, factors)
    mesh = build_mesh(params, config)
    ridges = sample_ridges(wr_rng, mesh, rnd)
    tuck = sample_tuck(tuck_rng, mesh, rnd)
    if perturbation:
        mesh = replace(mesh, initial=perturb(mesh, ridges, tuck))
    else:
        ridges, tuck = [], None
    mesh.meta.update(
        {
            "seed": s_int,
            "size_scale": scale,
            "proportion_factors": factors,
            "params": params_dict(params),
            "wrinkles": [ridge_dict(r) for r in ridges],
            "tuck": tuck_dict(tuck),
            "perturbation": "geometric pre-deformation (training/garment/perturb.py)" if perturbation else "none",
            "randomization_file": "training/garment/garment_randomization.json",
            "generator": "training.garment.randomize.sample_garment",
        }
    )
    return mesh


def nominal_garment(scale: float = 1.0, base: fs.ShirtParams | None = None, config: MeshConfig = MeshConfig()) -> GarmentMesh:
    """The target shirt at a size scale, nominal proportions, flat (no RNG)."""
    base = base or target_params()
    mesh = build_mesh(base.scaled(scale), config)
    mesh.meta.update({"seed": None, "size_scale": scale, "proportion_factors": {k: 1.0 for k in PROPORTION_FIELDS},
                      "params": params_dict(mesh.params), "wrinkles": [], "tuck": None, "perturbation": "none",
                      "generator": "training.garment.randomize.nominal_garment"})
    return mesh


def main(argv: list[str] | None = None) -> int:
    """Write one garment's JSON and MJCF flexcomp snippet:

        python -m training.garment.randomize --seed 7 --out /tmp/shirt7
        python -m training.garment.randomize --nominal 1.0 --out /tmp/shirt-nominal
    """
    import argparse

    from training.garment import export

    ap = argparse.ArgumentParser(description="Sample a sewn T-shirt mesh (decision 027).")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--seed", type=int, help="training-range seed (reserved seeds are refused)")
    src.add_argument("--nominal", type=float, metavar="SCALE", help="the target shirt at this size scale, flat, no RNG")
    ap.add_argument("--flat", action="store_true", help="with --seed: no wrinkles or tuck")
    ap.add_argument("--out", type=Path, required=True, help="output directory (mesh.json, flex.xml)")
    args = ap.parse_args(argv)
    mesh = nominal_garment(args.nominal) if args.nominal is not None else sample_garment(args.seed, perturbation=not args.flat)
    args.out.mkdir(parents=True, exist_ok=True)
    export.write_json(mesh, args.out / "mesh.json")
    (args.out / "flex.xml").write_text(export.flex_mjcf(mesh))
    print(f"{mesh.n_vertices} vertices, {len(mesh.triangles)} triangles -> {args.out}/mesh.json, {args.out}/flex.xml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
