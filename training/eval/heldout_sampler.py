"""The evaluation runner's held-out start sampler (the first gate run adds it: Gate B parity, decision 040).

`training/task_package.py` leaves drawing a held-out start to "the evaluation runner's own sampler (not written
yet; the first gate or validation run adds it)". This is that sampler, kept narrow:

- **Evaluation only.** It takes a held-out set's NAME and a seed, and accepts the seed only if it is one of that
  set's frozen seeds in `experiments/heldout_seeds.json` (which also puts it in the reserved range). Anything else
  raises `HeldOutSeedError`: an unknown set, a training-range seed, a reserved-range seed outside the named set, a
  seed of another set, a float, a bool or a string.
- **Out of the training samplers' reach.** Nothing in `training/` outside `training/eval/` imports this module (a
  test checks it), and the training samplers (`training.seeds.training_seed` and everything built on it:
  `randomize.sample_garment`, `tier1.sample_tier1_start`, `scripted_fold.seeded_garment`, `episode_rng`) still
  refuse every reserved seed by range. This module adds no flag or bypass to them.
- **The same start the training construction gives.** A held-out seed gets exactly what
  `scripted_fold.seeded_garment(seed, mesh_config=...)` builds for a training seed (decision 027's garment with
  wrinkles and at most one tuck, decision 020's Tier-1 pose): the same random streams in the same order
  (`PCG64(seed)` for the size scale and the pose, as `training_rng` builds it; `randomize._streams(seed)` for the
  proportions, wrinkles and tuck) and the same garment code. `_garment_for_seed` is that construction without a
  guard; tests check that it equals `seeded_garment` exactly for training seeds, so the two cannot drift apart.

Usage:
    from training.eval.heldout_sampler import heldout_garment, heldout_seeds
    for s in heldout_seeds("gateB_parity"):
        mesh = heldout_garment("gateB_parity", s, mesh_config=...)

Never use this for training, tuning or debugging (RULES: never train or tune on held-out seeds); a gate's set is
read for the gate it is named for, once, on a frozen harness.
"""

from __future__ import annotations

import json
import numbers
from dataclasses import replace

import numpy as np

from training.garment import flat_shirt as fs
from training.garment import randomize as rz
from training.garment.mesh import GarmentMesh, MeshConfig, build_mesh, params_dict
from training.garment.perturb import perturb, ridge_dict, tuck_dict
from training.seeds import HELDOUT_PATH, seed_ranges


class HeldOutSeedError(ValueError):
    """Not a frozen seed of the named held-out set."""


def _heldout_file() -> dict:
    return json.loads(HELDOUT_PATH.read_text())


def heldout_seeds(set_name: str) -> list[int]:
    """The frozen seeds of a held-out set, in the file's order (each checked by `heldout_seed`)."""
    if not isinstance(set_name, str):
        raise HeldOutSeedError(f"set name must be a string, got {type(set_name).__name__} {set_name!r}")
    sets = _heldout_file()["sets"]
    if set_name not in sets:
        raise HeldOutSeedError(f"unknown held-out set {set_name!r} (sets: {sorted(sets)})")
    return [heldout_seed(set_name, s) for s in sets[set_name]["seeds"]]


def heldout_seed(set_name: str, seed: object) -> int:
    """`seed` as an int if it is one of the named set's frozen seeds; else HeldOutSeedError."""
    if not isinstance(set_name, str):
        raise HeldOutSeedError(f"set name must be a string, got {type(set_name).__name__} {set_name!r}")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, numbers.Integral):
        raise HeldOutSeedError(f"seed must be an integer, got {type(seed).__name__} {seed!r}")
    s = int(seed)
    data = _heldout_file()
    sets = data["sets"]
    if set_name not in sets:
        raise HeldOutSeedError(f"unknown held-out set {set_name!r} (sets: {sorted(sets)})")
    _, (rlo, rhi) = seed_ranges()
    if not rlo <= s < rhi:
        raise HeldOutSeedError(f"seed {s} is not in the reserved range [{rlo}, {rhi}): not a held-out seed")
    if s not in {int(v) for v in sets[set_name]["seeds"]}:
        raise HeldOutSeedError(f"seed {s} is not one of held-out set {set_name!r}'s frozen seeds")
    return s


def _garment_for_seed(s: int, mesh_config: MeshConfig | None = None) -> GarmentMesh:
    """scripted_fold.seeded_garment(s, mesh_config=mesh_config)'s construction (perturbation and tuck on), unguarded.

    Private: callers go through `heldout_garment`, which accepts only a named set's frozen seeds. The streams and
    their order are randomize.sample_garment's and tier1.sample_tier1_start's; the size draw is the first draw of
    PCG64(s) in both, so the garment and the pose agree on the size, as in the training path.
    """
    rnd = rz.load_randomization()
    base = rz.target_params(rnd=rnd)
    config = mesh_config if mesh_config else MeshConfig()
    # randomize.sample_garment
    sized, scale = fs.sample_size(base, np.random.Generator(np.random.PCG64(s)))
    prop_rng, wr_rng, tuck_rng = rz._streams(s)
    factors = rz.sample_proportions(prop_rng, rnd)
    params = rz.apply_proportions(sized, factors)
    mesh = build_mesh(params, config)
    ridges = rz.sample_ridges(wr_rng, mesh, rnd)
    tuck = rz.sample_tuck(tuck_rng, mesh, rnd)
    mesh = replace(mesh, initial=perturb(mesh, ridges, tuck))
    mesh.meta.update(
        {
            "seed": s,
            "size_scale": scale,
            "proportion_factors": factors,
            "params": params_dict(params),
            "wrinkles": [ridge_dict(r) for r in ridges],
            "tuck": tuck_dict(tuck),
            "perturbation": "geometric pre-deformation (training/garment/perturb.py)",
            "randomization_file": "training/garment/garment_randomization.json",
            "generator": "training.garment.randomize.sample_garment",
        }
    )
    # tier1.sample_tier1_start with scripted_fold.tier1_config() (decision 020's zone)
    from training.cloth import scripted_fold as sf

    cfg = sf.tier1_config()
    rng = np.random.Generator(np.random.PCG64(s))
    _, start_scale = fs.sample_size(base, rng)
    dx = float(rng.uniform(-cfg.pos_range, cfg.pos_range))
    dy = float(rng.uniform(-cfg.pos_range, cfg.pos_range))
    dyaw = float(rng.uniform(-cfg.yaw_range, cfg.yaw_range))
    x, y, yaw = cfg.nominal_x + dx, cfg.nominal_y + dy, cfg.nominal_yaw + dyaw
    # scripted_fold.seeded_garment
    placed = mesh.placed(x, y, yaw)
    placed.meta["tier1"] = {"x": x, "y": y, "yaw": yaw, "size_scale": start_scale,
                            "pos_range_m": sf.TIER1_POS_RANGE_M, "yaw_range_rad": sf.TIER1_YAW_RANGE_RAD}
    return placed


def heldout_garment(set_name: str, seed: object, mesh_config: MeshConfig | None = None) -> GarmentMesh:
    """The Tier-1 start (garment and pose) of a frozen held-out seed, as the training construction builds a start."""
    return _garment_for_seed(heldout_seed(set_name, seed), mesh_config)

