"""Training-seed guard (decision 001).

Seeds are non-negative int32 values. `experiments/heldout_seeds.json` splits
them into a training range [0, 2e9) and a reserved range [2e9, 2^31 - 1) that
holds every held-out evaluation set. Training, expert tuning, DAgger and any
study that samples starts must draw seeds only from the training range, so
every sampler in `training/` passes its seed through `training_seed()` first.

The guard rejects by RANGE, not by membership in a named set, so derived
seeds such as `base + i` are covered too, and it keeps seeds as Python ints
(never floats, never bools): float32 would make nearby reserved seeds collide.
"""

from __future__ import annotations

import json
import numbers
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
HELDOUT_PATH = REPO_ROOT / "experiments" / "heldout_seeds.json"


class ReservedSeedError(ValueError):
    """A seed outside the training range (reserved for evaluation, or not a valid seed)."""


@lru_cache(maxsize=1)
def seed_ranges() -> tuple[tuple[int, int], tuple[int, int]]:
    """(training_range, reserved_range) as half-open [lo, hi) integer pairs."""
    data = json.loads(HELDOUT_PATH.read_text())
    tr = tuple(int(x) for x in data["training_range"])
    rs = tuple(int(x) for x in data["reserved_range"])
    if not (tr[0] == 0 and tr[1] == rs[0] and rs[0] < rs[1]):
        raise RuntimeError(f"unexpected seed ranges in {HELDOUT_PATH.name}: {tr}, {rs}")
    return tr, rs  # type: ignore[return-value]


def training_seed(seed: object) -> int:
    """Return `seed` as an int if it is a training-range seed, else raise ReservedSeedError.

    Accepts Python and NumPy integers. Rejects bools, floats (even integral
    ones), strings, negative seeds, and every seed at or above the training
    range's upper bound (the reserved range and beyond).
    """
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, numbers.Integral):
        raise ReservedSeedError(f"seed must be an integer, got {type(seed).__name__} {seed!r}")
    s = int(seed)
    (lo, hi), (rlo, rhi) = seed_ranges()
    if rlo <= s < rhi:
        raise ReservedSeedError(f"seed {s} is in the reserved range [{rlo}, {rhi}): held-out evaluation only")
    if not lo <= s < hi:
        raise ReservedSeedError(f"seed {s} is outside the training range [{lo}, {hi})")
    return s


def training_rng(seed: object) -> np.random.Generator:
    """A NumPy PCG64 generator for a guarded training seed."""
    return np.random.Generator(np.random.PCG64(training_seed(seed)))
