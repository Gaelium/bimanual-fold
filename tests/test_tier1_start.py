"""Seed guard and the Tier-1 start distribution (decisions 001 and 005)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from training.garment import flat_shirt as fs
from training.garment import tier1
from training.seeds import HELDOUT_PATH, ReservedSeedError, seed_ranges, training_rng, training_seed

BASE = fs.size_candidates()["gildan_5000B_youth_S"].params


def _all_heldout_seeds() -> list[int]:
    data = json.loads(HELDOUT_PATH.read_text())
    return sorted({s for v in data["sets"].values() for s in v["seeds"]})


def test_ranges_match_frozen_file() -> None:
    (lo, hi), (rlo, rhi) = seed_ranges()
    assert (lo, hi, rlo, rhi) == (0, 2_000_000_000, 2_000_000_000, 2_147_483_647)


def test_guard_rejects_every_heldout_seed() -> None:
    seeds = _all_heldout_seeds()
    assert len(seeds) > 3000
    for s in seeds:
        with pytest.raises(ReservedSeedError):
            training_seed(s)
        with pytest.raises(ReservedSeedError):
            tier1.sample_tier1_start(s, BASE)


@pytest.mark.parametrize(
    "seed", [2_000_000_000, 2_000_000_001, 2_147_483_646, 2_147_483_647, 2**31, 2**40, -1, -2_000_000_000]
)
def test_guard_rejects_by_range(seed: int) -> None:
    with pytest.raises(ReservedSeedError):
        training_seed(seed)
    with pytest.raises(ReservedSeedError):
        training_rng(seed)


def test_guard_rejects_derived_seeds_crossing_into_reserved_range() -> None:
    base = 1_999_999_998
    ok = [training_seed(base + i) for i in range(2)]
    assert ok == [1_999_999_998, 1_999_999_999]
    for i in range(2, 6):
        with pytest.raises(ReservedSeedError):
            training_seed(base + i)


@pytest.mark.parametrize("seed", [1.0, 5.0, float(2_000_000_000), True, False, "7", None, np.float64(3.0)])
def test_guard_rejects_non_integers(seed: object) -> None:
    with pytest.raises(ReservedSeedError):
        training_seed(seed)


def test_guard_accepts_python_and_numpy_ints_and_returns_int() -> None:
    for s in (0, 1, 1_999_999_999, np.int64(42), np.int32(7), np.uint32(9)):
        out = training_seed(s)
        assert type(out) is int and out == int(s)


def test_tier1_samples_inside_spec_ranges_and_deterministic() -> None:
    # Decision 020 (Connor, 2 Dec 2026): +-2 cm and +-7.5 deg replace spec 1's +-8 cm and +-20 deg.
    cfg = tier1.Tier1Config()
    assert cfg.pos_range == 0.02 and cfg.yaw_range == math.radians(7.5)
    assert tier1.POS_RANGE_M == 0.02 and tier1.YAW_RANGE_RAD == math.radians(7.5)
    starts = [tier1.sample_tier1_start(s, BASE) for s in range(2000)]
    xs = np.array([t.x for t in starts])
    ys = np.array([t.y for t in starts])
    yaws = np.array([t.yaw for t in starts])
    scales = np.array([t.size_scale for t in starts])
    assert np.all(np.abs(xs) <= 0.02) and np.all(np.abs(ys) <= 0.02)
    assert np.all(np.abs(yaws) <= math.radians(7.5))
    assert np.all((scales >= 0.9) & (scales <= 1.1))
    # The draws actually cover the ranges (2000 uniform draws).
    for v, r in ((xs, 0.02), (ys, 0.02), (yaws, math.radians(7.5)), (scales - 1.0, 0.1)):
        assert v.min() < -0.97 * r and v.max() > 0.97 * r
    a, b = tier1.sample_tier1_start(123, BASE), tier1.sample_tier1_start(123, BASE)
    assert (a.x, a.y, a.yaw, a.size_scale) == (b.x, b.y, b.yaw, b.size_scale)
    c = tier1.sample_tier1_start(124, BASE)
    assert (a.x, a.y, a.yaw) != (c.x, c.y, c.yaw)
    for t in starts[:20]:
        assert math.isclose(t.params.body_width, t.size_scale * BASE.body_width, rel_tol=1e-12)


def test_tier1_nominal_pose_collar_away_from_arms() -> None:
    """Zone +y points away from the arms; at the nominal pose the collar is at +y."""
    t = tier1.Tier1Start(0, BASE, 1.0, 0.0, 0.0, 0.0)
    k = t.keypoints_zone()
    assert k["collar_front"][1] > 0 > k["hem_centre"][1]
    flipped = tier1.sample_tier1_start(0, BASE, tier1.Tier1Config(nominal_yaw=math.pi))
    assert flipped.keypoints_zone()["collar_front"][1] < 0


def test_tier1_zone_contains_sampled_starts() -> None:
    zone = tier1.tier1_zone(BASE)
    hull = zone["footprint_hull"]
    edges = np.roll(hull, -1, axis=0) - hull
    for s in range(300):
        pts = tier1.sample_tier1_start(s, BASE).outline_zone()
        rel = pts[:, None, :] - hull[None, :, :]
        cross = edges[None, :, 0] * rel[:, :, 1] - edges[None, :, 1] * rel[:, :, 0]
        assert np.all(cross >= -1e-4 * np.linalg.norm(edges, axis=1)[None, :])
    xmin, xmax, ymin, ymax = zone["bounds"]
    assert xmin < -BASE.body_width / 2 and xmax > BASE.body_width / 2
    assert set(zone["keypoint_hulls"]) == set(fs.FOLD_KEYPOINTS)
