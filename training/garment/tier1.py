"""Tier-1 start distribution (spec section 1) and the placement zone it sweeps.

Zone frame (decision 005): a table-plane frame whose origin is the NOMINAL
shirt-frame origin (the shirt's body centre), +y points away from the arms,
+x is to the right as seen from the arms, z is up from the table surface.
The placement study (spec 5.4) places this frame relative to the arm bases.

Tier-1 start: the shirt's frame sits at the nominal pose (default: yaw 0,
i.e. shirt +y along zone +y, so the collar points away from the arms),
displaced by dx, dy ~ U(-2 cm, +2 cm) each and rotated by dyaw ~ U(-7.5 deg,
+7.5 deg) about its own origin; its size is the target size scaled by
s ~ U(0.9, 1.1) (spec section 6). Draw order from the guarded training RNG is
fixed: s, dx, dy, dyaw (one rng.uniform call each).

The ranges are decision 020's (Connor, 2 Dec 2026), frozen for every Tier-1
use: placement, training randomization, held-out evaluation and the real
trials' start poses. They replace spec 1's +-8 cm and +-20 deg (decision 005,
section 5), which runs registered before decision 020 used; those runs
reproduce from their pinned commits.

Wrinkles and "at most one sleeve or corner tucked under" are cloth states for
the Phase B garment generator; they are not sampled here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull

from training.garment import flat_shirt as fs
from training.seeds import training_rng, training_seed

POS_RANGE_M = 0.02  # decision 020 (Connor, 2 Dec 2026): position +-2 cm (spec 1 said +-8 cm)
YAW_RANGE_RAD = math.radians(7.5)  # decision 020: yaw +-7.5 deg (spec 1 said +-20 deg)


@dataclass(frozen=True)
class Tier1Config:
    nominal_x: float = 0.0
    nominal_y: float = 0.0
    nominal_yaw: float = 0.0  # 0 = collar away from the arms; pi = collar toward them
    pos_range: float = POS_RANGE_M
    yaw_range: float = YAW_RANGE_RAD


@dataclass(frozen=True)
class Tier1Start:
    seed: int
    params: fs.ShirtParams
    size_scale: float
    x: float
    y: float
    yaw: float

    def to_zone(self, pts: np.ndarray) -> np.ndarray:
        """Shirt-frame points (N, 2) -> zone-frame points."""
        return shirt_to_zone(np.asarray(pts, dtype=float), self.x, self.y, self.yaw)

    def keypoints_zone(self) -> dict[str, np.ndarray]:
        return {k: self.to_zone(v)[0] for k, v in fs.keypoints(self.params).items()}

    def outline_zone(self) -> np.ndarray:
        return self.to_zone(fs.outline(self.params))


def shirt_to_zone(pts: np.ndarray, x: float, y: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    r = np.array([[c, -s], [s, c]])
    return np.atleast_2d(pts) @ r.T + np.array([x, y])


def sample_tier1_start(seed: object, base: fs.ShirtParams, config: Tier1Config = Tier1Config()) -> Tier1Start:
    """One Tier-1 start for a TRAINING-range seed (reserved seeds raise ReservedSeedError)."""
    s_int = training_seed(seed)
    rng = training_rng(s_int)
    params, scale = fs.sample_size(base, rng)
    dx = float(rng.uniform(-config.pos_range, config.pos_range))
    dy = float(rng.uniform(-config.pos_range, config.pos_range))
    dyaw = float(rng.uniform(-config.yaw_range, config.yaw_range))
    return Tier1Start(
        seed=s_int,
        params=params,
        size_scale=scale,
        x=config.nominal_x + dx,
        y=config.nominal_y + dy,
        yaw=config.nominal_yaw + dyaw,
    )


def extreme_poses(config: Tier1Config = Tier1Config(), yaw_steps: int = 41) -> list[tuple[float, float, float]]:
    """Corner positions x a fine yaw grid: the poses whose union bounds the Tier-1 sweep."""
    out = []
    for dx in (-config.pos_range, config.pos_range):
        for dy in (-config.pos_range, config.pos_range):
            for dyaw in np.linspace(-config.yaw_range, config.yaw_range, yaw_steps):
                out.append((config.nominal_x + dx, config.nominal_y + dy, config.nominal_yaw + float(dyaw)))
    return out


def tier1_zone(base: fs.ShirtParams, config: Tier1Config = Tier1Config(), yaw_steps: int = 41) -> dict[str, object]:
    """Region swept by the shirt over the Tier-1 distribution (largest size, s = 1.1).

    Returns the convex hull (zone frame, CCW) of every footprint vertex over
    the extreme poses, its axis-aligned bounds, and per fold keypoint the
    convex hull of its positions over the extreme poses and both size
    extremes (s = 0.9 and 1.1). Shirt-frame points scale about the origin, so
    a point's position is affine in s and the two extremes bound it.
    """
    lo, hi = fs.size_scale_range()
    poses = extreme_poses(config, yaw_steps)
    big = base.scaled(hi)
    foot = np.vstack([shirt_to_zone(fs.outline(big), *pose) for pose in poses])
    hull = foot[ConvexHull(foot).vertices]
    kp: dict[str, np.ndarray] = {}
    for name in fs.FOLD_KEYPOINTS:
        pts = np.vstack(
            [shirt_to_zone(fs.keypoints(base.scaled(s))[name], *pose) for s in (lo, hi) for pose in poses]
        )
        kp[name] = pts[ConvexHull(pts).vertices]
    return {
        "footprint_hull": hull,
        "bounds": (float(foot[:, 0].min()), float(foot[:, 0].max()), float(foot[:, 1].min()), float(foot[:, 1].max())),
        "keypoint_hulls": kp,
    }
