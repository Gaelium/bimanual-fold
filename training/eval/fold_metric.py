"""Sim success metric for the Tier-1 fold (spec 1), computed from cloth vertices.

Spec 1, "Sim success": "the folded footprint matches the target rectangle
with IoU >= 0.70 in the shirt's starting frame, covers <= 40% of the flat
footprint, no vertex hangs off the table, and the policy finishes within 12
steps."

Definitions used here (decision 028). The parameters live here, in the
constants below and the `MetricParams` defaults; the Phase A task package
(`models/task/tier1_fold.json`, decision 021) publishes them generated from
this module, with the table bounds of the rig's work surface, and
tests/test_task_package.py checks that the two agree:
- **Footprint:** the union of the cloth's triangles projected onto the table
  plane, rasterized on a square grid of `cell` metres (default 1 mm). A cell
  belongs to the footprint when cv2.fillPoly covers its centre.
- **Starting frame:** the shirt frame of the episode's Tier-1 start, i.e. the
  placement (x, y, yaw) the garment was put down with. World points map into
  it by the inverse of that placement.
- **Target rectangle:** decision 005's [-W/4, W/4] x [0, L/2] of the
  episode's own shirt parameters (`flat_shirt.target_rect`).
- **Flat footprint:** the footprint of the garment's flat rest shape (both
  panels laid flat), rasterized the same way.
- **Off the table:** a vertex whose (x, y) lies outside the table top's
  rectangle (`table_bounds`, world frame), or whose height is more than
  `below_table_tol` below the table top.
- **Steps:** the number of pick-and-place steps the policy (or script) used.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from training.garment import flat_shirt as fs

# spec 1
IOU_MIN = 0.70
AREA_RATIO_MAX = 0.40
MAX_STEPS = 12


@dataclass(frozen=True)
class MetricParams:
    iou_min: float = IOU_MIN
    area_ratio_max: float = AREA_RATIO_MAX
    max_steps: int = MAX_STEPS
    cell: float = 0.001  # raster cell, metres (agent's choice, decision 028)
    below_table_tol: float = 0.01  # a vertex more than 1 cm below the table top has fallen off it

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Pose2D:
    x: float
    y: float
    yaw: float

    def world_to_frame(self, pts: np.ndarray) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        d = np.atleast_2d(pts)[:, :2] - np.array([self.x, self.y])
        return np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]])


def raster(points_xy: np.ndarray, triangles: np.ndarray, origin: tuple[float, float], shape: tuple[int, int],
           cell: float) -> np.ndarray:
    """Boolean mask (rows = y, cols = x) of the union of the triangles, cell centres inside."""
    mask = np.zeros(shape, dtype=np.uint8)
    shift = 8
    scale = float(1 << shift)
    # pixel (i, j) centre is at origin + (j + 0.5, i + 0.5) * cell; fillPoly fills pixel centres inside
    px = (np.asarray(points_xy)[:, 0] - origin[0]) / cell - 0.5
    py = (np.asarray(points_xy)[:, 1] - origin[1]) / cell - 0.5
    # Far-off vertices (an exploded cloth) are clamped so the shifted int32 coordinates cannot overflow;
    # fillConvexPoly clips to the mask, and such a state fails the on-table check anyway.
    lim = float(1 << 22)
    px, py = np.clip(px, -lim, lim), np.clip(py, -lim, lim)
    pts = np.round(np.column_stack([px, py]) * scale).astype(np.int64)
    tris = pts[np.asarray(triangles)].astype(np.int32)
    # one call per triangle: fillPoly with several contours uses the even-odd rule, so overlapping layers would cancel
    for t in tris:
        cv2.fillConvexPoly(mask, t, 1, lineType=cv2.LINE_8, shift=shift)
    return mask.astype(bool)


def rect_mask(rect: fs.Rect, origin: tuple[float, float], shape: tuple[int, int], cell: float) -> np.ndarray:
    xs = origin[0] + (np.arange(shape[1]) + 0.5) * cell
    ys = origin[1] + (np.arange(shape[0]) + 0.5) * cell
    return ((ys[:, None] >= rect.ymin) & (ys[:, None] <= rect.ymax)) & ((xs[None, :] >= rect.xmin) & (xs[None, :] <= rect.xmax))


MAX_RASTER_CELLS = 64_000_000  # 64 MB per uint8 mask; a grid this large means the inputs are wrong


def _grid_for(*point_sets: np.ndarray, cell: float, pad: float = 0.01) -> tuple[tuple[float, float], tuple[int, int]]:
    allp = np.vstack([np.atleast_2d(p)[:, :2] for p in point_sets])
    lo = allp.min(axis=0) - pad
    hi = allp.max(axis=0) + pad
    lo = np.floor(lo / cell) * cell
    n = np.ceil((hi - lo) / cell).astype(int)
    if int(n[0]) * int(n[1]) > MAX_RASTER_CELLS:
        raise ValueError(f"raster grid {int(n[1])} x {int(n[0])} cells exceeds {MAX_RASTER_CELLS}; check the inputs")
    return (float(lo[0]), float(lo[1])), (int(n[1]), int(n[0]))


def _table_in_frame(start: Pose2D, table_bounds: tuple[float, float, float, float]) -> np.ndarray:
    """The table top's four corners in the shirt's starting frame."""
    xmin, xmax, ymin, ymax = table_bounds
    return start.world_to_frame(np.array([[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]], dtype=float))


def evaluate(
    positions: np.ndarray,
    triangles: np.ndarray,
    rest_positions_shirt: np.ndarray,
    shirt: fs.ShirtParams,
    start: Pose2D,
    table_bounds: tuple[float, float, float, float],
    steps: int,
    table_top_z: float = 0.0,
    params: MetricParams = MetricParams(),
) -> dict:
    """The spec 1 success test for one final cloth state.

    positions: (N, 3) world vertex positions at the end; triangles: (F, 3);
    rest_positions_shirt: (N, 3) the flat rest shape in the shirt frame;
    table_bounds: (xmin, xmax, ymin, ymax) of the table top in the world frame.
    """
    pos = np.asarray(positions, dtype=float)
    if not np.isfinite(pos).all():
        return {"success": False, "iou_ok": False, "area_ok": False, "on_table_ok": False, "steps_ok": bool(steps <= params.max_steps),
                "iou": 0.0, "footprint_area_m2": float("nan"), "flat_footprint_area_m2": float("nan"), "area_ratio": float("nan"),
                "target_area_m2": fs.target_rect(shirt).area, "vertices_off_table": int(len(pos)), "steps": int(steps), "finite": False}
    local = start.world_to_frame(pos)
    rect = fs.target_rect(shirt)
    rest_xy = np.asarray(rest_positions_shirt, dtype=float)[:, :2]
    # The grid covers the table, the flat footprint and the target, never the folded cloth's own bounding box:
    # an exploded cloth would otherwise size the raster (2 Dec 2026: tens of GB per sweep worker). Cloth off
    # the table is clipped from the footprint, and such a state fails on_table_ok. The lattice is anchored at
    # multiples of the cell, so any state on the table scores exactly as with the old, tighter grid.
    origin, shape = _grid_for(_table_in_frame(start, table_bounds), rest_xy, rect.polygon(), cell=params.cell)
    fold = raster(local, triangles, origin, shape, params.cell)
    flat = raster(rest_xy, triangles, origin, shape, params.cell)
    target = rect_mask(rect, origin, shape, params.cell)
    inter = int(np.logical_and(fold, target).sum())
    union = int(np.logical_or(fold, target).sum())
    cell_a = params.cell**2
    iou = inter / union if union else 0.0
    area = float(fold.sum()) * cell_a
    flat_area = float(flat.sum()) * cell_a
    ratio = area / flat_area if flat_area > 0 else math.inf
    xmin, xmax, ymin, ymax = table_bounds
    off_xy = (pos[:, 0] < xmin) | (pos[:, 0] > xmax) | (pos[:, 1] < ymin) | (pos[:, 1] > ymax)
    off_z = pos[:, 2] < table_top_z - params.below_table_tol
    off = int(np.count_nonzero(off_xy | off_z))
    finite = bool(np.isfinite(pos).all())
    checks = {
        "iou_ok": bool(finite and iou >= params.iou_min),
        "area_ok": bool(finite and ratio <= params.area_ratio_max),
        "on_table_ok": bool(finite and off == 0),
        "steps_ok": bool(steps <= params.max_steps),
    }
    return {
        "success": all(checks.values()),
        **checks,
        "iou": float(iou),
        "footprint_area_m2": area,
        "flat_footprint_area_m2": flat_area,
        "area_ratio": float(ratio),
        "target_area_m2": rect.area,
        "vertices_off_table": off,
        "steps": int(steps),
        "finite": finite,
    }
