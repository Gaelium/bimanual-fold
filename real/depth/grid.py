"""The Phase D observation grid (spec 8; decision 034): a top-down grid aligned to the table, two channels.

Spec 8: "a top-down grid aligned to the table, <= 6 mm per cell, covering the placement zone, with two channels: cloth
mask and height above the table". The grid is built from a depth map, a cloth mask in the same (rectified left) image and
the camera's pose in the table frame, the same way in simulation and on the real rig.

Layout. Rows run from y_max (the collar side, the top of the camera image) down to y_min; columns from x_min to x_max, so
the grid reads like the top view and like the left image. Cell (r, c) covers x in [x_min + c s, x_min + (c + 1) s) and y
in (y_max - (r + 1) s, y_max - r s] for cell size s. Every array is sized by the grid (a constant of the spec), never by
the scene.

Channels.
- mask: 1 where at least `mask_threshold` of the image pixels that land in the cell are cloth, else 0. A pixel lands at
  its back-projected point when its depth is valid; a pixel without depth lands where its ray meets the plane at the
  frame's median cloth height (cloth pixels) or the table (other pixels).
- height (m above the table, clipped to [0, h_max_m]): on mask cells, the median height of the cell's cloth pixels with
  valid depth; mask cells with no such pixel take the mean of their known neighbours, grown `fill_passes` times, then the
  frame's median cloth height. Off the mask: 0 (`height_outside_mask="zero"`, the default: the table, the parked arms'
  bases and anything else that is not cloth read as the table) or the cell's mean measured height ("measured").
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage

from real.depth.geometry import CameraPose, TablePlane, backproject, ray_plane_z


@dataclass(frozen=True)
class GridSpec:
    cell_m: float = 0.005
    x_min: float = -0.42
    x_max: float = 0.42
    y_min: float = -0.34
    y_max: float = 0.34
    h_max_m: float = 0.15
    mask_threshold: float = 0.5
    height_outside_mask: str = "zero"  # "zero" | "measured"
    fill_passes: int = 12

    def __post_init__(self) -> None:
        if not 0 < self.cell_m <= 0.006:
            raise ValueError("spec 8: cells of at most 6 mm")
        if self.height_outside_mask not in ("zero", "measured"):
            raise ValueError("height_outside_mask is 'zero' or 'measured'")
        for lo, hi in ((self.x_min, self.x_max), (self.y_min, self.y_max)):
            n = (hi - lo) / self.cell_m
            if hi <= lo or abs(n - round(n)) > 1e-6:
                raise ValueError("the extent must be a whole number of cells")

    @property
    def shape(self) -> tuple[int, int]:
        return int(round((self.y_max - self.y_min) / self.cell_m)), int(round((self.x_max - self.x_min) / self.cell_m))

    def cell_index(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(row, col, inside) of table points."""
        ny, nx = self.shape
        c = np.floor((np.asarray(x) - self.x_min) / self.cell_m).astype(np.int64)
        r = np.floor((self.y_max - np.asarray(y)) / self.cell_m).astype(np.int64)
        inside = (c >= 0) & (c < nx) & (r >= 0) & (r < ny)
        return r, c, inside

    def centres(self) -> tuple[np.ndarray, np.ndarray]:
        """X, Y (ny, nx) of the cell centres."""
        ny, nx = self.shape
        x = self.x_min + (np.arange(nx) + 0.5) * self.cell_m
        y = self.y_max - (np.arange(ny) + 0.5) * self.cell_m
        return np.meshgrid(x, y)

    def corners(self, z: float) -> np.ndarray:
        return np.array([[x, y, z] for x in (self.x_min, self.x_max) for y in (self.y_min, self.y_max)])

    def to_dict(self) -> dict:
        return {**asdict(self), "shape": list(self.shape)}


DEFAULT_GRID = GridSpec()


@dataclass
class GridObservation:
    mask: np.ndarray  # (ny, nx) float32 in {0, 1}
    height: np.ndarray  # (ny, nx) float32, m, clipped to [0, h_max_m]
    height_unclipped: np.ndarray  # (ny, nx) float32, m (0 off the mask in "zero" mode)
    coverage: np.ndarray  # (ny, nx) float32: cloth share of the pixels landing in the cell
    n_valid: np.ndarray  # (ny, nx) int32: cloth pixels with valid depth in the cell
    filled: np.ndarray  # (ny, nx) bool: mask cells whose height was filled (no valid pixel)
    seen: np.ndarray  # (ny, nx) bool: at least one pixel landed in the cell
    cloth_height_median_m: float

    def channels(self) -> np.ndarray:
        """The policy input: (2, ny, nx) float32, [mask, height]."""
        return np.stack([self.mask, self.height]).astype(np.float32)


def _cell_medians(flat: np.ndarray, values: np.ndarray, ncell: int) -> tuple[np.ndarray, np.ndarray]:
    """Median of `values` per cell index `flat` (NaN where none) and the counts. Memory: O(len(values) + ncell)."""
    counts = np.bincount(flat, minlength=ncell).astype(np.int64)
    med = np.full(ncell, np.nan, np.float32)
    if values.size == 0:
        return med, counts
    order = np.lexsort((values, flat))
    v = values[order]
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    has = counts > 0
    lo = starts[has] + (counts[has] - 1) // 2
    hi = starts[has] + counts[has] // 2
    med[has] = 0.5 * (v[lo] + v[hi])
    return med, counts


def fill_holes(height: np.ndarray, need: np.ndarray, passes: int) -> tuple[np.ndarray, np.ndarray]:
    """Fill NaN cells of `height` where `need`: mean of known 8-neighbours, grown `passes` times. Returns (height, filled)."""
    h = height.copy()
    known = np.isfinite(h)
    filled = np.zeros_like(known)
    k = np.ones((3, 3), np.float32)
    for _ in range(int(passes)):
        todo = need & ~known
        if not todo.any():
            break
        s = ndimage.convolve(np.where(known, h, 0.0).astype(np.float32), k, mode="constant")
        n = ndimage.convolve(known.astype(np.float32), k, mode="constant")
        take = todo & (n > 0)
        if not take.any():
            break
        h[take] = s[take] / n[take]
        known |= take
        filled |= take
    return h, filled


def build_grid(z: np.ndarray, mask: np.ndarray, K: np.ndarray, pose: CameraPose, spec: GridSpec = DEFAULT_GRID,
               offset: tuple[int, int] = (0, 0), plane: TablePlane | None = None) -> GridObservation:
    """The observation grid from a depth map z (h, w; m along the optical axis, NaN where invalid) and a cloth mask
    (h, w bool) of a crop of the rectified left image whose top-left pixel is `offset` (module docstring).

    plane: heights relative to a fitted table plane instead of the table frame's z (a session calibration); None uses z."""
    z = np.asarray(z, np.float32)
    mask = np.asarray(mask, bool)
    if z.shape != mask.shape:
        raise ValueError("depth and mask must have the same shape")
    ny, nx = spec.shape
    ncell = ny * nx
    valid = np.isfinite(z) & (z > 0)
    P = backproject(np.where(valid, z, np.float32(1.0)), K, pose, offset)
    hgt = plane.height(P) if plane is not None else P[..., 2]
    cv = valid & mask
    cloth_med = float(np.median(hgt[cv])) if cv.any() else 0.0
    # Where a pixel lands: its point, or its ray at the plane of the frame's cloth height (cloth) or the table (other).
    if not valid.all():
        fallback = ray_plane_z(K, pose, z.shape, np.where(mask, np.float32(cloth_med), np.float32(0.0)), offset)
        P = np.where(valid[..., None], P, fallback)
    r, c, inside = spec.cell_index(P[..., 0], P[..., 1])
    flat_all = (r * nx + c)[inside]
    count_all = np.bincount(flat_all, minlength=ncell)
    count_mask = np.bincount((r * nx + c)[inside & mask], minlength=ncell)
    with np.errstate(divide="ignore", invalid="ignore"):
        coverage = np.where(count_all > 0, count_mask / np.maximum(count_all, 1), 0.0).astype(np.float32)
    gmask = (coverage >= spec.mask_threshold) & (count_all > 0)
    sel = inside & cv
    med, nvalid = _cell_medians((r * nx + c)[sel], hgt[sel].astype(np.float32), ncell)
    med = med.reshape(ny, nx)
    gmask2 = gmask.reshape(ny, nx)
    h = np.where(gmask2, med, np.nan).astype(np.float32)
    h, filled = fill_holes(h, gmask2, spec.fill_passes)
    rest = gmask2 & ~np.isfinite(h)
    h[rest] = np.float32(cloth_med)
    filled |= rest
    if spec.height_outside_mask == "measured":
        selv = inside & valid
        flat_v = (r * nx + c)[selv]
        s = np.bincount(flat_v, weights=hgt[selv].astype(np.float64), minlength=ncell)
        n = np.bincount(flat_v, minlength=ncell)
        mean = np.where(n > 0, s / np.maximum(n, 1), 0.0).reshape(ny, nx).astype(np.float32)
        h = np.where(gmask2, h, mean)
    else:
        h = np.where(gmask2, h, np.float32(0.0))
    h = h.astype(np.float32)
    return GridObservation(
        mask=gmask2.astype(np.float32),
        height=np.clip(h, 0.0, spec.h_max_m).astype(np.float32),
        height_unclipped=h,
        coverage=coverage.reshape(ny, nx),
        n_valid=nvalid.reshape(ny, nx).astype(np.int32),
        filled=filled & gmask2,
        seen=(count_all > 0).reshape(ny, nx),
        cloth_height_median_m=cloth_med,
    )


def image_roi(K: np.ndarray, pose: CameraPose, spec: GridSpec, size: tuple[int, int], h_lo: float, h_hi: float,
              margin_px: int) -> tuple[int, int, int, int]:
    """(u0, v0, u1, v1) half-open box of the left image that sees the grid's rectangle at heights h_lo..h_hi, grown by
    margin_px and clipped to the image (w, h)."""
    w, h = size
    pts = np.vstack([spec.corners(h_lo), spec.corners(h_hi)])
    u, v, _ = pose.project(pts, K)
    u0 = max(0, int(np.floor(u.min())) - margin_px)
    v0 = max(0, int(np.floor(v.min())) - margin_px)
    u1 = min(w, int(np.ceil(u.max())) + 1 + margin_px)
    v1 = min(h, int(np.ceil(v.max())) + 1 + margin_px)
    return u0, v0, u1, v1
