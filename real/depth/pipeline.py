"""The depth pipeline shared by simulation and the real ZED Mini (spec 8 and 9 E1; decision 034).

    raw left/right -> rectify (factory .conf; identity for the rendered pair) -> crop to the grid's image box
    -> SGBM (+ refinement) -> depth -> heights in the table frame -> observation grid (mask, height)

Sim and real share everything from the images on (spec 9 E1). The simulator renders an ideal, already rectified pair, so
its calibration is `calibration.ideal_calibration` and the rectification maps are the identity (checked by a test).

Fixed settings (decision 034): the disparity search covers heights H_LO_M..H_HI_M above the table over the grid's
rectangle, plus DISPARITY_MARGIN_PX either side; the crop is the left image's box of that rectangle at those heights plus
CROP_MARGIN_PX, extended left by the disparity search so every cropped pixel can be matched.

Memory bound: the disparity search's width comes from the pose, and the matcher's buffers grow with it. A pose that asks
for more than sgbm.MAX_NUM_DISPARITIES (128; the rig at 0.94 m needs 32) is refused when the pipeline is built, with a
ValueError, before any buffer is allocated. It is never clipped, which would change the frozen pipeline's output.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from real.depth.calibration import Rectifier
from real.depth.geometry import CameraPose, TablePlane, depth_from_disparity
from real.depth.grid import DEFAULT_GRID, GridObservation, GridSpec, build_grid, image_roi
from real.depth.sgbm import FROZEN, MAX_NUM_DISPARITIES, SGBMParams, compute_disparity, disparity_range

H_LO_M = -0.02  # below the table: pose error and a sagging surface
H_HI_M = 0.15  # the grid's height clip; folded stacks measured up to ~0.065 m in Gate B's fold run
DISPARITY_MARGIN_PX = 2.0
CROP_MARGIN_PX = 16


@dataclass
class DepthResult:
    grid: GridObservation
    disparity: np.ndarray  # (h, w) float32 of the crop, NaN invalid
    depth: np.ndarray  # (h, w) float32 of the crop, m along the optical axis, NaN invalid
    roi: tuple[int, int, int, int]  # (u0, v0, u1, v1) of the crop in the rectified left image
    timings_s: dict = field(default_factory=dict)


@dataclass
class DepthPipeline:
    rectifier: Rectifier
    pose: CameraPose  # of the RECTIFIED left camera, table frame
    params: SGBMParams = FROZEN
    grid: GridSpec = DEFAULT_GRID
    plane: TablePlane | None = None

    def __post_init__(self) -> None:
        K = self.rectifier.K
        B = self.rectifier.baseline_m
        size = self.rectifier.size
        pts = np.vstack([self.grid.corners(H_LO_M), self.grid.corners(H_HI_M)])
        _, _, z = self.pose.project(pts, K)
        if not (z > 0).all():
            raise ValueError("the grid is behind the camera")
        self.min_disparity, self.num_disparities = disparity_range(K[0, 0], B, float(z.min()), float(z.max()), DISPARITY_MARGIN_PX)
        if self.num_disparities > MAX_NUM_DISPARITIES:
            w, h = size
            raise ValueError(
                f"the pose asks for {self.num_disparities} disparities (camera {float(np.asarray(self.pose.t)[2]):.3f} m "
                f"above the table top; up to {4 * w * h * self.num_disparities / 1e9:.1f} GB of matcher "
                f"buffers); the bound is {MAX_NUM_DISPARITIES}: check the pose's units and the calibration")
        u0, v0, u1, v1 = image_roi(K, self.pose, self.grid, size, H_LO_M, H_HI_M, CROP_MARGIN_PX)
        self.grid_roi = (u0, v0, u1, v1)
        self.match_u0 = max(0, u0 - (self.min_disparity + self.num_disparities) - self.params.block_size)

    def describe(self) -> dict:
        return {"min_disparity": self.min_disparity, "num_disparities": self.num_disparities, "grid_roi": list(self.grid_roi),
                "match_u0": self.match_u0, "K_rect": self.rectifier.K.round(6).tolist(), "baseline_m": self.rectifier.baseline_m,
                "h_lo_m": H_LO_M, "h_hi_m": H_HI_M, "disparity_margin_px": DISPARITY_MARGIN_PX, "crop_margin_px": CROP_MARGIN_PX,
                "params": self.params.to_dict(), "grid": self.grid.to_dict()}

    def disparity(self, left_rect: np.ndarray, right_rect: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        """SGBM over the match crop; returns the disparity of the grid crop and that crop's box."""
        u0, v0, u1, v1 = self.grid_roi
        a = np.ascontiguousarray(left_rect[v0:v1, self.match_u0:u1])
        b = np.ascontiguousarray(right_rect[v0:v1, self.match_u0:u1])
        disp = compute_disparity(a, b, self.params, self.min_disparity, self.num_disparities)
        return disp[:, u0 - self.match_u0:], self.grid_roi

    def process(self, left_raw: np.ndarray, right_raw: np.ndarray, mask_rect: np.ndarray) -> DepthResult:
        """One capture: raw pair and the cloth mask in the RECTIFIED left image (full size) -> grid."""
        t = {}
        t0 = time.perf_counter()
        lr, rr = self.rectifier.rectify(left_raw, right_raw)
        t["rectify"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        disp, roi = self.disparity(lr, rr)
        t["match"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        u0, v0, u1, v1 = roi
        K = self.rectifier.K
        z = depth_from_disparity(disp, K[0, 0], self.rectifier.baseline_m)
        g = build_grid(z, mask_rect[v0:v1, u0:u1], K, self.pose, self.grid, (u0, v0), self.plane)
        t["grid"] = time.perf_counter() - t0
        t["total"] = t["rectify"] + t["match"] + t["grid"]
        return DepthResult(g, disp, z, roi, t)
