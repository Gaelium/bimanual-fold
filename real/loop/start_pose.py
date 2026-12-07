"""The trial runner's start (spec 9 E4: "draw a start pose from the Tier-1 distribution and overlay its outline on the
live camera image"; decision 046).

`draw_start(seed)` is the Tier-1 start of a training-range seed (training.garment.tier1.sample_tier1_start with the
cloth scenes' Tier-1 config and the target shirt, decision 020's ranges: +-2 cm, +-7.5 deg, size x U(0.9, 1.1)); the
seed guard refuses reserved seeds. The outline (training.garment.flat_shirt's footprint, zone frame, z = 0 on the
table top) is projected into the rectified left image with the camera service's own K_rect and pose (its `info`
reply: no simulator state) and drawn on the image the service returned.

In this design-phase gate the image is a replayed render, so the shirt is already where the seed's simulated episode
put it: the outline is drawn on it as the operator would see it, and how much of the outline the rendered cloth fills
(`outline_iou`) is logged as a check of the projection, not as a placement. The real trials' R1/R2 seed sets are not
drawn here (spec 9 E4: they are drawn when the trials start).
"""

from __future__ import annotations

import cv2
import numpy as np

from training.garment import randomize as rz
from training.garment import tier1

OUTLINE_RGB = (255, 0, 255)


def draw_start(seed: int) -> tier1.Tier1Start:
    from training.cloth import scripted_fold as sf

    return tier1.sample_tier1_start(int(seed), rz.target_params(), sf.tier1_config())


def start_record(start: tier1.Tier1Start) -> dict:
    return {"seed": start.seed, "x_m": round(start.x, 6), "y_m": round(start.y, 6), "yaw_rad": round(start.yaw, 6),
            "size_scale": round(start.size_scale, 6), "pos_range_m": tier1.POS_RANGE_M,
            "yaw_range_rad": round(tier1.YAW_RANGE_RAD, 6)}


def project_table_points(pts_xy: np.ndarray, K: np.ndarray, pose: dict) -> np.ndarray:
    """(N, 2) table-frame points (z = 0) -> (N, 2) pixels of the camera (K, pose as the service's info gives them)."""
    R = np.asarray(pose["R_world_from_camera"], float)
    t = np.asarray(pose["t_m"], float)
    P = np.column_stack([np.asarray(pts_xy, float), np.zeros(len(pts_xy))])
    pc = (P - t) @ R
    K = np.asarray(K, float)
    u = K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2]
    v = K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]
    return np.column_stack([u, v])


def draw_outline(image: np.ndarray, poly_px: np.ndarray, rgb=OUTLINE_RGB, thickness: int = 4) -> np.ndarray:
    out = np.ascontiguousarray(image.copy())
    pts = np.round(poly_px).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(out, [pts], True, tuple(int(c) for c in rgb), thickness, cv2.LINE_AA)
    return out


def outline_iou(poly_px: np.ndarray, mask: np.ndarray) -> float:
    """Intersection over union of the filled outline and a cloth mask of the same image."""
    fill = np.zeros(mask.shape[:2], np.uint8)
    cv2.fillPoly(fill, [np.round(poly_px).astype(np.int32).reshape(-1, 1, 2)], 1)
    a, b = fill.astype(bool), np.asarray(mask).astype(bool)
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0
