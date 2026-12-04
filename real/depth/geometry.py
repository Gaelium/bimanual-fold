"""Camera pose in the table frame, disparity to depth, back-projection to heights (spec 8, 9 E1; decision 034).

Frames. The table frame is placement.json's zone frame (models/rig): origin at the nominal shirt centre on the table top,
+x from the left arm's base toward the right arm's, +y toward the collar, z up; the table top is z = 0. A camera pose is
the pose of the RECTIFIED left camera: R (world_from_camera, OpenCV axes: x right, y down, z along the optical axis) and t,
its optical centre. In simulation the rendered left camera is already rectified. On the real rig, calibration (E3)
gives the raw left camera's pose; `CameraPose.rectified(R1)` turns it into the rectified one (x_rect = R1 x_raw).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
CAMERA_JSON = REPO_ROOT / "models" / "rig" / "camera.json"


@dataclass(frozen=True)
class CameraPose:
    R: np.ndarray  # (3, 3) world_from_camera, OpenCV axes
    t: np.ndarray  # (3,) optical centre in the table frame (m)

    def rectified(self, R1: np.ndarray) -> "CameraPose":
        """The rectified camera of a raw camera at this pose: same centre, R_world_rect = R_world_raw R1^T."""
        return CameraPose(np.asarray(self.R, float) @ np.asarray(R1, float).T, np.asarray(self.t, float))

    def project(self, pts: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pixel u, v (OpenCV: integer at pixel centres) and depth along the optical axis of world points (N, 3)."""
        pc = (np.asarray(pts, float) - self.t) @ np.asarray(self.R, float)
        z = pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            return K[0, 0] * pc[:, 0] / z + K[0, 2], K[1, 1] * pc[:, 1] / z + K[1, 2], z

    def to_dict(self) -> dict:
        return {"R_world_from_camera": np.asarray(self.R, float).round(9).tolist(), "t_m": np.asarray(self.t, float).round(9).tolist()}


def nominal_left_pose(camera_json: Path = CAMERA_JSON) -> CameraPose:
    """The rig's left optical centre and orientation (decision 008): the rectified left camera of the rendered pair."""
    cam = json.loads(Path(camera_json).read_text())["pose"]
    return CameraPose(np.array(cam["R_world_from_camera"], float), np.array(cam["left_optical_centre_m"], float))


def depth_from_disparity(disp: np.ndarray, fx: float, baseline_m: float) -> np.ndarray:
    """z = f B / d along the rectified optical axis; NaN where the disparity is not positive or NaN (float32)."""
    d = np.asarray(disp, dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.float32(fx * baseline_m) / d
    z[~(d > 0)] = np.nan
    return z


def pixel_rays(shape: tuple[int, int], K: np.ndarray, offset: tuple[int, int] = (0, 0)) -> tuple[np.ndarray, np.ndarray]:
    """Normalized image coordinates x_n = (u - cx) / fx, y_n = (v - cy) / fy of a (h, w) crop whose top-left pixel is
    `offset` = (u0, v0) in the full image (float32 arrays of the crop's shape)."""
    h, w = shape
    u0, v0 = offset
    xn = ((np.arange(w, dtype=np.float32) + np.float32(u0 - K[0, 2])) / np.float32(K[0, 0]))[None, :]
    yn = ((np.arange(h, dtype=np.float32) + np.float32(v0 - K[1, 2])) / np.float32(K[1, 1]))[:, None]
    return np.broadcast_to(xn, (h, w)), np.broadcast_to(yn, (h, w))


def backproject(z: np.ndarray, K: np.ndarray, pose: CameraPose, offset: tuple[int, int] = (0, 0)) -> np.ndarray:
    """World points (h, w, 3) float32 of a depth map (z along the optical axis; NaN stays NaN)."""
    xn, yn = pixel_rays(z.shape, K, offset)
    R = np.asarray(pose.R, np.float32)
    t = np.asarray(pose.t, np.float32)
    zc = np.asarray(z, np.float32)
    out = np.empty(z.shape + (3,), np.float32)
    for i in range(3):
        out[..., i] = (R[i, 0] * xn + R[i, 1] * yn + R[i, 2]) * zc + t[i]
    return out


def ray_plane_z(K: np.ndarray, pose: CameraPose, shape: tuple[int, int], height: np.ndarray | float,
                offset: tuple[int, int] = (0, 0)) -> np.ndarray:
    """World points (h, w, 3) where each pixel's ray meets the horizontal plane z = height (scalar or per pixel)."""
    xn, yn = pixel_rays(shape, K, offset)
    R = np.asarray(pose.R, np.float32)
    t = np.asarray(pose.t, np.float32)
    dirs = [R[i, 0] * xn + R[i, 1] * yn + R[i, 2] for i in range(3)]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (np.asarray(height, np.float32) - t[2]) / dirs[2]
    out = np.empty(tuple(shape) + (3,), np.float32)
    for i in range(3):
        out[..., i] = t[i] + s * dirs[i]
    return out


@dataclass(frozen=True)
class TablePlane:
    """n . X = d (unit normal, up), fitted to the empty-table points of one session; heights become n . X - d."""

    n: np.ndarray
    d: float

    def height(self, P: np.ndarray) -> np.ndarray:
        return P @ np.asarray(self.n, np.float32) - np.float32(self.d)


def fit_plane(P: np.ndarray) -> tuple[TablePlane, np.ndarray]:
    """Least-squares plane z = a x + b y + c through points (N, 3); returns it and the points' signed distances (m)."""
    P = np.asarray(P, np.float64)
    A = np.column_stack([P[:, 0], P[:, 1], np.ones(len(P))])
    coef, *_ = np.linalg.lstsq(A, P[:, 2], rcond=None)
    n = np.array([-coef[0], -coef[1], 1.0])
    s = np.linalg.norm(n)
    n /= s
    d = coef[2] / s
    return TablePlane(n, float(d)), P @ n - d
