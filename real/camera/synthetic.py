"""Synthetic stereo scenes for tests: a textured table and an optional textured box, ray-cast analytically.

Not a renderer of the rig (decision 034's MuJoCo renders are): a cheap, exactly known scene at any ZED Mini mode, so the
service, the recorder and the replay can be tested without the raw run folder or a GPU. The camera is the rig's nominal
left camera (models/rig/camera.json: straight down, 0.94 m) with the mode's prior focal length and the principal point at
the image centre, and an ideal rectified pair (the right camera one baseline along the left camera's x). The box's
vertical walls are not drawn (a ray that would hit a wall sees the table or the top), which only matters at its edges.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from real.camera.frames import StereoFrame, side_by_side
from real.camera.recording import RecordingWriter
from real.depth.calibration import RESOLUTIONS, StereoCalibration, ideal_calibration, to_conf_text
from real.depth.geometry import CAMERA_JSON, CameraPose, nominal_left_pose


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    half_x: float
    half_y: float
    height: float


def mode_calibration(mode: str) -> StereoCalibration:
    cam = json.loads(Path(CAMERA_JSON).read_text())
    _, w, h = RESOLUTIONS[mode]
    f = float(cam["intrinsics_prior"]["per_mode"][mode]["focal_px"])
    return ideal_calibration(mode, f, f, (w - 1) / 2.0, (h - 1) / 2.0, float(cam["pose"]["baseline_m"]))


def _texture(rng: np.random.Generator, shape: tuple[int, int], base: tuple[float, float, float], contrast: float) -> np.ndarray:
    n = rng.standard_normal(shape).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), 1.2)
    n /= max(float(n.std()), 1e-6)
    img = np.clip(np.asarray(base, np.float32)[None, None, :] * (1.0 + contrast * n[..., None]), 0.0, 1.0)
    return (img * 255.0).astype(np.uint8)


class Scene:
    """Textures over the table (x -0.7..0.7, y -0.5..0.5 m) and one box texture, at `texel_m` per texel."""

    X0, X1, Y0, Y1 = -0.7, 0.7, -0.5, 0.5

    def __init__(self, seed: int = 0, texel_m: float = 0.001):
        rng = np.random.default_rng(seed)
        self.texel = float(texel_m)
        ny = int(round((self.Y1 - self.Y0) / self.texel))
        nx = int(round((self.X1 - self.X0) / self.texel))
        self.table = _texture(rng, (ny, nx), (0.55, 0.5, 0.45), 0.35)
        self.cloth = _texture(rng, (ny, nx), (0.15, 0.25, 0.75), 0.25)

    def _sample(self, tex: np.ndarray, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        mx = ((X - self.X0) / self.texel - 0.5).astype(np.float32)
        my = ((self.Y1 - Y) / self.texel - 0.5).astype(np.float32)
        return cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    def view(self, K: np.ndarray, pose: CameraPose, size: tuple[int, int], box: Box | None) -> tuple[np.ndarray, np.ndarray]:
        """RGB image and box mask of a pinhole camera at `pose` (OpenCV axes, table frame)."""
        w, h = size
        u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        d_cam = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], axis=-1)
        d = d_cam @ np.asarray(pose.R, float).T
        c = np.asarray(pose.t, float)
        s0 = (0.0 - c[2]) / d[..., 2]
        X, Y = c[0] + s0 * d[..., 0], c[1] + s0 * d[..., 1]
        img = self._sample(self.table, X, Y)
        mask = np.zeros((h, w), bool)
        if box is not None:
            s1 = (box.height - c[2]) / d[..., 2]
            Xb, Yb = c[0] + s1 * d[..., 0], c[1] + s1 * d[..., 1]
            mask = (np.abs(Xb - box.x) <= box.half_x) & (np.abs(Yb - box.y) <= box.half_y)
            top = self._sample(self.cloth, Xb, Yb)
            img = np.where(mask[..., None], top, img)
        return img, mask


def stereo_frame(scene: Scene, mode: str, box: Box | None, index: int = 0, t: float = 0.0,
                 pose: CameraPose | None = None) -> tuple[StereoFrame, StereoCalibration, CameraPose]:
    calib = mode_calibration(mode)
    pose = pose or nominal_left_pose()
    K = calib.left.K()
    right = CameraPose(np.asarray(pose.R), np.asarray(pose.t) + calib.baseline_m * np.asarray(pose.R)[:, 0])
    li, lm = scene.view(K, pose, calib.size, box)
    ri, _ = scene.view(K, right, calib.size, box)
    return StereoFrame(index, t, 0.0, side_by_side(li, ri), lm), calib, pose


def write_recording(out: str | Path, mode: str, boxes: list[Box | None], seed: int = 0, texel_m: float = 0.001,
                    interval_s: float = 0.2, with_masks: bool = True) -> Path:
    """A recording of one synthetic frame per entry of `boxes` (None: the empty table)."""
    scene = Scene(seed, texel_m)
    calib = mode_calibration(mode)
    pose = nominal_left_pose()
    w = RecordingWriter(out, mode=mode, calibration_text=to_conf_text([calib], synthetic_ideal=True),
                        calibration_meta={"serial": None, "synthetic_ideal": True, "lens_model": "auto"},
                        pose=pose, pose_source="the rig's nominal left camera (decision 008)",
                        source={"kind": "synthetic", "seed": seed, "boxes": [None if b is None else b.__dict__ for b in boxes]})
    try:
        for i, b in enumerate(boxes):
            f, _, _ = stereo_frame(scene, mode, b, i, i * interval_s, pose)
            if not with_masks:
                f = StereoFrame(f.index, f.t_mono, f.t_wall, f.sbs, None)
            w.put(f, kind="observation", block_s=60.0)
    finally:
        w.close()
    return Path(out)
