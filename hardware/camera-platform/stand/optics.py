"""Image shift of table points when the camera moves a little (pinhole, models/rig/camera.json).

The camera's nominal pose and intrinsics prior (fx = fy = 1492 px at HD2K, principal point at the image centre)
come from decision 008's camera.json; a small pose change is a world-frame translation d (m) of the camera centre
and a small rotation vector theta (rad, world axes) about it.
"""

from __future__ import annotations

import numpy as np

from . import params as P


def _rot(theta: np.ndarray) -> np.ndarray:
    th = np.asarray(theta, float)
    a = float(np.linalg.norm(th))
    if a < 1e-15:
        return np.eye(3)
    k = th / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


class Camera:
    def __init__(self, mode: str = "HD2K"):
        cam = P.camera()
        self.c = np.asarray(cam["pose"]["centre_m"], float)
        self.R = np.asarray(cam["pose"]["R_world_from_camera"], float)
        ip = cam["intrinsics_prior"]
        pm = ip["per_mode"][mode]
        self.w, self.h = pm["width"], pm["height"]
        self.f = float(pm["focal_px"])
        self.cx, self.cy = (self.w - 1) / 2, (self.h - 1) / 2
        # Table points (z = 0) that the image sees, on a 41 x 41 grid over the image's footprint (5 % inset).
        u = np.linspace(0.05 * self.w, 0.95 * self.w, 41)
        v = np.linspace(0.05 * self.h, 0.95 * self.h, 41)
        uu, vv = np.meshgrid(u, v)
        rays = np.stack([(uu - self.cx) / self.f, (vv - self.cy) / self.f, np.ones_like(uu)], -1).reshape(-1, 3) @ self.R.T
        s = -self.c[2] / rays[:, 2]
        self.pts = self.c + rays * s[:, None]

    def project(self, pts: np.ndarray, c: np.ndarray, R: np.ndarray) -> np.ndarray:
        pc = (pts - c) @ R  # camera coordinates
        return np.stack([self.f * pc[:, 0] / pc[:, 2] + self.cx, self.f * pc[:, 1] / pc[:, 2] + self.cy], -1)

    def shift_px(self, d, theta) -> dict:
        """Pixel displacement of the table points for a camera move (d, theta): max and RMS (px)."""
        p0 = self.project(self.pts, self.c, self.R)
        p1 = self.project(self.pts, self.c + np.asarray(d, float), _rot(theta) @ self.R)
        e = np.linalg.norm(p1 - p0, axis=1)
        return {"max_px": float(e.max()), "rms_px": float(np.sqrt((e**2).mean()))}
