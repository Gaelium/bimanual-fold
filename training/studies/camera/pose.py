"""Stereo camera pose in the zone frame and pinhole projection (decision 008).

Frames. The zone frame is placement.json's (origin at the nominal shirt
centre on the table, +x from the left base to the right base, collar toward
+y, z up). A camera rotation R (3x3, world_from_camera) uses the OpenCV
convention: camera x to the right of the image, y down the image, z along the
optical axis. The two optical centres sit B/2 either side of `centre` along
the camera x axis: left = centre - (B/2) x_c, right = centre + (B/2) x_c, so
the right camera is +x_c of the left one, as in a rectified ZED pair, whose
left camera is the reference.

nadir(): optical axis straight down, image x along world +x and image y along
world -y, so the image reads like the top view with the collar up.
`pitch_deg` tilts the optical axis from straight down toward -y (a camera on
the +y side looking back over the shirt); `yaw_deg` turns the camera about
world z.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from training.studies.camera import zed

R_NADIR = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])  # columns: camera x, y, z in the world


def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@dataclass(frozen=True)
class StereoPose:
    centre: np.ndarray  # (3,) midpoint of the two optical centres, zone frame (m)
    R: np.ndarray  # (3, 3) world_from_camera, OpenCV axes
    baseline: float = zed.BASELINE_M

    @property
    def left(self) -> np.ndarray:
        return self.centre - self.baseline / 2 * self.R[:, 0]

    @property
    def right(self) -> np.ndarray:
        return self.centre + self.baseline / 2 * self.R[:, 0]

    def optical_centre(self, which: str) -> np.ndarray:
        return {"left": self.left, "right": self.right}[which]

    @property
    def axis(self) -> np.ndarray:
        return self.R[:, 2]

    def to_camera(self, pts: np.ndarray, which: str = "left") -> np.ndarray:
        """World points (N, 3) in that camera's frame (N, 3)."""
        return (np.asarray(pts, float) - self.optical_centre(which)) @ self.R

    def project(self, pts: np.ndarray, K: np.ndarray, which: str = "left") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pixel u, v and depth z (along the optical axis) of world points; z <= 0 means behind the camera."""
        pc = self.to_camera(pts, which)
        z = pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = K[0, 0] * pc[:, 0] / z + K[0, 2]
            v = K[1, 1] * pc[:, 1] / z + K[1, 2]
        return u, v, z

    def perturbed(self, dpos: np.ndarray, drot_deg: np.ndarray) -> "StereoPose":
        """Shifted by dpos (world, m) and turned by small rotations (deg) about world x, y, z through the centre."""
        rx, ry, rz = (math.radians(a) for a in drot_deg)
        return StereoPose(self.centre + np.asarray(dpos, float), rot_z(rz) @ rot_y(ry) @ rot_x(rx) @ self.R, self.baseline)

    def to_dict(self) -> dict:
        return {
            "centre_m": [round(float(v), 5) for v in self.centre],
            "left_optical_centre_m": [round(float(v), 5) for v in self.left],
            "right_optical_centre_m": [round(float(v), 5) for v in self.right],
            "R_world_from_camera": [[round(float(v), 7) for v in row] for row in self.R],
            "baseline_m": self.baseline,
        }


def nadir(x: float, y: float, h: float, *, pitch_deg: float = 0.0, yaw_deg: float = 0.0,
          baseline: float = zed.BASELINE_M) -> StereoPose:
    """Optical centres' midpoint at (x, y, h); optical axis down, tilted by pitch_deg toward -y, turned by yaw_deg."""
    R = rot_z(math.radians(yaw_deg)) @ rot_x(-math.radians(pitch_deg)) @ R_NADIR
    return StereoPose(np.array([x, y, h], float), R, baseline)


def tolerance_poses(pose: StereoPose, pos_m: float, rot_deg: float) -> list[StereoPose]:
    """The nominal pose and the 64 corners of the mounting-tolerance box (+-pos_m on x, y, z; +-rot_deg about x, y, z)."""
    out = [pose]
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                for rx in (-1, 1):
                    for ry in (-1, 1):
                        for rz in (-1, 1):
                            out.append(pose.perturbed(np.array([sx, sy, sz]) * pos_m, np.array([rx, ry, rz]) * rot_deg))
    return out


def position_corners(pose: StereoPose, pos_m: float) -> list[np.ndarray]:
    """Both optical centres at the nominal pose and at the 8 position corners of the tolerance box (rotation does not move
    an optical centre by more than B/2 sin(rot); that term is added by the caller's margin)."""
    out = [pose.left, pose.right]
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                d = np.array([sx, sy, sz]) * pos_m
                out += [pose.left + d, pose.right + d]
    return out
