"""Rigid transforms and point-set registration (Kabsch / Umeyama) for the calibration steps.

Conventions: a transform T_A_B is a 4x4 homogeneous matrix that maps points
expressed in frame B into frame A (p_A = T_A_B p_B). Lengths in metres.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def hom(r: np.ndarray, t) -> np.ndarray:
    """4x4 transform from a 3x3 rotation and a translation."""
    out = np.eye(4)
    out[:3, :3] = np.asarray(r, dtype=float)
    out[:3, 3] = np.asarray(t, dtype=float)
    return out


def inv(t: np.ndarray) -> np.ndarray:
    """Inverse of a rigid 4x4 transform."""
    r = t[:3, :3]
    return hom(r.T, -r.T @ t[:3, 3])


def apply(t: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Transform (N, 3) or (3,) points."""
    p = np.asarray(p, dtype=float)
    return p @ t[:3, :3].T + t[:3, 3]


def rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def planar(x: float, y: float, yaw: float, z: float = 0.0) -> np.ndarray:
    """Transform of a frame at (x, y, z) turned by yaw about z."""
    return hom(rot_z(yaw), (x, y, z))


def yaw_of(r: np.ndarray) -> float:
    """Heading of a rotation's x axis projected on the xy plane (rad)."""
    return math.atan2(r[1, 0], r[0, 0])


def tilt_of(r: np.ndarray) -> float:
    """Angle between a rotation's z axis and the world z axis (rad)."""
    return math.acos(max(-1.0, min(1.0, float(r[2, 2]))))


def rotation_angle(r: np.ndarray) -> float:
    """Angle of a rotation matrix (rad), in [0, pi]."""
    return math.acos(max(-1.0, min(1.0, (float(np.trace(r)) - 1.0) / 2.0)))


@dataclass(frozen=True)
class Registration:
    """Result of registering points `a` onto points `b`: b ~= scale * R a + t."""

    transform: np.ndarray  # 4x4, rigid part (maps a-frame points into the b frame when scale == 1)
    scale: float
    residuals: np.ndarray  # (N,) distances |b_i - (scale R a_i + t)| in metres

    @property
    def rms(self) -> float:
        return float(np.sqrt(np.mean(self.residuals**2)))

    @property
    def max(self) -> float:
        return float(np.max(self.residuals))


def kabsch(a: np.ndarray, b: np.ndarray, *, with_scale: bool = False) -> Registration:
    """Least-squares rigid (or similarity, Umeyama 1991) transform taking points a onto points b.

    Minimises sum_i |b_i - (s R a_i + t)|^2 over rotations R (det +1), translations t
    and, if `with_scale`, a scale s > 0. Needs at least 3 non-collinear points.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3:
        raise ValueError(f"need two (N, 3) arrays of equal shape, got {a.shape} and {b.shape}")
    if len(a) < 3:
        raise ValueError("need at least 3 point pairs")
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    da, db = a - ca, b - cb
    if np.linalg.matrix_rank(da, tol=1e-9) < 2:
        raise ValueError("points are collinear: the rotation is not determined")
    h = da.T @ db / len(a)
    u, sv, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
    dm = np.diag([1.0, 1.0, d])
    r = vt.T @ dm @ u.T
    s = float(np.sum(sv * np.diag(dm)) / np.mean(np.sum(da**2, axis=1))) if with_scale else 1.0
    t = cb - s * r @ ca
    res = np.linalg.norm(b - (s * a @ r.T + t), axis=1)
    return Registration(hom(r, t), s, res)
