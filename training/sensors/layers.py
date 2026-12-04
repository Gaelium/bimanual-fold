"""Layer profile of a grasp from any cloth mesh (backend-independent).

Input: the cloth's vertex positions in the gripper's TCP frame (as
`training.cloth.grasp.caught_vertices` computes them, `(x - p) @ R`), its
triangles, and the grasp kind. Any backend that has vertices and triangles can
call it (MuJoCo flex, XPBD, OGC); nothing here imports a cloth backend. The
attachment grasp's caught set (the vertices it holds after its miss and slip
draws) selects the triangles that count: those with a held vertex. A missed
or slipped grasp therefore reads as empty, and a held sheet's triangle that
spans the jaw with its other vertices outside still counts.

TCP frame (training.kinematics.grasp, the current gripper): x is the closing
axis (fixed finger -> moving finger), z the approach axis (toward the
fingertips), y across the jaw. The fixed finger's grip face is at
x = FIXED_GRIP_FACE_X_F - TCP_x, the fingertip plane at z = FINGERTIP_PLANE_Z_F - TCP_z.

- scoop (0 < tilt < pi/2): the lower finger slides under the sheet, which lies
  across the pad. Rays along the closing axis, from the fixed grip face to the
  far side of the jaw volume, at a grid over the pad face (strips back from the
  fingertip x cells across); each crossing is one layer between the pads.
- top_down (tilt = pi/2): the cloth lies flat across the jaw opening and the
  close gathers each sheet into a fold. Rays along the approach axis through
  the jaw volume's height, at a grid across the opening x cells across, count
  the sheets there. Sheet level l of a cell spans the width w_l of the rays
  that see at least l sheets; its fold stands w_l / 2 deep between the pads
  (the gathered width folded in two; a geometric model, UNVERIFIED) and puts
  two layers in every strip it reaches.

Memory: rays x triangles pairs are tested in chunks of at most PAIR_BUDGET,
after keeping only the triangles whose bounding box meets the rays' box.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from training.kinematics import grasp as kgrasp
from training.sensors import priors
from training.sensors.state import GRASP_KINDS, LayerProfile

PAIR_BUDGET = 400_000          # ray-triangle pairs per chunk: each (pairs, 3) float64 array is 9.6 MB
OPENING_RAYS = 12              # rays across the jaw opening (top_down)
_JITTER = 1.37e-7              # m; keeps rays off mesh edges that lie on a grid line


@dataclass(frozen=True)
class JawFrame:
    """Jaw geometry in the TCP frame (m). Defaults match training.cloth.grasp.JawVolume (decision 028)."""

    grip_face_x: float = kgrasp.FIXED_GRIP_FACE_X_F - kgrasp.TCP_FIXED_JAW[0]
    open_x: float = 0.0417 - kgrasp.TCP_FIXED_JAW[0]
    half_y: float = 0.012
    tip_z: float = kgrasp.FINGERTIP_PLANE_Z_F - kgrasp.TCP_FIXED_JAW[2]
    volume_z: tuple[float, float] = (kgrasp.FINGERTIP_PLANE_Z_F - 0.010 - kgrasp.TCP_FIXED_JAW[2],
                                     kgrasp.FINGERTIP_PLANE_Z_F + 0.001 - kgrasp.TCP_FIXED_JAW[2])


def segment_crossings(p0: np.ndarray, p1: np.ndarray, tri: np.ndarray, budget: int = PAIR_BUDGET) -> np.ndarray:
    """How many triangles each segment p0[i] -> p1[i] crosses (Moller-Trumbore, strict interior).

    p0, p1: (R, 3); tri: (T, 3, 3). Returns (R,) int. Pairs are processed in chunks of at most `budget`.
    """
    r = len(p0)
    out = np.zeros(r, dtype=np.int64)
    if r == 0 or len(tri) == 0:
        return out
    d = p1 - p0
    step = max(1, budget // r)
    for j in range(0, len(tri), step):
        t = tri[j:j + step]
        a, e1, e2 = t[:, 0], t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        h = np.cross(d[:, None, :], e2[None, :, :])                       # (R, t, 3)
        det = np.einsum("tk,rtk->rt", e1, h)
        ok = np.abs(det) > 1e-18
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        s = p0[:, None, :] - a[None, :, :]
        u = inv * np.einsum("rtk,rtk->rt", s, h)
        q = np.cross(s, e1[None, :, :])
        v = inv * np.einsum("rk,rtk->rt", d, q)
        w = inv * np.einsum("tk,rtk->rt", e2, q)
        hit = ok & (u > 0) & (v > 0) & (u + v < 1) & (w > 0) & (w < 1)
        out += hit.sum(axis=1)
    return out


def _near(tri: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    tmin, tmax = tri.min(axis=1), tri.max(axis=1)
    return tri[np.all((tmax >= lo) & (tmin <= hi), axis=1)]


def _grid(strips: int, cells: int, pad_depth_m: float, pad_width_m: float, frame: JawFrame):
    depth = (np.arange(strips) + 0.5) * pad_depth_m / strips
    y = (np.arange(cells) + 0.5) * pad_width_m / cells - pad_width_m / 2.0
    return depth, y


def profile_from_mesh(local_xyz: np.ndarray, triangles: np.ndarray, kind: str, *,
                      caught: np.ndarray | None = None,
                      strips: int | None = None, cells: int | None = None,
                      pad_depth_mm: float | None = None, pad_width_mm: float | None = None,
                      frame: JawFrame = JawFrame()) -> LayerProfile:
    """The layer profile of a grasp. `local_xyz` (V, 3) in the TCP frame (m); `triangles` (F, 3) vertex ids.

    `caught`: the attachment grasp's held vertex ids (after its miss and slip draws). When
    given, only triangles with at least one held vertex count, so a missed or slipped grasp
    reads as empty even with cloth lying between the jaws; None counts every triangle.
    """
    if kind not in GRASP_KINDS:
        raise ValueError(f"kind must be one of {GRASP_KINDS}, got {kind!r}")
    strips = int(priors.nominal("profile_strips")) if strips is None else strips
    cells = int(priors.nominal("profile_cells")) if cells is None else cells
    pad_depth_mm = float(priors.nominal("pad_depth_mm")) if pad_depth_mm is None else pad_depth_mm
    pad_width_mm = (float(np.sqrt(priors.nominal("pad_area_mm2"))) if pad_width_mm is None else pad_width_mm)
    x = np.asarray(local_xyz, dtype=float)
    f = np.asarray(triangles, dtype=np.int64)
    if x.ndim != 2 or x.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3:
        raise ValueError("local_xyz must be (V, 3) and triangles (F, 3)")
    if len(f) and (f.min() < 0 or f.max() >= len(x)):
        raise ValueError("triangle ids out of range")
    if caught is not None:
        held = np.zeros(len(x), dtype=bool)
        ids = np.asarray(caught, dtype=np.int64)
        if ids.size and (ids.min() < 0 or ids.max() >= len(x)):
            raise ValueError("caught vertex ids out of range")
        held[ids] = True
        f = f[held[f].any(axis=1)] if len(f) else f
    tri = x[f] if len(f) else np.zeros((0, 3, 3))
    pd, pw = pad_depth_mm / 1e3, pad_width_mm / 1e3
    depth, ys = _grid(strips, cells, pd, pw, frame)
    counts = np.zeros((strips, cells), dtype=np.int64)

    if kind == "scoop":
        zs = frame.tip_z - depth
        zz, yy = np.meshgrid(zs, ys, indexing="ij")                           # (strips, cells)
        n = zz.size
        p0 = np.column_stack([np.full(n, frame.grip_face_x), yy.ravel() + _JITTER, zz.ravel() + _JITTER])
        p1 = p0.copy()
        p1[:, 0] = frame.open_x
        lo, hi = p0.min(axis=0), p1.max(axis=0)
        counts[:] = segment_crossings(p0, p1, _near(tri, lo, hi)).reshape(strips, cells)
    else:
        xs = frame.grip_face_x + (np.arange(OPENING_RAYS) + 0.5) * (frame.open_x - frame.grip_face_x) / OPENING_RAYS
        xx, yy = np.meshgrid(xs, ys, indexing="ij")                           # (rays across, cells)
        n = xx.size
        z0, z1 = frame.volume_z
        p0 = np.column_stack([xx.ravel() + _JITTER, yy.ravel() + _JITTER, np.full(n, z0)])
        p1 = p0.copy()
        p1[:, 2] = z1
        lo, hi = p0.min(axis=0), p1.max(axis=0)
        sheets = segment_crossings(p0, p1, _near(tri, lo, hi)).reshape(OPENING_RAYS, cells)
        dx = (frame.open_x - frame.grip_face_x) / OPENING_RAYS
        for j in range(cells):
            for level in range(1, int(sheets[:, j].max()) + 1):
                fold_depth = min(dx * int((sheets[:, j] >= level).sum()) / 2.0, pd)
                counts[depth < fold_depth, j] += 2
    return LayerProfile(counts, pad_depth_mm, pad_width_mm)
