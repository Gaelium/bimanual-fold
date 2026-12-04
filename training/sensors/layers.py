"""Layer profile of a grasp from any cloth mesh (backend-independent).

Input: the cloth's vertex positions in the gripper's TCP frame (as
`training.cloth.grasp.caught_vertices` computes them, `(x - p) @ R`), its
triangles, and the grasp kind. Any backend that has vertices and triangles can
call it (MuJoCo flex, XPBD, OGC); nothing here imports a cloth backend. The
attachment grasp's caught set (the vertices inside the jaw volume when it
closes) selects the triangles that count: those with a caught vertex. A held
sheet's triangle that spans the jaw with its other vertices outside still
counts; a missed or slipped grasp reads as empty (`GraspSnapshot.at_check`).

TCP frame (training.kinematics.grasp, the current gripper): x is the closing
axis (fixed finger -> moving finger), z the approach axis (toward the
fingertips), y across the jaw. The fixed finger's grip face is at
x = FIXED_GRIP_FACE_X_F - TCP_x, the fingertip plane at z = FINGERTIP_PLANE_Z_F - TCP_z.

- scoop (0 < tilt < pi/2): the lower finger slides under the sheet, which lies
  across the pad. Rays along the closing axis, from the fixed grip face to the
  far side of the jaw volume, at a grid over the pad face (strips back from the
  fingertip x cells across); each crossing is one layer between the pads.
- top_down (tilt = pi/2): the cloth lies flat across the jaw opening (as it
  does when the caught set is chosen, before the close) and the close
  gathers each sheet into a fold. Rays along the approach axis through
  the jaw volume's height, at a grid across the opening x cells across, count
  the sheets there. Sheet level l of a cell spans the width w_l of the rays
  that see at least l sheets; its fold stands w_l / 2 deep between the pads
  (the gathered width folded in two; a geometric model, UNVERIFIED) and puts
  two layers in every strip it reaches.

When the profile is taken (decision 033, protocol item 4; both kinds). The
attachment grasp of decision 028 moves the held vertices in ways that are not
a picture of cloth between pads: the close gathers them onto the closed-gap
line (`AttachmentGrasp.set_closure`) and the lift carries them while the rest
of the sheet hangs. On a flat sheet the gathered mesh reads a top-down pinch
of one sheet as SEVERAL (6-10 layers) and the hanging mesh after a lift reads
it as EMPTY; a scoop's hanging mesh lies along the closing-axis rays and reads
EMPTY or SEVERAL (tests/test_sensors_layers.py). So the profile is fixed once,
from the mesh at the moment the grasp chooses its caught set, before the close
gathers it (`snapshot_at_close`), and every later check (after the close,
after the lift) reads that profile while the attachment still holds the patch
(`GraspSnapshot.at_check`). Decision 028's grasp holds or releases its patch
as a unit (a miss holds nothing; a slip releases every vertex), so a miss or a
slip reads as empty; its independent-set thinning and connect-slot cap choose
which caught vertices the solver pins, not which cloth lies between the pads.

Counts above `MAX_LAYERS` in a cell (a crumpled mesh) are clipped to it: such
a grasp reads SEVERAL, never an error.

Memory: rays x triangles pairs are tested in chunks of at most PAIR_BUDGET,
after keeping only the triangles whose bounding box meets the rays' box.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from training.kinematics import grasp as kgrasp
from training.sensors import priors
from training.sensors.state import GRASP_KINDS, MAX_LAYERS, GraspState, LayerProfile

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

    `caught`: vertex ids of the grasp's caught set. When given, only triangles with at least
    one of them count (an empty set reads as empty even with cloth lying between the jaws);
    None counts every triangle. The executor does not call this on the mesh after the close or
    the lift: it takes the profile once with `snapshot_at_close` (see the module docstring).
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
    return LayerProfile(np.minimum(counts, MAX_LAYERS), pad_depth_mm, pad_width_mm)


@dataclass(frozen=True)
class GraspSnapshot:
    """A grasp's layer profile, fixed when the attachment grasp chooses its caught set (before the close gathers it).

    `caught`: the vertex ids inside the jaw volume at that moment (`training.cloth.grasp.caught_vertices`,
    before the independent-set thinning and the connect-slot cap). `profile`: `profile_from_mesh` on that
    mesh with those vertices.
    """

    kind: str
    caught: np.ndarray
    profile: LayerProfile

    def at_check(self, held: np.ndarray) -> LayerProfile:
        """The profile at a check after the close or the lift.

        `held`: the vertex ids the attachment holds now (`Attachment.vertices`; empty after a miss or a
        slip). The close-time profile while any caught vertex is still held, else an empty profile.
        """
        ids = np.asarray(held, dtype=np.int64).ravel()
        if np.intersect1d(ids, self.caught).size == 0:
            p = self.profile
            return LayerProfile.empty(*p.shape, p.pad_depth_mm, p.pad_width_mm)
        return self.profile

    def state(self, held: np.ndarray) -> GraspState:
        """The `GraspState` the signal models read at a check (the attachment grasp leaves the jaw opening unset)."""
        return GraspState(self.at_check(held), self.kind, None)


def snapshot_at_close(local_xyz: np.ndarray, triangles: np.ndarray, kind: str, caught: np.ndarray,
                      **kwargs) -> GraspSnapshot:
    """Fix a grasp's profile from the mesh (TCP frame) when the caught set is chosen; see the module docstring.

    Call it with the positions the attachment grasp's close reads, before `set_closure` gathers them.
    `kwargs` go to `profile_from_mesh` (grid, pad and jaw frame).
    """
    ids = np.unique(np.asarray(caught, dtype=np.int64).ravel())
    prof = profile_from_mesh(local_xyz, triangles, kind, caught=ids, **kwargs)
    ids.setflags(write=False)
    return GraspSnapshot(kind, ids, prof)
