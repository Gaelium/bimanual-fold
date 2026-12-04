"""Cloth geometry for the stereo renders: logged vertex states of Gate B's flex fold run (decision 034).

The renderer takes any (vertices, triangles); this adapter supplies them from the trajectory logs of Gate B's fold run
`20261203-094338-B-gate-fold` (MuJoCo flex, configuration emp256_m0.5_2k; decision 029, PR #17): one npz per training
seed with the vertex positions at the five step boundaries (start_settle: the flat shirt after it settles; left_side,
right_side, hem_up: after each fold; final_settle). The triangles are the seed's garment mesh (decision 027's generator,
the run's mesh configuration), rebuilt from the seed; a log whose vertex count differs from the rebuilt mesh is refused.
Nothing is re-simulated. Another backend's logs only need another adapter returning the same ClothStates.

Texture coordinates come from the garment's flat rest state (shirt frame, metres / SHIRT_TEX_M), the back panel shifted
by half a texture so the two panels do not carry the same pattern.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

from real.depth.grid import GridSpec
from real.stereo_render.appearance import SHIRT_TEX_M
from training.seeds import training_seed

FOLD_RUN = "20261203-094338-B-gate-fold"
PHASES = ("start_settle", "left_side", "right_side", "hem_up", "final_settle")


def raw_runs_root() -> Path:
    from tools.robot_sim import _main_checkout_root

    here = Path(__file__).resolve().parents[2]
    main = _main_checkout_root(here) or here
    return main.parent / "bimanual-fold-raw" / "runs"


@dataclass(frozen=True)
class ClothStates:
    seed: int
    triangles: np.ndarray  # (T, 3) int64
    uv: np.ndarray  # (N, 2) float32
    phases: tuple[str, ...]
    positions: np.ndarray  # (P, N, 3) float64, table frame
    source: str

    def state(self, phase: str) -> np.ndarray:
        return self.positions[self.phases.index(phase)]


def load_fold_states(seed: int, run: str = FOLD_RUN, runs_root: Path | None = None) -> ClothStates:
    from training.cloth import sweep
    from training.cloth.scripted_fold import seeded_garment
    from training.garment.mesh import BACK

    s = training_seed(seed)
    root = (runs_root or raw_runs_root()) / run
    candidate = json.loads((root / "summary.json").read_text())["config"]["candidate"]
    z = np.load(root / "traj" / f"{s}.npz", allow_pickle=False)
    phases = tuple(str(p) for p in z["phases"])
    pos = z["positions"].astype(np.float64)
    mesh = seeded_garment(s, mesh_config=sweep.candidate_mesh(candidate))
    if mesh.n_vertices != pos.shape[1]:
        raise ValueError(f"seed {s}: log has {pos.shape[1]} vertices, the rebuilt mesh {mesh.n_vertices}")
    if not np.isfinite(pos).all():
        raise ValueError(f"seed {s}: non-finite vertex positions in the log")
    rest = np.asarray(mesh.rest, np.float64)
    c = 0.5 * (rest[:, :2].min(0) + rest[:, :2].max(0))
    uv = (rest[:, :2] - c) / SHIRT_TEX_M + 0.5
    uv[np.asarray(mesh.vertex_panel) == BACK, 0] += 0.5
    return ClothStates(s, np.asarray(mesh.triangles, np.int64), uv.astype(np.float32), phases, pos, f"{run}/traj/{s}.npz")


def layer_count_grid(V: np.ndarray, F: np.ndarray, spec: GridSpec) -> np.ndarray:
    """(ny, nx) uint8: how many cloth triangles a vertical line through each cell centre crosses (simulator truth, for
    metrics only). Each triangle visits only the cells of its own bounding box, so the cost is bounded by the mesh."""
    ny, nx = spec.shape
    out = np.zeros((ny, nx), np.int32)
    P = np.asarray(V, np.float64)[:, :2]
    # Continuous column/row coordinates; the tiny irrational offset keeps a cell centre off any shared triangle edge, so
    # a centre on an edge between two triangles of one layer is not counted twice.
    cx = (P[:, 0] - spec.x_min) / spec.cell_m - 0.5 + 1e-6 * np.sqrt(2.0)
    cy = (spec.y_max - P[:, 1]) / spec.cell_m - 0.5 + 1e-6 * np.sqrt(3.0)
    for a, b, c in np.asarray(F):
        us, vs = np.array([cx[a], cx[b], cx[c]]), np.array([cy[a], cy[b], cy[c]])
        i0, i1 = max(int(np.ceil(us.min())), 0), min(int(np.floor(us.max())), nx - 1)
        j0, j1 = max(int(np.ceil(vs.min())), 0), min(int(np.floor(vs.max())), ny - 1)
        if i0 > i1 or j0 > j1:
            continue
        den = (vs[1] - vs[2]) * (us[0] - us[2]) + (us[2] - us[1]) * (vs[0] - vs[2])
        if abs(den) < 1e-12:
            continue
        jj, ii = np.mgrid[j0:j1 + 1, i0:i1 + 1]
        l0 = ((vs[1] - vs[2]) * (ii - us[2]) + (us[2] - us[1]) * (jj - vs[2])) / den
        l1 = ((vs[2] - vs[0]) * (ii - us[2]) + (us[0] - us[2]) * (jj - vs[2])) / den
        out[j0:j1 + 1, i0:i1 + 1] += (l0 >= 0) & (l1 >= 0) & (1.0 - l0 - l1 >= 0)
    return np.minimum(out, 255).astype(np.uint8)


def interior_cells(count: np.ndarray, half: int = 1) -> np.ndarray:
    """Cells whose layer count is the same over the (2 half + 1)^2 square around them, and at least 1."""
    size = 2 * half + 1
    lo = ndimage.minimum_filter(count, size=size, mode="nearest")
    hi = ndimage.maximum_filter(count, size=size, mode="nearest")
    return (count >= 1) & (lo == hi)
