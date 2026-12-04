"""The observation grid (real/depth/grid.py; spec 8; decision 034), on synthetic depth maps."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from real.depth import geometry as geo
from real.depth.grid import DEFAULT_GRID, GridSpec, build_grid, fill_holes, image_roi

ROOT = Path(__file__).resolve().parents[1]
R_NADIR = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])


def small_camera(w: int = 480, h: int = 360, f: float = 300.0, height: float = 0.94):
    K = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])
    return K, geo.CameraPose(R_NADIR, np.array([0.0, 0.0, height])), (w, h)


def scene_depth(K, pose, size, box=(-0.10, 0.06, -0.05, 0.08), box_h=0.03):
    """Depth (along the axis) of a nadir camera over the table with a raised box, and the box's pixel mask."""
    w, h = size
    P0 = geo.ray_plane_z(K, pose, (h, w), 0.0)
    P1 = geo.ray_plane_z(K, pose, (h, w), box_h)
    x0, x1, y0, y1 = box
    inb = (P1[..., 0] >= x0) & (P1[..., 0] < x1) & (P1[..., 1] >= y0) & (P1[..., 1] < y1)
    zc = pose.t[2] - np.where(inb, box_h, 0.0)  # nadir: depth = camera height - surface height
    return zc.astype(np.float32), inb, P0


def test_default_grid_meets_spec_8_and_covers_the_placement_zone() -> None:
    g = DEFAULT_GRID
    assert g.cell_m <= 0.006
    assert g.shape == (136, 168)
    zone = json.loads((ROOT / "models" / "rig" / "placement.json").read_text())["zone"]["bounds"]  # xmin, xmax, ymin, ymax
    assert g.x_min <= zone[0] and g.x_max >= zone[1] and g.y_min <= zone[2] and g.y_max >= zone[3]
    with pytest.raises(ValueError):
        GridSpec(cell_m=0.007)
    with pytest.raises(ValueError):
        GridSpec(x_max=0.4213)


def test_cell_index_reads_like_the_top_view() -> None:
    g = DEFAULT_GRID
    r, c, ok = g.cell_index(np.array([g.x_min + 1e-4, g.x_max - 1e-4, 0.0]), np.array([g.y_max - 1e-4, g.y_min + 1e-4, 0.0]))
    assert ok.all()
    assert (r[0], c[0]) == (0, 0)
    assert (r[1], c[1]) == (g.shape[0] - 1, g.shape[1] - 1)
    X, Y = g.centres()
    assert X[0, 0] == pytest.approx(g.x_min + g.cell_m / 2) and Y[0, 0] == pytest.approx(g.y_max - g.cell_m / 2)
    _, _, out = g.cell_index(np.array([g.x_max + 0.01]), np.array([0.0]))
    assert not out.any()


def test_box_heights_and_mask_from_exact_depth() -> None:
    K, pose, size = small_camera()
    z, inb, _ = scene_depth(K, pose, size)
    spec = GridSpec(cell_m=0.005, x_min=-0.2, x_max=0.2, y_min=-0.15, y_max=0.15)
    g = build_grid(z, inb, K, pose, spec)
    X, Y = spec.centres()
    inside = (X > -0.10 + 0.006) & (X < 0.06 - 0.006) & (Y > -0.05 + 0.006) & (Y < 0.08 - 0.006)
    outside = (X < -0.10 - 0.006) | (X > 0.06 + 0.006) | (Y < -0.05 - 0.006) | (Y > 0.08 + 0.006)
    assert (g.mask[inside] == 1).all() and (g.mask[outside] == 0).all()
    np.testing.assert_allclose(g.height[inside], 0.03, atol=1e-4)
    assert (g.height[outside] == 0).all()
    assert g.channels().shape == (2,) + spec.shape and g.channels().dtype == np.float32
    assert not g.filled.any()


def test_missing_depth_inside_the_mask_is_filled_and_flagged() -> None:
    K, pose, size = small_camera()
    z, inb, _ = scene_depth(K, pose, size)
    z = z.copy()
    hole = np.zeros_like(inb)
    hole[150:200, 180:230] = True
    z[hole & inb] = np.nan
    spec = GridSpec(cell_m=0.005, x_min=-0.2, x_max=0.2, y_min=-0.15, y_max=0.15)
    g = build_grid(z, inb, K, pose, spec)
    assert g.filled.any()
    np.testing.assert_allclose(g.height[g.filled], 0.03, atol=1e-4)


def test_measured_mode_keeps_off_mask_heights() -> None:
    K, pose, size = small_camera()
    z, inb, _ = scene_depth(K, pose, size)
    spec = GridSpec(cell_m=0.005, x_min=-0.2, x_max=0.2, y_min=-0.15, y_max=0.15, height_outside_mask="measured")
    g = build_grid(z, np.zeros_like(inb), K, pose, spec)  # nothing is cloth
    assert g.mask.sum() == 0
    assert g.height.max() == pytest.approx(0.03, abs=1e-4)  # the box reads as measured, not zero


def test_grid_buffers_are_sized_by_the_spec_whatever_the_depth() -> None:
    """The 2 Dec crash rule: nothing is sized by the scene. Wild depths land outside the grid and are dropped."""
    K, pose, size = small_camera()
    w, h = size
    rng = np.random.default_rng(0)
    z = rng.choice([1e9, -5.0, 0.0, np.nan, 1e-6, 0.94], size=(h, w)).astype(np.float32)
    g = build_grid(z, rng.random((h, w)) > 0.5, K, pose, DEFAULT_GRID)
    for a in (g.mask, g.height, g.coverage, g.n_valid, g.filled, g.seen):
        assert a.shape == DEFAULT_GRID.shape
    assert np.isfinite(g.height).all() and (g.height >= 0).all() and (g.height <= DEFAULT_GRID.h_max_m).all()


def test_fill_holes_stops_after_its_passes() -> None:
    h = np.full((5, 9), np.nan, np.float32)
    h[2, 0] = 1.0
    need = np.ones_like(h, bool)
    out, filled = fill_holes(h, need, passes=3)
    assert np.isfinite(out[:, :4]).all() and np.isnan(out[:, 4:]).all()
    assert filled.sum() == np.isfinite(out).sum() - 1


def test_plane_fit_and_roi() -> None:
    rng = np.random.default_rng(2)
    P = np.column_stack([rng.uniform(-0.3, 0.3, 500), rng.uniform(-0.3, 0.3, 500), np.zeros(500)])
    P[:, 2] = 0.01 * P[:, 0] - 0.02 * P[:, 1] + 0.003
    plane, res = geo.fit_plane(P)
    assert np.abs(res).max() < 1e-12
    assert plane.height(np.array([[0.0, 0.0, 0.003]], np.float32))[0] == pytest.approx(0.0, abs=1e-6)
    K, pose, size = small_camera(w=2208, h=1242, f=1492.0)
    u0, v0, u1, v1 = image_roi(K, pose, DEFAULT_GRID, size, -0.02, 0.15, 16)
    u, v, _ = pose.project(np.vstack([DEFAULT_GRID.corners(0.0), DEFAULT_GRID.corners(0.15)]), K)
    seen = (u >= 0) & (u <= size[0] - 1) & (v >= 0) & (v <= size[1] - 1)  # the roi is clipped to the image
    assert seen[:4].all()  # the grid's corners on the table are in view (decision 008's coverage)
    assert (u[seen] >= u0).all() and (u[seen] < u1).all() and (v[seen] >= v0).all() and (v[seen] < v1).all()
    assert (u0, v0) >= (0, 0) and (u1, v1) <= size


def test_rectified_pose_composes_R1() -> None:
    R1 = geo.CameraPose(np.eye(3), np.zeros(3)).R  # identity
    p = geo.nominal_left_pose()
    assert np.allclose(p.rectified(R1).R, p.R)
    a = np.radians(1.0)
    R1 = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    pr = p.rectified(R1)
    x_raw = np.array([0.1, -0.2, 1.0])
    np.testing.assert_allclose(pr.R @ (R1 @ x_raw), p.R @ x_raw)  # the same world direction
