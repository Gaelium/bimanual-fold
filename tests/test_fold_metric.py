"""Spec 1 success metric on synthetic footprints (training/eval/fold_metric.py, decision 028)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from training.eval import fold_metric as fm
from training.garment import flat_shirt as fs
from training.garment.randomize import target_params

P = target_params()
RECT = fs.target_rect(P)
TABLE = (-0.5, 0.5, -0.4, 0.4)


def rect_mesh(r: fs.Rect, z: float = 0.003, nx: int = 8, ny: int = 8) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = np.linspace(r.xmin, r.xmax, nx + 1), np.linspace(r.ymin, r.ymax, ny + 1)
    pts = np.array([[x, y, z] for y in ys for x in xs])
    tris = []
    for j in range(ny):
        for i in range(nx):
            a, b, c, d = j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i
            tris += [[a, b, c], [a, c, d]]
    return pts, np.array(tris)


def flat_rest_like(pts: np.ndarray) -> np.ndarray:
    """A flat reference with pts' grid topology spanning the flat outline's bounding rectangle (area > target / 0.4)."""
    o = fs.outline(P)
    lo, hi = pts[:, :2].min(0), pts[:, :2].max(0)
    u = (pts[:, :2] - lo) / np.where(hi - lo > 0, hi - lo, 1)
    out = np.zeros_like(pts)
    out[:, 0] = o[:, 0].min() + u[:, 0] * (o[:, 0].max() - o[:, 0].min())
    out[:, 1] = o[:, 1].min() + u[:, 1] * (o[:, 1].max() - o[:, 1].min())
    return out


def flat_mesh() -> tuple[np.ndarray, np.ndarray]:
    o = fs.outline(P)
    return rect_mesh(fs.Rect(o[:, 0].min(), o[:, 0].max(), o[:, 1].min(), o[:, 1].max()))


def evaluate(pts, tris, start=fm.Pose2D(0, 0, 0), steps=3, table=TABLE, rest=None):
    rest = flat_rest_like(np.nan_to_num(pts)) if rest is None else rest
    return fm.evaluate(pts, tris, rest, P, start, table, steps)


def test_spec_constants():
    assert fm.IOU_MIN == 0.70 and fm.AREA_RATIO_MAX == 0.40 and fm.MAX_STEPS == 12


def test_target_rectangle_itself_succeeds():
    pts, tris = rect_mesh(RECT)
    r = evaluate(pts, tris)
    assert r["iou"] == pytest.approx(1.0, abs=0.01)
    assert r["area_ratio"] < 0.40
    assert r["success"]


def test_shifted_rectangle_has_the_expected_iou():
    dx = 0.25 * RECT.width
    pts, tris = rect_mesh(fs.Rect(RECT.xmin + dx, RECT.xmax + dx, RECT.ymin, RECT.ymax))
    r = evaluate(pts, tris)
    expected = (RECT.width - dx) / (RECT.width + dx)  # 0.6
    assert r["iou"] == pytest.approx(expected, abs=0.01)
    assert not r["iou_ok"] and not r["success"]


def test_overlapping_layers_count_once():
    """Two identical stacked layers (a folded shirt) cover the same footprint as one (union, not even-odd)."""
    pts, tris = rect_mesh(RECT)
    two = np.vstack([pts, pts + [0, 0, 0.002]])
    tris2 = np.vstack([tris, tris + len(pts)])
    r1 = evaluate(pts, tris)
    r2 = evaluate(two, tris2, rest=np.vstack([flat_rest_like(pts)] * 2))
    assert r2["footprint_area_m2"] == pytest.approx(r1["footprint_area_m2"], rel=1e-9)
    assert r2["iou"] == pytest.approx(1.0, abs=0.01)


def test_unfolded_shirt_fails_the_area_bar():
    pts, tris = flat_mesh()
    r = evaluate(pts, tris)
    assert r["area_ratio"] == pytest.approx(1.0, abs=0.01)
    assert not r["area_ok"] and not r["success"]


def test_vertex_off_the_table_fails():
    pts, tris = rect_mesh(RECT)
    r = evaluate(pts, tris, table=(-0.5, 0.5, -0.4, 0.2))  # table ends below the collar line
    assert r["vertices_off_table"] > 0 and not r["on_table_ok"] and not r["success"]
    fallen = pts.copy()
    fallen[0, 2] = -0.02
    r2 = evaluate(fallen, tris)
    assert r2["vertices_off_table"] == 1 and not r2["success"]


def test_more_than_twelve_steps_fails():
    pts, tris = rect_mesh(RECT)
    assert evaluate(pts, tris, steps=12)["success"]
    r = evaluate(pts, tris, steps=13)
    assert not r["steps_ok"] and not r["success"]


def test_non_finite_state_fails():
    pts, tris = rect_mesh(RECT)
    bad = pts.copy()
    bad[3, 0] = np.nan
    r = evaluate(bad, tris)
    assert not r["finite"] and not r["success"]


def test_scored_in_the_starting_frame():
    """Moving and turning both the result and the start pose leaves the score unchanged."""
    pts, tris = rect_mesh(RECT)
    x, y, yaw = 0.03, -0.015, math.radians(7.0)
    c, s = math.cos(yaw), math.sin(yaw)
    moved = pts.copy()
    moved[:, 0] = x + c * pts[:, 0] - s * pts[:, 1]
    moved[:, 1] = y + s * pts[:, 0] + c * pts[:, 1]
    r0 = evaluate(pts, tris)
    r1 = evaluate(moved, tris, start=fm.Pose2D(x, y, yaw), rest=flat_rest_like(pts))
    assert r1["iou"] == pytest.approx(r0["iou"], abs=0.01)
    # scored in the world frame instead, the turned result no longer matches
    r_wrong = evaluate(moved, tris, rest=flat_rest_like(pts))
    assert r_wrong["iou"] < r1["iou"] - 0.05


def test_raster_union_of_triangles():
    pts = np.array([[0, 0], [0.01, 0], [0, 0.01], [0.01, 0.01]], dtype=float)
    tris = np.array([[0, 1, 3], [0, 3, 2]])
    m = fm.raster(pts, tris, (0.0, 0.0), (10, 10), 0.001)
    assert m.sum() == pytest.approx(100, abs=10)


def test_exploded_cloth_is_scored_on_a_bounded_raster():
    """A finite but exploded state (a vertex 1 km away) must fail without a raster sized by its bounding box.

    On 2 Dec 2026 the sweep's `stretch_elastic` candidate exploded; the 1 mm raster grew with the cloth's
    bounding box (tens to hundreds of GB per worker) and swapped the machine to a halt. The grid now covers
    the table, the flat footprint and the target only, so the raster stays a few MB whatever the cloth does.
    """
    import tracemalloc

    pts, tris = rect_mesh(RECT)
    pts = pts.copy()
    pts[0] = [1000.0, 0.0, 0.003]  # finite, 1 km off the table
    tracemalloc.start()
    try:
        r = evaluate(pts, tris)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert not r["success"] and not r["on_table_ok"] and r["vertices_off_table"] == 1
    assert peak < 64 * 1024**2, f"raster peak {peak / 1024**2:.0f} MB"


def test_bounded_raster_scores_an_on_table_state_as_before():
    """The grid's lattice is anchored at multiples of the cell, so widening it to the table leaves every count unchanged."""
    pts, tris = rect_mesh(fs.Rect(RECT.xmin + 0.01, RECT.xmax + 0.01, RECT.ymin - 0.02, RECT.ymax - 0.02))
    rest = flat_rest_like(pts)
    local = pts[:, :2]
    origin, shape = fm._grid_for(local, rest[:, :2], RECT.polygon(), cell=fm.MetricParams().cell)
    fold = fm.raster(local, tris, origin, shape, fm.MetricParams().cell)
    target = fm.rect_mask(RECT, origin, shape, fm.MetricParams().cell)
    iou_old = np.logical_and(fold, target).sum() / np.logical_or(fold, target).sum()
    r = evaluate(pts, tris, rest=rest)
    assert r["iou"] == iou_old
    assert r["footprint_area_m2"] == fold.sum() * fm.MetricParams().cell ** 2
