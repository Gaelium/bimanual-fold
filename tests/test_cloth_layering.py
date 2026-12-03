"""Layering test: shell overlap and piercing edges (training/cloth/layering.py, decision 028)."""

from __future__ import annotations

import numpy as np
import pytest

from training.cloth import layering, priors


def two_sheets(gap: float, n: int = 6, h: float = 0.02, shift: tuple[float, float] = (0.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
    """Two separate flat grids, the second `gap` above the first (and shifted in x, y)."""
    pts, tris = [], []
    for layer in range(2):
        base = len(pts)
        for j in range(n + 1):
            for i in range(n + 1):
                pts.append([i * h + (shift[0] if layer else 0), j * h + (shift[1] if layer else 0), layer * gap])
        for j in range(n):
            for i in range(n):
                a = base + j * (n + 1) + i
                tris += [[a, a + 1, a + n + 2], [a, a + n + 2, a + n + 1]]
    return np.array(pts, dtype=float), np.array(tris)


def test_default_tau_is_the_thickness_prior():
    pts, tris = two_sheets(0.002)
    assert layering.inside_other_layer(pts, tris)["tau_m"] == priors.nominal("thickness")


def test_separated_layers_are_not_inside():
    pts, tris = two_sheets(0.002, shift=(0.007, 0.004))
    r = layering.inside_other_layer(pts, tris)
    assert r["fraction"] == 0.0 and r["piercing_edges"] == 0
    assert r["min_distance_m"] == pytest.approx(0.002, abs=1e-9)


def test_layers_closer_than_the_shell_are_inside():
    pts, tris = two_sheets(0.0004, shift=(0.007, 0.004))
    r = layering.inside_other_layer(pts, tris)
    assert r["shell_fraction"] > 0.5
    assert r["fraction"] >= r["shell_fraction"]


def test_a_vertex_pushed_through_the_other_layer_pierces():
    pts, tris = two_sheets(0.003, shift=(0.007, 0.004))
    n_layer = len(pts) // 2
    v = n_layer + 3 * 7 + 3  # an interior vertex of the upper sheet
    pts[v, 2] = -0.003  # now 3 mm below the lower sheet: its edges cross the lower sheet
    r = layering.inside_other_layer(pts, tris)
    assert r["piercing_edges"] > 0
    assert r["flags"][v]
    # the moved vertex is 3 mm from the lower sheet, outside its shell: only the piercing test flags it
    assert r["pierce_fraction"] > 0


def test_own_neighbourhood_is_ignored():
    """A single sheet folded nowhere has nothing inside another layer, however fine the mesh."""
    pts, tris = two_sheets(0.002, n=8, h=0.002)
    one = pts[: len(pts) // 2]
    tri1 = tris[: len(tris) // 2]
    r = layering.inside_other_layer(one, tri1)
    assert r["fraction"] == 0.0


def test_point_triangle_distance_regions():
    a, b, c = np.array([[0.0, 0, 0]]), np.array([[1.0, 0, 0]]), np.array([[0.0, 1, 0]])
    pts = np.array([[0.2, 0.2, 0.5], [-1, -1, 0], [2, 0, 0], [0.5, -1, 0], [1, 1, 0]])
    d = layering._point_triangle_distance(pts, np.repeat(a, 5, 0), np.repeat(b, 5, 0), np.repeat(c, 5, 0))
    assert d == pytest.approx([0.5, np.sqrt(2), 1.0, 1.0, np.sqrt(0.5)])


def _layered_and_pierced() -> tuple[np.ndarray, np.ndarray]:
    """Two sheets inside each other's shell, and one vertex pushed through: shell and piercing flags both set."""
    pts, tris = two_sheets(0.0004, shift=(0.007, 0.004))
    pts[len(pts) // 2 + 3 * 7 + 3, 2] = -0.003
    return pts, tris


def test_exploded_state_is_tested_in_bounded_memory():
    """One vertex 1 km away makes its triangles huge, so every vertex and edge is a candidate of every triangle.

    On 2 Dec 2026 an exploding cloth sized the metric's raster and swapped the machine to a halt; the same state
    here made the candidate pairs grow with vertices x triangles (201 MB on this 338-vertex mesh, about 4 GB on
    the garment). The pairs are now tested in chunks of a fixed size, so memory has a constant bound.
    """
    import tracemalloc

    pts, tris = two_sheets(0.002, n=12, shift=(0.007, 0.004))
    pts[0] = [1000.0, 0.0, 0.0]
    tracemalloc.start()
    try:
        r = layering.inside_other_layer(pts, tris)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert 0.0 < r["fraction"] < 1.0
    assert peak < 64 * 1024**2, f"layering peak {peak / 1024**2:.0f} MB"


@pytest.mark.parametrize("budget", [1, 7, 500])
def test_chunked_candidate_pairs_give_the_same_answer(monkeypatch, budget):
    """Testing the candidate pairs in chunks changes nothing: flags, fractions, counts and the minimum distance."""
    pts, tris = _layered_and_pierced()
    whole = layering.inside_other_layer(pts, tris)
    assert whole["shell_fraction"] > 0 and whole["piercing_edges"] > 0
    monkeypatch.setattr(layering, "PAIR_BUDGET", budget)
    r = layering.inside_other_layer(pts, tris)
    assert np.array_equal(r.pop("flags"), whole.pop("flags"))
    assert r == whole
