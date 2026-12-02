"""Sewn 3-D T-shirt mesh: counts, closed seams, openings, keypoints, layers and quality (decision 027)."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import pytest
from matplotlib.path import Path as MplPath

from training.garment import flat_shirt as fs
from training.garment import mesh as gm
from training.garment import tier1

CANDIDATES = fs.size_candidates()
TARGET = CANDIDATES["gildan_5000B_youth_XS"].params
SCALES = (0.9, 1.0, 1.1)


@lru_cache(maxsize=None)
def nominal(scale: float) -> gm.GarmentMesh:
    return gm.build_mesh(TARGET.scaled(scale))


def _directed_edges(tris: np.ndarray) -> np.ndarray:
    return np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])


def _edge_triangle_counts(tris: np.ndarray) -> dict[tuple[int, int], list[int]]:
    out: dict[tuple[int, int], list[int]] = {}
    for f, t in enumerate(tris):
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            out.setdefault((min(a, b), max(a, b)), []).append(f)
    return out


def _cyclic_equal(a: list[int], b: list[int]) -> bool:
    """Same closed loop, up to the start vertex and the direction."""
    if len(a) != len(b) or set(a) != set(b):
        return False
    i = b.index(a[0])
    rot = b[i:] + b[:i]
    rev = [rot[0]] + rot[1:][::-1]
    return a == rot or a == rev


@pytest.mark.parametrize("scale", SCALES)
def test_vertex_count_in_spec_range(scale: float) -> None:
    m = nominal(scale)
    assert 1000 <= m.n_vertices <= 2000, m.n_vertices
    # The edge length follows the size, so the count is the same at every scale.
    assert m.n_vertices == nominal(1.0).n_vertices
    assert math.isclose(m.edge_length, scale * nominal(1.0).edge_length, rel_tol=1e-9)


@pytest.mark.parametrize("scale", SCALES)
def test_sphere_with_four_openings(scale: float) -> None:
    """Closed at the seams, open at the hem, both sleeve openings and the collar: V - E + F = 2 - 4."""
    m = nominal(scale)
    st = gm.mesh_stats(m)
    assert st["euler_characteristic"] == -2
    loops = gm.boundary_loops(m.triangles)
    assert len(loops) == 4
    assert set(m.openings) == {"hem", "sleeve_right", "sleeve_left", "collar"}
    for name, loop in m.openings.items():
        assert any(_cyclic_equal(loop, lp) for lp in loops), name
    counts = _edge_triangle_counts(m.triangles)
    assert max(len(v) for v in counts.values()) == 2  # manifold
    boundary = {e for e, f in counts.items() if len(f) == 1}
    opening_edges = {
        (min(a, b), max(a, b)) for loop in m.openings.values() for a, b in zip(loop, loop[1:] + loop[:1])
    }
    assert boundary == opening_edges


@pytest.mark.parametrize("scale", SCALES)
def test_seams_are_closed_and_not_duplicated(scale: float) -> None:
    m = nominal(scale)
    counts = _edge_triangle_counts(m.triangles)
    assert set(m.seams) == set(gm.SEAM_NAMES) and len(m.seams) == 8
    for name, chain in m.seams.items():
        assert len(chain) >= 2
        for a, b in zip(chain, chain[1:]):
            faces = counts[(min(a, b), max(a, b))]
            assert len(faces) == 2, (name, a, b)
            assert sorted(m.triangle_panel[faces].tolist()) == [gm.FRONT, gm.BACK], (name, a, b)
        assert (m.vertex_panel[chain] == gm.SEAM).all()
    # No two vertices at the same place: seams share their vertices instead of duplicating them.
    d = np.linalg.norm(m.rest[:, None, :] - m.rest[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    assert d.min() > 0.2 * m.edge_length
    # Each panel's (x, y) outline vertices on the seams appear once in the whole mesh.
    seam_xy = m.rest[m.vertex_panel == gm.SEAM, :2]
    assert len(np.unique(np.round(seam_xy, 12), axis=0)) == len(seam_xy)


def _distance_to_seam_lines(p: fs.ShirtParams, xy: np.ndarray) -> np.ndarray:
    """(x, y) distance to the nearest seam line, the straight segments between flat_shirt keypoints (mesh.SEGMENTS)."""
    k = fs.keypoints(p)
    out = np.full(len(xy), np.inf)
    for _, a, b, kind in gm.SEGMENTS:
        if kind != "seam":
            continue
        pa, pb = k[a], k[b]
        t = np.clip(((xy - pa) @ (pb - pa)) / float((pb - pa) @ (pb - pa)), 0.0, 1.0)
        out = np.minimum(out, np.linalg.norm(xy - (pa + t[:, None] * (pb - pa)), axis=1))
    return out


@pytest.mark.parametrize("scale", SCALES)
def test_coincident_vertices_are_front_back_twins_off_the_seams(scale: float) -> None:
    """Vertices that share an (x, y) are a front vertex over its back twin, and never on a seam line.

    A seam left unsewn would put a front copy over a back copy ON a seam line; the
    3-D distance check above cannot see that (the copies are a layer gap apart).
    The seam lines come from flat_shirt's keypoints, not from the mesh's labels.
    """
    m = nominal(scale)
    xy = m.rest[:, :2]
    on_seam = _distance_to_seam_lines(m.params, xy) < 1e-9
    # Every vertex on a seam line is one shared seam vertex, and every seam vertex is on a seam line.
    np.testing.assert_array_equal(on_seam, m.vertex_panel == gm.SEAM)
    _, group, size = np.unique(np.round(xy, 9), axis=0, return_inverse=True, return_counts=True)
    group = group.ravel()
    assert size.max() == 2
    paired = size[group] == 2
    assert not (paired & on_seam).any()
    for g in np.where(size == 2)[0]:
        a, b = np.where(group == g)[0]
        f, bk = (a, b) if m.vertex_panel[a] == gm.FRONT else (b, a)
        assert (m.vertex_panel[f], m.vertex_panel[bk]) == (gm.FRONT, gm.BACK), (a, b)
        assert math.isclose(m.rest[f, 2] - m.rest[bk, 2], m.config.layer_gap, abs_tol=1e-12)
    # Every front vertex has its back twin; the only unpaired back vertices are the
    # band between the necklines, which lies inside the front panel's neck opening.
    assert paired[m.vertex_panel == gm.FRONT].all()
    lone_back = np.where((m.vertex_panel == gm.BACK) & ~paired)[0]
    front_outline = fs.outline(m.params, "front")
    inside_front = MplPath(front_outline).contains_points(xy[lone_back])
    assert not inside_front.any()


@pytest.mark.parametrize("scale", SCALES)
def test_outward_orientation(scale: float) -> None:
    """Front triangles face up, back triangles face down, every interior edge is walked once each way."""
    m = nominal(scale)
    p = m.rest
    n = np.cross(p[m.triangles[:, 1]] - p[m.triangles[:, 0]], p[m.triangles[:, 2]] - p[m.triangles[:, 0]])
    assert (n[m.triangle_panel == gm.FRONT, 2] > 0).all()
    assert (n[m.triangle_panel == gm.BACK, 2] < 0).all()
    directed = _directed_edges(m.triangles)
    assert len({tuple(e) for e in directed.tolist()}) == len(directed)


@pytest.mark.parametrize("scale", SCALES)
def test_layers_stacked_with_the_stated_gap(scale: float) -> None:
    m = nominal(scale)
    c = m.config
    z = m.rest[:, 2]
    np.testing.assert_allclose(z[m.vertex_panel == gm.FRONT], c.back_height + c.layer_gap)
    np.testing.assert_allclose(z[m.vertex_panel == gm.BACK], c.back_height)
    np.testing.assert_allclose(z[m.vertex_panel == gm.SEAM], c.back_height + c.layer_gap / 2)
    assert (c.layer_gap, c.back_height) == (0.005, 0.002)
    np.testing.assert_array_equal(m.initial, m.rest)
    # The back panel is the footprint, the front panel the front outline (flat_shirt).
    for panel, outline in ((gm.FRONT, "front"), (gm.BACK, "footprint")):
        t = m.triangles[m.triangle_panel == panel]
        a = m.rest[t[:, 1], :2] - m.rest[t[:, 0], :2]
        b = m.rest[t[:, 2], :2] - m.rest[t[:, 0], :2]
        area = 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum()
        assert math.isclose(area, fs.polygon_area(fs.outline(m.params, outline)), rel_tol=0.02)


@pytest.mark.parametrize("scale", SCALES)
def test_keypoints_at_flat_shirt_keypoints(scale: float) -> None:
    m = nominal(scale)
    k = fs.keypoints(m.params)
    assert set(m.keypoints) == set(k)
    assert set(fs.FOLD_KEYPOINTS) <= set(m.keypoints)
    for name, ids in m.keypoints.items():
        for side in ("front", "back"):
            i = ids[side]
            if i is None:
                continue
            err = np.linalg.norm(m.rest[i, :2] - k[name])
            assert err <= m.edge_length, (name, side, err)
            assert err < 1e-9, (name, side, err)  # in fact exact
        f, b = ids["front"], ids["back"]
        if name in ("collar_back",):
            assert f is None and m.vertex_panel[b] == gm.BACK  # in the front panel's neck opening
        elif name in ("sleeve_tip_left", "sleeve_tip_right", "hem_centre", "collar_front"):
            assert f != b and m.vertex_panel[f] == gm.FRONT and m.vertex_panel[b] == gm.BACK
            np.testing.assert_array_equal(m.rest[f, :2], m.rest[b, :2])  # the back twin lies straight below
        else:  # hps, shoulder, sleeve hem corners, armpit, hem corner: on a seam, one shared vertex
            assert f == b and m.vertex_panel[f] == gm.SEAM, name
    # The keypoint vertices sit on the right outline chains.
    assert m.keypoints["sleeve_tip_right"]["front"] in m.openings["sleeve_right"]
    assert m.keypoints["sleeve_tip_right"]["back"] in m.openings["sleeve_right"]
    assert m.keypoints["hem_centre"]["back"] in m.openings["hem"]
    assert m.keypoints["collar_back"]["back"] in m.openings["collar"]
    assert m.keypoints["armpit_left"]["front"] == m.seams["side_left"][0] == m.seams["underarm_left"][-1]
    assert m.keypoints["shoulder_right"]["front"] == m.seams["shoulder_right"][0] == m.seams["sleeve_top_right"][-1]


@pytest.mark.parametrize("scale", SCALES)
def test_near_uniform_edges_and_good_triangles(scale: float) -> None:
    m = nominal(scale)
    st = gm.mesh_stats(m)
    h = m.edge_length
    lo, mean, hi = (st["edge_length_m"][k] for k in ("min", "mean", "max"))
    assert 0.6 * h <= lo and 0.9 * h <= mean <= 1.15 * h and hi <= 1.6 * h, (lo / h, mean / h, hi / h)
    assert st["min_angle_deg"]["min"] >= 30.0
    assert st["radius_ratio"]["mean"] >= 0.97
    assert st["radius_ratio"]["min"] >= 0.6


@pytest.mark.parametrize("name", sorted(CANDIDATES))
def test_every_size_candidate_meshes(name: str) -> None:
    m = gm.build_mesh(CANDIDATES[name].params)
    st = gm.mesh_stats(m)
    assert 1000 <= st["n_vertices"] <= 2000
    assert st["euler_characteristic"] == -2 and st["n_boundary_loops"] == 4
    assert st["min_angle_deg"]["min"] >= 30.0


def test_build_is_deterministic() -> None:
    a = gm.build_mesh(TARGET)
    b = gm.build_mesh(TARGET)
    np.testing.assert_array_equal(a.rest, b.rest)
    np.testing.assert_array_equal(a.triangles, b.triangles)
    assert a.keypoints == b.keypoints and a.seams == b.seams and a.openings == b.openings


def test_placed_is_rigid_and_matches_tier1_frame() -> None:
    m = nominal(1.0)
    q = m.placed(0.03, -0.05, math.radians(12.0), table_z=0.7)
    np.testing.assert_allclose(q.rest_edge_lengths(), m.rest_edge_lengths(), atol=1e-12)
    np.testing.assert_allclose(q.rest[:, 2], m.rest[:, 2] + 0.7)
    for name, ids in m.keypoints.items():
        if ids["front"] is None:
            continue
        expect = tier1.shirt_to_zone(m.rest[ids["front"], :2], 0.03, -0.05, math.radians(12.0))[0]
        np.testing.assert_allclose(q.rest[ids["front"], :2], expect, atol=1e-12)
    assert q.meta["placement"]["table_z"] == 0.7
    assert "placement" not in m.meta


def test_rejects_bad_inputs() -> None:
    from dataclasses import replace

    with pytest.raises(ValueError):
        gm.build_mesh(replace(TARGET, back_collar_depth=TARGET.collar_depth))
    with pytest.raises(ValueError):
        gm.build_mesh(TARGET, gm.MeshConfig(target_vertices=10))
    with pytest.raises(ValueError):
        gm.build_mesh(TARGET, gm.MeshConfig(layer_gap=0.0))
    with pytest.raises(ValueError):
        gm.build_mesh(TARGET, edge_length=-1.0)
