"""Layer profiles from cloth meshes (training/sensors/layers.py): synthetic sheets, folds and stacks."""

from __future__ import annotations

import numpy as np
import pytest

from training.kinematics import grasp as kgrasp
from training.sensors import layers
from training.sensors.layers import JawFrame, profile_from_mesh, segment_crossings
from training.sensors.state import GraspState, GraspClass

FR = JawFrame()


def sheet(origin, u, v, nu=6, nv=6):
    """A flat rectangle origin + a u + b v (a, b in [0, 1]) as a triangle mesh."""
    a, b = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1), indexing="ij")
    x = np.asarray(origin) + a.ravel()[:, None] * np.asarray(u) + b.ravel()[:, None] * np.asarray(v)
    idx = np.arange((nu + 1) * (nv + 1)).reshape(nu + 1, nv + 1)
    t = []
    for i in range(nu):
        for j in range(nv):
            p, q, r, s = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
            t += [(p, q, r), (p, r, s)]
    return x, np.array(t)


def merge(*meshes):
    xs, ts, off = [], [], 0
    for x, t in meshes:
        xs.append(x)
        ts.append(t + off)
        off += len(x)
    return np.vstack(xs), np.vstack(ts)


def across(x_plane, depth_lo_mm=-10.0, depth_hi_mm=30.0, nu=5, nv=7):
    """A sheet across the pad (normal to the closing axis), from depth_lo to depth_hi behind the fingertip."""
    z_hi, z_lo = FR.tip_z - depth_lo_mm / 1e3, FR.tip_z - depth_hi_mm / 1e3
    return sheet((x_plane, -0.02, z_lo), (0, 0.04, 0), (0, 0, z_hi - z_lo), nu, nv)


def flat(z_plane, x_lo=-0.02, x_hi=0.06):
    """A horizontal sheet (in the TCP frame of a top-down grasp) across the jaw opening."""
    return sheet((x_lo, -0.02, z_plane), (x_hi - x_lo, 0, 0), (0, 0.04, 0), 9, 5)


def test_frame_matches_the_attachment_grasp_volume():
    from training.cloth.grasp import JawVolume
    v = JawVolume()
    assert v.lo == pytest.approx((FR.grip_face_x, -FR.half_y, FR.volume_z[0]))
    assert v.hi == pytest.approx((FR.open_x, FR.half_y, FR.volume_z[1]))
    assert v.tip_below_tcp == pytest.approx(FR.tip_z)


def test_scoop_one_sheet_across_the_pad():
    p = profile_from_mesh(*across(0.005), "scoop")
    assert p.counts.shape == (8, 4) and np.all(p.counts == 1)
    assert GraspState(p, "scoop").true_class == GraspClass.ONE


def test_scoop_sheet_reaching_8_mm():
    p = profile_from_mesh(*across(0.005, depth_hi_mm=8.0), "scoop")
    assert np.all(p.counts[:3] == 1) and np.all(p.counts[3:] == 0)
    assert p.insertion_mm == pytest.approx(7.5)


def test_scoop_stack_of_two():
    p = profile_from_mesh(*merge(across(0.002), across(0.010)), "scoop")
    assert np.all(p.counts == 2)
    assert GraspState(p, "scoop").true_class == GraspClass.SEVERAL


def test_scoop_sheet_folded_at_15_mm():
    arm1 = across(0.002, depth_hi_mm=15.0)
    arm2 = across(0.012, depth_hi_mm=15.0)
    z = FR.tip_z - 0.015
    crest = sheet((0.002, -0.02, z), (0.010, 0, 0), (0, 0.04, 0), 2, 5)   # parallel to the rays: no crossing
    p = profile_from_mesh(*merge(arm1, arm2, crest), "scoop")
    assert np.all(p.counts[:6] == 2) and np.all(p.counts[6:] == 0)


def test_rays_on_mesh_edges_still_count_once():
    # mesh vertices exactly on the ray grid: y at the cell centres, z at the strip centres
    ys = np.r_[-0.02, (np.arange(4) + 0.5) * 0.005 - 0.01, 0.02]
    zs = np.r_[FR.tip_z + 0.01, FR.tip_z - (np.arange(8) + 0.5) * 0.0025, FR.tip_z - 0.03]
    yy, zz = np.meshgrid(ys, zs, indexing="ij")
    x = np.column_stack([np.full(yy.size, 0.004), yy.ravel(), zz.ravel()])
    idx = np.arange(yy.size).reshape(yy.shape)
    t = []
    for i in range(yy.shape[0] - 1):
        for j in range(yy.shape[1] - 1):
            a, b, c, d = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
            t += [(a, b, c), (a, c, d)]
    p = profile_from_mesh(x, np.array(t), "scoop")
    assert np.all(p.counts == 1)


def test_top_down_flat_sheet_folds_into_two_layers():
    p = profile_from_mesh(*flat(0.006), "top_down")
    assert np.all(p.counts == 2)     # gathered width 51.7 mm folds 25.9 mm deep, more than the 20 mm pad
    assert GraspState(p, "top_down").true_class == GraspClass.ONE


def test_top_down_narrow_sheet_folds_shallow():
    p = profile_from_mesh(*flat(0.006, x_hi=FR.grip_face_x + 0.010), "top_down")
    # two of twelve rays (4.31 mm each) see it: 8.6 mm gathered, a fold 4.3 mm deep
    assert np.all(p.counts[:2] == 2) and np.all(p.counts[2:] == 0)


def test_top_down_two_sheets():
    p = profile_from_mesh(*merge(flat(0.004), flat(0.008)), "top_down")
    assert np.all(p.counts == 4)
    assert GraspState(p, "top_down").true_class == GraspClass.SEVERAL


def test_top_down_sheet_outside_the_jaw_volume_is_not_caught():
    p = profile_from_mesh(*flat(0.020), "top_down")
    assert p.max_layers == 0
    assert GraspState(p, "top_down").true_class == GraspClass.EMPTY


def test_world_mesh_through_the_tcp_transform():
    """The caller passes (x - p) @ R, as training.cloth.grasp.caught_vertices computes it."""
    r = kgrasp.top_down(0.7)
    np.testing.assert_allclose(r[:, 2], [0, 0, -1], atol=1e-12)
    xw, t = sheet((-0.1, -0.1, 0.002), (0.2, 0, 0), (0, 0.2, 0), 20, 20)   # a sheet 2 mm above the table
    tcp = np.array([0.03, -0.01, 0.002 + 0.006])
    p = profile_from_mesh((xw - tcp) @ r, t, "top_down")
    assert np.all(p.counts == 2)


def test_only_triangles_with_a_held_vertex_count():
    a, b = across(0.002), across(0.010)
    x, t = merge(a, b)
    assert np.all(profile_from_mesh(x, t, "scoop").counts == 2)
    held_top = np.arange(len(a[0]))                       # the attachment holds only the first sheet
    assert np.all(profile_from_mesh(x, t, "scoop", caught=held_top).counts == 1)
    missed = np.zeros(0, dtype=int)                       # a miss: nothing held, cloth still between the jaws
    assert profile_from_mesh(x, t, "scoop", caught=missed).max_layers == 0
    with pytest.raises(ValueError):
        profile_from_mesh(x, t, "scoop", caught=np.array([len(x)]))


def test_chunking_does_not_change_counts():
    rng = np.random.default_rng(0)
    tri = rng.uniform(-0.03, 0.03, size=(500, 3, 3))
    p0 = rng.uniform(-0.03, 0.03, size=(40, 3))
    p1 = p0 + rng.uniform(-0.05, 0.05, size=(40, 3))
    np.testing.assert_array_equal(segment_crossings(p0, p1, tri, budget=7), segment_crossings(p0, p1, tri))


def test_bad_meshes():
    x, t = across(0.005)
    with pytest.raises(ValueError):
        profile_from_mesh(x, t + len(x), "scoop")
    with pytest.raises(ValueError):
        profile_from_mesh(x, t, "sideways")
    assert profile_from_mesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int), "scoop").max_layers == 0


def test_pair_budget_bounds_memory():
    assert layers.PAIR_BUDGET * 3 * 8 <= 16 * 2 ** 20
