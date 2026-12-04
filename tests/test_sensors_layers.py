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


# ---------------------------------------------------------------- when the profile is taken (decision 033, item 4)

def _grid_sheet(h, half=0.12, z=0.0008):
    """A flat square sheet of side 2 half at height z above the table (world frame), mesh spacing h."""
    n = int(round(2 * half / h))
    x, t = sheet((-half, -half, z), (2 * half, 0, 0), (0, 2 * half, 0), n, n)
    return x, t


def _neighbours(t, nv):
    nb = [set() for _ in range(nv)]
    for a, b, c in t:
        for u, v in ((a, b), (b, c), (c, a)):
            nb[int(u)].add(int(v))
            nb[int(v)].add(int(u))
    return nb


def _attachment_close_and_lift(kind, h, lift=0.05):
    """Decision 028's close (independent set, gather) and a lift, applied to a flat sheet with the real grasp code.

    Returns the TCP-frame mesh when the caught set is chosen, after the close and after the lift, the triangles,
    the caught (in-volume) ids and the held ids. The lift is a hanging model: the held vertices keep their offsets
    in the gripper frame; every other vertex hangs straight down (world) from its nearest held vertex, as far
    below it as it lay from it on the table, never below the table, on its own side of the closing axis.
    """
    import types

    from training.cloth.grasp import Attachment, AttachmentGrasp, JawVolume

    xw, t = _grid_sheet(h)
    tip = kgrasp.FINGERTIP_PLANE_Z_F - kgrasp.TCP_FIXED_JAW[2]
    if kind == "top_down":
        r = kgrasp.top_down(0.3)
        p = np.array([0.003, -0.002, tip])                                  # fingertips on the table
    else:
        r = kgrasp.scoop(0.3, 0.6)
        p = np.array([0.003, -0.002, 0.0008]) - 0.005 * r[:, 0] - (tip - 0.004) * r[:, 2]
    local = (xw - p) @ r
    inside = np.where(JawVolume().contains(local))[0]
    held, off = AttachmentGrasp._independent(types.SimpleNamespace(_nbr=_neighbours(t, len(xw))), inside, local[inside])
    att = Attachment("g", vertices=held, offsets=off.copy(), offsets0=off.copy())
    AttachmentGrasp.set_closure(types.SimpleNamespace(held={"g": att}, mode="kinematic"), "g", 1.0)
    closed = local.copy()
    closed[held] = att.offsets
    up = np.array([0.0, 0.0, lift])
    held_w = p + up + att.offsets @ r.T
    xl = xw.copy()
    xl[held] = held_w
    free = np.setdiff1d(np.arange(len(xw)), held)
    d = np.linalg.norm(xw[free][:, None, :2] - xw[held][None, :, :2], axis=2)
    k = np.argmin(d, axis=1)
    side = np.sign((xw[free] - xw[held][k]) @ r[:, 0])
    drop = np.minimum(d[np.arange(len(free)), k], held_w[k, 2] - 0.0008)
    xl[free] = held_w[k] + np.outer(side * 0.0005, r[:, 0]) - np.outer(drop, [0.0, 0.0, 1.0])
    lifted = (xl - (p + up)) @ r
    return local, closed, lifted, t, inside, held


@pytest.mark.parametrize("h", [0.005, 0.010, 0.015])
@pytest.mark.parametrize("kind", ["top_down", "scoop"])
def test_one_sheet_reads_one_after_the_gather_and_the_lift(kind, h):
    """Decision 033, protocol item 4: the profile fixed when the caught set is chosen survives the close and the lift.

    The mesh after the gather and after the lift is not a picture of the cloth between the pads: read directly,
    a top-down pinch of one sheet gives SEVERAL after the gather and EMPTY after the lift, and a scoop's hanging
    cloth lies along the closing-axis rays. The snapshot reads ONE at both checks, and EMPTY once the grasp lets go.
    """
    local, closed, lifted, t, caught, held = _attachment_close_and_lift(kind, h)
    assert len(held) > 0
    snap = layers.snapshot_at_close(local, t, kind, caught)
    # the close check and the lift check both read the snapshot with what the attachment holds then (the same set
    # until a slip: decision 028 releases the patch as a unit)
    assert snap.state(held).true_class == GraspClass.ONE
    assert snap.state(np.zeros(0, dtype=int)).true_class == GraspClass.EMPTY        # a miss or a slip
    after_close = GraspState(profile_from_mesh(closed, t, kind, caught=held), kind).true_class
    after_lift = GraspState(profile_from_mesh(lifted, t, kind, caught=held), kind).true_class
    if kind == "top_down":
        assert after_close == GraspClass.SEVERAL and after_lift == GraspClass.EMPTY
    else:
        assert after_close == GraspClass.ONE and after_lift != GraspClass.ONE


def test_snapshot_on_the_garment_with_decision_028s_close():
    """The real flex scene and attachment grasp (kinematic, gathering): a pinch between the shirt's two layers holds
    one sheet, on the table two; the gathered mesh read directly overcounts the pinch between the layers."""
    import mujoco

    from training.cloth.grasp import AttachmentGrasp, JawVolume, caught_vertices, gripper_pose
    from training.cloth.scene import SceneConfig, build_scene, with_overrides
    from training.garment.randomize import nominal_garment

    mesh = nominal_garment(1.0).placed(0.0, 0.0, 0.0)
    sc = build_scene(mesh, with_overrides(SceneConfig(), attach="kinematic"))
    between = mesh.config.back_height + 0.5 * mesh.config.layer_gap
    for tip_height, expect in ((between, GraspClass.ONE), (0.0, GraspClass.SEVERAL)):
        sc.reset()
        sc.set_gripper("left", np.array([0.0, -0.08, tip_height + JawVolume().tip_below_tcp]), kgrasp.top_down(0.0))
        mujoco.mj_forward(sc.model, sc.data)
        p, r = gripper_pose(sc, "left")
        ids, _ = caught_vertices(sc, "left")
        snap = layers.snapshot_at_close((sc.positions() - p) @ r, mesh.triangles, "top_down", ids)
        g = AttachmentGrasp(sc, independent=True)
        att = g.close("left")
        g.set_closure("left", 1.0)
        g.before_step()                                    # writes the gathered positions (kinematic mode)
        mujoco.mj_forward(sc.model, sc.data)
        gathered = profile_from_mesh((sc.positions() - p) @ r, mesh.triangles, "top_down", caught=att.vertices)
        assert snap.state(att.vertices).true_class == expect
        assert gathered.max_layers > snap.profile.max_layers
        g.release("left")
        assert snap.state(g.held["left"].vertices).true_class == GraspClass.EMPTY


def test_crumpled_stacks_are_clipped_not_refused():
    from training.sensors.state import MAX_LAYERS
    stack = merge(*[across(0.001 + 0.0005 * i) for i in range(MAX_LAYERS + 6)])
    p = profile_from_mesh(*stack, "scoop")
    assert p.max_layers == MAX_LAYERS
    assert GraspState(p, "scoop").true_class == GraspClass.SEVERAL
