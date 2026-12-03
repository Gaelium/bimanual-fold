"""Attachment grasp: attach, carry, release, layer selection, miss and slip (training/cloth/grasp.py, decision 028)."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from training.cloth.grasp import AttachmentGrasp, GraspNoise, JawVolume, caught_vertices
from training.cloth.scene import SceneConfig, build_scene, with_overrides
from training.garment.mesh import BACK, FRONT
from training.garment.randomize import nominal_garment
from training.kinematics import grasp as kgrasp


@pytest.fixture(scope="module")
def mesh():
    return nominal_garment(1.0).placed(0.0, 0.0, 0.0)


@pytest.fixture(scope="module", params=["connect", "kinematic"])
def scene(request, mesh):
    return build_scene(mesh, with_overrides(SceneConfig(), attach=request.param))


def put_gripper(scene, xy, tip_height, yaw=0.0):
    tcp_z = tip_height + JawVolume().tip_below_tcp
    scene.set_gripper("left", np.array([xy[0], xy[1], tcp_z]), kgrasp.top_down(yaw))


def interior_point(mesh):
    """A point well inside the body (front and back layers both present)."""
    return np.array([0.0, -0.08])


def test_jaw_volume_matches_the_stock_jaw():
    v = JawVolume()
    tcp = np.asarray(kgrasp.TCP_FIXED_JAW)
    assert v.lo[0] + tcp[0] == pytest.approx(kgrasp.FIXED_GRIP_FACE_X_F)
    assert v.hi[1] - v.lo[1] == pytest.approx(0.024)  # the fin's width (URDF box 0.024)
    assert v.hi[2] + tcp[2] == pytest.approx(kgrasp.FINGERTIP_PLANE_Z_F + 0.001)
    assert v.tip_below_tcp == pytest.approx(0.011)


def test_layer_selection_is_geometric(scene, mesh):
    """Fingertips on the table catch both layers; fingertips between the layers catch only the top (front) layer."""
    scene.reset()
    xy = interior_point(mesh)
    put_gripper(scene, xy, 0.0)
    mujoco.mj_forward(scene.model, scene.data)
    ids, _ = caught_vertices(scene, "left")
    panels = set(mesh.vertex_panel[ids].tolist())
    assert FRONT in panels and BACK in panels
    gap_mid = mesh.config.back_height + 0.5 * mesh.config.layer_gap  # between the back (2 mm) and front (7 mm) layers
    put_gripper(scene, xy, gap_mid)
    mujoco.mj_forward(scene.model, scene.data)
    ids2, _ = caught_vertices(scene, "left")
    assert len(ids2) > 0 and set(mesh.vertex_panel[ids2].tolist()) == {FRONT}


def test_attach_carry_release(scene, mesh):
    scene.reset()
    m, d = scene.model, scene.data
    xy = interior_point(mesh)
    put_gripper(scene, xy, 0.0)
    mujoco.mj_forward(m, d)
    g = AttachmentGrasp(scene, GraspNoise())
    att = g.close("left")
    assert att.held and not att.missed
    if scene.config.attach == "connect":
        assert all(d.eq_active[e] for e in att.slots)
        assert all(m.eq_obj2id[e] == scene.vert_body[v] for e, v in zip(att.slots, att.vertices))
    # lift 5 cm over 0.25 s: held vertices follow
    p0 = d.mocap_pos[scene.gripper_mocap["left"]].copy()
    steps = int(0.25 / m.opt.timestep)
    prev = None
    for k in range(1, steps + 1):
        p = p0 + np.array([0, 0, 0.05 * k / steps])
        prev = {"left": (d.mocap_pos[scene.gripper_mocap["left"]].copy(), kgrasp.top_down(0.0))}
        scene.set_gripper("left", p, kgrasp.top_down(0.0))
        g.before_step(prev)
        mujoco.mj_step(m, d)
    for _ in range(int(0.1 / m.opt.timestep)):
        g.before_step({"left": (d.mocap_pos[scene.gripper_mocap["left"]].copy(), kgrasp.top_down(0.0))})
        mujoco.mj_step(m, d)
    x = scene.positions()
    assert x[att.vertices, 2].mean() > 0.04
    g.release("left")
    assert not g.held["left"].held
    if scene.config.attach == "connect":
        assert not any(d.eq_active[e] for e in att.slots)
    for _ in range(int(0.4 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    assert scene.positions()[att.vertices, 2].max() < 0.02  # dropped back onto the shirt


def test_miss_and_slip(scene, mesh):
    scene.reset()
    put_gripper(scene, interior_point(mesh), 0.0)
    mujoco.mj_forward(scene.model, scene.data)
    miss = AttachmentGrasp(scene, GraspNoise(p_miss=1.0), np.random.default_rng(0)).close("left")
    assert miss.missed and not miss.held
    g = AttachmentGrasp(scene, GraspNoise(p_slip=1.0), np.random.default_rng(0))
    att = g.close("left")
    assert att.held and att.slip_at is not None
    assert not g.maybe_slip("left", att.slip_at - 1e-6)
    assert g.maybe_slip("left", att.slip_at)
    assert not g.held["left"].held
    assert any(e["event"] == "slip" for e in g.log)
    g.release("left")


def test_closing_gathers_the_cloth_into_the_gap(scene, mesh):
    scene.reset()
    put_gripper(scene, interior_point(mesh), 0.0)
    mujoco.mj_forward(scene.model, scene.data)
    g = AttachmentGrasp(scene)
    att = g.close("left")
    assert np.abs(att.offsets[:, 0]).max() > 0.005
    g.set_closure("left", 1.0)
    assert np.abs(g.held["left"].offsets[:, 0]).max() == 0.0
    assert np.allclose(g.held["left"].offsets[:, 1:], att.offsets0[:, 1:])
    if scene.config.attach == "connect":
        assert np.allclose(scene.model.eq_data[att.slots, 0], 0.0)
    g.release("left")


def test_slots_overflow_keeps_the_nearest(mesh):
    sc = build_scene(mesh, with_overrides(SceneConfig(), attach_slots=2))
    put_gripper(sc, interior_point(mesh), 0.0)
    mujoco.mj_forward(sc.model, sc.data)
    att = AttachmentGrasp(sc).close("left")
    assert len(att.vertices) == 2 and att.overflow > 0


def test_gathering_grasp_holds_no_two_neighbours(mesh):
    """Gathering two vertices joined by an inextensible edge onto one line is infeasible; the grasp keeps an independent set."""
    sc = build_scene(mesh, SceneConfig())
    put_gripper(sc, interior_point(mesh), 0.0)
    mujoco.mj_forward(sc.model, sc.data)
    all_ids, _ = caught_vertices(sc, "left")
    att = AttachmentGrasp(sc, independent=True).close("left")
    held = set(att.vertices.tolist())
    assert 0 < len(held) < len(all_ids)
    edges = {tuple(e) for e in mesh.edges().tolist()}
    assert not any((a, b) in edges or (b, a) in edges for a in held for b in held if a < b)
    # the vertex nearest the approach axis is always kept
    _, off = caught_vertices(sc, "left")
    nearest = int(all_ids[np.argmin(np.linalg.norm(off[:, :2], axis=1))])
    assert nearest in held
