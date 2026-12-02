"""Flex scene builder: structure, bending repairs, settle, priors snapshot (training/cloth/scene.py, decision 028)."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from training.cloth import bending, priors
from training.cloth.scene import GRIPPERS, SceneConfig, build_scene, scene_xml, with_overrides
from training.garment.mesh import BACK, FRONT
from training.garment.randomize import nominal_garment


@pytest.fixture(scope="module")
def mesh():
    return nominal_garment(1.0).placed(0.0, 0.0, 0.0)


@pytest.fixture(scope="module")
def scene(mesh):
    return build_scene(mesh, SceneConfig())


def test_priors_snapshot_matches_decision_026_when_present():
    assert priors.check_against_material_priors() == []


def test_young_follows_decision_026_mapping():
    y = priors.young_from_bending(2.513e-6, 9.19e-4, 0.45)
    assert y == pytest.approx(2 * 1.45 * 2.513e-6 / (0.125 * 9.19e-4**3))
    assert priors.bending_from_young(y, 9.19e-4, 0.45) == pytest.approx(2.513e-6)
    assert SceneConfig().young_pa == pytest.approx(priors.NOMINAL_YOUNG)


def test_structure(scene, mesh):
    m = scene.model
    assert m.nflex == 1 and int(m.flex_vertnum[0]) == mesh.n_vertices
    spheres = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
    assert len(spheres) == mesh.n_vertices
    assert set(m.geom_bodyid[spheres]) == set(scene.vert_body.tolist())
    # flex triangles collide only with the spheres; no flex self-collision; table has priority
    assert m.flex_contype[0] == 0 and m.flex_conaffinity[0] == 2
    table = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table")
    assert m.geom_priority[table] == 1 and m.geom_friction[table][0] == pytest.approx(priors.nominal("friction_cloth_surface"))
    assert all(m.geom_contype[g] == 2 and m.geom_conaffinity[g] == 1 for g in spheres)
    # grippers are mocap and collide with nothing
    for n in GRIPPERS:
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"gripper_{n}")
        assert m.body_mocapid[b] >= 0
        assert all(m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0 for g in range(m.ngeom) if m.geom_bodyid[g] == b)
        assert len(scene.eq_slots[n]) == SceneConfig().attach_slots
        assert not any(scene.data.eq_active[e] for e in scene.eq_slots[n])
    # areal density x rest area, spread equally
    assert float(m.body_mass[scene.vert_body].sum()) == pytest.approx(priors.nominal("areal_density") * _rest_area(mesh), rel=1e-6)


def _rest_area(mesh):
    a = mesh.rest[mesh.triangles[:, 1]] - mesh.rest[mesh.triangles[:, 0]]
    b = mesh.rest[mesh.triangles[:, 2]] - mesh.rest[mesh.triangles[:, 0]]
    return 0.5 * np.linalg.norm(np.cross(a, b), axis=1).sum()


def test_flex_is_appended_after_the_rest_of_the_scene(scene):
    """Vertex bodies come after the grippers (decision 027's rule: existing indices do not move)."""
    m = scene.model
    last_gripper = max(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"jaw_{n}") for n in GRIPPERS)
    assert int(scene.vert_body.min()) > last_gripper


def test_initial_state_is_the_mesh_initial(scene, mesh):
    scene.reset()
    assert np.allclose(scene.positions(), mesh.initial, atol=1e-9)


def test_stencil_fix_and_seam_hinges_remove_the_rest_force(mesh, scene):
    info = scene.build_info
    w = priors.nominal("areal_density") * _rest_area(mesh) / mesh.n_vertices * 9.81
    assert info["rest_force_compiled_n"] > 2 * w  # MuJoCo 3.7.0 as compiled: a spurious rest force over twice a vertex's weight
    assert info["stencil_swapped"] > 0 and info["seam_edges_zeroed"] > 0
    assert info["rest_force_n"] < 0.35 * w
    # idempotent: a second pass finds nothing to swap
    assert bending.fix_stencil_order(scene.model, scene.flex_id) == 0
    assert bending.misordered_edges(scene.model, scene.flex_id).size == 0


def test_seam_band_leaves_no_rest_force(mesh):
    sc = build_scene(mesh, with_overrides(SceneConfig(), seams="band"))
    assert sc.build_info["rest_force_n"] < 1e-12


def test_flat_stack_settles_without_layer_crossing(mesh):
    sc = build_scene(mesh, SceneConfig())
    for _ in range(int(0.3 / sc.model.opt.timestep)):
        mujoco.mj_step(sc.model, sc.data)
    x = sc.positions()
    assert np.isfinite(x).all() and sc.warnings() == {}
    front, back = x[mesh.vertex_panel == FRONT, 2], x[mesh.vertex_panel == BACK, 2]
    r = SceneConfig().sphere_radius
    assert back.min() > 0.5 * r  # resting on the table on their spheres
    assert front.mean() - back.mean() > 0.8 * (SceneConfig().sphere_radius + SceneConfig().flex_radius)


def test_config_validation():
    with pytest.raises(ValueError):
        with_overrides(SceneConfig(), elastic2d="both")  # stretch elasticity with edge equality: MuJoCo refuses it
    with pytest.raises(ValueError):
        with_overrides(SceneConfig(), collision="spheres")
    assert with_overrides(SceneConfig(), elastic2d="both", edge_equality="false").elastic2d == "both"


def test_start_clearance_is_checked(mesh):
    with pytest.raises(ValueError):
        build_scene(mesh, with_overrides(SceneConfig(), sphere_radius=0.0021))


def test_config_hash_is_stable():
    assert SceneConfig().hash() == SceneConfig().hash()
    assert SceneConfig().hash() != with_overrides(SceneConfig(), timestep=0.01).hash()


def test_scene_xml_mentions_the_decision(mesh):
    xml = scene_xml(mesh, SceneConfig())
    assert "decision 028" in xml and "<flexcomp" in xml


def test_flexvert_equality_does_not_compile_on_the_stacked_garment(mesh):
    """MuJoCo 3.7.0's flexvert edge equality needs a planar flex; decision 027's two stacked layers are not one plane."""
    with pytest.raises(ValueError, match="same plane"):
        build_scene(mesh, with_overrides(SceneConfig(), edge_equality="vert"))
