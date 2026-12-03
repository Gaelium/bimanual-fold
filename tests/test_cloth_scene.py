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


# --- review round 2: decision 026 merged with a thinner nominal fabric -------------------------------------------------
# PR #9 merged models/cloth/material_priors.json with a nominal thickness of 0.8345 mm (its Sitotaw 95/5 row); every run
# of decision 028 compiled the draft's 0.919 mm. In elastic2d="bend" MuJoCo's shell thickness is a free knob (decision 026:
# only young * t^3 matters, and young is derived from B at that thickness), so the scene keeps 0.919 mm and the merged value
# is the layering threshold's, not the shell's.

def test_scene_shell_thickness_is_the_value_the_recorded_runs_compiled():
    assert priors.MUJOCO_SHELL_THICKNESS_M == 9.19e-4
    assert SceneConfig().thickness == priors.MUJOCO_SHELL_THICKNESS_M
    assert priors.nominal("thickness") != priors.MUJOCO_SHELL_THICKNESS_M  # the fabric's nominal is decision 026's own


def test_scene_bending_is_decision_026s_nominal_whatever_the_shell_thickness():
    cfg = SceneConfig()
    b = priors.bending_from_young(cfg.young_pa, cfg.thickness, cfg.poisson)
    assert b == pytest.approx(priors.nominal("bending_rigidity"), rel=1e-12)


def test_every_recorded_candidate_compiles_the_model_its_run_recorded():
    """A snapshot update must not move any candidate's model: each candidate's scene hash and script are the ones the
    full, final and grid runs recorded (study section 3.7), so the records still describe the code."""
    import json
    from pathlib import Path

    from training.cloth import sweep

    runs = {"20261202-123958-B-flex-full", "20261202-123243-B-flex-final", "20261202-131929-B-flex-grid",
            "20261202-145554-B-flex-grid", "20261202-163646-B-flex-grid"}
    seen = 0
    for line in (Path(__file__).resolve().parents[1] / "experiments" / "registry.jsonl").read_text().splitlines():
        o = json.loads(line)
        if o["run_id"] not in runs:
            continue
        for name, rec in o["config"]["candidates"].items():
            cfg, script = sweep.candidate(name)
            assert cfg.hash() == rec["scene_hash"], name
            assert script.to_dict() == rec["script"], name
            seen += 1
    assert seen == 1 + 3 + 18 + 12 + 13
