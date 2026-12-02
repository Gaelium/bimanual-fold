"""Garment exporters: JSON round trip, MJCF flex in MuJoCo 3.7.0, initial state, smoke settle (decision 027)."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
import pytest

from training.garment import export as ex
from training.garment import mesh as gm
from training.garment import randomize as rz

FLEX = ex.placeholder_flex_params()

BASE_XML = """<mujoco model="base">
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.01"/>
    <body name="link1" pos="0.5 0 0.1">
      <joint name="j1" type="hinge" axis="0 0 1"/>
      <geom type="capsule" size="0.02 0.1"/>
      <body name="link2" pos="0.2 0 0">
        <joint name="j2" type="hinge" axis="0 1 0"/>
        <geom type="box" size="0.03 0.03 0.03"/>
      </body>
    </body>
    <body name="ball" pos="-0.5 0 0.3">
      <freejoint name="ball_free"/>
      <geom type="sphere" size="0.03"/>
    </body>
  </worldbody>
  <actuator>
    <position name="a1" joint="j1" kp="10"/>
    <position name="a2" joint="j2" kp="10"/>
  </actuator>
</mujoco>
"""


@lru_cache(maxsize=None)
def garment(seed: int | None) -> gm.GarmentMesh:
    return rz.nominal_garment(1.0) if seed is None else rz.sample_garment(seed)


def test_mujoco_is_3_7_0() -> None:
    assert mujoco.__version__ == "3.7.0"


@pytest.mark.parametrize("seed", [None, 0])
def test_json_round_trip(seed, tmp_path) -> None:
    m = garment(seed)
    path = tmp_path / "mesh.json"
    ex.write_json(m, path)
    data = json.loads(path.read_text())
    assert data["format"] == "bimanual-fold/garment-mesh" and data["version"] == 1
    assert len(data["vertices"]) == m.n_vertices == len(data["vertex_panel"]) == len(data["initial_positions"])
    assert len(data["triangles"]) == len(data["triangle_panel"])
    assert len(data["edges"]) == len(data["rest_edge_lengths"])
    e = np.array(data["edges"])
    v = np.array(data["vertices"])
    np.testing.assert_allclose(np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1), data["rest_edge_lengths"])
    assert set(data["keypoints"]) >= set(data["fold_keypoints"])
    back = ex.read_json(path)
    np.testing.assert_array_equal(back.rest, m.rest)
    np.testing.assert_array_equal(back.initial, m.initial)
    np.testing.assert_array_equal(back.triangles, m.triangles)
    np.testing.assert_array_equal(back.vertex_panel, m.vertex_panel)
    assert back.keypoints == m.keypoints and back.seams == m.seams and back.openings == m.openings
    assert back.params == m.params and back.config == m.config
    with pytest.raises(ValueError):
        ex.from_json({**data, "version": 2})


@pytest.mark.parametrize("seed", [None, 0])
def test_mjcf_flex_compiles_with_the_mesh(seed) -> None:
    m = garment(seed)
    model = mujoco.MjModel.from_xml_string(ex.smoke_model_xml(m, FLEX))
    assert model.nflex == 1
    fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, "shirt")
    assert model.flex_dim[fid] == 2
    assert model.flex_vertnum[fid] == m.n_vertices
    assert model.flex_elemnum[fid] == len(m.triangles)
    elem = model.flex_elem[model.flex_elemdataadr[fid]: model.flex_elemdataadr[fid] + 3 * len(m.triangles)]
    np.testing.assert_array_equal(np.asarray(elem).reshape(-1, 3), m.triangles)
    bodies = model.flex_vertbodyid[model.flex_vertadr[fid]: model.flex_vertadr[fid] + m.n_vertices]
    np.testing.assert_allclose(model.body_pos[bodies], m.rest, atol=1e-6)  # the points are the REST shape
    mass = model.body_mass[bodies].sum()
    assert math.isclose(mass, FLEX.areal_density * ex.rest_area(m), rel_tol=1e-5)


def test_appending_at_the_end_keeps_every_existing_index() -> None:
    m = garment(None)
    base = mujoco.MjModel.from_xml_string(BASE_XML)
    xml = ex.insert_at_end_of_worldbody(BASE_XML, ex.flex_mjcf(m, FLEX))
    comp = mujoco.MjModel.from_xml_string(xml)
    for obj, n in ((mujoco.mjtObj.mjOBJ_BODY, base.nbody), (mujoco.mjtObj.mjOBJ_JOINT, base.njnt),
                   (mujoco.mjtObj.mjOBJ_GEOM, base.ngeom), (mujoco.mjtObj.mjOBJ_ACTUATOR, base.nu)):
        for i in range(n):
            name = mujoco.mj_id2name(base, obj, i)
            if name:
                assert mujoco.mj_name2id(comp, obj, name) == i, name
    np.testing.assert_array_equal(comp.jnt_qposadr[: base.njnt], base.jnt_qposadr)
    np.testing.assert_array_equal(comp.jnt_dofadr[: base.njnt], base.jnt_dofadr)
    np.testing.assert_array_equal(comp.actuator_trnid[: base.nu], base.actuator_trnid)
    assert comp.nq == base.nq + 3 * m.n_vertices and comp.nu == base.nu
    qadr = ex.flex_qpos_addresses(comp)
    assert qadr.min() == base.nq
    with pytest.raises(ValueError):
        ex.insert_at_end_of_worldbody("<mujoco/>", "x")


@pytest.mark.parametrize("seed", [0, 1])
def test_initial_state_goes_into_qpos(seed) -> None:
    m = garment(seed)
    assert not np.array_equal(m.initial, m.rest)
    model = mujoco.MjModel.from_xml_string(ex.smoke_model_xml(m, FLEX))
    data = mujoco.MjData(model)
    ex.set_initial_state(model, data, m)
    fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, "shirt")
    x = data.flexvert_xpos[model.flex_vertadr[fid]: model.flex_vertadr[fid] + m.n_vertices]
    np.testing.assert_allclose(x, m.initial, atol=1e-9)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    x = data.flexvert_xpos[model.flex_vertadr[fid]: model.flex_vertadr[fid] + m.n_vertices]
    np.testing.assert_allclose(x, m.rest, atol=1e-6)  # a reset returns to the rest shape


@pytest.mark.parametrize("seed", [None, 1, 4])
def test_flat_and_wrinkled_starts_are_contact_free(seed) -> None:
    """With radius < back_height and 2 radius < layer_gap nothing touches at t = 0 (no tuck in these seeds)."""
    m = garment(seed)
    assert seed is None or m.meta["tuck"] is None
    model = mujoco.MjModel.from_xml_string(ex.smoke_model_xml(m, FLEX))
    data = mujoco.MjData(model)
    ex.set_initial_state(model, data, m)
    assert data.ncon == 0


def test_start_clearance_is_checked() -> None:
    m = garment(None)
    from dataclasses import replace

    with pytest.raises(ValueError):
        ex.flex_mjcf(m, replace(FLEX, radius=0.0021))  # above back_height
    with pytest.raises(ValueError):
        ex.flex_mjcf(m, replace(FLEX, radius=0.0019, margin=0.0015))  # 2 r + margin over the gap
    with pytest.raises(ValueError):
        ex.flex_mjcf(m, replace(FLEX, elastic2d="twist"))


@pytest.mark.parametrize("seed", [None, 0])
def test_smoke_settles_half_a_second_without_nan(seed) -> None:
    """Smoke only (tuning is Phase B's): 0.5 s on a table plane, auto-reset off, no NaN, no MuJoCo warning.

    Not a physics check. A single plane gives the shirt at most 50 contacts
    (MuJoCo's per-pair cap), so most vertices sink through it; decision 027.
    Seed 0 has wrinkles and a tucked hem corner.
    """
    m = garment(seed)
    r = ex.settle(m, FLEX, seconds=0.5, table="plane")
    assert r["finite"], r
    assert r["warnings"] == {}, r["warnings"]
    assert r["steps"] == 500
    assert math.isfinite(r["edge_ratio_max"]) and math.isfinite(r["z_min_m"])


def test_mujoco_caps_flex_contacts_at_50_per_pair() -> None:
    """Characterizes the MuJoCo 3.7.0 limit the decision records (mjMAXCONPAIR = 50).

    A flat shirt pushed 1.5 mm into the table: one plane gives exactly 50
    contacts; the same table cut into tiles that are separate bodies gives far
    more, each tile at most 50; two overlapping layers give at most 50
    self-contacts.
    """
    m = garment(None)
    from dataclasses import replace

    low = m.rest.copy()
    low[:, 2] -= 0.0015
    flat = replace(m, rest=low, initial=low)
    flex = replace(FLEX, selfcollide="none")
    plane = mujoco.MjModel.from_xml_string(
        ex.insert_at_end_of_worldbody('<mujoco><worldbody><geom type="plane" size="1 1 0.01"/></worldbody></mujoco>',
                                      _flex_unchecked(flat, flex)))
    d = mujoco.MjData(plane)
    mujoco.mj_forward(plane, d)
    assert d.ncon == ex.MJ_MAXCONPAIR
    lo, hi = m.rest[:, :2].min(0) - 0.05, m.rest[:, :2].max(0) + 0.05
    tiles = mujoco.MjModel.from_xml_string(
        ex.insert_at_end_of_worldbody(
            "<mujoco><worldbody>\n" + ex.table_tiles_mjcf(lo[0], hi[0], lo[1], hi[1], tile=0.04) + "</worldbody></mujoco>",
            _flex_unchecked(flat, flex)))
    d = mujoco.MjData(tiles)
    mujoco.mj_forward(tiles, d)
    pc = ex._pair_counts(d)
    assert d.ncon > 10 * ex.MJ_MAXCONPAIR and pc["flex_geom_max"] <= ex.MJ_MAXCONPAIR
    squeezed = m.rest.copy()
    squeezed[m.vertex_panel == gm.FRONT, 2] = m.config.back_height + 0.002
    squeezed[m.vertex_panel == gm.SEAM, 2] = m.config.back_height + 0.001
    layers = replace(m, rest=squeezed, initial=squeezed)
    model = mujoco.MjModel.from_xml_string(
        ex.insert_at_end_of_worldbody("<mujoco><worldbody></worldbody></mujoco>", _flex_unchecked(layers, FLEX)))
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    assert ex._pair_counts(d)["flex_self_total"] == ex.MJ_MAXCONPAIR


def _flex_unchecked(m: gm.GarmentMesh, flex: ex.FlexParams) -> str:
    """flex_mjcf without the start-clearance check (these meshes overlap on purpose)."""
    return ex.flex_mjcf(m, flex, check_clearance=False)


def test_flex_params_loader(tmp_path) -> None:
    missing = ex.default_flex_params(tmp_path / "none.json")
    assert missing == FLEX and missing.status.startswith("PLACEHOLDER")
    assert math.isclose(FLEX.areal_density, 5.3 * 0.028349523125 / 0.83612736, abs_tol=1e-4)
    p = tmp_path / "material_priors.json"
    p.write_text(json.dumps({"garment_mesh_flex": {"young": {"value": 2.0e4}, "radius": 0.001, "friction": [0.8, 0.005, 0.0001]}}))
    fp = ex.default_flex_params(p)
    assert (fp.young, fp.radius, fp.friction) == (2.0e4, 0.001, (0.8, 0.005, 0.0001))
    assert "garment_mesh_flex" in fp.status
    # A priors file with only a descriptive simulators.mujoco_flex block (decision 026's shape) gives the placeholders.
    p.write_text(json.dumps({"simulators": {"mujoco_flex": {"mode": "elastic2d=bend"}}}))
    assert ex.default_flex_params(p).status.startswith("PLACEHOLDER")
    p.write_text(json.dumps({"garment_mesh_flex": {"stiffness": 1}}))
    with pytest.raises(ValueError):
        ex.default_flex_params(p)


def test_raw_outputs_go_next_to_the_main_checkout() -> None:
    """../bimanual-fold-raw/ is a sibling of the MAIN checkout, also when this code runs from a git worktree."""
    import subprocess

    from training.garment import mesh_study

    common = subprocess.run(["git", "-C", str(mesh_study.REPO_ROOT), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                            check=True, capture_output=True, text=True).stdout.strip()
    main_root = Path(common).parent
    assert mesh_study.RAW_ROOT == main_root.parent / "bimanual-fold-raw"
