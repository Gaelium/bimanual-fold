"""MuJoCo 3.7.0's flex bending inside a sheet: the interior factor k = B / (mu t^3) from the compiled flex_bending (decision 026)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from training.studies.cloth_priors import mujoco_flex_operator as op

ROOT = Path(__file__).resolve().parent.parent


def test_bending_force_is_minus_k_x_with_k_from_flex_bending() -> None:
    # The premise of the energy sums: qfrc_spring = -K x, K assembled from flex_bending in flex_edge order.
    for kind in op.MESHES:
        model = op.compile_mesh(kind, n=6)
        err, scale = op.force_residual(model)
        assert scale > 1e-4, kind
        assert err < 1e-12 * scale, (kind, err, scale)
        k = op.stiffness_matrix(model)
        assert np.array_equal(k, k.T)


def test_flexcomp_grid_is_an_eighth_along_an_axis_and_three_times_that_across_its_diagonals() -> None:
    d = op.bending_tensor("flexcomp_grid")
    assert op.k_direction(d, 0.0) == pytest.approx(1 / 8, abs=1e-12)
    assert op.k_direction(d, 90.0) == pytest.approx(1 / 8, abs=1e-12)
    # flexcomp's diagonals run at +45 deg: a fold line across them (curvature at 45 deg) is 3x stiffer,
    # a fold line along them (curvature at 135 deg) is back at 1/8.
    assert op.k_direction(d, 45.0) == pytest.approx(3 / 8, abs=1e-12)
    assert op.k_direction(d, 135.0) == pytest.approx(1 / 8, abs=1e-12)
    assert op.k_direction(d, 30.0) == pytest.approx(0.327003, abs=1e-6)
    # Along an axis that is 3/4 of plate theory with nu = 0 (1/6).
    assert op.k_direction(d, 0.0) == pytest.approx(0.75 * op.PLATE_K_NU0)
    # The quadratic form: bend-twist coupling D13 = D23 = 1/16, no D12, twist 3/16.
    np.testing.assert_allclose(d, [[1 / 8, 0, 1 / 16], [0, 1 / 8, 1 / 16], [1 / 16, 1 / 16, 3 / 16]], atol=1e-12)
    ext = op.k_extremes(d)
    assert ext["min"] == pytest.approx(3 / 32) and ext["min_at_deg"] == pytest.approx(105.0)
    assert op.k_direction(d, 165.0) == pytest.approx(3 / 32)
    assert ext["max"] / ext["min"] == pytest.approx(4.0)
    # A narrow free strip along either axis relaxes its twist and transverse curvature: 1/10.
    assert op.k_free_strip(d, "x") == pytest.approx(0.1) and op.k_free_strip(d, "y") == pytest.approx(0.1)


def test_interior_factor_does_not_depend_on_spacing_thickness_or_poisson() -> None:
    base = op.bending_tensor("flexcomp_grid")
    for kwargs in ({"h": 0.005}, {"h": 0.02}, {"poisson": 0.45}, {"thickness": 2e-3}):
        np.testing.assert_allclose(op.bending_tensor("flexcomp_grid", **kwargs), base, atol=1e-12, err_msg=str(kwargs))
    np.testing.assert_allclose(op.bending_tensor("equilateral", h=0.005), op.bending_tensor("equilateral"), atol=1e-12)


def test_equilateral_mesh_is_isotropic_at_an_eighth() -> None:
    d = op.bending_tensor("equilateral")
    for phi in range(0, 180, 5):
        assert op.k_direction(d, float(phi)) == pytest.approx(1 / 8, abs=1e-12), phi
    assert op.k_free_strip(d, "x") == pytest.approx(1 / 9)


def test_mujoco_370_applies_reversed_asymmetric_stencils_swapped() -> None:
    # flex_bending is built in the first triangle's vertex order and applied in flex_edge's sorted order.
    # On the alternating grid some reversed stencils are asymmetric, so a flat sheet is not force-free.
    alt = op.compile_mesh("alternating", n=8)
    assert op.reversed_interior_count(alt) > 0
    assert op.rest_force(alt) > 1e-3  # 5e-3 N at young 1e5 Pa, t 1 mm, h 10 mm
    assert op.fix_stencil_order(alt) > 0
    assert op.rest_force(alt) < 1e-12
    # Reversed edges exist on the symmetric meshes too, and do no harm there.
    for kind in ("flexcomp_grid", "equilateral"):
        model = op.compile_mesh(kind, n=8)
        assert op.reversed_interior_count(model) > 0
        assert op.rest_force(model) < 1e-12, kind


def test_alternating_grid_has_no_bending_factor_as_compiled_and_is_1_5x_anisotropic_after_the_fix() -> None:
    with pytest.raises(ValueError, match="does not annihilate the flat sheet"):
        op.bending_tensor("alternating")
    fixed = op.bending_tensor("alternating", fixed=True)
    assert op.k_direction(fixed, 0.0) == pytest.approx(1 / 8) and op.k_direction(fixed, 90.0) == pytest.approx(1 / 8)
    assert op.k_direction(fixed, 45.0) == pytest.approx(3 / 16) and op.k_direction(fixed, 135.0) == pytest.approx(3 / 16)
    # The fixed tensor is local: the same for a larger counting window.
    np.testing.assert_allclose(op.bending_tensor("alternating", fixed=True, cells=6), fixed, atol=1e-12)


def test_garment_front_panel_flat_is_not_force_free_as_compiled() -> None:
    # Decision 027's nominal youth XS front panel laid flat as one flex (young 1e5 Pa, nu 0, t 1 mm).
    g = op.garment_front_panel()
    assert g["reversed_interior_edges"] > 0.3 * g["interior_edges"]
    assert g["as_compiled"]["rest_force_max_n"] > 1e-3  # 2.49e-3 N
    assert g["stencil_order_fixed"]["rest_force_max_n"] < 1e-12
    fixed = g["stencil_order_fixed"]["k_by_curvature_direction_deg"].values()
    assert all(0.12 < k < 0.13 for k in fixed)  # near-equilateral: about 1/8 in every direction


def test_priors_record_the_interior_factor() -> None:
    priors = json.loads((ROOT / "models" / "cloth" / "material_priors.json").read_text())
    assert priors["derivations"]["mujoco_flex_interior_bending"] == op.survey()
    bending = priors["simulators"]["mujoco_flex"]["bending"]
    interior = bending["k_interior"]
    assert interior["equilateral_any_direction"] == pytest.approx(1 / 8)
    assert interior["flexcomp_grid_along_an_axis"] == pytest.approx(1 / 8)
    assert interior["flexcomp_grid_across_its_diagonals"] == pytest.approx(3 / 8)
    assert interior["flexcomp_grid_min"] == pytest.approx(3 / 32)
    p = priors["parameters"]
    nu, t, b = p["poisson_ratio"]["value"], p["thickness"]["value"], p["bending_rigidity"]["value"]
    ex = bending["examples_at_nominal_B_t_nu"]["garment_interior_near_equilateral"]
    assert ex["k"] == pytest.approx(1 / 8)
    assert ex["young_pa"] == pytest.approx(2 * (1 + nu) * b / (ex["k"] * t**3))


def test_fix_stencil_order_is_idempotent_and_reads_the_order_from_the_model() -> None:
    # A second call, or a call on a copy of a fixed model, must not swap the blocks back.
    import copy

    alt = op.compile_mesh("alternating", n=8)
    assert op.misordered_edges(alt).size > 0
    assert set(op.misordered_edges(alt).tolist()) <= set(op.reversed_edges(alt).tolist())
    assert op.fix_stencil_order(alt) > 0
    fixed = np.array(alt.flex_bending)
    assert op.misordered_edges(alt).size == 0
    assert op.fix_stencil_order(alt) == 0
    assert np.array_equal(np.array(alt.flex_bending), fixed)
    assert op.rest_force(alt) < 1e-12
    twin = copy.deepcopy(alt)
    assert op.fix_stencil_order(twin) == 0 and op.rest_force(twin) < 1e-12
    # Symmetric stencils are reversed but not misordered: swapping them changes nothing.
    for kind in ("flexcomp_grid", "equilateral"):
        model = op.compile_mesh(kind, n=8)
        assert op.misordered_edges(model).size == 0, kind
        assert op.fix_stencil_order(model) == 0, kind


def test_misordered_edges_are_found_on_a_folded_rest_shape() -> None:
    # Decision 027's stacked garment: the seams give folded flaps, where the flat rest force cannot tell
    # the order. The along-edge test still finds exactly the reversed asymmetric stencils, and none after the fix.
    from training.garment import export as ex
    from training.garment import mesh as gm
    from training.garment import randomize as rz

    import mujoco

    mesh = gm.build_mesh(rz.target_params())
    model = mujoco.MjModel.from_xml_string(ex.smoke_model_xml(mesh, ex.placeholder_flex_params()))
    bad = op.misordered_edges(model)
    rev = set(op.reversed_edges(model).tolist())
    assert bad.size > 1000 and set(bad.tolist()) <= rev
    flap = model.flex_edgeflap.reshape(-1, 2)
    folded = [e for e in bad if abs(model.flex_bending.reshape(-1, 17)[e, 16]) > 0.0]
    assert folded, "some misordered edges must sit on folded (curved-reference) flaps"
    assert all(flap[e, 1] != -1 for e in bad)
    assert op.fix_stencil_order(model) == bad.size
    assert op.misordered_edges(model).size == 0
    assert op.fix_stencil_order(model) == 0


def test_stencil_functions_refuse_a_model_with_more_than_one_flex() -> None:
    import mujoco

    sheet = (
        '<flexcomp name="{n}" type="grid" count="4 4 1" spacing=".01 .01 .01" dim="2" mass="1" pos="0 0 {z}">'
        '<elasticity young="1e5" thickness="1e-3" elastic2d="bend"/>'
        '<contact selfcollide="none" internal="false" contype="0" conaffinity="0"/></flexcomp>'
    )
    xml = f'<mujoco><worldbody>{sheet.format(n="a", z=0)}{sheet.format(n="b", z=0.1)}</worldbody></mujoco>'
    model = mujoco.MjModel.from_xml_string(xml)
    assert model.nflex == 2
    for fn in (op.reversed_edges, op.misordered_edges, op.fix_stencil_order, op.interior_edges):
        with pytest.raises(ValueError, match="one 2-D flex"):
            fn(model)


def test_survey_refuses_another_mujoco_version(monkeypatch: pytest.MonkeyPatch) -> None:
    # The derivations block records "mujoco": "3.7.0"; it must not be regenerated under another version.
    monkeypatch.setattr(op.mujoco, "__version__", "0.0.0")
    with pytest.raises(RuntimeError, match="records 3.7.0"):
        op.survey()
