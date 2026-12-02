"""The simulated ASTM D1388 cantilever used to map MuJoCo flex bending to a fabric's bending rigidity (decision 026)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import pytest

from training.studies.cloth_priors import mujoco_bending as mb

ROOT = Path(__file__).resolve().parent.parent


def test_astm_convention_is_exact_for_a_heavy_elastica() -> None:
    # c = l / 2 at a 41.5 deg chord means w l^3 / B = 8.
    assert mb.elastica_chord_angle_deg(8.0) == pytest.approx(mb.ASTM_ANGLE_DEG, abs=0.05)
    assert mb.elastica_chord_angle_deg(6.0) < mb.elastica_chord_angle_deg(8.0) < mb.elastica_chord_angle_deg(10.0)


def test_strip_holds_the_clamp_columns_without_pins_and_lumps_one_cell_per_column() -> None:
    cfg = mb.CONFIG
    model = mujoco.MjModel.from_xml_string(mb.strip_xml(3, 1e5, 0.0))
    ny = cfg["n_wide"] + 1
    assert model.nflexvert == (cfg["n_clamp"] + 3) * ny
    types = [int(model.eq_type[i]) for i in range(model.neq)]
    assert types.count(int(mujoco.mjtEq.mjEQ_CONNECT)) == cfg["n_clamp"] * ny
    # The rest is the flex's own edge equality (inextensible edges).
    assert types.count(int(mujoco.mjtEq.mjEQ_FLEX)) == 1
    assert len(types) == cfg["n_clamp"] * ny + 1
    masses = model.body_mass[model.flex_vertbodyid]
    h = cfg["cell_m"]
    # One column weighs areal_density x one cell x the strip width.
    assert masses.sum() / (cfg["n_clamp"] + 3) == pytest.approx(cfg["areal_density_kg_m2"] * h * cfg["n_wide"] * h)


def test_pinned_vertices_are_refused_on_a_bending_flex() -> None:
    # The reason the clamp uses equalities, and a constraint on Phase B grasping (decision 026).
    xml = """<mujoco><worldbody><flexcomp name="s" type="grid" count="3 3 1" spacing=".01 .01 .01" dim="2" mass="1">
    <elasticity young="1e5" thickness="1e-3" elastic2d="bend"/><pin id="0"/></flexcomp></worldbody></mujoco>"""
    with pytest.raises(ValueError, match="pins are not supported for bending"):
        mujoco.MjModel.from_xml_string(xml)


def _angle(young: float) -> float:
    rest, pos, vmax, _, stable = mb.settle(mb.strip_xml(2, young, 0.0))
    assert stable and vmax < mb.CONFIG["settle_tol_m_s"]
    return mb.chord_angle_deg(rest, pos, "x")


def test_chord_angle_falls_as_young_rises() -> None:
    soft, stiff = _angle(1e4), _angle(1e6)
    assert 0.0 < stiff < soft < 90.0


def test_bending_factor_depends_on_mu_only() -> None:
    k0 = mb.bending_factor(2, 0.0)["k_b_over_mu_t3"]
    k3 = mb.bending_factor(2, 0.3)["k_b_over_mu_t3"]
    assert k3 == pytest.approx(k0, rel=0.03)


def test_recorded_check_matches_its_registry_line() -> None:
    doc = json.loads((ROOT / "models" / "cloth" / "mujoco-bending-check.json").read_text())
    lines = [json.loads(x) for x in (ROOT / "experiments" / "registry.jsonl").read_text().splitlines()]
    line = next(x for x in lines if x["run_id"] == doc["run_id"])
    assert line["robot_sim_commit"] is None and line["dirty"] is False
    assert line["config_hash"] == doc["config_hash"]
    assert doc["config"] == mb.CONFIG, "CONFIG changed since the recorded run: re-run the check"
    assert doc["elastica_chord_angle_deg_at_lam_8"] == pytest.approx(41.5, abs=0.05)
    for row in doc["rows"]:
        assert abs(row["chord_angle_deg"] - mb.ASTM_ANGLE_DEG) < doc["config"]["angle_tol_deg"]
        assert row["max_qvel_m_s"] < doc["config"]["settle_tol_m_s"]
        # B = w c^3 with c = l / 2, and k = B / (mu t^3).
        w = doc["config"]["areal_density_kg_m2"] * doc["config"]["gravity_m_s2"]
        c = row["n_free"] * doc["config"]["cell_m"] / 2.0
        mu = row["young_pa"] / (2.0 * (1.0 + row["poisson"]))
        assert row["b_astm_n_m"] == pytest.approx(w * c**3)
        assert row["k_b_over_mu_t3"] == pytest.approx(row["b_astm_n_m"] / (mu * doc["config"]["thickness_m"] ** 3))
    equal = [r for r in doc["rows"] if r["tip_lumping"] == "equal"]
    assert math.isclose(doc["k_min"], min(r["k_b_over_mu_t3"] for r in equal))
    assert math.isclose(doc["k_max"], max(r["k_b_over_mu_t3"] for r in equal))
    half = {r["n_free"]: r["k_b_over_mu_t3"] for r in doc["rows"] if r["tip_lumping"] == "half"}
    assert sorted(half) == doc["config"]["half_tip_check_n_free"]
    assert doc["k_half_tip_by_n_free"] == {str(n): [k] for n, k in half.items()}
    # The overweight tip column needs a stiffer strip for the same chord, so equal lumping reads a lower k.
    for n, ks in doc["k_by_n_free"].items():
        assert all(k < half[int(n)] for k in ks)
    # This run corrects the first one (which had no half-tip rows); the first line stays in the registry.
    assert line.get("supersedes") == doc.get("supersedes") == "20261202-083234-B-cloth-mujoco-bending-check"
    assert any(x["run_id"] == line["supersedes"] for x in lines)


def test_no_local_paths_in_the_recorded_check() -> None:
    text = (ROOT / "models" / "cloth" / "mujoco-bending-check.json").read_text()
    assert "/Users/" not in text and "/private/" not in text and "/home/" not in text


def test_halving_the_tip_column_mass_touches_only_the_tip() -> None:
    cfg = mb.CONFIG
    model = mujoco.MjModel.from_xml_string(mb.strip_xml(3, 1e5, 0.0))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    rest = data.flexvert_xpos.reshape(-1, 3).copy()
    before = model.body_mass[model.flex_vertbodyid].copy()
    assert mb.halve_tip_mass(model, rest, "x") == cfg["n_wide"] + 1
    after = model.body_mass[model.flex_vertbodyid]
    tip = rest[:, 0] == rest[:, 0].max()
    assert after[tip] == pytest.approx(0.5 * before[tip])
    assert (after[~tip] == before[~tip]).all()
    # The free part now weighs (n_free - 1/2) cells of strip, as trapezoidal lumping of the overhang does.
    col_mass = cfg["areal_density_kg_m2"] * cfg["cell_m"] ** 2 * cfg["n_wide"]
    free = rest[:, 0] > rest[:, 0].min() + (cfg["n_clamp"] - 0.5) * cfg["cell_m"]
    assert after[free].sum() == pytest.approx((3 - 0.5) * col_mass)


def test_a_bracket_found_on_the_last_widening_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    # Fake test: the chord angle is 60 deg below a threshold young and 20 deg above it. The threshold sits
    # so that only the eighth (last) widening of the lower end brackets 41.5 deg.
    cfg = {**mb.CONFIG, "max_bisect": 2}
    t = cfg["thickness_m"]
    b = cfg["areal_density_kg_m2"] * cfg["gravity_m_s2"] * (2 * cfg["cell_m"] / 2.0) ** 3
    y0 = b / ((1.0 / 6.0) * t**3) * 2.0
    threshold = y0 / 4.0**8.5
    monkeypatch.setattr(mb, "strip_xml", lambda n, young, nu, c=None, o="x": young)
    monkeypatch.setattr(mb, "settle", lambda young, c=None, lump="equal", o="x": (young, None, 0.0, 0.0, True))
    monkeypatch.setattr(mb, "chord_angle_deg", lambda young, pos, o, c=None: 60.0 if young < threshold else 20.0)
    row = mb.bending_factor(2, 0.0, "x", cfg)
    assert row["bisect_steps"] == 2


def test_main_refuses_another_mujoco_version(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mb.mujoco, "__version__", "0.0.0")
    with pytest.raises(SystemExit, match="CONFIG records 3.7.0"):
        mb.main(["--no-record"])


FINE_OVERRIDES = {"n_free", "poisson", "orientation", "tip_lumping", "timestep_s", "k_probes"}


def test_fine_config_differs_from_config_only_by_its_overrides() -> None:
    # The 20-cells-per-bending-length check: one strip, half tip, a finer timestep, plus chords at fixed k.
    fine = mb.FINE_CONFIG
    for key, value in fine.items():
        if key not in FINE_OVERRIDES:
            assert value == mb.CONFIG[key], key
    assert fine["n_free"] == 40 and fine["tip_lumping"] == "half" and fine["poisson"] == 0.0
    assert fine["timestep_s"] < mb.CONFIG["timestep_s"]
    assert fine["k_probes"] == [3 / 32, 1 / 10, 1 / 8]


def test_tip_twist_is_the_height_change_across_the_tip_column() -> None:
    import numpy as np

    rest = np.array([[0.0, 0.0, 0.0], [0.0, 0.01, 0.0], [0.02, 0.0, 0.0], [0.02, 0.01, 0.0], [0.02, 0.02, 0.0]])
    pos = rest.copy()
    pos[2:, 2] = [-0.010, -0.008, -0.004]
    assert mb.tip_twist_m(rest, pos, "x") == pytest.approx(0.006)
    swapped = rest[:, [1, 0, 2]]
    assert mb.tip_twist_m(swapped, pos[:, [1, 0, 2]], "y") == pytest.approx(0.006)


def test_recorded_fine_check_matches_its_registry_line() -> None:
    doc = json.loads((ROOT / "models" / "cloth" / "mujoco-bending-fine.json").read_text())
    lines = [json.loads(x) for x in (ROOT / "experiments" / "registry.jsonl").read_text().splitlines()]
    line = next(x for x in lines if x["run_id"] == doc["run_id"])
    assert doc["run_id"].endswith("-B-cloth-mujoco-bending-fine")
    assert line["robot_sim_commit"] is None and line["dirty"] is False
    assert line["config_hash"] == doc["config_hash"]
    assert doc["config"] == mb.FINE_CONFIG, "FINE_CONFIG changed since the recorded run: re-run it"
    cfg = doc["config"]
    width = cfg["n_wide"] * cfg["cell_m"]
    probes = doc["probes"]
    assert [p["k"] for p in probes] == cfg["k_probes"]
    for p in probes:
        assert p["max_qvel_m_s"] < cfg["settle_tol_m_s"]
        assert p["tip_twist_over_width"] == pytest.approx(p["tip_twist_m"] / width)
    # A softer strip (larger k at the same B) hangs further: the chord angle rises with k.
    angles = [p["chord_angle_deg"] for p in probes]
    assert angles == sorted(angles)
    row = doc["row"]
    assert abs(row["chord_angle_deg"] - mb.ASTM_ANGLE_DEG) < cfg["angle_tol_deg"]
    assert row["max_qvel_m_s"] < cfg["settle_tol_m_s"]
    assert row["n_free"] == 40 and row["tip_lumping"] == "half" and row["bending_length_cells"] == 20.0
    k = row["k_b_over_mu_t3"]
    assert doc["k"] == k and line["metrics"]["k_half_tip_20_cells"] == round(k, 4)
    # Bracketed by the probes it sits between, above the coarser half-tip rows, below the free-strip 1/10.
    check = json.loads((ROOT / "models" / "cloth" / "mujoco-bending-check.json").read_text())
    assert k > check["k_half_tip_by_n_free"]["20"][0]
    assert k < 0.1
    below = [p for p in probes if p["chord_angle_deg"] < mb.ASTM_ANGLE_DEG]
    above = [p for p in probes if p["chord_angle_deg"] > mb.ASTM_ANGLE_DEG]
    assert all(p["k"] < k for p in below) and all(p["k"] > k for p in above)


def test_no_local_paths_in_the_recorded_fine_check() -> None:
    text = (ROOT / "models" / "cloth" / "mujoco-bending-fine.json").read_text()
    assert "/Users/" not in text and "/private/" not in text and "/home/" not in text
