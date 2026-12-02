"""Schema and unit sanity of models/cloth/material_priors.json (spec 6, decision 026)."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest

from training.studies.cloth_priors import priors

ROOT = Path(__file__).resolve().parent.parent
PRIORS = json.loads((ROOT / "models" / "cloth" / "material_priors.json").read_text())
PARAMS = PRIORS["parameters"]
G0 = 9.80665

REQUIRED_PARAM_KEYS = {"symbol", "description", "units", "value", "nominal_rule", "range", "sampling", "status", "evidence", "notes"}
UNITS = {"kg/m^2", "m", "N m", "N/m", "1", "simulator-specific"}
SAMPLING = {"uniform", "log-uniform", "derived", "none"}
# Parameters whose range is the published spread widened by the rule, without a clip.
RULE_RANGES = [
    "areal_density",
    "thickness",
    "bending_rigidity",
    "shear_stiffness_2d",
    "hang_elongation",
    "friction_cloth_surface",
    "friction_cloth_cloth",
    "air_drag_coefficient",
]


def _flat(x: object) -> list[float]:
    if x is None:
        return []
    if isinstance(x, list):
        return [float(v) for v in x]
    return [float(x)]


def test_json_is_what_the_builder_writes() -> None:
    assert (ROOT / "models" / "cloth" / "material_priors.json").read_text() == priors.render()


def test_top_level_schema() -> None:
    for key in ("schema_version", "status", "decision", "target_shirt", "range_rule", "conversions", "sources", "parameters", "simulators", "fit_targets"):
        assert key in PRIORS, key
    assert (ROOT / PRIORS["decision"]).exists()
    assert (ROOT / PRIORS["study"]).exists()
    assert PRIORS["range_rule"]["widen_low"] == 0.7 and PRIORS["range_rule"]["widen_high"] == 1.3


@pytest.mark.parametrize("name", sorted(PARAMS))
def test_parameter_schema(name: str) -> None:
    p = PARAMS[name]
    assert REQUIRED_PARAM_KEYS <= p.keys(), REQUIRED_PARAM_KEYS - p.keys()
    assert p["units"] in UNITS
    assert p["sampling"] in SAMPLING
    assert p["evidence"], "every parameter cites at least one source"
    for ev in p["evidence"]:
        assert ev["source"] in PRIORS["sources"], ev["source"]
        assert ev["method"] and ev["quote"]
    lo, hi = p["range"]
    if p["status"] == "UNVERIFIED":
        assert p["value"] is None and lo is None and hi is None and p["sampling"] == "none"
        return
    assert 0 < lo < hi
    assert lo <= p["value"] <= hi


@pytest.mark.parametrize("name", RULE_RANGES)
def test_range_follows_the_rule(name: str) -> None:
    p = PARAMS[name]
    si = [v for ev in p["evidence"] for v in _flat(ev["si"])]
    lo, hi = p["range"]
    assert lo == pytest.approx(0.7 * min(si))
    assert hi == pytest.approx(1.3 * max(si))
    expected = "log-uniform" if hi / lo > 3.0 else "uniform"
    assert p["sampling"] == expected


def test_sources_are_fetched_urls_with_bib_entries() -> None:
    bib = (ROOT / "docs" / "paper" / "refs.bib").read_text()
    keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
    for sid, s in PRIORS["sources"].items():
        assert s["url"].startswith("https://"), sid
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", s["fetched"]), sid
        assert s["bib"] in keys, f"{sid}: no refs.bib entry {s['bib']}"


def test_no_local_paths() -> None:
    text = (ROOT / "models" / "cloth" / "material_priors.json").read_text()
    assert "/Users/" not in text and "/private/" not in text


def test_unit_conversions() -> None:
    c = PRIORS["conversions"]
    # 1 oz/yd^2 = 28.349523125 g / 0.83612736 m^2.
    assert 5.3 * c["oz_per_yd2_to_kg_per_m2"] * 1000 == pytest.approx(179.70, abs=0.01)
    assert c["gf_cm2_per_cm_to_n_m"] == pytest.approx(9.80665e-5)
    assert c["gf_per_cm_deg_to_n_per_m_rad"] == pytest.approx(0.980665 * 180 / math.pi)
    assert c["mg_cm_to_n_m"] == pytest.approx(9.80665e-8)


def test_physical_sanity() -> None:
    rho = PARAMS["areal_density"]
    assert 0.05 < rho["range"][0] < rho["value"] < rho["range"][1] < 0.5
    t = PARAMS["thickness"]
    assert 1e-4 < t["range"][0] and t["range"][1] < 3e-3
    # Bending length c = (B / (rho g0))^(1/3), between 5 mm and 5 cm for a T-shirt jersey.
    b, cl = PARAMS["bending_rigidity"], PARAMS["bending_length"]
    w = rho["value"] * G0
    assert cl["value"] == pytest.approx((b["value"] / w) ** (1 / 3))
    assert cl["range"][0] == pytest.approx((b["range"][0] / w) ** (1 / 3))
    assert cl["range"][1] == pytest.approx((b["range"][1] / w) ** (1 / 3))
    assert 0.005 < cl["range"][0] < cl["value"] < cl["range"][1] < 0.05
    for name in ("friction_cloth_surface", "friction_cloth_cloth"):
        lo, hi = PARAMS[name]["range"]
        assert 0.1 < lo < hi < 1.5
    # Friction angles convert as mu = tan(angle).
    for ev in PARAMS["friction_cloth_surface"]["evidence"] + PARAMS["friction_cloth_cloth"]["evidence"]:
        if ev["units"] == "deg":
            assert ev["si"] == pytest.approx([math.tan(math.radians(a)) for a in ev["value"]])
    nu = PARAMS["poisson_ratio"]
    assert 0 <= nu["range"][0] < nu["range"][1] < 0.5
    drag = PARAMS["air_drag_coefficient"]
    assert drag["terminal_speed_flat_m_s"] == pytest.approx(math.sqrt(2 * w / (drag["air_density_kg_m3"] * drag["value"])))


def test_mujoco_mapping_uses_the_recorded_bending_check() -> None:
    check = json.loads((ROOT / "models" / "cloth" / "mujoco-bending-check.json").read_text())
    bending = PRIORS["simulators"]["mujoco_flex"]["bending"]
    assert bending["k_source_run"] == check["run_id"]
    nu = PARAMS["poisson_ratio"]["value"]
    t = PARAMS["thickness"]["value"]
    b = PARAMS["bending_rigidity"]["value"]
    cantilever = {k: v for k, v in bending["examples_at_nominal_B_t_nu"].items() if k.startswith("cantilever_equivalent_")}
    assert len(cantilever) == 2
    for ex in cantilever.values():
        assert ex["young_pa"] == pytest.approx(2 * (1 + nu) * b / (ex["k"] * t**3))
        assert ex["young_pa_half_tip"] == pytest.approx(2 * (1 + nu) * b / (ex["k_half_tip"] * t**3))
        assert ex["k_half_tip"] > ex["k"]
    half = bending["k_cantilever_equivalent_half_tip_by_bending_length_cells"]
    assert half == {f"{int(n) / 2:g}": ks[0] for n, ks in check["k_half_tip_by_n_free"].items()}
    ks = [k for v in bending["k_cantilever_equivalent_by_bending_length_cells"].values() for k in v]
    assert min(ks) == pytest.approx(check["k_min"]) and max(ks) == pytest.approx(check["k_max"])
    # The cantilever-equivalent k grows with resolution and stays below the free-strip limit of flexcomp's grid
    # (1/10: the strip relaxes its twist), itself below the interior factor along an axis (1/8).
    means = [sum(v) / len(v) for _, v in sorted(bending["k_cantilever_equivalent_by_bending_length_cells"].items(), key=lambda kv: float(kv[0]))]
    assert means == sorted(means)
    free_strip = bending["k_interior"]["flexcomp_grid_free_strip"]
    assert max(ks + list(half.values())) < free_strip < bending["k_interior"]["flexcomp_grid_along_an_axis"]


def test_arcsim_hinge_coefficients_are_converted_to_b() -> None:
    # wang2011 eq. 4 / ARCSim bending_energy: B = k / 4 (training/studies/cloth_priors/arcsim_hinge.py).
    assert PRIORS["conversions"]["arcsim_hinge_k_to_b"] == 0.25
    ev = next(e for e in PARAMS["bending_rigidity"]["evidence"] if e["source"] == "arcsim_gray_interlock")
    assert ev["value"] == [7.052906e-6, 39.014420e-6]
    assert ev["si"] == pytest.approx([v / 4 for v in ev["value"]])
    d = PRIORS["derivations"]["arcsim_hinge_to_continuum_b"]
    eq = d["equilateral"]
    assert eq["min"] == pytest.approx(0.25, rel=0.005) and eq["max"] == pytest.approx(0.25, rel=0.005)
    right = d["right"]["by_bend_direction_deg"]
    assert right["0"] == pytest.approx(0.25, rel=0.01) and right["90"] == pytest.approx(0.25, rel=0.01)
    assert d["right"]["max"] == pytest.approx(0.75, rel=0.01)
    # The nominal B is the geometric mean of the published extremes: a KES jersey and the converted ARCSim maximum.
    b = PARAMS["bending_rigidity"]
    si = [v for e in b["evidence"] for v in _flat(e["si"])]
    assert b["value"] == pytest.approx(math.sqrt(min(si) * max(si)))
    assert max(si) == pytest.approx(39.014420e-6 / 4)


def test_thickness_takes_both_fetched_single_jersey_rows_of_each_source() -> None:
    # Decision 026 takes every fetched physical measurement of cotton jersey, the 95/5 blends included (Ramaiah's
    # fabric B is 95% cotton / 5% PU). Sitotaw 2020 Table 1 has two single jerseys: 100% cotton (0.621 mm) and
    # cotton/elastane 95/5 (0.750 mm), both ASTM D1777. Review round 4 found the second one missing.
    t = PARAMS["thickness"]
    rows = sorted((ev["source"], ev["value"]) for ev in t["evidence"])
    assert rows == [("ramaiah_kes", 0.919), ("ramaiah_kes", 0.943), ("sitotaw2020", 0.621), ("sitotaw2020", 0.75)]
    si = sorted(v for ev in t["evidence"] for v in _flat(ev["si"]))
    assert t["nominal_rule"] == "median of the evidence"
    assert t["value"] == pytest.approx(0.5 * (si[1] + si[2]))
    assert t["value"] == pytest.approx(0.8345e-3)
    assert t["range"] == pytest.approx([0.7 * 0.621e-3, 1.3 * 0.943e-3])


def _registry_line(run_id: str) -> dict:
    for line in (ROOT / "experiments" / "registry.jsonl").read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec["run_id"] == run_id:
                return rec
    raise AssertionError(f"no registry line {run_id}")


def test_garment_mesh_cells_per_bending_length_come_from_its_run() -> None:
    # Decision 027's mean rest edge at x1.0 against the prior bending-length range. Round 4 caught "0.33" written
    # for 0.6355 cm / 1.9745 cm = 0.322: the number is now computed, not typed.
    run_id = "20261202-084952-B-garment-mesh"
    edges = _registry_line(run_id)["metrics"]["edge_length_nominal_x1.0_m"]
    c_lo, c_hi = PARAMS["bending_length"]["range"]
    lo, hi = c_lo / edges["mean"], c_hi / edges["mean"]
    bending = PRIORS["simulators"]["mujoco_flex"]["bending"]
    g = bending["garment_mesh_decision_027"]
    assert g["run_id"] == run_id
    assert g["edge_length_nominal_x1_0_m"] == pytest.approx([edges["min"], edges["mean"], edges["max"]])
    assert g["cells_per_bending_length_mean_edge"] == pytest.approx([lo, hi])
    assert (round(lo, 2), round(hi, 2)) == (0.32, 0.98)
    assert f"puts {lo:.2f}-{hi:.2f} mean edges" in bending["note"]
