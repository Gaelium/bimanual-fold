"""models/sensors/sensor_priors.json: every number cited or labelled, and the per-episode draws (decision 033)."""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path

import numpy as np
import pytest

from training.seeds import training_rng
from training.sensors import priors

ROOT = Path(__file__).resolve().parent.parent
DATA = json.loads((ROOT / "models" / "sensors" / "sensor_priors.json").read_text())
PARAMS = DATA["parameters"]
SOURCES = DATA["sources"]
CITED = {"datasheet", "paper", "vendor", "requirement"}
NEEDS_NOTE = {"UNVERIFIED", "prior", "design", "derived"}


def test_statuses_and_sources_resolve():
    for name, e in PARAMS.items():
        assert e["status"] in DATA["statuses"], name
        assert e["sampling"] in {"fixed", "uniform", "log-uniform", "integer-uniform", "uniform over material_priors' range"}, name
        for s in e["sources"]:
            assert s["source"] in SOURCES, (name, s["source"])
            assert s["quote"].strip(), name


def test_cited_numbers_have_a_quote_and_labelled_ones_a_note():
    for name, e in PARAMS.items():
        if e["status"] in CITED:
            assert e["sources"], f"{name} is {e['status']} but cites nothing"
        if e["status"] in NEEDS_NOTE:
            assert e["notes"].strip(), f"{name} is {e['status']} and needs a note saying why"


def test_fetched_sources_have_a_url_and_date():
    for key, s in SOURCES.items():
        if s["kind"] == "repo":
            assert not s["url"].startswith("/"), key
            continue
        assert s["url"].startswith("https://"), key
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", s["fetched"]), key


def test_no_absolute_local_paths():
    text = (ROOT / "models" / "sensors" / "sensor_priors.json").read_text()
    assert "/Users/" not in text and "/private/" not in text


def test_ranges_hold_their_nominal():
    for name, e in PARAMS.items():
        if e["range"] is None or not isinstance(e["value"], (int, float)):
            continue
        lo, hi = e["range"]
        assert lo <= e["value"] <= hi, name
        if e["sampling"] == "log-uniform":
            assert lo > 0, name


def test_gent_relation_matches_the_cited_table():
    # The Wikipedia table computed from Gent's relation: 30A 1.142, 40A 1.690, 50A 2.456 MPa.
    assert priors.gent_young_mpa(30) == pytest.approx(1.142, abs=5e-4)
    assert priors.gent_young_mpa(40) == pytest.approx(1.690, abs=5e-4)
    assert priors.gent_young_mpa(50) == pytest.approx(2.456, abs=5e-4)
    with pytest.raises(ValueError):
        priors.gent_young_mpa(100)


def test_kes_compressed_thickness_ratio():
    # 1 - 2 x 0.378 / (0.341 x 50 x 0.0919) for KES fabric A
    assert priors.kes_tm_ratio() == pytest.approx(0.5175, abs=1e-4)


def test_layer_thickness_comes_from_decision_026():
    mat = json.loads((ROOT / "models" / "cloth" / "material_priors.json").read_text())["parameters"]["thickness"]
    nom, (lo, hi) = priors.layer_thickness_prior_m()
    assert nom == mat["value"] and [lo, hi] == mat["range"]


def test_vcnl_curve_peaks_near_the_recess():
    c = priors.nominal("vcnl4040_curve_100mA_1T")
    d, n = np.asarray(c["distance_mm"]), np.asarray(c["counts"])
    assert np.all(np.diff(d) > 0) and np.all(n > 0)
    assert 2.5 <= d[np.argmax(n)] <= 3.0
    assert priors.nominal("optical_window_recess_mm") == pytest.approx(2.8)


def test_episode_draws_are_deterministic_and_in_range():
    a = priors.sample_episode(training_rng(11))
    b = priors.sample_episode(training_rng(11))
    c = priors.sample_episode(training_rng(12))
    assert a == b and a != c
    for f, name in [("grip_force_N", "grip_force_N"), ("pinch_compression_factor", "pinch_compression_factor"),
                    ("stall_repeatability_mm", "stall_repeatability_mm"), ("cloth_R1", "cloth_nir_reflectance_1layer"),
                    ("mlx_noise_uT", "mlx90393_noise_z_uT"), ("magnetic_gain", "magnetic_gain_spread")]:
        for s in range(50):
            v = getattr(priors.sample_episode(training_rng(s)), f)
            lo, hi = PARAMS[name]["range"]
            assert lo <= v <= hi, (f, v)
    lo, hi = PARAMS["pad_shore_a"]["range"]
    for s in range(20):
        e = priors.sample_episode(training_rng(s)).pad_young_MPa
        assert priors.gent_young_mpa(lo) <= e <= priors.gent_young_mpa(hi)


def test_nominal_mode_is_the_nominal_values():
    p = priors.sample_episode(training_rng(3), "nominal")
    assert p.grip_force_N == PARAMS["grip_force_N"]["value"]
    assert p.layer_thickness_mm == pytest.approx(1e3 * priors.layer_thickness_prior_m()[0])
    assert p.pad_young_MPa == pytest.approx(priors.gent_young_mpa(PARAMS["pad_shore_a"]["value"]))
    assert p.cloth_R1 == PARAMS["cloth_nir_reflectance_1layer"]["value"]
    assert priors.sample_episode(training_rng(4), "nominal") == p


@pytest.mark.parametrize("mode", ["prior", "nominal"])
def test_draws_consume_one_uniform_per_field(mode):
    n = len(dataclasses.fields(priors.EpisodeParams))
    g1, g2 = training_rng(5), training_rng(5)
    priors.sample_episode(g1, mode)
    g2.uniform(size=n)
    assert g1.uniform() == g2.uniform()


def test_unknown_mode_is_refused():
    with pytest.raises(ValueError):
        priors.draw("grip_force_N", training_rng(0), "best")
