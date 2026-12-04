"""XPBD calibration helpers (decision 029): the heavy elastica, the strip mesh, the compliance interpolation."""

import math

import numpy as np
import pytest

from training.cloth import xpbd_calibration as cal


def test_elastica_reproduces_the_astm_relation():
    # D1388: at w l^3 / B = 8 (c = l / 2) the chord makes 41.5 deg
    assert cal.elastica_chord_deg(8.0) == pytest.approx(41.49, abs=0.01)


def test_elastica_small_load_is_the_linear_beam():
    # small deflection: tip drop = w l^4 / (8 B), so the chord angle is lam / 8 radians
    lam = 0.1
    assert math.radians(cal.elastica_chord_deg(lam)) == pytest.approx(lam / 8, rel=1e-3)


@pytest.mark.parametrize("chord", [5.0, 30.0, 41.5, 60.0])
def test_lambda_for_chord_inverts(chord):
    assert cal.elastica_chord_deg(cal.lambda_for_chord(chord)) == pytest.approx(chord, abs=1e-6)


def test_lambda_for_chord_refuses_outside_the_range():
    with pytest.raises(ValueError):
        cal.lambda_for_chord(85.0)


@pytest.mark.parametrize("strip", [cal.Strip(0.0014, 16, 3, 6), cal.Strip(0.0197, 2, 2, 4), cal.Strip(0.01, 1, 1, 1)])
def test_strip_mesh_tiles_the_rectangle(strip):
    p, t = strip.build()
    a = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])[:, 2] / 2
    assert (a > 0).all()  # consistently oriented, none degenerate
    length = (strip.clamp_cells + strip.overhang_cells) * strip.spacing
    width = strip.width_cells * strip.spacing * math.sqrt(3) / 2
    assert a.sum() == pytest.approx(length * width, rel=1e-9)
    # straight ends: every row starts at the clamp end and ends at the tip
    assert len(strip.tip(p)) == strip.width_cells + 1
    assert p[:, 0].min() == pytest.approx(-strip.clamp_cells * strip.spacing)
    assert p[strip.tip(p), 0] == pytest.approx(strip.overhang)


def test_clamp_edge_is_the_mean_last_clamped_x():
    s = cal.Strip(0.01, 4, 2, 4)  # rows 0, 2, 4 end at 0; rows 1, 3 at -a/2
    p, _ = s.build()
    assert s.clamp_edge_x(p) == pytest.approx(-0.01 / 2 * 2 / 5)


def test_interpolate_compliance_log_log():
    pts = [(0.0, 0.002), (0.01, 0.01), (0.1, 0.1)]
    assert cal.interpolate_compliance(pts, 0.01) == pytest.approx(0.01)
    assert cal.interpolate_compliance(pts, math.sqrt(0.01 * 0.1)) == pytest.approx(math.sqrt(0.01 * 0.1))
    assert cal.interpolate_compliance(pts, 0.5) is None


def test_garment_mesh_json_has_the_fields_the_server_reads():
    p, t = cal.Strip(0.01, 2, 1, 2).build()
    d = cal.garment_mesh_json(p, p + [0, 0, 1], t, "s")
    assert d["format"] == "bimanual-fold/garment-mesh" and d["version"] == 1 and d["units"] == "metres"
    assert d["stats"] == {"n_vertices": len(p), "n_triangles": len(t)}


def test_hang_prior_is_decision_026():
    nominal, (lo, hi) = cal.hang_prior()
    assert (nominal, round(lo, 4), round(hi, 4)) == (0.029, 0.0077, 0.0403)
