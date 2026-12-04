"""Signal models of the grasp-check options (training/sensors/models.py, decision 033)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from training.seeds import ReservedSeedError, training_rng
from training.sensors import models, priors
from training.sensors.state import GraspState, LayerProfile

NOM = priors.sample_episode(training_rng(0), "nominal")
QUIET = dataclasses.replace(NOM, stall_repeatability_mm=0.0, load_noise_sigma=0.0, vcnl_noise_counts=0.0,
                            vl6180x_noise_mm=0.0, tof_rate_noise_rel=0.0, mlx_noise_uT=0.0,
                            elastomer_repeatability_rel=0.0, elastomer_floor_mm=0.0, magnet_drift_rel=0.0,
                            tof_offset_residual_mm=0.0)


def full(n, kind="scoop"):
    return GraspState(LayerProfile.block(n, 20.0, 8, 4, 20.0, 20.0), kind)


def features(m, state, p, seed=1):
    s = models.ReadingStream(seed)
    tare = m.tare(state, p, s)
    return m.features(m.read(state, p, s), tare, p)


OPTS = models.options()


@pytest.mark.parametrize("key", list(OPTS))
def test_readings_are_deterministic_per_seed_and_finite(key):
    m = OPTS[key]
    st = full(2)
    a = m.read(st, NOM, models.ReadingStream(7))
    b = m.read(st, NOM, models.ReadingStream(7))
    np.testing.assert_array_equal(a, b)
    assert a.shape == (len(m.raw_names),) and np.all(np.isfinite(a))
    f = features(m, st, NOM)
    assert f.shape == (len(m.feature_names),) and np.all(np.isfinite(f))


def test_reading_streams_reject_reserved_seeds():
    with pytest.raises(ReservedSeedError):
        models.ReadingStream(2_000_000_123)


def test_fused_parts_read_exactly_what_they_read_alone():
    for key, m in OPTS.items():
        if "+" not in key:
            continue
        st = full(3, "top_down")
        fused = m.read(st, NOM, models.ReadingStream(9))
        parts = np.concatenate([part.read(st, NOM, models.ReadingStream(9)) for part in m.parts])
        np.testing.assert_array_equal(fused, parts)
        if m.parts[1].lower_pad == "tpu":
            np.testing.assert_array_equal(m.parts[0].read(st, NOM, models.ReadingStream(9)),
                                          OPTS["servo"].read(st, NOM, models.ReadingStream(9)))


def test_baseline_reads_the_stack_height_in_ticks():
    base = OPTS["servo"]
    t = QUIET.compressed_layer_mm
    for n in range(0, 7):
        f = features(base, full(n), QUIET)
        assert f[0] == pytest.approx(n * t, abs=QUIET.gap_mm_per_tick)
        assert f[1] == pytest.approx(QUIET.load_per_mm_stack * n * t, abs=1e-3)


def test_baseline_noise_is_the_stall_repeatability():
    base = OPTS["servo"]
    p = dataclasses.replace(NOM, stall_repeatability_mm=0.2)
    d = np.array([base.read(full(2), p, models.ReadingStream(s))[0] for s in range(2000)]) * p.gap_mm_per_tick
    assert np.std(d) == pytest.approx(0.2, rel=0.08)


def test_ir_counts_rise_with_layers_over_the_dark_pad():
    ir = OPTS["vcnl4040"]
    counts = [ir.read(full(n), QUIET, models.ReadingStream(1))[0] for n in range(0, 5)]
    assert np.all(np.diff(counts) > 0)
    empty = counts[0]
    ref = priors.nominal("vcnl4040_reference_reflectance")
    expect = QUIET.vcnl_offset_counts + models.vcnl_counts_at(2.8) * QUIET.dark_R / ref
    assert empty == pytest.approx(float(expect), abs=1.0)


def test_ir_noise_matches_the_application_note():
    ir = OPTS["vcnl4040"]
    p = dataclasses.replace(NOM, vcnl_noise_counts=2.0)
    c = np.array([ir.read(full(1), p, models.ReadingStream(s))[0] for s in range(2000)])
    assert np.std(c) == pytest.approx(2.0, rel=0.1)


def test_ir_sees_nothing_when_the_cloth_stops_short_of_the_window():
    ir = OPTS["vcnl4040"]
    shallow = GraspState(LayerProfile.block(2, 4.0, 8, 4, 20.0, 20.0), "scoop")   # window at 6 mm
    deep = GraspState(LayerProfile.block(2, 8.0, 8, 4, 20.0, 20.0), "scoop")
    # the stack near the tip props the jaws open, so the dark pad moves away and the counts fall a little
    assert -20.0 < features(ir, shallow, QUIET)[0] <= 0.0
    assert features(ir, deep, QUIET)[0] > 1000.0


def test_tof_range_noise_and_rate():
    tof = OPTS["vl6180x"]
    p = dataclasses.replace(NOM, vl6180x_noise_mm=2.0, tof_rate_noise_rel=0.0)
    r = np.array([tof.read(full(1), p, models.ReadingStream(s))[0] for s in range(3000)])
    assert np.std(r) == pytest.approx(np.sqrt(2.0 ** 2 + 1 / 12), rel=0.12)
    rates = [tof.read(full(n), QUIET, models.ReadingStream(1))[1] for n in range(0, 4)]
    assert np.all(np.diff(rates) > 0)
    assert models.VL53L4CD.fixed_sigma_mm == pytest.approx(7.0 / 1.645)


def test_gap_gauge_field_falls_as_the_stack_opens_the_jaws():
    gap = OPTS["maggap"]
    b = [gap.read(full(n), QUIET, models.ReadingStream(1))[0] for n in range(0, 6)]
    assert np.all(np.diff(b) < 0)
    d0 = priors.nominal("magnet_gap_distance_mm")
    assert b[0] < models.mlx_range_uT()
    expect = 1e6 * models.axial_field_T(d0 - 10.0 / (0.5 * QUIET.pad_k_N_per_mm3("tpu") * 400.0), QUIET.magnet_remanence_T,
                                        1.0, 2.0)
    assert b[0] == pytest.approx(float(expect), abs=priors.nominal("mlx90393_resolution_uT"))


def test_magnetic_noise_is_the_datasheet_rms():
    gap = OPTS["maggap"]
    p = dataclasses.replace(QUIET, mlx_noise_uT=1.75)
    b = np.array([gap.read(full(2), p, models.ReadingStream(s))[0] for s in range(2000)])
    q = priors.nominal("mlx90393_resolution_uT")
    assert np.std(b) == pytest.approx(np.sqrt(1.75 ** 2 + q ** 2 / 12), rel=0.1)


def test_magnetic_pad_cannot_count_layers_under_full_coverage():
    """Force-limited close, cloth over the whole pad: the indentation is F / (k A) whatever the layer count."""
    for key in ("magpad", "anyskin"):
        pad = OPTS[key]
        r = [pad.read(full(n), QUIET, models.ReadingStream(1)) for n in range(1, 5)]
        for x in r[1:]:
            np.testing.assert_allclose(x, r[0], atol=priors.nominal("mlx90393_resolution_uT"))


def test_magnetic_pad_sees_partial_coverage():
    pad = OPTS["magpad"]
    shallow = GraspState(LayerProfile.block(4, 8.0, 8, 4, 20.0, 20.0), "scoop")      # covers site 0 (4 mm), not site 1 (14 mm)
    f = features(pad, shallow, QUIET)
    assert f[0] > 0.0 > f[1]


def test_mlx90393_is_configured_at_gain_7_res_2():
    """Datasheet rev 012, Table 17 (GAIN_SEL 7, RES 2: SENSZ 0.968 uT/LSB) and Table 21 (RES 2: +-22000 LSB)."""
    assert priors.nominal("mlx90393_resolution_uT") == 0.968
    assert priors.nominal("mlx90393_output_range_lsb") == 22000
    assert models.mlx_range_uT() == pytest.approx(21296.0)
    assert models.mlx_range_uT() < 1e3 * priors.nominal("mlx90393_saturation_mT")
    # RES 0 at the same gain (0.242 uT/LSB, +-2^15 LSB) would end at 7.9 mT, below the ~14 mT rest field
    assert 0.242 * 2 ** 15 < 1e6 * models.axial_field_T(priors.nominal("magnet_pad_distance_mm"), 1.29, 1.0, 2.0)


@pytest.mark.parametrize("key", ["magpad", "anyskin", "maggap"])
def test_rest_and_nominal_loads_lie_inside_the_configured_range(key):
    """The rest field (an empty close) and nominal full-coverage grasps of one and two sheets read inside the range."""
    m = OPTS[key]
    lim = models.mlx_range_uT()
    for state in (full(0), full(1, "scoop"), full(2, "top_down"), full(1, "top_down"), full(4, "top_down")):
        b = m.read(state, NOM, models.ReadingStream(3))
        assert np.all(np.abs(b) < lim) and not m.railed(b), (key, state.profile.max_layers, b)
        assert np.all(b > 5000.0), (key, b)          # well above zero: the designs use the range, not its foot


def test_gap_gauge_at_the_strongest_empty_squeeze_stays_inside_the_range():
    gap = models.rest_field_upper_uT(priors.nominal("magnet_gap_distance_mm") + models._empty_close_gap_extreme_mm())
    assert models._empty_close_gap_extreme_mm() == pytest.approx(-15.0 / (0.5 * priors.gent_young_mpa(30) / 3.0 * 400.0))
    assert gap < models.mlx_range_uT()


def test_magnetic_readings_clip_at_the_configured_range():
    """A load concentrated over one site indents the pad far enough to pass the range: the reading sits at the rail."""
    pad = OPTS["anyskin"]
    p = dataclasses.replace(QUIET, grip_force_N=15.0, skin_young_MPa=0.2)
    tip = GraspState(LayerProfile.block(6, 5.0, 8, 4, 20.0, 20.0, first_cell=1, n_cells=2), "scoop")   # over site 0 only
    b = pad.read(tip, p, models.ReadingStream(1))
    lim = models.mlx_range_uT()
    assert np.all(np.abs(b) <= lim)
    assert b[0] == pytest.approx(lim) and abs(b[1]) < lim
    assert pad.railed(b) and not pad.railed(pad.tare(tip, p, models.ReadingStream(1)))
    fused = OPTS["servo+anyskin"]
    assert fused.can_rail and fused.railed(fused.read(tip, p, models.ReadingStream(1)))
    assert not OPTS["servo"].can_rail and not OPTS["servo"].railed(OPTS["servo"].read(tip, p, models.ReadingStream(1)))


def test_magnet_geometries_outside_the_range_are_refused():
    models.check_magnet_geometry(3.0, "pad")
    with pytest.raises(ValueError, match="outside"):
        models.check_magnet_geometry(2.0, "pad")       # 35 mT at rest (nominal remanence)


def test_axial_field_formula():
    br, d, dia = 1.3, 1.0, 2.0
    assert models.axial_field_T(0.0, br, d, dia) == pytest.approx(br / 2 * d / np.sqrt(1 + d * d))
    z = np.linspace(0, 10, 50)
    assert np.all(np.diff(models.axial_field_T(z, br, d, dia)) < 0)
    # about 14 mT at 3 mm for the 2 x 1 mm N42 magnet (sensor_priors.json magnet_pad_distance_mm note)
    assert 1e3 * models.axial_field_T(3.0, 1.305, d, dia) == pytest.approx(14.0, abs=0.1)


def test_stack_reflectance_adding_rule():
    assert models.stack_reflectance(0, 0.45, 0.3, 0.05) == 0.05
    r = [models.stack_reflectance(n, 0.45, 0.3, 0.05) for n in range(8)]
    assert np.all(np.diff(r) > 0)
    r_inf = (1 + 0.45 ** 2 - 0.3 ** 2 - np.sqrt((1 + 0.45 ** 2 - 0.3 ** 2) ** 2 - 4 * 0.45 ** 2)) / (2 * 0.45)
    assert models.stack_reflectance(60, 0.45, 0.3, 0.05) == pytest.approx(r_inf, rel=1e-6)
    assert models.stack_reflectance(3, 0.8, 0.5, 0.05) < 1.0     # R + T clipped below 1


def test_jaw_opening_input_holds_the_jaws_open():
    base = OPTS["servo"]
    st_free = full(1)
    st_held = GraspState(st_free.profile, "scoop", jaw_opening_mm=2.0)
    a = base.read(st_free, QUIET, models.ReadingStream(1))
    b = base.read(st_held, QUIET, models.ReadingStream(1))
    assert (b[0] - a[0]) * QUIET.gap_mm_per_tick == pytest.approx(2.0 - QUIET.compressed_layer_mm + 10.0 / (0.5 * QUIET.pad_k_N_per_mm3("tpu") * 400), abs=QUIET.gap_mm_per_tick)
