"""The characterization study's seeds and determinism (training/sensors/study.py), and the synthetic grasps."""

from __future__ import annotations

import numpy as np
import pytest

from training.seeds import seed_ranges, training_rng
from training.sensors import study, synthetic
from training.sensors.state import GRASP_KINDS, GraspClass


def test_study_seeds_are_training_range_and_disjoint():
    (lo, hi), _ = seed_ranges()
    spans = []
    for base, n in [(study.CAL_BASE, study.N_CAL_PER_CLASS), (study.TEST_BASE, study.N_TEST_PER_CLASS)]:
        for off in study.KIND_OFFSET.values():
            spans.append((base + off, base + off + 3 * n))
    for a, b in spans:
        assert lo <= a < b <= hi
    spans.sort()
    for (a0, b0), (a1, b1) in zip(spans, spans[1:]):
        assert b0 <= a1


def test_collect_refuses_reserved_seeds():
    from training.seeds import ReservedSeedError
    from training.sensors import models
    with pytest.raises(ReservedSeedError):
        study.collect({"servo": models.options()["servo"]}, 2_000_000_000, 1, "scoop", "prior")


@pytest.mark.parametrize("kind", GRASP_KINDS)
def test_synthetic_states_have_the_requested_class(kind):
    for s in range(200):
        for cls in GraspClass:
            st = synthetic.sample_state(cls, kind, training_rng(s))
            assert st.true_class == cls


def test_synthetic_draws_consume_six_uniforms():
    for cls in GraspClass:
        g1, g2 = training_rng(9), training_rng(9)
        synthetic.sample_state(cls, "scoop", g1)
        g2.uniform(size=6)
        assert g1.uniform() == g2.uniform()


def test_small_study_is_deterministic_and_complete():
    a = study.study(10, 10)
    b = study.study(10, 10)
    assert a == b
    from training.sensors import models
    assert set(a) == set(models.options())
    for key, by_mode in a.items():
        assert set(by_mode) == set(study.MODES)
        for mode in by_mode:
            for kind in GRASP_KINDS:
                res = by_mode[mode][kind]
                assert np.array(res["confusion_counts"]).sum() == 30
                assert 0 <= res["balanced_accuracy"] <= 1
                assert ("rail_fraction" in res) == models.options()[key].can_rail
                if "rail_fraction" in res:
                    assert 0 <= res["rail_fraction"] <= 1
    assert {k for k, m in models.options().items() if m.can_rail} >= {"vcnl4040", "magpad", "anyskin", "maggap"}


def test_wilson_interval():
    lo, hi = study.wilson(0, 10)
    assert lo == 0.0 and 0.27 < hi < 0.28
    lo, hi = study.wilson(10, 10)
    assert hi == pytest.approx(1.0) and 0.72 < lo < 0.73
    assert study.wilson(0, 0) == (0.0, 1.0)
