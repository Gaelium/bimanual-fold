"""Force balance of the force-limited squeeze (training/sensors/pinch.py)."""

from __future__ import annotations

import numpy as np
import pytest

from training.sensors.pinch import series, settle
from training.sensors.state import LayerProfile

K = 0.676      # N/mm^3, a 40A pad 2.5 mm thick
T = 0.324      # mm, one compressed layer at the nominal priors
F = 10.0


def block(n, insertion=20.0, first=0, n_cells=None):
    return LayerProfile.block(n, insertion, 8, 4, 20.0, 20.0, first, n_cells)


def test_empty_close_presses_the_pads_together():
    p = block(0)
    pin = settle(p, T, K, K, F)
    assert pin.gap_mm == pytest.approx(-F / (series(K, K) * 400.0))
    assert pin.force_N == pytest.approx(F)


@pytest.mark.parametrize("n", [1, 2, 4, 6])
def test_full_coverage_opens_by_the_stack_and_indents_the_same(n):
    empty = settle(block(0), T, K, K, F)
    pin = settle(block(n), T, K, K, F)
    assert pin.gap_mm - empty.gap_mm == pytest.approx(n * T)
    a = block(n).cell_area_mm2
    np.testing.assert_allclose(pin.indentation_mm(K, a), empty.indentation_mm(K, a))


def test_partial_coverage_balances_the_force_and_grows_with_layers():
    gaps = []
    for n in range(0, 7):
        pin = settle(block(n, insertion=6.0, first=1, n_cells=2), T, K, K, F)
        assert pin.force_N == pytest.approx(F)
        assert np.all(pin.cell_force_N >= 0)
        gaps.append(pin.gap_mm)
    assert np.all(np.diff(gaps) > 0)


def test_exact_solution_matches_bisection_on_random_profiles():
    rng = np.random.default_rng(0)
    for _ in range(50):
        counts = rng.integers(0, 6, size=(8, 4))
        prof = LayerProfile(counts, 20.0, 20.0)
        ku, kl = rng.uniform(0.05, 1.5, size=2)
        f = rng.uniform(5, 15)
        pin = settle(prof, T, ku, kl, f)
        ka = series(ku, kl) * prof.cell_area_mm2
        s = counts * T
        lo, hi = -100.0, float(s.max())
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if ka * np.clip(s - mid, 0, None).sum() > f:
                lo = mid
            else:
                hi = mid
        assert pin.gap_mm == pytest.approx(0.5 * (lo + hi), abs=1e-9)


def test_position_limited_stop():
    pin = settle(block(2), T, K, K, F, jaw_opening_mm=0.6)
    assert pin.position_limited and pin.gap_mm == 0.6
    assert pin.force_N == pytest.approx(series(K, K) * 400.0 * (2 * T - 0.6))
    free = settle(block(2), T, K, K, F, jaw_opening_mm=-5.0)
    assert not free.position_limited and free.force_N == pytest.approx(F)


def test_bad_inputs_are_refused():
    with pytest.raises(ValueError):
        settle(block(1), 0.0, K, K, F)
    with pytest.raises(ValueError):
        settle(block(1), T, K, K, -1.0)
