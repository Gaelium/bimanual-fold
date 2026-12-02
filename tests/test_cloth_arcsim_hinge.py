"""The factor from Wang et al.'s / ARCSim's hinge coefficient k to a continuum bending rigidity B (decision 026)."""

from __future__ import annotations

import pytest

from training.studies.cloth_priors import arcsim_hinge as ah


def test_right_grid_bent_along_an_axis_gives_a_quarter() -> None:
    # Edges parallel to the bend axis turn by kappa h, the diagonals not at all: B = k / 4 (module docstring).
    for angle in (0.0, 90.0):
        assert ah.b_over_k("right", angle) == pytest.approx(0.25, rel=0.01)


def test_equilateral_mesh_is_isotropic_at_a_quarter() -> None:
    for angle in (0.0, 20.0, 45.0, 75.0, 110.0):
        assert ah.b_over_k("equilateral", angle) == pytest.approx(0.25, rel=0.005)


def test_right_grid_bent_across_its_diagonals_is_three_times_stiffer() -> None:
    # At 45 deg the diagonals lie across the bend: legs turn by kappa h (2 per cell, k kappa^2 h^2 / 8 each) and
    # diagonals by kappa h / sqrt(2) (1 per cell, l^2 / (2 a) = 1, k kappa^2 h^2 / 8): 3 k kappa^2 / 8 per area.
    assert ah.b_over_k("right", 45.0) == pytest.approx(0.75, rel=0.01)
    # At 135 deg they lie along the bend axis and the quarter comes back.
    assert ah.b_over_k("right", 135.0) == pytest.approx(0.25, rel=0.01)


def test_factor_does_not_depend_on_curvature_or_spacing() -> None:
    base = ah.b_over_k("equilateral", 30.0)
    assert ah.b_over_k("equilateral", 30.0, kappa=1.0) == pytest.approx(base, rel=1e-3)
    assert ah.b_over_k("equilateral", 30.0, h=0.01) == pytest.approx(base, rel=1e-3)
