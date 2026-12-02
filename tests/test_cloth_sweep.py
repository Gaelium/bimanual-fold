"""Flex feasibility sweep: candidate grid, stages and summaries (training/cloth/sweep.py, decision 028)."""

from __future__ import annotations

import pytest

from training.cloth import priors, sweep


def test_every_candidate_is_a_valid_configuration():
    for name in sweep.CANDIDATES:
        cfg, script = sweep.candidate(name)
        cfg.validate()
        assert script.to_dict()


def test_recommended_configuration_is_tested_at_both_table_friction_ends():
    """Decision 028 says elliptic_margin holds the whole table-friction prior; the grid must run it at both ends."""
    lo, hi = priors.prior_range("friction_cloth_surface")
    em, _ = sweep.candidate("elliptic_margin")
    for name, mu in (("elliptic_margin_mu_lo", lo), ("elliptic_margin_mu_hi", hi)):
        cfg, script = sweep.candidate(name)
        assert cfg.friction_table == mu
        assert cfg.cone == em.cone == "elliptic" and cfg.margin == em.margin
        assert cfg.to_dict() | {"friction_table": em.friction_table} == em.to_dict()


def test_grid_stage_runs_on_the_full_runs_seeds():
    """The grid run is paired with the full run: same 50 training seeds (tucks included)."""
    assert sweep.STAGE_SEEDS["grid"] == sweep.STAGE_SEEDS["full"] == (1000, 50)


def _episode(rest, steps_rest, final, success=True):
    return {"ok": True, "finite": True, "exploded": False, "rest_stretch": rest, "final_rest_stretch": final,
            "steps": [{"rest_stretch": v, "layering": {"fraction": 0.0}} for v in steps_rest],
            "metric": {"success": success, "iou": 0.8, "area_ratio": 0.3}, "warnings": {}, "task_wall_s": 10.0}


def test_summary_reports_rest_stretch_after_the_folds():
    """Gate B's "< 1.3x at rest" covers the folded states, not only the start settle."""
    rs = [_episode(1.01, [1.05, 1.10, 1.08], 1.07), _episode(1.02, [1.04, 1.35, 1.20], 1.31)]
    s = sweep.summarize(rs)
    assert s["rest_stretch_max"] == 1.02  # after the start settle, as before
    assert s["rest_stretch_folded_max"] == pytest.approx(1.35)
    assert s["rest_stretch_folded_over_1.3"] == 1
