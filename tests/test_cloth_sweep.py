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


# --- review round 2: the memory rule's process cap, and estimates at the run's own process count ---------------------

def test_default_process_count_is_within_the_memory_rule():
    """Since the crash of 2 Dec 2026 no multi-process job runs more than 10 processes (decision 028, study 3.6)."""
    assert sweep.MAX_PROCESSES == 10
    assert 1 <= sweep.PROCESSES <= sweep.MAX_PROCESSES


@pytest.mark.parametrize("n", ["11", "14", "0"])
def test_process_counts_outside_the_cap_are_refused_before_anything_runs(monkeypatch, n):
    ran = []
    monkeypatch.setattr(sweep, "run", lambda *a, **k: ran.append(a))
    with pytest.raises(SystemExit):
        sweep.main(["screen", "--processes", n, "--no-record"])
    assert not ran


def test_episodes_per_hour_estimate_is_at_the_runs_own_process_count():
    """Registry line 20261202-145554-B-flex-grid (10 processes) carries `episodes_per_hour_at_14_processes_est`: 14 x 3600 / mean
    wall, 40% above an estimate at its own 10 processes. The estimate's key must name the count it was made at."""
    rs = [_episode(1.01, [1.05], 1.02) for _ in range(3)]  # task_wall_s 10 s each
    s = sweep.summarize(rs, processes=7)
    assert s["episodes_per_hour_at_7_processes_est"] == pytest.approx(7 * 3600.0 / 10.0)
    assert s["processes"] == 7
    assert not [k for k in s if "at_14_processes" in k]
    assert not [k for k in sweep.summarize(rs) if k.startswith("episodes_per_hour")]  # no count, no estimate


def test_every_config_of_a_multi_config_run_gets_the_runs_process_count():
    results = {"base": [_episode(1.01, [1.05], 1.02)], "iter200": [_episode(1.01, [1.05], 1.02)]}
    out = sweep.summaries(results, wall_s=100.0, processes=10)
    assert all(v["processes"] == 10 and "episodes_per_hour_at_10_processes_est" in v for v in out.values())
    assert not any("episodes_per_hour_measured" in v for v in out.values())  # wall time measures a single-config run only
    one = sweep.summaries({"base": results["base"]}, wall_s=100.0, processes=10)
    assert one["base"]["episodes_per_hour_measured"] == pytest.approx(36.0)


def test_run_refuses_more_processes_than_the_cap(tmp_path):
    """Called from code rather than the command line, the pool still never starts above the cap."""
    with pytest.raises(ValueError):
        sweep.run("screen", ["base"], [100], True, "zero", 11, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_summary_reports_layering_at_each_extra_threshold():
    rs = []
    for k in (1, 3):
        ep = _episode(1.01, [1.05, 1.10, 1.08], 1.07)
        for i, st in enumerate(ep["steps"]):
            st["layering"] = {"fraction": 0.01 * i * k}
            st["layering_also"] = [{"tau_m": 9.19e-4, "fraction": 0.02 * i * k}]
        rs.append(ep)
    s = sweep.summarize(rs)
    assert s["layering_per_fold"]["hem_up"]["mean"] == pytest.approx(0.04)
    also = s["layering_per_fold_also"]["0.000919"]
    assert also["hem_up"]["mean"] == pytest.approx(0.08) and also["left_side"]["mean"] == 0.0
    assert also["right_side"]["max"] == pytest.approx(0.06)
    assert "layering_per_fold_also" not in sweep.summarize([_episode(1.01, [1.05], 1.02)])


class _Stop(Exception):
    pass


def test_extra_layering_thresholds_reach_every_episode_from_the_command_line(monkeypatch):
    got = {}

    def fake_run(*a, **k):
        got.update(k)
        raise _Stop

    monkeypatch.setattr(sweep, "run", fake_run)
    with pytest.raises(_Stop):
        sweep.main(["grid", "--configs", "base", "--processes", "2", "--layering-also-tau", "0.000919", "--no-record"])
    assert got["layering_also_tau"] == (0.000919,)
    for bad in ("-0.001", "x", "0"):
        with pytest.raises(SystemExit):
            sweep.main(["grid", "--configs", "base", "--layering-also-tau", bad, "--no-record"])
