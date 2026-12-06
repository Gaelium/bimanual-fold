"""XPBD sweep summaries (decision 030): stability counts, layering per fold over every episode, the pre-check."""

import math

import pytest

from training.cloth import xpbd_sweep as xs


def ep(seed, exploded=False, folds=3, lay=(0.0, 0.0, 0.0), success=True, off_table=0, tuck=False):
    steps = [{"step": f, "ok": not (exploded and i == folds - 1), **({} if exploded and i == folds - 1 else
                                                                    {"layering": {"fraction": lay[i]}, "rest_stretch": 1.02})}
             for i, f in enumerate(xs.FOLDS[:folds])]
    return {"seed": seed, "steps": steps, "exploded": exploded, "finite": True, "ok": not exploded and folds == 3,
            "metric": {"success": success and not exploded, "iou": 0.8, "area_ratio": 0.25, "vertices_off_table": off_table},
            "layering_start": {"fraction": 0.0}, "rest_stretch": 1.004, "rest_stretch_worst": 1.02 if not exploded else math.nan,
            "peak_stretch": 2.5 if exploded else 1.2, "sim_time_s": 11.4, "rtf": 0.5, "tuck": tuck, "capacity": {}}


def test_unstable_episodes_are_counted_not_averaged():
    rs = [ep(1, lay=(0.002, 0.004, 0.008)), ep(2, exploded=True, folds=3, lay=(0.001, 0.002, 0)), ep(3, exploded=True, folds=1)]
    s = xs.summarize_xpbd(rs, wall_s=36.0)
    assert (s["stable"], s["unstable"]) == (1, 2)
    assert s["exploded_at_fold"] == {"left_side": 1, "right_side": 0, "hem_up": 1}
    lay = s["layering_after_fold"]
    assert [lay[f]["measured"] for f in xs.FOLDS] == [2, 2, 1]
    assert lay["left_side"]["mean"] == pytest.approx(0.0015) and lay["hem_up"]["per_episode"] == [0.008, None, None]
    assert s["episodes_per_hour_batch"] == pytest.approx(300.0)
    pc = xs.precheck(s)
    assert not pc["every_episode_stable"] and not pc["layering_mean_below_1pct_each_fold"]
    assert pc["layering_mean_per_fold_all_episodes"]["hem_up"] is None


def test_precheck_passes_only_with_every_episode_stable_and_layered_below_1pct():
    rs = [ep(i, lay=(0.001, 0.002, 0.009)) for i in range(4)]
    pc = xs.precheck(xs.summarize_xpbd(rs, wall_s=4.0))
    assert pc["every_episode_stable"] and pc["layering_mean_below_1pct_each_fold"] and pc["rest_stretch_below_1.3"]
    rs[0] = ep(0, lay=(0.001, 0.002, 0.05))  # the mean over episodes of the hem fold is 1.925%
    assert not xs.precheck(xs.summarize_xpbd(rs, wall_s=4.0))["layering_mean_below_1pct_each_fold"]


def test_off_table_is_not_an_explosion():
    s = xs.summarize_xpbd([ep(1, off_table=12), ep(2)], wall_s=2.0)
    assert s["off_table_not_exploded"] == 1 and s["unstable"] == 0


def test_candidates_validate_and_keep_the_grid_starts():
    assert xs.GRID_SEEDS == (1000, 50)
    for name in xs.CANDIDATES:
        cfg, script = xs.candidate(name)
        assert cfg.substeps in (10, 20, 40)
        assert xs.candidate_record(name)["xpbd_hash"] == cfg.hash()


def test_an_episode_that_explodes_in_the_start_settle_is_counted():
    # 20261203-233523-B-xpbd-grid stopped here: s40_cal_hang_high had envs explode before the first fold
    bad = ep(9, exploded=True, folds=0, tuck=True)
    bad.pop("layering_start")
    bad["rest_stretch"] = math.nan
    s = xs.summarize_xpbd([ep(1, tuck=True), bad, ep(2)], wall_s=3.0)
    assert s["exploded_at_start_settle"] == 1 and s["unstable"] == 1
    assert s["layering_start"]["measured"] == 2 and s["layering_start"]["tucked_mean"] == 0.0
    assert s["layering_after_fold"]["left_side"]["measured"] == 2
    assert not xs.precheck(s)["every_episode_stable"]


class _NoPool:
    """Stands in for the multiprocessing context: any Pool is a failure (it would start xpbd-serve processes)."""

    def __init__(self):
        self.pools = []

    def Pool(self, n):  # noqa: N802 (multiprocessing's name)
        self.pools.append(n)
        raise AssertionError(f"a pool of {n} was started")


@pytest.fixture
def no_run(monkeypatch, tmp_path):
    """main() with nothing heavy reachable: no pool, no server, no git, no files in the repo."""
    import tools.robot_sim

    ctx = _NoPool()
    monkeypatch.setattr(xs.mp, "get_context", lambda method: ctx)
    monkeypatch.setattr(xs, "run_candidate", lambda *a, **k: (_ for _ in ()).throw(AssertionError("a candidate ran")))
    monkeypatch.setattr(tools.robot_sim, "run_record_fields", lambda root: {})
    monkeypatch.setattr(xs, "REPO_ROOT", tmp_path)
    return ctx, tmp_path


def test_process_cap_is_the_memory_rule_counting_each_workers_server():
    # each throughput worker starts its own Node xpbd-serve (GPU) process, so a worker counts twice against the
    # memory rule's 10 processes (2 Dec 2026)
    from training.cloth import sweep

    assert xs.MAX_PROCESSES == sweep.MAX_PROCESSES // 2 == 5


@pytest.mark.parametrize("n", [0, 6, 14, 64])
def test_throughput_refuses_a_process_count_outside_the_cap_before_anything_runs(no_run, n):
    ctx, root = no_run
    with pytest.raises(SystemExit):
        xs.main(["throughput", "--configs", "s40_cal_detect4", "--processes", str(n), "--batch", "8", "--no-record"])
    assert ctx.pools == []
    assert not (root / "runs").exists()


def test_the_recorded_throughput_process_counts_stay_allowed():
    # 20261204-002604 / -004158 ran 1 process, 20261204-003209 ran 4
    for n in (1, 4, xs.MAX_PROCESSES):
        assert xs.process_count(str(n)) == n
