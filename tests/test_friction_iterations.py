"""Decision 037 (Connor, 5 Dec 2026): the training cloth's name, the iteration-cap check's variant, the per-step solver
iteration counts the fold-rate runs now keep, and the reading docs/studies/friction-iterations.md fixed before the
check ran (training/cloth/fold_rate.py: `cap_check` and its parts)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from training.cloth import fold_rate as fr
from training.cloth import scripted_fold as sf
from training.cloth import sweep
from training.cloth.scene import SceneConfig, scene_xml, with_overrides
from training.garment.mesh import MeshConfig

IT200 = "emp256_m0.5_2k_mu_mem256_it200"


# --- the training cloth and the check's variant ----------------------------------------------------------------------

def test_training_cloth_is_connors_choice_and_keeps_the_cap_of_100():
    """Connor, 5 Dec 2026: "(a). Adopt emp256_m0.5_2k_mu_mem256 as the training cloth" -- condim-3 cloth contacts
    (decision 026's mu 0.404 acting), elliptic cones, a 256 MB arena. The check at 200 iterations is not a config change."""
    assert sweep.TRAINING_CLOTH == "emp256_m0.5_2k_mu_mem256"
    cfg, script = sweep.candidate(sweep.TRAINING_CLOTH)
    assert (cfg.cloth_condim, cfg.cone, cfg.memory_mb) == (3, "elliptic", 256)
    assert cfg.friction_cloth == pytest.approx(0.404)
    assert (cfg.solver, cfg.iterations, cfg.ls_iterations) == ("CG", 100, 50)
    assert sweep.candidate_mesh(sweep.TRAINING_CLOTH) == MeshConfig(target_vertices=2000)
    assert script == sweep.candidate("emp256_m0.5_2k")[1]


def test_training_cloth_is_what_the_reference_run_recorded():
    """The check pairs with run 20261204-194012-B-flex-fold-rate and re-runs its configuration: the candidate as this code
    builds it must be the one that run recorded, field for field."""
    ref_run, ref_cfg = fr.CAP_CHECK_REF.split(":")
    assert ref_cfg == sweep.TRAINING_CLOTH
    lines = [json.loads(x) for x in (fr.REPO_ROOT / "experiments" / "registry.jsonl").read_text().splitlines()]
    (line,) = [x for x in lines if x["run_id"] == ref_run]
    assert line["seeds"] == {"range": [1000, 1050]} and not line["dirty"]
    assert json.loads(json.dumps(sweep.candidate_record(ref_cfg))) == line["config"]["candidates"][ref_cfg]


def test_cap_check_variant_changes_the_iteration_cap_and_nothing_else():
    base, s1 = sweep.candidate(sweep.TRAINING_CLOTH)
    it, s2 = sweep.candidate(IT200)
    assert it.iterations == 200 and it.ls_iterations == base.ls_iterations == 50
    assert it.to_dict() | {"iterations": 100} == base.to_dict() and it.hash() != base.hash()
    assert s1 == s2 and sweep.candidate_mesh(IT200) == sweep.candidate_mesh(sweep.TRAINING_CLOTH)
    xml = scene_xml(sf.seeded_garment(1000, tuck=False), it)
    assert 'iterations="200" ls_iterations="50"' in xml and 'size memory="256M"' in xml


def test_cap_check_variant_stays_out_of_every_recorded_stage():
    assert IT200 in sweep.FRICTION_CHECK_CANDIDATES and IT200 in sweep.CANDIDATES
    assert len(sweep.GRID_CANDIDATES) == 39 and IT200 not in sweep.GRID_CANDIDATES
    assert IT200 not in sweep.LAYER_CANDIDATES and IT200 not in sweep.FOLD_RATE_CANDIDATES


# --- per-step solver iterations --------------------------------------------------------------------------------------

FAST = sf.FoldScript(start_settle=0.05, approach_height=0.02, descend_speed=0.4, close_time=0.05, carry_speed=2.0,
                     release_time=0.03, rise_time=0.03, settle_time=0.05, final_settle=0.05)


def test_boundary_recorder_counts_every_physics_steps_iterations():
    """The histograms count every physics step of the episode, once, and agree with the episode's own counters; the cap
    comes from the model; the cloth is one island; the states and the outcome are unchanged."""
    cfg = with_overrides(SceneConfig(), timestep=0.01, iterations=37)
    mesh = sf.seeded_garment(7, tuck=False)
    plain = sf.run_episode(mesh, cfg, FAST, rng=sf.episode_rng(7))
    rec = fr.BoundaryRecorder()
    r = sf.run_episode(mesh, cfg, FAST, rng=sf.episode_rng(7), recorder=rec)
    assert r["metric"] == plain["metric"] and r["physics_steps"] == plain["physics_steps"]
    r["solver_iter"] = it = rec.iterations()
    assert it["cap"] == 37 and it["nisland_max"] == 1
    assert list(it["hist"]) == list(fr.PHASES)
    assert all(0 <= int(k) <= 37 for c in it["hist"].values() for k in c)
    assert fr.histogram_matches_episode(r)
    h = fr.pooled_iterations([r])
    assert h.shape == (38,) and int(h.sum()) == r["physics_steps"]
    json.dumps(r["solver_iter"])  # the episode line stays plain JSON


def test_pooled_iterations_by_group_and_phase():
    r = {"solver_iter": {"cap": 4, "hist": {"start_settle": {"1": 2}, "hem_up:carry": {"4": 3, "2": 1},
                                            "hem_up:settle": {"3": 1}, "left_side:carry": {"4": 1}}}}
    assert fr.pooled_iterations([r]).tolist() == [0, 2, 1, 1, 4]
    assert fr.pooled_iterations([r], groups=("hem_up",)).tolist() == [0, 0, 1, 1, 3]
    assert fr.pooled_iterations([r], phases=("hem_up:carry",)).tolist() == [0, 0, 1, 0, 3]
    assert fr.pooled_iterations([r, r]).tolist() == [0, 4, 2, 2, 8]
    with pytest.raises(ValueError):
        fr.pooled_iterations([r, {"solver_iter": {"cap": 5, "hist": {}}}])


def test_histogram_stats_nearest_rank_and_the_cap():
    h = np.zeros(101, dtype=np.int64)
    h[10], h[50], h[100] = 90, 5, 5  # 100 steps
    st = fr.histogram_stats(h)
    assert st["steps"] == 100 and st["mean"] == pytest.approx((900 + 250 + 500) / 100)
    assert st["median"] == 10 and st["p95"] == 50 and st["max"] == 100
    assert st["at_cap_steps"] == 5 and st["at_cap_share"] == pytest.approx(0.05)
    h[50] = 4  # 99 steps: 95% is 94.05 steps, so the 95th step's count, which is at the cap
    assert fr.histogram_stats(h)["p95"] == 100
    assert fr.histogram_stats(np.zeros(5, np.int64)) == {"cap": 4, "steps": 0}


def test_recorded_iterations_are_step_weighted():
    rs = [{"physics_steps": 100, "solver_iter_mean": 90.0, "solver_iter_max": 100},
          {"physics_steps": 300, "solver_iter_mean": 50.0, "solver_iter_max": 99}]
    st = fr.iteration_summary_recorded(rs, 100)
    assert st["mean"] == pytest.approx((9000 + 15000) / 400) and st["episode_mean_of_means"] == pytest.approx(70.0)
    assert st["episodes_with_a_step_at_cap"] == 1 and st["p95"] is None and st["at_cap_share"] is None


def test_histogram_must_match_the_episode_counters():
    r = {"physics_steps": 3, "solver_iter_mean": 2.0, "solver_iter_max": 3, "ok": True,
         "solver_iter": {"cap": 5, "hist": {"start_settle": {"1": 1, "2": 1, "3": 1}}}}
    assert fr.histogram_matches_episode(r)
    assert not fr.histogram_matches_episode({**r, "physics_steps": 4})  # a step not counted
    assert fr.histogram_matches_episode({**r, "physics_steps": 4, "ok": False})  # the failing step is never captured
    assert not fr.histogram_matches_episode({**r, "solver_iter_max": 4})


# --- the reading (docs/studies/friction-iterations.md, fixed before the run) -----------------------------------------

def _ep(seed, success, lay_hem, lay_side=0.002, iou=0.8):
    lay = [{"layering": {"fraction": lay_side}}, {"layering": {"fraction": lay_side}}, {"layering": {"fraction": lay_hem}}]
    return {"seed": seed, "ok": True, "steps": lay, "metric": {"success": success, "iou": iou, "iou_ok": success,
                                                               "area_ok": True, "on_table_ok": True, "steps_ok": True}}


def _runs(n_success_ref, n_success_new, hem_ref, hem_new, n=50):
    ref = [_ep(1000 + i, i < n_success_ref, hem_ref[i]) for i in range(n)]
    new = [_ep(1000 + i, i < n_success_new, hem_new[i]) for i in range(n)]
    return new, ref


RNG = np.random.default_rng(37)
HEM_REF = 0.0113 + 0.004 * RNG.standard_normal(50)


def test_crossings_fall_and_folds_hold_is_friction_doing_the_folding():
    new, ref = _runs(38, 38, HEM_REF, HEM_REF - 0.004 - 0.001 * np.abs(RNG.standard_normal(50)))
    got = fr.cap_check(new, ref)
    assert got["crossings_fall"] and not got["folds_fall"]
    assert got["outcome"] == "friction is doing the folding"
    assert got["layering_hem"]["lower"] == 50 and got["layering_hem"]["p_wilcoxon"] < 1e-6


def test_crossings_unchanged_and_folds_hold_clears_the_cap():
    new, ref = _runs(38, 37, HEM_REF, HEM_REF + 0.0005 * RNG.standard_normal(50))
    got = fr.cap_check(new, ref)
    assert not got["crossings_fall"] and not got["folds_fall"]
    assert got["outcome"] == "the cap is not behind the hem fold's crossings"


def test_four_fewer_folds_is_a_fall_even_without_a_significant_test():
    """38 -> 34: 4 lost, 0 gained, exact p = 0.125 > 0.05, but 4 or more fewer reads as 'folds fall'."""
    new, ref = _runs(38, 34, HEM_REF, HEM_REF - 0.005)
    got = fr.cap_check(new, ref)
    assert got["folds"]["lost"] == 4 and got["folds"]["p_exact"] == pytest.approx(0.125)
    assert got["folds_fall"] and got["crossings_fall"] and got["outcome"] == "folds fall: stop and report"
    new, ref = _runs(38, 35, HEM_REF, HEM_REF)  # 3 fewer, p = 0.25: folds hold
    assert not fr.cap_check(new, ref)["folds_fall"]


def test_more_folds_or_higher_crossings_never_read_as_a_fall():
    new, ref = _runs(30, 40, HEM_REF, HEM_REF + 0.005)
    got = fr.cap_check(new, ref)
    assert not got["folds_fall"] and not got["crossings_fall"]
    assert got["layering_hem"]["higher"] == 50  # significantly higher is not "crossings fall"


def test_layering_paired_is_scipys_two_sided_wilcoxon():
    from scipy.stats import wilcoxon

    hem_new = HEM_REF - 0.001 * RNG.standard_normal(50)
    new, ref = _runs(38, 38, HEM_REF, hem_new)
    got = fr.layering_paired(new, ref)
    assert got["p_wilcoxon"] == pytest.approx(wilcoxon(hem_new, HEM_REF).pvalue)
    assert got["method"] == "exact" and got["pairs"] == 50
    assert got["new_mean"] == pytest.approx(hem_new.mean()) and got["ref_mean"] == pytest.approx(HEM_REF.mean())
    same = fr.layering_paired(ref, ref)
    assert same["p_wilcoxon"] == 1.0 and same["equal"] == 50
    tied = fr.layering_paired(*_runs(38, 38, HEM_REF, np.where(np.arange(50) < 5, HEM_REF, HEM_REF - 0.001)))
    assert tied["method"] == "asymptotic" and tied["equal"] == 5


def test_layering_by_fold_reads_connors_ruling_on_the_mean():
    """< 1% after each side fold, a 2% mean after the hem fold; episodes at or over 1% reported, not barred."""
    rs = [_ep(1000 + i, True, 0.015, lay_side=0.009) for i in range(50)]
    got = fr.layering_by_fold(rs)
    assert got["left_side"]["within_ruling"] and got["right_side"]["within_ruling"] and got["hem_up"]["within_ruling"]
    assert got["hem_up"]["at_or_over_1pct"] == 50 and got["hem_up"]["ruled_bar_mean"] == 0.02
    assert not fr.layering_by_fold([_ep(1, True, 0.021)])["hem_up"]["within_ruling"]
    assert not fr.layering_by_fold([_ep(1, True, 0.001, lay_side=0.01)])["left_side"]["within_ruling"]


def test_reproduction_compares_success_iou_and_every_folds_layering():
    ref = [_ep(1000 + i, i < 38, 0.01) for i in range(50)]
    assert fr.reproduction(ref, ref) == {"pairs": 50, "identical": 50, "differ": [], "unpaired_seeds": []}
    rep = [dict(r) for r in ref]
    rep[3] = _ep(1003, True, 0.0100001)
    assert fr.reproduction(rep, ref)["differ"] == [1003]


# --- the sequential run ----------------------------------------------------------------------------------------------

def test_sequential_run_gives_each_configuration_its_own_rate_and_power(monkeypatch, tmp_path):
    calls = []

    def fake_run(configs, seeds, processes, out, append=False):
        calls.append((list(configs), append))
        out.mkdir(parents=True, exist_ok=True)
        rs = [{**_ep(s, True, 0.01), "config": configs[0], "task_wall_s": 100.0} for s in seeds]
        return {configs[0]: rs}, 900.0 if configs[0] == sweep.TRAINING_CLOTH else 1800.0

    monkeypatch.setattr(fr, "run", fake_run)
    monkeypatch.setattr(fr, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(fr, "record_fields", lambda: {"bimanual_fold_commit": "a" * 40, "robot_sim_commit": "b" * 40,
                                                      "dirty": False})
    monkeypatch.setattr(sweep, "power_state", lambda: "AC Power; 90%; charging")
    fr.main(["run", "--configs", f"{sweep.TRAINING_CLOTH},{IT200}", "--sequential", "--seeds", "4", "--processes", "2",
             "--slug", "friction-iter-check", "--no-record"])
    assert calls == [([sweep.TRAINING_CLOTH], False), ([IT200], True)]
    (run_dir,) = (tmp_path / "runs").iterdir()
    assert run_dir.name.endswith("-B-friction-iter-check")
    s = json.loads((run_dir / "summary.json").read_text())
    assert s["wall_s"] == 2700.0 and s["config"]["sequential"] is True
    assert s["summary"][sweep.TRAINING_CLOTH]["episodes_per_hour_measured"] == pytest.approx(4 / 900 * 3600)
    assert s["summary"][IT200]["episodes_per_hour_measured"] == pytest.approx(4 / 1800 * 3600)
    assert set(s["power"]["per_config"]) == {sweep.TRAINING_CLOTH, IT200}


def test_default_run_keeps_its_config_and_slug(monkeypatch, tmp_path):
    """Without --sequential the config has no new key, so the 4 Dec runs' config hashes are what this code writes."""
    def fake_run(configs, seeds, processes, out, append=False):
        out.mkdir(parents=True, exist_ok=True)
        return {c: [{**_ep(s, True, 0.01), "config": c, "task_wall_s": 1.0} for s in seeds] for c in configs}, 10.0

    monkeypatch.setattr(fr, "run", fake_run)
    monkeypatch.setattr(fr, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(fr, "record_fields", lambda: {})
    monkeypatch.setattr(sweep, "power_state", lambda: None)
    fr.main(["run", "--configs", "emp256_m0.5_2k", "--seeds", "2", "--processes", "1", "--no-record"])
    (run_dir,) = (tmp_path / "runs").iterdir()
    assert run_dir.name.endswith("-B-flex-fold-rate")
    assert "sequential" not in json.loads((run_dir / "summary.json").read_text())["config"]


# --- the figure ------------------------------------------------------------------------------------------------------

def _with_iters(r, cap, rng):
    hist = {p: {str(int(k)): 1 for k in rng.integers(1, cap + 1, 3)} for p in fr.PHASES}
    return {**r, "solver_iter": {"cap": cap, "nisland_max": 1, "hist": hist}}


def test_figure_draws_from_records(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("friction_iterations_fig", fr.REPO_ROOT / "figures" / "friction_iterations.py")
    fig = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fig)
    rng = np.random.default_rng(0)
    new, ref = _runs(38, 38, HEM_REF, HEM_REF - 0.002)
    new = [_with_iters(r, 200, rng) for r in new]
    repro = [_with_iters(r, 100, rng) for r in ref]
    out = fig.figure(new, repro, ref, tmp_path / "iterations.png")
    assert out.exists() and out.stat().st_size > 10_000


def test_episode_extras_carry_the_per_step_iterations_only_when_recorded():
    rng = np.random.default_rng(1)
    ref = [_ep(1000 + i, True, 0.01) for i in range(5)]
    assert "solver_iter_per_step" not in fr.episode_extras(ref)  # the 4 Dec runs' records: no histograms, no new key
    got = fr.episode_extras([_with_iters(r, 100, rng) for r in ref])["solver_iter_per_step"]
    assert got["all"]["cap"] == 100 and got["episodes"] == 5 and set(got["groups"]) == set(fr.GROUPS)



def _crashed(seed, config=IT200):
    """An episode that raised, as `fold_rate._task` keeps it: no states, no histograms."""
    return {"config": config, "seed": seed, "error": "RuntimeError: boom", "traceback": "...", "ok": False,
            "finite": False, "metric": {"success": False}, "task_wall_s": 1.0, "pid": 1}


def test_a_crashed_episode_is_skipped_and_counted_not_a_crash():
    """A crash is a result too (`_task` keeps it), so the per-step iteration summary skips an episode without histograms
    and says how many it skipped, instead of raising KeyError on it."""
    rng = np.random.default_rng(2)
    recs = [_with_iters(_ep(1000 + i, True, 0.01), 100, rng) for i in range(4)] + [_crashed(1004)]
    it = fr.iteration_summary(recs)
    assert it["episodes"] == 4 and it["episodes_without_histograms"] == 1
    assert it["all"] == fr.histogram_stats(fr.pooled_iterations(recs[:4]))
    assert not fr.histogram_matches_episode(recs[-1])  # nothing to match, and no error
    got = fr.episode_extras(recs)["solver_iter_per_step"]
    assert got["episodes"] == 4 and got["episodes_without_histograms"] == 1
    none = fr.iteration_summary([_crashed(1000), _crashed(1001)])
    assert none["episodes"] == 0 and none["episodes_without_histograms"] == 2 and none["all"]["steps"] == 0
    assert fr.iteration_summary(recs[:4])["episodes_without_histograms"] == 0
    counters = [{"physics_steps": 10, "solver_iter_mean": 50.0, "solver_iter_max": 100}] * 2
    rec = fr.iteration_summary_recorded(counters + [_crashed(1002, sweep.TRAINING_CLOTH)], 100)
    assert rec["steps"] == 20 and rec["mean"] == pytest.approx(50.0) and rec["episodes_without_counters"] == 1


def test_cap_check_and_figure_report_a_run_with_a_crashed_episode(monkeypatch, tmp_path):
    import importlib.util

    rng = np.random.default_rng(3)
    new, ref = _runs(38, 38, HEM_REF, HEM_REF - 0.002)
    counters = {"physics_steps": 10, "solver_iter_mean": 90.0, "solver_iter_max": 100}  # every finished episode's
    ref = [{**r, **counters} for r in ref]
    repro = [_with_iters(r, 100, rng) for r in ref]
    new = [_with_iters({**r, **counters}, 200, rng) for r in new[:-1]] + [_crashed(1049)]
    eps = {("CHK", IT200): new, ("CHK", sweep.TRAINING_CLOTH): repro, ("REF", sweep.TRAINING_CLOTH): ref}
    monkeypatch.setattr(fr, "_episodes", lambda run, cfg: eps[(run, cfg)])
    monkeypatch.setattr(fr, "_summary", lambda run: {"summary": {}, "power": None})
    out = tmp_path / "cap-check.json"
    assert fr.main(["cap-check", "--run", "CHK", "--ref", f"REF:{sweep.TRAINING_CLOTH}", "--out", str(out)]) == 0
    got = json.loads(out.read_text())
    assert got["iterations"]["new"]["episodes"] == 49 and got["iterations"]["new"]["episodes_without_histograms"] == 1
    assert got["facts"]["new"]["errors"] == 1 and got["layering"]["new"]["hem_up"]["measured"] == 49
    spec = importlib.util.spec_from_file_location("friction_iterations_fig", fr.REPO_ROOT / "figures" / "friction_iterations.py")
    fig = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fig)
    assert fig.figure(new, repro, ref, tmp_path / "iterations.png").exists()


# --- this item's registry line ---------------------------------------------------------------------------------------

CHECK_RUN = "20261205-205439-B-friction-iter-check"


def test_the_checks_registry_line_uses_the_study_seeds_and_both_caps():
    """The check ran on the 50 study seeds (training range; not Gate B's 20000-21999, not the reserved range), from a
    clean tree, with the training cloth at 100 iterations and the check's variant at 200, one pool each."""
    held = json.loads((fr.REPO_ROOT / "experiments" / "heldout_seeds.json").read_text())
    lo, hi = held["reserved_range"]
    lines = [json.loads(x) for x in (fr.REPO_ROOT / "experiments" / "registry.jsonl").read_text().splitlines()]
    mine = [x for x in lines if x["run_id"].endswith("-B-friction-iter-check")]
    assert CHECK_RUN in {x["run_id"] for x in mine}
    for line in mine:
        a, b = line["seeds"]["range"]
        assert (a, b) == (1000, 1050) and b - 1 < 20000 and b - 1 < lo
        assert line["kind"] == "study" and line["gate"] is None and not line["dirty"]
    (line,) = [x for x in mine if x["run_id"] == CHECK_RUN]
    cands = line["config"]["candidates"]
    assert list(cands) == [sweep.TRAINING_CLOTH, IT200] and line["config"]["sequential"] is True
    assert cands[sweep.TRAINING_CLOTH]["scene"]["iterations"] == 100 and cands[IT200]["scene"]["iterations"] == 200
    assert json.loads(json.dumps(sweep.candidate_record(IT200))) == cands[IT200]
    assert set(line["power"]["per_config"]) == {sweep.TRAINING_CLOTH, IT200}
