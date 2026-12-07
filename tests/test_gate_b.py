"""Gate B runs on the flex cloth (training/cloth/gate_b.py, decision 029): seeds, material, episode kinds, scoring."""

from __future__ import annotations

import importlib.util
import math
import re
from pathlib import Path

import numpy as np
import pytest

from training.cloth import gate_b as gb
from training.cloth import priors, sweep
from training.cloth import scripted_fold as sf
from training.cloth.scene import SceneConfig, with_overrides
from training.seeds import ReservedSeedError

REPO = Path(__file__).resolve().parents[1]
# a short, coarse episode so the tests stay quick (as tests/test_cloth_episode.py); the gate runs the candidate's own
FAST = sf.FoldScript(start_settle=0.05, approach_height=0.02, descend_speed=0.4, close_time=0.05, carry_speed=2.0,
                     release_time=0.03, rise_time=0.03, settle_time=0.05, final_settle=0.05)
CFG = with_overrides(SceneConfig(), timestep=0.01)


@pytest.fixture
def fast_candidate(monkeypatch):
    """gate_b with the fast base scene and script in place of the candidate (no patches, decision 027's mesh)."""
    monkeypatch.setattr(gb.sweep, "candidate", lambda name: (CFG, FAST))
    monkeypatch.setattr(gb.sweep, "candidate_mesh", lambda name: None)
    monkeypatch.setitem(gb.DROP, "fall_settle_s", 0.1)
    monkeypatch.setitem(gb.DROP, "hold_s", 0.05)
    monkeypatch.setitem(gb.DROP, "lift_speed_m_s", 2.0)


def test_seeds_and_kinds():
    assert gb.STAGES == {"fold": (20000, 1000), "stress": (21000, 1000)}
    assert sum(n for _, n in gb.STAGES.values()) == gb.GATE_B_EPISODES == 2000
    assert gb.episode_kind(20000) == gb.episode_kind(20999) == "fold"
    assert gb.episode_kind(21000) == gb.episode_kind(21499) == "pick_place"
    assert gb.episode_kind(21500) == gb.episode_kind(21999) == "drop"
    for s in (19999, 22000, 1000):
        with pytest.raises(ValueError):
            gb.episode_kind(s)
    with pytest.raises(ReservedSeedError):
        gb.episode_kind(2_000_000_000)


def _within(seeds, src) -> bool:
    """Every seed of `seeds` (a {"range": [lo, hi)} or a list) is one of `src`'s seeds."""
    rng = seeds.get("range") if isinstance(seeds, dict) else None
    src_rng = src.get("range") if isinstance(src, dict) else None
    if rng and src_rng:
        return src_rng[0] <= rng[0] and rng[1] <= src_rng[1]
    if isinstance(seeds, list) and seeds and all(isinstance(x, int) and not isinstance(x, bool) for x in seeds):
        return all(src_rng[0] <= x < src_rng[1] for x in seeds) if src_rng else \
            isinstance(src, list) and set(seeds) <= set(src)
    return False


GATE_B_STATE_LOGS = ("-B-gate-fold", "-B-gate-stress")  # Gate B's episode runs: the runs that log cloth states
# A Gate B run's id, anchored (PR #17's post-approval review): "-B-gate-" anywhere in an id is not enough
GATE_B_RUN_ID = re.compile(r"^\d{8}-\d{6}-B-gate-")
PHASE_E_RUN_ID = re.compile(r"^\d{8}-\d{6}-E-")


def _is_gate_b_run(rec: dict) -> bool:
    """A Gate B run: its run_id starts `YYYYMMDD-HHMMSS-B-gate-` and its registry line's phase is B."""
    return bool(GATE_B_RUN_ID.match(rec["run_id"])) and rec.get("phase") == "B"


def _rerender_runs(recs: list[dict]) -> set:
    """Runs that only re-render cloth states a Gate B run logged (Connor, 5 Dec 2026, option (a)).

    A run qualifies when the first space-separated token of its `config.cloth_source` (or `config.source`) is the
    run_id of a registered Gate B episode run (a run_id matching `GATE_B_RUN_ID` and ending in one of
    `GATE_B_STATE_LOGS`), or of a run that itself qualifies, every one of its seeds is one of that source's seeds, and
    it is not a phase-B run. The test trusts the source a run's registry line declares: it cannot tell a re-render from
    a re-simulation that names the same source, so it does not trust the cloth phase, where a re-simulation is the
    likely use. Registry order does not matter (a rebase appends a branch's lines after main's). The seed tests read it
    over Gate B's and phase-E runs only (`_exempt_rerenders`)."""
    sources = {r["run_id"]: r.get("seeds") for r in recs
               if GATE_B_RUN_ID.match(r["run_id"]) and r["run_id"].endswith(GATE_B_STATE_LOGS)}
    rerenders: set = set()
    while True:
        found = set()
        for rec in recs:
            if rec["run_id"] in sources or re.match(r"\d{8}-\d{6}-B-", rec["run_id"]):
                continue
            cfg = rec.get("config") or {}
            src = str(cfg.get("cloth_source") or cfg.get("source") or "").split(" ")[0]
            if src in sources and _within(rec.get("seeds"), sources[src]):
                found.add(rec["run_id"])
        if not found:
            return rerenders
        rerenders |= found
        sources.update({r["run_id"]: r.get("seeds") for r in recs if r["run_id"] in found})


def _exempt_rerenders(recs: list[dict]) -> set:
    """The re-renders the two seed tests exempt: `_rerender_runs` read over Gate B's runs and phase-E runs only (run_id
    `YYYYMMDD-HHMMSS-E-` and phase field E; PR #17's post-approval review). Every run on record that re-renders logged
    Gate B states is an E1 run (decision 034), so a run of any other phase that names a Gate B source is not exempt,
    and no chain of re-renders passes through one."""
    return _rerender_runs([r for r in recs if _is_gate_b_run(r)
                           or (PHASE_E_RUN_ID.match(r["run_id"]) and r.get("phase") == "E")])


def test_gate_seeds_are_fresh_training_seeds():
    """No earlier registry run used 20000-21999 (the flex runs used 100-103, 1000-1049, 5000-5111, 6000-6049), whether
    its registry line gives a seed range or an explicit list of seeds. A Gate B run (`_is_gate_b_run`) is not checked.

    One exemption (Connor, 5 Dec 2026, option (a)): a phase-E run that only re-renders cloth states a Gate B run logged
    (`_exempt_rerenders`: its source names Gate B's fold or stress run, or a phase-E re-render of one, and its seeds
    are among the source's).
    It draws no new start from those seeds: E1's depth tune, eval and timing re-render Gate B's folded shirts, and the
    camera-service latency bench replays one of those renders (decision 034). Any other use of the range still fails."""
    import json

    recs = [json.loads(line) for line in (REPO / "experiments" / "registry.jsonl").read_text().splitlines()]
    rerenders = _exempt_rerenders(recs)

    used, listed = [], []
    for rec in recs:
        if _is_gate_b_run(rec) or rec["run_id"] in rerenders:
            continue
        seeds = rec.get("seeds")
        rng = seeds.get("range") if isinstance(seeds, dict) else None
        if rng:
            used.append(tuple(rng))
        elif isinstance(seeds, list):
            listed += [s for s in seeds if isinstance(s, int) and not isinstance(s, bool)]
    for lo, hi in used:
        assert hi <= 20000 or lo >= 22000, (lo, hi)
    assert not [s for s in listed if 20000 <= s < 22000]


def test_rerender_exemption_is_narrow():
    """The re-render exemption covers only a registered Gate B episode run's own logged seeds, directly or through a
    re-render of them; anything else is not exempt."""
    src = "20261203-094338-B-gate-fold (flex emp256_m0.5_2k, decision 029)"
    recs = [
        {"run_id": "20261203-094338-B-gate-fold", "seeds": {"range": [20000, 21000]}},
        {"run_id": "tune", "seeds": {"range": [20100, 20116]}, "config": {"cloth_source": src}},
        {"run_id": "eval", "seeds": {"range": [20600, 20650]}, "config": {"cloth_source": src}},
        {"run_id": "latency", "seeds": [20600], "config": {"source": "eval figure arrays, seed 20600"}},
        {"run_id": "spill", "seeds": {"range": [20900, 21100]}, "config": {"cloth_source": src}},
        {"run_id": "stress-half", "seeds": {"range": [21000, 21050]}, "config": {"cloth_source": src}},
        {"run_id": "no-source", "seeds": {"range": [20100, 20116]}},
        {"run_id": "outside-eval", "seeds": [20700], "config": {"source": "eval figure arrays"}},
        {"run_id": "from-spill", "seeds": [20950], "config": {"source": "spill"}},
        {"run_id": "unregistered", "seeds": {"range": [20100, 20116]},
         "config": {"cloth_source": "20261203-000000-B-gate-missing"}},
        {"run_id": "before-source", "seeds": [20600], "config": {"source": "later"}},
        {"run_id": "later", "seeds": {"range": [20600, 20601]}, "config": {"cloth_source": src}},
        {"run_id": "loop-a", "seeds": [20100], "config": {"source": "loop-b"}},
        {"run_id": "loop-b", "seeds": [20100], "config": {"source": "loop-a"}},
    ]
    assert _rerender_runs(recs) == {"tune", "eval", "latency", "before-source", "later"}
    assert _rerender_runs(recs[1:]) == set()  # without the Gate B run nothing qualifies


def test_rerender_exemption_takes_only_logged_episode_runs_as_sources_and_no_cloth_phase_run():
    """Option (a) exempts re-renders of logged Gate B states. Only Gate B's episode runs log cloth states for these
    seeds (`-B-gate-fold`, `-B-gate-stress`), so a run naming the score reading (seeds 20000-21999), the throughput
    run or the browser bound is not exempt. A phase-B run is never exempt: cloth work on these seeds is what the rule
    forbids, and the test cannot tell its re-simulation from a re-render that names the same source."""
    fold, stress = "20261203-094338-B-gate-fold", "20261203-120606-B-gate-stress"
    score, tp, browser = "20261203-164950-B-gate-score", "20261203-141839-B-gate-throughput", \
        "20261203-164259-B-gate-browser"
    recs = [
        {"run_id": fold, "seeds": {"range": [20000, 21000]}},
        {"run_id": stress, "seeds": {"range": [21000, 22000]}},
        {"run_id": score, "seeds": {"range": [20000, 22000]}},
        {"run_id": tp, "seeds": {"range": [20000, 21000]}},
        {"run_id": browser, "seeds": {"range": [20000, 20005]}},
        {"run_id": "20261206-000000-E-drop-render", "seeds": [21744], "config": {"cloth_source": stress}},
        {"run_id": "20261206-000001-E-depth-again", "seeds": [20100], "config": {"cloth_source": f"{fold} (flex)"}},
        {"run_id": "20261206-000002-E-score-stress", "seeds": {"range": [21000, 21050]},
         "config": {"cloth_source": f"{score} (the reading)"}},
        {"run_id": "20261206-000003-E-score-fold", "seeds": [20100], "config": {"source": score}},
        {"run_id": "20261206-000004-E-from-throughput", "seeds": [20100], "config": {"cloth_source": tp}},
        {"run_id": "20261206-000005-E-from-browser", "seeds": [20000], "config": {"source": browser}},
        {"run_id": "20261206-000006-B-flex-debug", "seeds": {"range": [20100, 20116]},
         "config": {"cloth_source": f"{fold} (flex)"}},
        {"run_id": "20261206-000007-E-from-b", "seeds": [20100], "config": {"source": "20261206-000006-B-flex-debug"}},
        {"run_id": "20261206-000008-E-from-drop", "seeds": [21744],
         "config": {"source": "20261206-000000-E-drop-render arrays"}},
    ]
    assert _rerender_runs(recs) == {"20261206-000000-E-drop-render", "20261206-000001-E-depth-again",
                                    "20261206-000008-E-from-drop"}


def _seed_checks(monkeypatch, tmp_path, recs: list[dict]) -> dict:
    """Run both registry seed tests on a synthetic registry: for each, None if it passes, else its assertion text."""
    import json

    (tmp_path / "experiments").mkdir(exist_ok=True)
    (tmp_path / "experiments" / "registry.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    monkeypatch.setitem(globals(), "REPO", tmp_path)
    out = {}
    for test in (test_gate_seeds_are_fresh_training_seeds, test_paired_gate_seeds_are_used_only_by_gate_b_runs):
        try:
            test()
            out[test.__name__] = None
        except AssertionError as e:
            out[test.__name__] = str(e) or "failed"
    return out


SYNTH_FOLD = {"run_id": "20261203-094338-B-gate-fold", "phase": "B", "seeds": {"range": [20000, 21000]}}
SYNTH_STRESS = {"run_id": "20261203-120606-B-gate-stress", "phase": "B", "seeds": {"range": [21000, 22000]}}
SYNTH_E = {"run_id": "20261204-093848-E-depth-tune", "phase": "E", "seeds": {"range": [20100, 20116]},
           "config": {"cloth_source": "20261203-094338-B-gate-fold (flex emp256_m0.5_2k, decision 029)"}}


def test_seed_checks_exempt_only_phase_e_rerenders(monkeypatch, tmp_path):
    """PR #17's post-approval review: Connor's option (a) exempts runs that only re-render logged Gate B states, and
    every such run on record is a phase-E run (E1's depth tune, eval and timing, and the camera-service bench). So the
    seed tests exempt phase-E runs only: a run of any other phase that names a Gate B episode run as its source, with
    seeds among that run's, fails both tests, and so does a run whose id says E but whose phase field does not."""
    assert _seed_checks(monkeypatch, tmp_path, [SYNTH_FOLD, SYNTH_STRESS, SYNTH_E]) == {
        "test_gate_seeds_are_fresh_training_seeds": None, "test_paired_gate_seeds_are_used_only_by_gate_b_runs": None}
    for phase, rec in (
        ("D", {"run_id": "20261210-000000-D-bc-train", "phase": "D", "seeds": {"range": [20000, 21000]},
               "config": {"cloth_source": "20261203-094338-B-gate-fold"}}),
        ("C", {"run_id": "20261210-000001-C-grasp-check", "phase": "C", "seeds": {"range": [21000, 21500]},
               "config": {"source": "20261203-120606-B-gate-stress"}}),
        ("A", {"run_id": "20261210-000002-A-replay", "phase": "A", "seeds": [20100],
               "config": {"source": "20261204-093848-E-depth-tune arrays"}}),
        ("E id, phase B", {"run_id": "20261210-000003-E-depth-again", "phase": "B", "seeds": [20100],
                           "config": {"cloth_source": "20261203-094338-B-gate-fold"}}),
    ):
        res = _seed_checks(monkeypatch, tmp_path, [SYNTH_FOLD, SYNTH_STRESS, SYNTH_E, rec])
        assert all(v is not None for v in res.values()), (phase, res)


def test_seed_checks_anchor_the_gate_b_run_id(monkeypatch, tmp_path):
    """PR #17's post-approval review: a Gate B run is one whose run_id starts `YYYYMMDD-HHMMSS-B-gate-` (and whose
    phase field is B), not any id containing "-B-gate-". A D-phase run named `…-D-B-gate-fold` is neither skipped by the
    seed tests nor a source for a re-render's exemption."""
    fake = {"run_id": "20261210-000000-D-B-gate-fold", "phase": "D", "seeds": {"range": [20000, 21000]}}
    res = _seed_checks(monkeypatch, tmp_path, [SYNTH_FOLD, SYNTH_STRESS, fake])
    assert all(v is not None for v in res.values()), res
    # nor a source: a phase-E run that names it is not a re-render of logged Gate B states
    via_fake = {"run_id": "20261210-000001-E-depth-fake", "phase": "E", "seeds": [20100],
                "config": {"cloth_source": "20261210-000000-D-B-gate-fold"}}
    assert _rerender_runs([fake, via_fake]) == set()
    wrong_phase = {**SYNTH_FOLD, "run_id": "20261210-000005-B-gate-fold", "phase": "D"}
    res = _seed_checks(monkeypatch, tmp_path, [SYNTH_FOLD, SYNTH_STRESS, wrong_phase])
    assert all(v is not None for v in res.values()), res


def test_material_is_decision_026_ranges_with_their_laws():
    a, b = gb.sample_material(20000), gb.sample_material(20000)
    assert a == b and set(a) == set(gb.MATERIAL_KEYS)
    draws = [gb.sample_material(s) for s in range(20000, 20400)]
    for k in gb.MATERIAL_KEYS:
        lo, hi = priors.prior_range(k)
        v = np.array([d[k] for d in draws])
        assert v.min() >= lo and v.max() <= hi and v.std() > 0
        law = priors.PRIORS[k][2]
        # the median of a log-uniform draw is the geometric mean of the range; of a uniform draw, the midpoint
        mid = math.sqrt(lo * hi) if law == "log-uniform" else 0.5 * (lo + hi)
        assert abs(np.median(v) - mid) < 0.15 * (hi - lo), k
    assert {priors.PRIORS[k][2] for k in gb.MATERIAL_KEYS} == {"uniform", "log-uniform"}


def test_gate_scene_is_the_candidate_with_the_episode_material():
    cfg, script, mat = gb.gate_scene(20001)
    base, base_script = sweep.candidate(gb.GATE_CONFIG)
    assert script == base_script
    assert cfg.areal_density == mat["areal_density"] and cfg.bending_rigidity == mat["bending_rigidity"]
    assert cfg.poisson == mat["poisson_ratio"] and cfg.friction_table == mat["friction_cloth_surface"]
    same = {k: v for k, v in cfg.to_dict().items() if k not in ("areal_density", "bending_rigidity", "poisson", "friction_table", "young_pa")}
    assert same == {k: v for k, v in base.to_dict().items() if k in same}
    assert cfg.patch_grid == (16, 8) and cfg.patch_contact_margin == 0.0005 and cfg.cone == "elliptic"
    assert sweep.candidate_mesh(gb.GATE_CONFIG).target_vertices == 2000


def test_random_pick_place_is_seeded_clipped_and_ordered():
    mesh = sf.seeded_garment(21003, mesh_config=sweep.candidate_mesh(gb.GATE_CONFIG))
    x = mesh.initial
    cfg = SceneConfig()
    out1 = [gb.random_pick_place(gb._stream(21003, gb.ACTION_STREAM_KEY), mesh.keypoints, x, cfg) for _ in range(2)]
    assert out1[0][0] == out1[1][0] and all(np.array_equal(out1[0][1][g], out1[1][1][g]) for g in out1[0][1])
    rng = np.random.default_rng(5)
    n_two = 0
    box = gb._table_box(cfg, gb.PICK_PLACE["table_inset_m"])
    for _ in range(200):
        picks, places = gb.random_pick_place(rng, mesh.keypoints, x, cfg)
        assert set(picks) == set(places) and len(picks) in (1, 2)
        if len(picks) == 2:
            n_two += 1
            assert x[picks["left"], 0] <= x[picks["right"], 0]
        for g, p in places.items():
            assert box[0] <= p[0] <= box[1] and box[2] <= p[1] <= box[3]
            d = np.linalg.norm(p - x[picks[g], :2])
            assert d <= gb.PICK_PLACE["distance_m"][1] + math.sqrt(2) * gb.PICK_PLACE["jitter_m"] + 1e-9
    assert 60 < n_two < 140


def _ep(seed, kind="fold", lay=(0.001, 0.002, 0.005), rest=1.05, ok=True, warnings=None, success=True):
    return {"seed": seed, "kind": kind, "ok": ok, "finite": True, "exploded": False, "warnings": warnings or {}, "error": None,
            "metric": {"success": success, "vertices_off_table": 0}, "rest_stretch": 1.01, "final_rest_stretch": rest,
            "rtf": 0.2, "task_wall_s": 80.0, "sim_time_s": 11.7, "peak_stretch": 1.5, "max_speed_m_s": 1.0,
            "solver_iter_max": 100, "ncon_max": 9000, "grasp_log": [],
            "steps": [{"ok": True, "layering": {"fraction": v}, "rest_stretch": rest} for v in lay]}


def test_stable_matches_the_addendum_definition():
    spec = importlib.util.spec_from_file_location("flex_layering_fig", REPO / "figures" / "flex_layering.py")
    fig = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fig)
    cases = [_ep(1), _ep(2, rest=1.3), _ep(3, rest=1.2999), _ep(4, ok=False), _ep(5, warnings={"mjWARN_BADQACC": 1}),
             {**_ep(6), "finite": False}, {**_ep(7), "exploded": True}, {**_ep(8), "error": "boom"},
             {**_ep(9), "rest_stretch": 1.31}, {**_ep(10), "final_rest_stretch": float("nan")}]
    for r in cases:
        assert gb.stable(r) == fig.stable(r), r["seed"]
    assert [gb.stable(r) for r in cases] == [True, False, True, False, False, False, False, False, False, True]


def test_summarize_checks_and_layering():
    rs = [_ep(s) for s in range(20)]
    out = gb.summarize(rs, wall_s=3600.0 * 20 / 600, processes=10)
    assert out["stable"] == 20 and out["checks"]["stability_all_stable"]
    lay = out["by_kind"]["fold"]["layering_per_fold"]
    assert lay["hem_up"]["mean"] == pytest.approx(0.005) and lay["hem_up"]["episodes_at_or_over_1pct"] == 0
    assert out["checks"]["layering_mean_below_1pct_each_fold"]
    assert out["episodes_per_hour_measured"] == pytest.approx(600.0)
    assert out["checks"]["throughput_measured_at_least_500_per_hour"]
    slow = gb.summarize(rs, wall_s=3600.0 * 20 / 400, processes=10)
    assert not slow["checks"]["throughput_measured_at_least_500_per_hour"]
    # the mean decides; the share at or over 1% is reported next to it
    mixed = [_ep(s, lay=(0.001, 0.002, 0.015 if s < 5 else 0.002)) for s in range(20)]
    m = gb.summarize(mixed)["by_kind"]["fold"]["layering_per_fold"]["hem_up"]
    assert m["episodes_at_or_over_1pct"] == 5 and m["share_at_or_over_1pct"] == pytest.approx(0.25)
    assert gb.summarize(mixed)["checks"]["layering_mean_below_1pct_each_fold"]
    high = [_ep(s, lay=(0.001, 0.002, 0.011)) for s in range(20)]
    assert not gb.summarize(high)["checks"]["layering_mean_below_1pct_each_fold"]
    # a fold that did not run to its end leaves a hole: the check needs every fold episode measured
    hole = [_ep(s) for s in range(19)] + [{**_ep(19), "steps": _ep(19)["steps"][:2]}]
    assert not gb.summarize(hole)["checks"]["layering_mean_below_1pct_each_fold"]
    bad = rs + [_ep(99, kind="drop", rest=1.4)]
    s = gb.summarize(bad)
    assert not s["checks"]["stability_all_stable"] and s["unstable_seeds"] == [99]
    assert "throughput_measured_at_least_500_per_hour" not in gb.summarize(bad, wall_s=100.0, processes=10)["checks"]


def test_bootstrap_interval_brackets_the_mean():
    v = np.random.default_rng(1).exponential(0.006, size=1000)
    lo, hi = gb.bootstrap_mean_ci(v)
    assert lo < v.mean() < hi and hi - lo < 0.002


def test_run_refuses_more_than_ten_processes_and_foreign_seeds(tmp_path):
    with pytest.raises(ValueError):
        gb.run([20000], 11, tmp_path)
    with pytest.raises(ValueError):
        gb.run([1000], 1, tmp_path)
    with pytest.raises(ReservedSeedError):
        gb.run([2_000_000_005], 1, tmp_path)


def test_throughput_stage_runs_the_fold_episodes_on_up_to_14_processes(tmp_path):
    """Connor's answer 1 (decision 029): the throughput measurement only may use more than 10 processes (14 of 15 cores);
    it runs the fold stage's episodes, so its records pair with the fold run's. Every other stage keeps 10."""
    assert gb.stage_seeds(gb.THROUGHPUT_STAGE) == gb.STAGES["fold"]
    assert gb.stage_max_processes(gb.THROUGHPUT_STAGE) == gb.THROUGHPUT_MAX_PROCESSES == 14
    assert gb.stage_max_processes("fold") == gb.stage_max_processes("stress") == gb.MAX_PROCESSES == 10
    with pytest.raises(ValueError):
        gb.stage_max_processes("drop")
    with pytest.raises(ValueError):
        gb.run([20000], 15, tmp_path, max_processes=gb.THROUGHPUT_MAX_PROCESSES)
    with pytest.raises(ValueError):
        gb.run([20000], 16, tmp_path, max_processes=16)  # no cap other than the two
    for argv in (["fold", "--processes", "11"], ["stress", "--processes", "14"], ["throughput", "--processes", "15"],
                 ["throughput", "--processes", "0"]):
        with pytest.raises(SystemExit):  # refused before anything runs
            gb.main([*argv, "--no-record"])
    assert not any(tmp_path.iterdir())


def test_run_episode_records_boundary_states():
    mesh = sf.seeded_garment(7, tuck=False)
    bnd: list = []
    r = sf.run_episode(mesh, CFG, FAST, rng=sf.episode_rng(7), boundaries=bnd)
    assert r["ok"]
    assert [b[0] for b in bnd] == ["start_settle", "left_side", "right_side", "hem_up", "final_settle"]
    assert all(b[1].shape == (mesh.n_vertices, 3) and b[1].dtype == np.float32 for b in bnd)
    # recording changes nothing
    r2 = sf.run_episode(sf.seeded_garment(7, tuck=False), CFG, FAST, rng=sf.episode_rng(7))
    assert r2["metric"] == r["metric"] and r2["peak_stretch"] == r["peak_stretch"]


@pytest.mark.parametrize("seed,kind", [(21000, "pick_place"), (21500, "drop")])
def test_stress_episodes_run_and_are_deterministic(fast_candidate, seed, kind):
    bnd: list = []
    a = gb.run_gate_episode(seed, boundaries=bnd)
    rec = sf.EpisodeRecorder(every=4)
    b = gb.run_gate_episode(seed, recorder=rec)  # recording frames (the clips) changes nothing
    assert len(rec.frames) > 10 and rec.frames[0]["phase"] == "start_settle"
    assert a["kind"] == kind and a["material"] == gb.sample_material(seed)
    assert a["ok"] and a["finite"] and not a["exploded"]
    for k in ("rest_stretch", "final_rest_stretch", "peak_stretch", "warnings", "metric", "rtf", "noise"):
        assert k in a
    assert 0.0 <= a["noise"]["p_miss"] <= 0.3 and 0.0 <= a["noise"]["p_slip"] <= 0.3
    assert a["metric"] == b["metric"] and a["peak_stretch"] == b["peak_stretch"] and a["grasp_log"] == b["grasp_log"]
    assert [s.get("rest_stretch") for s in a["steps"]] == [s.get("rest_stretch") for s in b["steps"]]
    assert bnd[0][0] == "start_settle" and bnd[-1][0] == "final_settle"
    if kind == "pick_place":
        assert 1 <= len(a["steps"]) <= 3 and all(s["step"].startswith("pick_place_") for s in a["steps"])
        assert all(set(s["pick"]) == set(s["place"]) for s in a["steps"])
    else:
        assert [s["step"] for s in a["steps"]] == ["drop"]
        st = a["steps"][0]
        assert 0.15 <= st["tip_height_m"] <= 0.35 and math.isfinite(st["rest_stretch"])
        assert len(bnd) == 3


def test_drop_lifts_the_cloth_and_lets_it_fall(fast_candidate, monkeypatch):
    """With no grasp noise the picked keypoint leaves the table and comes back down after the release."""
    monkeypatch.setattr(gb, "sample_noise", lambda rng, a, b: gb.GraspNoise())
    bnd: list = []
    r = gb.run_stress_episode(21500, "drop", boundaries=bnd)
    st = r["steps"][0]
    (g, v), = st["pick"].items()
    assert st["held"][g] > 0 and st["slipped"] == []
    assert r["max_speed_m_s"] > 0.5  # it fell
    assert float(bnd[-1][1][:, 2].max()) < 0.05  # and lies on the table again


def test_fold_episode_has_no_grasp_noise_and_the_seed_material(fast_candidate):
    r = gb.run_gate_episode(20000)
    assert r["kind"] == "fold" and r["noise"] == {"p_miss": 0.0, "p_slip": 0.0}
    assert r["material"] == gb.sample_material(20000) and len(r["steps"]) == 3


def test_task_writes_the_trajectory_log(fast_candidate, tmp_path):
    r = gb._task((21500, str(tmp_path)))
    assert r["error"] is None and r["kind"] == "drop"
    z = np.load(tmp_path / "21500.npz")
    assert list(z["phases"]) == ["start_settle", "drop", "final_settle"]
    assert z["positions"].dtype == np.float32 and z["positions"].shape[0] == 3


def test_keypoint_vertex_falls_back_to_the_back_layer():
    mesh = sf.seeded_garment(21003)
    assert mesh.keypoints["collar_back"]["front"] is None
    assert gb.keypoint_vertex(mesh.keypoints, "collar_back") == mesh.keypoints["collar_back"]["back"]
    assert gb.keypoint_vertex(mesh.keypoints, "hem_left") == mesh.keypoints["hem_left"]["front"]


# ---------------------------------------------------------------------------
# Decision 029's readings (Connor's answers, 3 Dec 2026)
# ---------------------------------------------------------------------------

BOUNDS = (-0.5, 0.5, -0.4, 0.4)
CHECK_S = 0.005 * sf.STRETCH_EVERY


def test_off_table_mask_is_fold_metric_s_own_count():
    """The off-table test is spec 1's, exactly as fold_metric counts `vertices_off_table` (x or y outside the table top,
    or more than 1 cm below it); a non-finite vertex is off."""
    from training.eval import fold_metric

    rng = np.random.default_rng(3)
    x = np.column_stack([rng.uniform(-0.7, 0.7, 4000), rng.uniform(-0.6, 0.6, 4000), rng.uniform(-0.05, 0.05, 4000)])
    mesh = sf.seeded_garment(7, tuck=False)
    pose = sf.start_pose(mesh)
    rest = np.zeros((len(x), 3))
    m = fold_metric.evaluate(x, np.zeros((0, 3), dtype=int), rest, mesh.params, pose, BOUNDS, 0)
    assert int(gb.off_table_mask(x, BOUNDS).sum()) == m["vertices_off_table"]
    assert gb.OFF_TABLE_BELOW_M == fold_metric.MetricParams().below_table_tol == 0.01
    edge = np.array([[0.5, 0.4, -0.01], [0.5001, 0.0, 0.0], [0.0, 0.0, -0.0101], [np.nan, 0.0, 0.0]])
    assert gb.off_table_mask(edge, BOUNDS).tolist() == [False, True, True, True]
    assert gb.table_bounds(SceneConfig()) == BOUNDS


def _fallen(**kw):
    """A drop episode whose shirt left the table and that the runner's position bound stopped, as drop 21744's record."""
    r = {"seed": 21744, "kind": "drop", "ok": False, "finite": True, "exploded": True, "warnings": {}, "error": None,
         "n_vertices": 4, "metric": {"vertices_off_table": 4, "success": False}, "max_speed_m_s": 7.95,
         "peak_stretch": 1.40, "rest_stretch": 1.0035, "final_rest_stretch": float("nan"),
         "steps": [{"step": "drop", "ok": False, "lift_to": [0.0, 0.347, 0.317 + 0.045], "tip_height_m": 0.317}]}
    r.update(kw)
    return r


def test_off_table_outcome_is_read_at_the_last_state():
    on, part, left = (gb.off_table_record(_fallen(metric={"vertices_off_table": k}), None, BOUNDS) for k in (0, 2, 4))
    assert (on["outcome"], part["outcome"], left["outcome"]) == ("on_table", "partly_off", "left_table")
    assert gb.off_table_record({"seed": 1, "metric": {}}, None, BOUNDS)["outcome"] == "unknown"
    # the logged step boundaries are reported next to the outcome, never instead of it
    logged = np.array([[[0.0, 0.0, 0.002]] * 4, [[0.0, 0.0, -0.02], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
    rec = gb.off_table_record({**_fallen(), "metric": {"vertices_off_table": 0}}, logged, BOUNDS)
    assert rec["outcome"] == "on_table" and rec["logged"] == [0, 1] and rec["any_off_last_or_logged"] and rec["max_off"] == 1


def test_fall_speed_limit_is_free_fall_to_the_runner_s_bound():
    v = gb.fall_speed_limit_m_s(0.362, CHECK_S)
    assert v == pytest.approx(math.sqrt(2 * 9.81 * 3.362) + 9.81 * 0.02)
    assert 7.95 < v < 8.4 < sf.EXPLOSION_SPEED_M_S


def test_a_fall_is_told_apart_from_a_numerical_explosion():
    """Connor's answer 4: a shirt off the table is no stability failure, but the runner's explosion test stops a falling
    shirt in this floorless scene. Only a stop that passes every condition of `is_fall` counts as a fall."""
    off = {"outcome": "left_table", "last": 4, "n_vertices": 4}
    assert gb.is_fall(_fallen(), off, 2.55, CHECK_S)
    assert gb.stability_outcome(_fallen(), off, 2.55, CHECK_S) == "fell"
    explosions = {
        "not stopped by the runner": _fallen(exploded=False),
        "non-finite state": _fallen(finite=False),
        "a MuJoCo warning": _fallen(warnings={"mjWARN_BADQACC": 1}),
        "an error": _fallen(error="boom"),
        "faster than free fall from its release": _fallen(max_speed_m_s=9.0),
        "the runner's speed test": _fallen(max_speed_m_s=25.0),
        "no logged release (not a drop)": _fallen(kind="pick_place", steps=[{"step": "pick_place_0", "ok": False}]),
        "stretched beyond the stable episodes": _fallen(peak_stretch=2.6),
        "no peak stretch": _fallen(peak_stretch=float("nan")),
        "a rest state at 1.3x": _fallen(rest_stretch=1.3),
    }
    for why, r in explosions.items():
        assert not gb.is_fall(r, off, 2.55, CHECK_S), why
        assert gb.stability_outcome(r, off, 2.55, CHECK_S) == "numerical", why
    for o in ("partly_off", "on_table", "unknown"):  # a shirt still partly on the table cannot reach the bound intact
        assert gb.stability_outcome(_fallen(), {**off, "outcome": o}, 2.55, CHECK_S) == "numerical", o
    assert gb.stability_outcome(_fallen(), off, None, CHECK_S) == "numerical"  # no stable episode to compare with
    assert gb.stability_outcome(_ep(1, kind="drop"), {"outcome": "on_table"}, 2.55, CHECK_S) == "stable"
    # a stable episode whose shirt ended off the table (a scene with a floor) is stable, its outcome reported apart
    assert gb.stability_outcome(_ep(2, kind="drop"), {"outcome": "left_table"}, 2.55, CHECK_S) == "stable"


def test_readings_report_off_table_apart_and_read_layering_on_the_mean():
    folds = [{**_ep(s, lay=(0.001, 0.002, 0.015 if s < 20003 else 0.004)), "n_vertices": 4} for s in range(20000, 20020)]
    drops = [{**_ep(s, kind="drop"), "n_vertices": 4} for s in range(21500, 21510)]
    drops[0]["peak_stretch"] = 2.55
    drops[1]["metric"] = {"vertices_off_table": 1, "success": False}
    drops[1]["peak_stretch"] = 9.0  # partly off: not an on-table reference for the fall test
    fell = _fallen(seed=21600)
    boom = _fallen(seed=21601, max_speed_m_s=30.0)
    hot = {**_ep(21602, kind="drop", rest=1.31), "n_vertices": 4}
    out = gb.readings(folds + drops + [fell, boom, hot], {}, BOUNDS, CHECK_S)
    d = out["by_kind"]["drop"]
    assert d["episodes"] == 13 and d["stable"] == 11 and d["numerical_failures"] == 2
    assert d["numerical_seeds"] == [21601, 21602] and d["fell_stopped_by_runner"] == [21600]
    assert d["stable_on_table_peak_stretch_max"] == 2.55  # the partly-off drop is not an on-table reference
    assert d["off_table"]["left_table"] == 2 and d["off_table"]["partly_off"] == 1 and d["off_table"]["left_table_seeds"] == [21600, 21601]
    assert d["fell_detail"][0]["seed"] == 21600 and d["fell_detail"][0]["max_speed_m_s"] == 7.95
    # every runner stop read as an explosion is listed with the fall test's numbers (decision 029, condition 4's caveat)
    assert [x["seed"] for x in d["runner_stops_read_as_explosions"]] == [21601]
    assert d["runner_stops_read_as_explosions"][0]["max_speed_m_s"] == 30.0
    assert d["runner_stops_read_as_explosions"][0]["stable_on_table_peak_stretch_max"] == 2.55
    assert out["numerical_failures"] == 2 and not out["checks"]["stability_no_numerical_failure"]
    f = out["by_kind"]["fold"]
    assert f["layering_per_fold"]["hem_up"]["episodes_at_or_over_1pct"] == 3 and f["layering_episodes_at_or_over_1pct_any_fold"] == 3
    assert f["layering_per_fold"]["hem_up"]["mean"] == pytest.approx((3 * 0.015 + 17 * 0.004) / 20)
    assert out["checks"]["layering_mean_below_1pct_each_fold"]  # the mean decides (answer 2); per episode is reported
    ok = gb.readings(folds + drops[:1] + [fell], {}, BOUNDS, CHECK_S)
    assert ok["checks"]["stability_no_numerical_failure"] and ok["stable"] == 22 and ok["off_table"]["left_table"] == 1
    high = gb.readings([{**_ep(s, lay=(0.001, 0.002, 0.011)), "n_vertices": 4} for s in range(20000, 20010)], {}, BOUNDS, CHECK_S)
    assert not high["checks"]["layering_mean_below_1pct_each_fold"]


def test_readings_count_every_numerical_failure_past_the_seed_list_cap():
    """The record keeps at most 200 failing seeds per kind, but the counts (per kind and overall) count every failure:
    250 drops at rest stretch 1.35x are 250 failures, not 200, and none of them stable."""
    drops = [{**_ep(s, kind="drop", rest=1.35), "n_vertices": 4} for s in range(21500, 21750)]
    picks = [{**_ep(s, kind="pick_place", rest=1.35), "n_vertices": 4} for s in range(21000, 21003)]
    out = gb.readings(drops, {}, BOUNDS, CHECK_S)
    d = out["by_kind"]["drop"]
    assert d["numerical_failures"] == 250 and d["stable"] == 0 and len(d["numerical_seeds"]) == 200
    assert out["numerical_failures"] == 250 and out["stable"] == 0 and out["episodes"] == 250
    assert not out["checks"]["stability_no_numerical_failure"]
    both = gb.readings(drops + picks + [{**_ep(21300, kind="pick_place"), "n_vertices": 4}], {}, BOUNDS, CHECK_S)
    assert both["numerical_failures"] == 253 and both["stable"] == 1 and both["episodes"] == 254
    # an episode of no Gate B kind is not read, so it is neither stable nor a pass
    odd = gb.readings([{**_ep(21301, kind="pick_place"), "n_vertices": 4}, {**_ep(5, kind="other"), "n_vertices": 4}],
                      {}, BOUNDS, CHECK_S)
    assert odd["stable"] == 1 and odd["episodes_of_no_gate_b_kind"] == 1 and not odd["checks"]["stability_no_numerical_failure"]


def test_readings_count_fells_and_runner_stops_past_the_detail_cap():
    """The per-kind detail lists keep at most 50 entries; a count beside each counts every one, so a list past 50 is
    visibly cut (PR #17, fourth review): 60 falls and 70 runner stops read as explosions in one kind."""
    ref = {**_ep(21500, kind="drop"), "n_vertices": 4, "peak_stretch": 2.55}  # the stable on-table reference
    fells = [_fallen(seed=s) for s in range(21600, 21660)]
    booms = [_fallen(seed=s, max_speed_m_s=30.0) for s in range(21700, 21770)]
    out = gb.readings([ref] + fells + booms, {}, BOUNDS, CHECK_S)
    d = out["by_kind"]["drop"]
    assert d["fell_count"] == 60 and len(d["fell_detail"]) == 50 and len(d["fell_stopped_by_runner"]) == 60
    assert d["runner_stops_read_as_explosions_count"] == 70 and len(d["runner_stops_read_as_explosions"]) == 50
    assert d["numerical_failures"] == 70 and out["fell_stopped_by_runner"] == list(range(21600, 21660))
    f = gb.readings([{**_ep(s), "n_vertices": 4} for s in range(20000, 20005)], {}, BOUNDS, CHECK_S)["by_kind"]["fold"]
    assert f["fell_count"] == 0 and f["runner_stops_read_as_explosions_count"] == 0


def _gate_eps(lo, hi):
    """Stable synthetic records of Gate B seeds lo..hi-1, each of its seed's kind."""
    return [{**_ep(s, kind=gb.episode_kind(s)), "n_vertices": 4} for s in range(lo, hi)]


def test_episode_set_is_gate_b_s_seeds_each_of_its_seed_s_kind():
    """Spec 6's "2,000 randomized episodes": a reading decides Gate B only over exactly seeds 20000-21999, each record of
    its seed's kind (folds 20000-20999, pick-and-place 21000-21499, drops 21500-21999); the throughput only over exactly
    the fold seeds 20000-20999."""
    assert gb.GATE_B_SEEDS == (20000, 22000) and gb.THROUGHPUT_SEEDS == (20000, 21000)
    full = _gate_eps(20000, 22000)
    s = gb.episode_set(full)
    assert s["complete"] and s["seeds"] == [20000, 22000] and s["episodes"] == 2000
    assert s["missing"] == s["outside"] == s["duplicates"] == s["wrong_kind"] == 0 and s["wrong_kind_seeds"] == []
    assert gb.episode_set(full[:1000], *gb.THROUGHPUT_SEEDS)["complete"]
    part = gb.episode_set(full[:1000])
    assert not part["complete"] and part["missing"] == 1000 and part["outside"] == 0
    over = gb.episode_set(full, *gb.THROUGHPUT_SEEDS)
    assert not over["complete"] and over["outside"] == 1000 and over["missing"] == 0
    wrong = [dict(r) for r in full]
    wrong[1500]["kind"] = "pick_place"  # seed 21500 is a drop
    w = gb.episode_set(wrong)
    assert not w["complete"] and w["wrong_kind"] == 1 and w["wrong_kind_seeds"] == [21500] and w["missing"] == 0
    dup = gb.episode_set(full + [dict(full[7])])
    assert not dup["complete"] and dup["duplicates"] == 1 and dup["episodes"] == 2001
    odd = gb.episode_set(full + [{**_ep(19999), "n_vertices": 4}])
    assert not odd["complete"] and odd["outside"] == 1
    assert not gb.episode_set([])["complete"]


def _gate_run(root, run_id, recs, traj=None, summary=None):
    """A finished Gate B run's directory as `run` writes it: episodes.jsonl, traj/<seed>.npz, and summary.json."""
    import json

    d = root / "runs" / run_id
    (d / "traj").mkdir(parents=True)
    (d / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    for seed, pos in (traj or {}).items():
        np.savez(d / "traj" / f"{seed}.npz", phases=np.array(["b"] * len(pos)), positions=np.asarray(pos, np.float32))
    if summary is not None:
        (d / "summary.json").write_text(json.dumps(summary))
    return d


def test_trajectory_logs_are_read_per_seed_and_a_seed_in_two_runs_is_refused(tmp_path):
    d = _gate_run(tmp_path, "A", [], traj={20001: np.zeros((2, 4, 3))})
    logs = gb.TrajLogs()
    logs.add([20000, 20001], d / "traj")
    assert logs.get(20001).shape == (2, 4, 3) and logs.get(20001).dtype == np.float32
    assert logs.get(20000) is None and logs.get(5, "none") == "none"  # no file, no run: nothing logged
    with pytest.raises(ValueError, match="20001"):
        logs.add([20001], d / "traj")


def test_score_reads_finished_runs_into_one_registry_line(tmp_path, monkeypatch):
    """`gate_b score` (decision 029's readings of finished runs): finds each run in runs/ or in the raw root, reads the
    trajectory logs per seed, reads with the candidate's table and the runner's check interval, pairs the throughput
    run with the fold episodes, and writes one registry line. Its 7 episodes and 5-episode throughput run are not Gate
    B's episode sets, so the line decides no gate (the full sets: test_score_decides_gates_only_over_gate_b_s_episode_sets)."""
    import json

    import tools.robot_sim as trs

    raw = tmp_path / "raw"
    folds = [{**_ep(s), "n_vertices": 4} for s in range(20000, 20004)]
    stress = [{**_ep(21000, kind="pick_place"), "n_vertices": 4}, {**_ep(21500, kind="drop"), "n_vertices": 4},
              _fallen(seed=21501)]
    below = np.zeros((2, 4, 3))
    below[0, 0, 2] = -0.02  # one vertex pressed into the table at the first logged boundary, back by the second
    _gate_run(tmp_path, "FOLD", folds, traj={20001: below})
    (tmp_path / "runs" / "STRESS").mkdir(parents=True)  # in runs/ without its records: read from the raw root
    _gate_run(raw, "STRESS", stress)
    tp = [dict(r) for r in folds]
    tp[2]["peak_stretch"] = 1.6
    _gate_run(tmp_path, "TP", tp + [{**_ep(21000, kind="pick_place"), "n_vertices": 4}],
              summary={"summary": {"episodes_per_hour_measured": 423.8, "processes": 14}, "wall_s": 8494.6,
                       "power": {"start": "AC Power; 100%; charged", "end": "Battery Power; 98%; discharging"}})
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "registry.jsonl").write_text("")
    fields = {"bimanual_fold_commit": "a" * 40, "robot_sim_commit": "b" * 40, "robot_sim_matches_lock": True, "dirty": False}
    monkeypatch.setattr(gb, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(gb.sweep, "_raw_root", lambda: raw)
    monkeypatch.setattr(trs, "run_record_fields", lambda root: dict(fields))
    assert gb.main(["score", "FOLD", "STRESS", "--throughput", "TP", "--supersedes", "OLD"]) == 0
    line = json.loads((tmp_path / "experiments" / "registry.jsonl").read_text().splitlines()[-1])
    cfg0, _ = sweep.candidate(gb.GATE_CONFIG)
    assert line["run_id"].endswith("-B-gate-score") and line["kind"] == "eval" and line["supersedes"] == "OLD"
    assert line["gate"] is None and line["config_hash"]  # 7 episodes decide no gate (PR #17, fourth review)
    assert not line["metrics"]["episode_set"]["complete"] and not line["metrics"]["throughput"]["episode_set"]["complete"]
    assert line["config"]["check_interval_s"] == pytest.approx(cfg0.timestep * sf.STRETCH_EVERY)
    assert line["config"]["table_bounds_m"] == list(gb.table_bounds(cfg0))
    assert line["seeds"] == [20000, 20001, 20002, 20003, 21000, 21500, 21501]  # not one range: listed
    assert {f"../bimanual-fold-raw/runs/{x}/" for x in ("FOLD", "STRESS", "TP")} <= set(line["logs"])
    m = line["metrics"]
    assert m["episodes"] == 7 and m["stable"] == 7 and m["numerical_failures"] == 0 and m["fell_stopped_by_runner"] == [21501]
    assert m["checks"]["stability_no_numerical_failure"] and m["checks"]["layering_mean_below_1pct_each_fold"]
    fo = m["by_kind"]["fold"]["off_table"]
    assert fo["any_vertex_off_last_or_logged"] == 1 and fo["logged_states"] == 2 and fo["on_table"] == 4
    t = m["throughput"]
    assert t["processes"] == 14 and t["episodes_per_hour_measured"] == 423.8 and t["episodes"] == 5
    assert t["power"]["end"].startswith("Battery")
    assert t["paired_with_fold_run"]["paired"] == 4 and t["paired_with_fold_run"]["differ_seeds"] == [20002]
    assert t["paired_with_fold_run"]["only_second"] == 1  # the stress record is not paired with the fold episodes
    assert m["checks"]["throughput_measured_at_least_500_per_hour"] is False
    summ = json.loads((tmp_path / "runs" / line["run_id"] / "summary.json").read_text())
    assert summ["summary"]["stable"] == 7 and (raw / "runs" / line["run_id"] / "summary.json").exists()
    # a dirty tree's reading decides no gate; without --throughput there is no throughput check
    fields["dirty"] = True
    monkeypatch.setattr(gb.sweep, "_raw_root", lambda: None)
    _gate_run(tmp_path, "STRESS2", stress)  # no raw root now: the run must be in runs/
    assert gb.main(["score", "FOLD", "STRESS2"]) == 0
    line2 = json.loads((tmp_path / "experiments" / "registry.jsonl").read_text().splitlines()[-1])
    assert line2["gate"] is None and "throughput" not in line2["metrics"] and "supersedes" not in line2
    assert "throughput_measured_at_least_500_per_hour" not in line2["metrics"]["checks"]
    # a seed in two runs is refused before anything is read or written
    n = len((tmp_path / "experiments" / "registry.jsonl").read_text().splitlines())
    with pytest.raises(ValueError, match="two runs"):
        gb.main(["score", "FOLD", "TP"])
    assert len((tmp_path / "experiments" / "registry.jsonl").read_text().splitlines()) == n


def _score_setup(tmp_path, monkeypatch):
    """`gate_b score` in a temporary repo on a clean tree, no raw root; returns a reader of the last registry line."""
    import json

    import tools.robot_sim as trs

    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "registry.jsonl").write_text("")
    fields = {"bimanual_fold_commit": "a" * 40, "robot_sim_commit": "b" * 40, "robot_sim_matches_lock": True, "dirty": False}
    monkeypatch.setattr(gb, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(gb.sweep, "_raw_root", lambda: None)
    monkeypatch.setattr(trs, "run_record_fields", lambda root: dict(fields))
    return lambda: json.loads((tmp_path / "experiments" / "registry.jsonl").read_text().splitlines()[-1])


def _register(root, *run_ids, **over):
    """Registry lines for finished Gate B runs, as the runner writes them: a clean tree, the reading's robot-sim commit
    (`_score_setup`'s "b" * 40), the candidate as it reads now; `over` changes fields of every line."""
    import json

    cand = json.loads(json.dumps(sweep.candidate_record(gb.GATE_CONFIG), default=float))
    with (root / "experiments" / "registry.jsonl").open("a") as f:
        for rid in run_ids:
            line = {"run_id": rid, "kind": "eval", "phase": "B", "gate": None, "bimanual_fold_commit": "c" * 40,
                    "robot_sim_commit": "b" * 40, "robot_sim_matches_lock": True, "dirty": False,
                    "config": {"candidate": gb.GATE_CONFIG, "candidate_record": cand}}
            f.write(json.dumps({**line, **over}) + "\n")


TP_SUMMARY ={"summary": {"episodes_per_hour_measured": 600.0, "processes": 14}, "wall_s": 6000.0,
              "power": {"start": "AC Power; 100%; charged", "end": "AC Power; 100%; charged"}}


def test_score_over_partial_runs_decides_no_gate(tmp_path, monkeypatch):
    """PR #17's fourth review: a reading of smoke runs, a partial fold run plus a partial stress run (and a partial
    throughput run), decides no gate, even on a clean tree with every check true. The runner records such runs as
    "partial (smoke), decides nothing"; reading them must not turn them into a gate."""
    last = _score_setup(tmp_path, monkeypatch)
    _gate_run(tmp_path, "FOLD", _gate_eps(20000, 20010))
    _gate_run(tmp_path, "STRESS", _gate_eps(21000, 21005) + _gate_eps(21500, 21505))
    _gate_run(tmp_path, "TP", _gate_eps(20000, 20010), summary=TP_SUMMARY)
    _register(tmp_path, "FOLD", "STRESS", "TP")  # registered clean, as the runner records its smoke runs
    assert gb.main(["score", "FOLD", "STRESS", "--throughput", "TP"]) == 0
    line = last()
    m = line["metrics"]
    assert m["checks"]["stability_no_numerical_failure"] and m["checks"]["layering_mean_below_1pct_each_fold"]
    assert m["checks"]["throughput_measured_at_least_500_per_hour"]
    assert line["gate"] is None
    assert not m["episode_set"]["complete"] and m["episode_set"]["missing"] == 1980
    assert not m["throughput"]["episode_set"]["complete"] and m["throughput"]["episode_set"]["missing"] == 990
    assert "decides nothing" in line["notes"]


def test_score_decides_gates_only_over_gate_b_s_episode_sets(tmp_path, monkeypatch):
    """The full set (seeds 20000-21999, each of its seed's kind) decides stability and layering; the throughput run
    decides throughput only over exactly the fold seeds 20000-20999. Each set is judged on its own."""
    last = _score_setup(tmp_path, monkeypatch)
    _gate_run(tmp_path, "FOLD", _gate_eps(20000, 21000))
    _gate_run(tmp_path, "STRESS", _gate_eps(21000, 22000))
    bad = _gate_eps(21000, 22000)
    bad[600]["kind"] = "pick_place"  # seed 21600 is a drop
    _gate_run(tmp_path, "STRESS_KIND", bad)
    _gate_run(tmp_path, "TP", _gate_eps(20000, 21000), summary=TP_SUMMARY)
    _gate_run(tmp_path, "TP_SHORT", _gate_eps(20000, 20999), summary=TP_SUMMARY)
    _gate_run(tmp_path, "TP_PLUS", _gate_eps(20000, 21000) + _gate_eps(21000, 21001), summary=TP_SUMMARY)
    # every source run registered clean (unregistered or dirty ones: test_score_decides_nothing_from_dirty_or_unregistered_source_runs)
    _register(tmp_path, "FOLD", "STRESS", "STRESS_KIND", "TP", "TP_SHORT", "TP_PLUS")
    assert gb.main(["score", "FOLD", "STRESS", "--throughput", "TP"]) == 0
    line = last()
    assert line["gate"] == "B-stability,B-layering,B-throughput" and line["seeds"] == {"range": [20000, 22000]}
    assert line["metrics"]["episode_set"]["complete"] and line["metrics"]["throughput"]["episode_set"]["complete"]
    assert "decides nothing" not in line["notes"]
    assert gb.main(["score", "FOLD", "STRESS"]) == 0
    assert last()["gate"] == "B-stability,B-layering"
    for tp in ("TP_SHORT", "TP_PLUS"):  # a throughput run that is not exactly the fold seeds decides no throughput
        assert gb.main(["score", "FOLD", "STRESS", "--throughput", tp]) == 0
        assert last()["gate"] == "B-stability,B-layering" and not last()["metrics"]["throughput"]["episode_set"]["complete"], tp
    assert gb.main(["score", "FOLD", "STRESS_KIND", "--throughput", "TP"]) == 0  # a record of the wrong kind
    line = last()
    assert line["gate"] == "B-throughput" and line["metrics"]["episode_set"]["wrong_kind_seeds"] == [21600]
    assert gb.main(["score", "FOLD", "STRESS_KIND"]) == 0
    assert last()["gate"] is None


def test_source_provenance_reads_every_registry_line_of_each_run(tmp_path):
    """`source_provenance`: a run can stand behind a reading's gate only if it has a registry line, every line of it from
    a clean tree, at the reading's robot-sim commit, recording the candidate as `GATE_CONFIG` reads now."""
    import json

    (tmp_path / "experiments").mkdir()
    reg = tmp_path / "experiments" / "registry.jsonl"
    reg.write_text("\n")  # a blank line is skipped
    _register(tmp_path, "A", "B")
    _register(tmp_path, "B", dirty=True)  # a second line of B, dirty
    _register(tmp_path, "N", config={})
    other = json.loads(json.dumps(sweep.candidate_record(gb.GATE_CONFIG), default=float))
    other["scene"]["timestep"] *= 2
    _register(tmp_path, "T", config={"candidate": gb.GATE_CONFIG, "candidate_record": other})
    p = gb.source_provenance(["A"], "b" * 40, reg)
    assert p["ok"] and p["problems"] == [] and p["runs"]["A"] == {"lines": 1, "problems": []}
    p = gb.source_provenance(["A", "B", "C"], "b" * 40, reg)
    assert not p["ok"] and p["problems"] == ["source run B dirty", "source run C unregistered"]
    assert p["runs"]["B"]["lines"] == 2 and p["runs"]["C"]["lines"] == 0
    assert gb.source_provenance(["A"], "d" * 40, reg)["problems"] == ["source run A at robot-sim bbbbbbb, not ddddddd"]
    for rid in ("N", "T"):
        assert gb.source_provenance([rid], "b" * 40, reg)["problems"] == [
            f"source run {rid} not candidate {gb.GATE_CONFIG} as this reading reads it"], rid
    assert not gb.source_provenance([], "b" * 40, reg)["ok"]  # no source run, no gate


def test_score_decides_nothing_from_dirty_or_unregistered_source_runs(tmp_path, monkeypatch):
    """PR #17's fifth review: a reading simulates nothing, so its gate rests on its source runs. It decides a gate only
    when every source run (fold, stress, throughput) has a registry line from a clean tree at the reading's robot-sim
    commit, recording the candidate it reads with (its table bounds and check interval). "Dirty runs never decide a
    gate" (experiments/README), and a `--no-record` run has no line and no tag. Before the fix, either, read on a clean
    tree, decided all three gates."""
    import json

    last = _score_setup(tmp_path, monkeypatch)
    reg = tmp_path / "experiments" / "registry.jsonl"
    _gate_run(tmp_path, "FOLD", _gate_eps(20000, 21000))
    _gate_run(tmp_path, "STRESS", _gate_eps(21000, 22000))
    _gate_run(tmp_path, "TP", _gate_eps(20000, 21000), summary=TP_SUMMARY)

    def read(**over):
        """The reading of FOLD, STRESS and TP with exactly these source lines (run_id -> field changes; None: none)."""
        reg.write_text("")
        for rid, o in over.items():
            if o is not None:
                _register(tmp_path, rid, **o)
        assert gb.main(["score", "FOLD", "STRESS", "--throughput", "TP"]) == 0
        return last()

    line = read(FOLD=None, STRESS=None, TP=None)  # --no-record runs
    assert line["gate"] is None and not line["metrics"]["source_runs"]["ok"]
    assert line["metrics"]["episode_set"]["complete"] and line["metrics"]["throughput"]["episode_set"]["complete"]
    assert ("decides nothing (source run FOLD unregistered; source run STRESS unregistered; source run TP unregistered)"
            in line["notes"])
    line = read(FOLD={"dirty": True}, STRESS={"dirty": True}, TP={"dirty": True})  # the review's probe
    assert line["gate"] is None and line["dirty"] is False and "source run FOLD dirty" in line["notes"]
    line = read(FOLD={}, STRESS={}, TP={"dirty": True})  # one dirty source run: no gate at all
    assert line["gate"] is None and "source run TP dirty" in line["notes"] and "source run FOLD" not in line["notes"]
    line = read(FOLD={}, STRESS=None, TP={})
    assert line["gate"] is None and "source run STRESS unregistered" in line["notes"]
    line = read(FOLD={}, STRESS={}, TP={"robot_sim_commit": "c" * 40})
    assert line["gate"] is None and "source run TP at robot-sim ccccccc, not bbbbbbb" in line["notes"]
    other = json.loads(json.dumps(sweep.candidate_record(gb.GATE_CONFIG), default=float))
    other["scene"]["timestep"] *= 2
    line = read(FOLD={"config": {"candidate": gb.GATE_CONFIG, "candidate_record": other}}, STRESS={}, TP={})
    assert line["gate"] is None and f"source run FOLD not candidate {gb.GATE_CONFIG}" in line["notes"]
    line = read(FOLD={}, STRESS={}, TP={})  # every source run registered, clean, same commit and candidate
    assert line["gate"] == "B-stability,B-layering,B-throughput" and line["metrics"]["source_runs"]["ok"]
    assert "decides nothing" not in line["notes"]


def test_score_decides_throughput_only_when_the_run_reproduces_the_fold_run(tmp_path, monkeypatch):
    """The throughput run re-runs the fold stage's 1,000 episodes, so it decides B-throughput only when each of its
    records is identical to its fold-run twin on the compared fields (`paired_differences`: none differ, none unpaired):
    a throughput run made at other code cannot stand in for the fold stage (PR #17's fifth review, a suggestion)."""
    last = _score_setup(tmp_path, monkeypatch)
    _gate_run(tmp_path, "FOLD", _gate_eps(20000, 21000))
    _gate_run(tmp_path, "STRESS", _gate_eps(21000, 22000))
    _gate_run(tmp_path, "TP", _gate_eps(20000, 21000), summary=TP_SUMMARY)
    other = _gate_eps(20000, 21000)
    other[17]["peak_stretch"] = 1.6
    _gate_run(tmp_path, "TP_OTHER", other, summary=TP_SUMMARY)
    _register(tmp_path, "FOLD", "STRESS", "TP", "TP_OTHER")
    assert gb.main(["score", "FOLD", "STRESS", "--throughput", "TP_OTHER"]) == 0
    line = last()
    assert line["gate"] == "B-stability,B-layering" and line["metrics"]["throughput"]["episode_set"]["complete"]
    assert line["metrics"]["throughput"]["paired_with_fold_run"]["differ_seeds"] == [20017]
    assert gb.main(["score", "FOLD", "STRESS", "--throughput", "TP"]) == 0
    assert last()["gate"] == "B-stability,B-layering,B-throughput"


def test_paired_differences_finds_records_that_differ():
    a = [_ep(s) for s in range(20000, 20005)]
    b = [_ep(s) for s in range(20000, 20005)]
    b[2] = {**b[2], "peak_stretch": 1.6}
    out = gb.paired_differences(a, b)
    assert out["paired"] == 5 and out["differ"] == 1 and out["differ_seeds"] == [20002]
    assert gb.paired_differences(a, a)["differ"] == 0


def test_a_real_fall_off_the_table_stops_on_the_bound_in_free_fall(monkeypatch):
    """Physics (Connor's answer 4): a drop carried 80 cm beyond the table's far edge and let go falls until the runner's
    position bound stops it, which the runner flags as an explosion. What the physics decides holds: the state is finite,
    there is no warning, every vertex is off the table, and no vertex outran free fall from the lift point. The fall test
    then reads it as a fall against a stable-episode stretch reference at least as large as its own peak, and as an
    explosion against a smaller one: the stretch condition is strict. In this reduced scene (decision 027's mesh, no
    collision patches) the shirt sliding over the edge stretches more than its one on-table twin, so the run-level
    reference decides; in Gate B, drop 21744 stayed at 1.40x against the stable drops' 2.55x (run 20261203-164950-B-gate-score)."""
    cfg = with_overrides(SceneConfig(), timestep=0.005)  # the gate's timestep: at 0.01 the falling shirt stretches ~7x
    monkeypatch.setattr(gb.sweep, "candidate", lambda name: (cfg, FAST))
    monkeypatch.setattr(gb.sweep, "candidate_mesh", lambda name: None)
    monkeypatch.setattr(gb, "sample_noise", lambda rng, a, b: gb.GraspNoise())
    monkeypatch.setitem(gb.DROP, "hold_s", 0.05)
    monkeypatch.setitem(gb.DROP, "fall_settle_s", 1.5)
    check_s = cfg.timestep * sf.STRETCH_EVERY
    ref = {**gb.run_stress_episode(21500, "drop"), "kind": "drop"}
    assert gb.stable(ref) and gb.off_table_record(ref, None, gb.table_bounds(cfg))["outcome"] == "on_table"
    monkeypatch.setattr(gb, "_clip_xy", lambda p, box: np.array([0.0, 1.2]))  # the lift point, beyond the far edge
    r = {**gb.run_stress_episode(21500, "drop"), "kind": "drop"}
    off = gb.off_table_record(r, None, gb.table_bounds(cfg))
    assert r["exploded"] and r["finite"] and not any(r["warnings"].values()) and off["outcome"] == "left_table"
    assert r["max_speed_m_s"] <= gb.fall_speed_limit_m_s(gb.release_height_m(r), check_s) < sf.EXPLOSION_SPEED_M_S
    assert math.isfinite(r["peak_stretch"]) and gb.rest_worst(r) < gb.GATE_B_STRETCH_AT_REST
    assert gb.stability_outcome(r, off, max(ref["peak_stretch"], r["peak_stretch"]), check_s) == "fell"
    assert gb.stability_outcome(r, off, 0.99 * r["peak_stretch"], check_s) == "numerical"
    # the same stop, faster than free fall from that height, is an explosion
    assert gb.stability_outcome({**r, "max_speed_m_s": 2 * r["max_speed_m_s"]}, off, r["peak_stretch"], check_s) == "numerical"


def test_paired_gate_seeds_are_used_only_by_gate_b_runs():
    """Decision 029: the 2,000 paired seeds (20000-21999) are known now, so no run but a Gate B run (`_is_gate_b_run`:
    run_id starting `YYYYMMDD-HHMMSS-B-gate-`, phase B) may use them before XPBD's Gate B: no calibrating, tuning or
    debugging on them. Ranges and explicit seed lists alike. The one exemption is the same as in
    `test_gate_seeds_are_fresh_training_seeds` (Connor, 5 Dec 2026, option (a)): phase-E runs that only re-render cloth
    states a Gate B run logged (`_exempt_rerenders`)."""
    import json

    lo, hi = gb.STAGES["fold"][0], gb.STAGES["stress"][0] + gb.STAGES["stress"][1]
    recs = [json.loads(line) for line in (REPO / "experiments" / "registry.jsonl").read_text().splitlines()]
    rerenders = _exempt_rerenders(recs)
    for rec in recs:
        if _is_gate_b_run(rec) or rec["run_id"] in rerenders:
            continue
        seeds = rec.get("seeds")
        if isinstance(seeds, dict) and seeds.get("range"):
            a, b = seeds["range"]
            assert b <= lo or a >= hi, (rec["run_id"], a, b)
        elif isinstance(seeds, list):
            flat = [s for s in seeds if isinstance(s, int) and not isinstance(s, bool)]
            assert not [s for s in flat if lo <= s < hi], rec["run_id"]
