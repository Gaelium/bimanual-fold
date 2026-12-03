"""Gate B runs on the flex cloth (training/cloth/gate_b.py, decision 029): seeds, material, episode kinds, scoring."""

from __future__ import annotations

import importlib.util
import math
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


def test_gate_seeds_are_fresh_training_seeds():
    """No earlier registry run used 20000-21999 (the flex runs used 100-103, 1000-1049, 5000-5111, 6000-6049)."""
    import json

    used = []
    for line in (REPO / "experiments" / "registry.jsonl").read_text().splitlines():
        rec = json.loads(line)
        if "-B-gate-" in rec["run_id"]:
            continue
        rng = (rec.get("seeds") or {}).get("range") if isinstance(rec.get("seeds"), dict) else None
        if rng:
            used.append(tuple(rng))
    for lo, hi in used:
        assert hi <= 20000 or lo >= 22000, (lo, hi)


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
