"""Expert v1 (decision 042): spec 8's primitive, the re-planning keypoint planner, the floating executor, the ideal folds
of the sequence candidates, and the runs' seeds and records (training/expert/)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from training.cloth import fold_rate as fr
from training.cloth import scripted_fold as sf
from training.cloth import sweep
from training.cloth.scene import SceneConfig, with_overrides
from training.expert import planner as pl
from training.expert import run as xr
from training.expert.episode import ExpertEpisode, run_expert_episode
from training.expert.primitive import ARMS, MAX_LIFT_M, MAX_STEPS, Action, ArmAction, done
from training.garment import flat_shirt as fs
from training.seeds import ReservedSeedError

MC = sweep.candidate_mesh(sweep.TRAINING_CLOTH)
CFG_TRAIN, _ = sweep.candidate(sweep.TRAINING_CLOTH)
FAST = sf.FoldScript(start_settle=0.05, approach_height=0.02, descend_speed=0.4, close_time=0.05, carry_speed=2.0,
                     release_time=0.03, rise_time=0.03, settle_time=0.05, final_settle=0.05)
CFG_FAST = with_overrides(SceneConfig(), timestep=0.01)


def _act(pick=(0.0, 0.0), place=(0.1, 0.0), yaw=0.0, lift=0.05, mode="pinch") -> ArmAction:
    return ArmAction(True, pick, yaw, mode, place, lift)


# --- spec 8's primitive ----------------------------------------------------------------------------------------------

def test_a_step_names_both_arms_and_moves_at_least_one():
    Action({"left": _act(), "right": ArmAction()}).validate()
    with pytest.raises(ValueError):
        Action({"left": ArmAction(), "right": ArmAction()}).validate()  # nothing moves: that is "done"
    with pytest.raises(ValueError):
        Action({"left": _act()}).validate()
    with pytest.raises(ValueError):
        Action({"left": _act(), "right": ArmAction()}, done=True).validate()
    done().validate()
    assert MAX_STEPS == 12


@pytest.mark.parametrize("bad", [
    ArmAction(False, (0.0, 0.0)),  # a waiting arm carries nothing
    _act(pick=(float("nan"), 0.0)),
    _act(place=(0.0,)),
    _act(yaw=float("inf")),
    _act(lift=-0.01),
    _act(lift=MAX_LIFT_M + 0.01),
    _act(mode="poke"),
])
def test_arm_actions_are_checked(bad):
    with pytest.raises(ValueError):
        bad.validate()


def test_scoop_is_in_the_schema_but_the_floating_executor_refuses_it():
    _act(mode="scoop").validate()
    mesh = sf.seeded_garment(7, tuck=False)
    from training.cloth.scene import build_scene

    ep = ExpertEpisode(build_scene(mesh, CFG_FAST), FAST)
    with pytest.raises(NotImplementedError):
        ep.execute(Action({"left": _act(mode="scoop"), "right": ArmAction()}))


# --- the planner's geometry --------------------------------------------------------------------------------------------

def test_fold_lines_are_decision_005s():
    p = sf.seeded_garment(1000).params
    lines = pl.fold_lines(p)
    plan = fs.fold_lines(p)
    for name, fl in zip(("left_side", "right_side", "hem_up"), plan):
        ln = lines[name]
        pt = np.array([[0.3, -0.2], [-0.3, 0.2], [0.05, 0.05]])
        assert np.array_equal(ln.past(pt) > 0, fl.moving(pt)), name
        assert np.allclose(ln.mirror(pt[fl.moving(pt)]), fl.reflect(pt[fl.moving(pt)]))
    assert lines["collar"].value == pytest.approx(p.body_length / 2)


def _frame(seed=1000, tuck=True):
    mesh = sf.seeded_garment(seed, tuck=tuck, mesh_config=MC)
    return mesh, pl.Frame(mesh, CFG_TRAIN)


def test_side_fold_grasps_are_the_sleeve_end_and_the_hem_corner_on_the_flat_shirt():
    mesh, f = _frame(1000, tuck=False)
    xs = f.rest_shirt
    p = mesh.params
    ids = pl.support_grasps(xs, f.lines["left_side"], pl.PlannerConfig())
    lo, hi = ids
    kp = fs.keypoints(p)
    assert np.linalg.norm(xs[lo, :2] - kp["hem_left"]) < 0.03  # the hem corner
    sleeve = np.array([kp["sleeve_hem_top_left"], kp["sleeve_hem_bottom_left"]])
    seg = sleeve[1] - sleeve[0]
    t = np.clip((xs[hi, :2] - sleeve[0]) @ seg / (seg @ seg), 0, 1)
    assert np.linalg.norm(xs[hi, :2] - (sleeve[0] + t * seg)) < 0.02  # on the sleeve's hem
    arms = pl.assign_arms(f.lines["left_side"], ids, xs)
    assert arms == {"left": hi, "right": lo}  # decision 028: the left arm on the sleeve, the right on the hem corner
    arms = pl.assign_arms(f.lines["right_side"], pl.support_grasps(xs, f.lines["right_side"], pl.PlannerConfig()), xs)
    assert xs[arms["right"], 1] > xs[arms["left"], 1]


def test_first_step_folds_the_left_side_with_mirrored_places_and_decision_028s_arc():
    mesh, f = _frame(1000, tuck=False)
    for seq in ("mirror", "band"):
        planner = pl.Planner(mesh, CFG_TRAIN, pl.PlannerConfig(sequence=seq))
        act = planner.next_action(mesh.rest, 0)
        assert act.label == "left_side" and act.acting == ["left", "right"]
        W = mesh.params.body_width
        for arm in ARMS:
            a = act.arms[arm]
            g = act.note["grasps"][arm]
            pick_s, place_s = np.array(g["pick_shirt"]), np.array(g["place_shirt"])
            mirror = np.array([-W / 2 - pick_s[0], pick_s[1]])
            if seq == "mirror" or mirror[0] <= W / 4:
                assert np.allclose(place_s, mirror)
            else:  # Connor's candidate: folded back into the band at its far edge
                assert place_s[0] == pytest.approx(W / 2 - mirror[0]) and -W / 4 <= place_s[0] <= W / 4
            span = np.linalg.norm(np.array(a.place) - np.array(a.pick))
            assert a.lift == pytest.approx(0.4 * span)
            to_c = mesh.rest[:, :2].mean(axis=0) - np.array(a.pick)
            assert math.isclose(a.yaw, math.atan2(to_c[1], to_c[0]), abs_tol=1e-9)
        if seq == "band":  # on this shirt the sleeve's mirror image overhangs the band, so the two candidates differ
            assert act.note["grasps"]["left"]["place_shirt"][0] <= W / 4


def test_a_tucked_sleeve_is_folded_from_where_it_lies_not_from_its_rest_position():
    """Seed 1025: right sleeve tucked under (the scripted fold, which places the sleeve tip at the mirror of its REST
    position, ends at IoU 0.53 there on the training cloth). The expert grasps the cloth that lies farthest past the
    line now and mirrors that point."""
    mesh, f = _frame(1025)
    assert mesh.meta["tuck"]["target"] == "sleeve_right"
    xs = f.to_shirt(mesh.initial)
    line = f.lines["right_side"]
    ids = pl.support_grasps(xs, line, pl.PlannerConfig())
    hi = max(ids, key=lambda i: xs[i, 1])
    tip_rest = f.rest_shirt[mesh.keypoints["sleeve_tip_right"]["front"], :2]
    assert line.past(xs[[hi]])[0] < line.past(tip_rest[None])[0] - 0.05  # the tuck's fold edge, well short of the tip
    assert f.rest_shirt[hi, 0] > mesh.params.body_width / 2  # a sleeve vertex: the tucked sleeve is what it folds
    planner = pl.Planner(mesh, CFG_TRAIN, pl.PlannerConfig(sequence="mirror", recheck=False))
    planner.fold_i, planner.attempts = 1, 0  # the left side is done: plan the right side from this state
    act = planner.next_action(mesh.initial, 1)
    g = act.note["grasps"]["right"]
    assert act.label == "right_side" and g["vertex"] == hi
    assert np.allclose(g["place_shirt"], line.mirror(xs[hi, :2]))  # mirrored from where it lies, not from its rest tip


def test_planner_replans_a_fold_that_did_not_happen_and_moves_on_when_it_did():
    mesh, f = _frame(1000, tuck=False)
    start = mesh.initial
    states = fr.ideal_states(mesh, start, band=True)
    pc = pl.PlannerConfig(sequence="band", max_attempts=2)
    planner = pl.Planner(mesh, CFG_TRAIN, pc)
    assert planner.next_action(start, 0).label == "left_side"
    a = planner.next_action(start, 1)  # nothing moved (a missed grasp): the same fold again
    assert a.label == "left_side" and planner.attempts == 2
    a = planner.next_action(start, 2)  # attempts used up: on to the right side, from the state as it is
    assert a.label == "right_side" and planner.phase_end["left_side"] == 2
    planner = pl.Planner(mesh, CFG_TRAIN, pc)
    planner.next_action(start, 0)
    assert planner.next_action(states[0], 1).label == "right_side"
    assert planner.next_action(states[1], 2).label == "hem_up"
    last = planner.next_action(states[2], 3)
    assert last.done and last.label == "IoU reached" and planner.phase_end == {"left_side": 1, "right_side": 2, "hem_up": 3}


def test_an_earlier_fold_is_redone_before_the_next_fold_starts_and_not_after_the_hem_fold():
    mesh, f = _frame(1000, tuck=False)
    states = fr.ideal_states(mesh, mesh.initial, band=True)
    xs = f.to_shirt(states[1])
    out = xs[:, 0] < f.rect.xmin + 0.03  # the right fold pushed a strip of the left side back out past its line
    pushed = states[1].copy()
    pushed[out, :2] = f.to_world(xs[out] - np.array([0.06, 0.0]))
    planner = pl.Planner(mesh, CFG_TRAIN, pl.PlannerConfig(sequence="band"))
    planner.next_action(mesh.initial, 0)
    planner.next_action(states[0], 1)
    a = planner.next_action(pushed, 2)
    assert a.label == "left_side" and planner.log[-1]["recheck"] and planner.total_attempts["left_side"] == 2
    assert planner.next_action(states[1], 3).label == "hem_up"
    # after the hem fold's step, the same overflow is the corrections' to fold back, not a side-fold redo
    xs3 = f.to_shirt(states[2])
    out3 = xs3[:, 0] < f.rect.xmin + 0.03
    pushed3 = states[2].copy()
    pushed3[out3, :2] = f.to_world(xs3[out3] - np.array([0.06, 0.0]))
    a = planner.next_action(pushed3, 4)
    assert a.label != "left_side" and not planner.log[-1].get("recheck")


def test_corrections_fold_back_the_cloth_past_an_edge():
    mesh, f = _frame(1000, tuck=False)
    folded = fr.ideal_states(mesh, mesh.initial, band=True)[-1]
    xs = f.to_shirt(folded)
    # push the strip's left third 6 cm past the left edge
    moved = xs[:, 0] < f.rect.xmin + 0.05
    shifted = folded.copy()
    shifted[moved, :2] = f.to_world(xs[moved] - np.array([0.06, 0.0]))
    planner = pl.Planner(mesh, CFG_TRAIN, pl.PlannerConfig(iou_done=0.99))
    planner.fold_i = len(planner.folds)  # the three folds are done
    a = planner.next_action(shifted, 3)
    assert a.label == "correct_left" and planner.corrections == 1
    assert all(g["line"] == "left_side" for g in a.note["grasps"].values())
    # a correction that did not raise the IoU ends the episode
    assert planner.next_action(shifted, 4).label == "last correction did not help"


def test_the_frozen_expert_folds_the_sleeves_into_the_band_and_corrects_only_just_above_the_bar():
    from training.eval import fold_metric

    p = pl.PlannerConfig()
    assert p.sequence == "band" and p.corrections
    assert p.iou_done == pytest.approx(fold_metric.MetricParams().iou_min + 0.02)
    # a fold above the bar plus 2 points is left alone: no correction step, done
    mesh, f = _frame(1000, tuck=False)
    folded = fr.ideal_states(mesh, mesh.initial, band=True)[-1]
    planner = pl.Planner(mesh, CFG_TRAIN, p)
    planner.fold_i = len(planner.folds)
    a = planner.next_action(folded, 3)
    assert a.done and a.label == "IoU reached"


def test_the_planner_never_asks_for_a_thirteenth_step():
    mesh, _ = _frame(1000, tuck=False)
    planner = pl.Planner(mesh, CFG_TRAIN, pl.PlannerConfig(max_attempts=50))
    for k in range(MAX_STEPS):
        assert not planner.next_action(mesh.initial, k).done
    a = planner.next_action(mesh.initial, MAX_STEPS)
    assert a.done and a.label == "step limit"


# --- the executor and an episode ---------------------------------------------------------------------------------------

def test_an_episode_folds_from_its_own_state_and_reports_each_fold():
    mesh = sf.seeded_garment(7, tuck=False)
    b: list = []
    r = run_expert_episode(mesh, CFG_FAST, pl.PlannerConfig(corrections=False), FAST, rng=sf.episode_rng(7), boundaries=b)
    assert r["ok"] and r["steps_taken"] == 3 and r["done"] == "folds finished"
    assert [s["step"] for s in r["steps"]] == ["left_side", "right_side", "hem_up"]
    assert set(r["layering_after_fold"]) == {"left_side", "right_side", "hem_up"}
    assert [n for n, _ in b] == ["start_settle", "left_side", "right_side", "hem_up", "final_settle"]
    assert r["metric"]["steps"] == 3 and "metric_after_folds" in r
    assert all(0.0 <= s["iou_after"] <= 1.0 and set(s["extra_after_m2"]) == set(pl.EDGES) for s in r["steps"])
    # after the left fold, little of the cloth lies past the left line any more
    f = pl.Frame(mesh, CFG_FAST)
    before = (f.lines["left_side"].past(f.to_shirt(b[0][1])) > 0.015).mean()
    after = (f.lines["left_side"].past(f.to_shirt(b[1][1])) > 0.015).mean()
    assert before > 0.15 and after < before / 3


@pytest.mark.parametrize("script, pcfg", [
    (sf.FoldScript(hem_carry_speed=0.2), pl.PlannerConfig()),          # decision 028's hem carry speed set
    (sf.FoldScript(hem_arc_height_ratio=0.5), pl.PlannerConfig()),     # its hem arc set
    (sf.FoldScript(), pl.PlannerConfig(lift_ratio=0.6)),               # the planner's lift off decision 028's hem arc
])
def test_an_episode_refuses_a_hem_carry_other_than_the_one_it_runs(script, pcfg):
    """PR #30's post-approval review: the executor carries every step at FoldScript.carry_speed and the planner lifts
    every step at lift_ratio, so decision 028's hem-fold timing (FoldScript.carry("hem_up"), its addendum's hem fields)
    is honoured only while it equals those. The episode refuses, before building a scene, any script and planner
    settings for which it would not; the training cloth and every expert run on record pass (lift 0.8, hem fields
    unset)."""
    mesh = sf.seeded_garment(7, tuck=False)
    with pytest.raises(AssertionError, match="hem fold"):
        run_expert_episode(mesh, CFG_FAST, pcfg, script, rng=sf.episode_rng(7))
    _, train = sweep.candidate(sweep.TRAINING_CLOTH)
    assert train.carry(sf.HEM_STEP) == (train.carry_speed, pl.PlannerConfig().lift_ratio)


def test_a_waiting_arm_is_parked():
    from training.cloth.scene import build_scene, park_position

    mesh = sf.seeded_garment(7, tuck=False)
    sc = build_scene(mesh, CFG_FAST)
    ep = ExpertEpisode(sc, FAST)
    ep.step_physics(2, "start_settle")
    p = sc.positions()
    v = int(np.argmin(p[:, 0]))
    st = ep.execute(Action({"left": _act(pick=tuple(p[v, :2]), place=(p[v, 0] + 0.1, p[v, 1]), lift=0.04), "right": ArmAction()},
                           label="left_side"))
    assert st["acting"] == ["left"] and st["ok"]
    assert np.allclose(sc.data.mocap_pos[sc.gripper_mocap["right"]], park_position("right"))


def test_noise_on_draws_the_episodes_rates_as_the_sweeps_final_stage_does(monkeypatch):
    seen = {}

    def fake(mesh, cfg, pcfg, script, noise, rng, recorder=None, boundaries=None):
        seen["noise"] = noise
        return {}

    monkeypatch.setattr(xr, "run_expert_episode", fake)
    xr.expert_episode(1003, pl.PlannerConfig(), noise="on")
    want = sf.sample_noise(sf.episode_rng(1003), sweep.MISS_RATE_RANGE, sweep.SLIP_RATE_RANGE)
    assert seen["noise"] == want and want.p_miss > 0
    xr.expert_episode(1003, pl.PlannerConfig(), noise="off")
    assert seen["noise"].p_miss == 0 and seen["noise"].p_slip == 0


def test_randomized_material_is_the_gate_b_samplers_draw():
    from training.cloth import gate_b

    cfg, mat = xr.episode_scene(1003, "randomized")
    assert mat == gate_b.sample_material(1003)
    assert cfg.bending_rigidity == mat["bending_rigidity"] and cfg.friction_table == mat["friction_cloth_surface"]
    base, none = xr.episode_scene(1003, "nominal")
    assert none is None and base == CFG_TRAIN and cfg.cloth_condim == 3 and cfg.memory_mb == 256


# --- ideal folds of the candidates -----------------------------------------------------------------------------------

def test_ideal_candidates_fold_the_flat_shirt_into_the_target():
    mesh, f = _frame(1000, tuck=False)
    cfg = CFG_TRAIN
    res = {}
    for seq in pl.SEQUENCES:
        states = xr.ideal_sequence(mesh, None, seq)
        assert len(states) == (4 if seq == "sleeves_first" else 3)
        res[seq] = fr.score(mesh, states[-1], cfg, len(states))
        assert res[seq]["success"], seq
    # folding the sleeves back into the band removes the mirrored sleeve's overhang (fold-rate study, section 2)
    assert fr.iou_loss(mesh, xr.ideal_sequence(mesh, None, "band")[-1], cfg)["loss"]["left"] <= \
        fr.iou_loss(mesh, xr.ideal_sequence(mesh, None, "mirror")[-1], cfg)["loss"]["left"] + 1e-12
    band = xr.ideal_sequence(mesh, None, "band")[-1]
    assert fr.ideal_fold(mesh, None, band=True) == pytest.approx(band)  # the band candidate is flat_shirt.fold_map's


# --- seeds and records -----------------------------------------------------------------------------------------------

def test_runs_refuse_gate_b_and_reserved_seeds():
    assert xr.check_seeds([1000, 7199]) == [1000, 7199]
    for bad in (20000, 21999, 2_000_000_000):
        with pytest.raises((ValueError, ReservedSeedError)):
            xr.check_seeds([bad])
    with pytest.raises(ReservedSeedError):
        xr.check_seeds([1.0])  # type: ignore[list-item]
    assert xr.parse_seeds("1000:1003,7000:7002") == [1000, 1001, 1002, 7000, 7001]
    assert xr.registry_seeds([1000, 1001, 1002]) == {"range": [1000, 1003]}
    assert xr.registry_seeds([1000, 7000]) == [1000, 7000]
    with pytest.raises(ValueError):
        xr.run([20001], pl.PlannerConfig(), "off", "nominal", 1, None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        xr.run([1000], pl.PlannerConfig(), "off", "nominal", 11, None)  # type: ignore[arg-type]


def test_planner_overrides_are_typed_by_the_fields_defaults():
    p = xr.planner_config("mirror", "corrections=false,iou_done=0.85,max_attempts=2")
    assert p.sequence == "mirror" and p.corrections is False and p.iou_done == 0.85 and p.max_attempts == 2
    with pytest.raises(ValueError):
        xr.planner_config("zigzag", None)


def test_layering_is_read_against_connors_5_dec_ruling():
    rs = [{"layering_after_fold": {"left_side": {"fraction": 0.004}, "right_side": {"fraction": 0.012},
                                   "hem_up": {"fraction": 0.019}}, "layering_final": {"fraction": 0.021}},
          {"layering_after_fold": {"left_side": {"fraction": 0.002}, "right_side": {"fraction": 0.006},
                                   "hem_up": {"fraction": 0.015}}, "layering_final": {"fraction": 0.017}}]
    s = xr.layering_summary(rs)
    assert s["left_side"]["within_ruling"] and s["right_side"]["within_ruling"]  # 0.9% mean < 1%
    assert s["right_side"]["episodes_at_or_over_1pct"] == 1
    assert s["hem_up"]["ruled_bar"] == 0.02 and s["hem_up"]["within_ruling"]
    assert s["final"]["mean"] == pytest.approx(0.019) and s["final"]["within_ruling"]


def test_this_items_registry_lines_use_training_seeds_outside_gate_b():
    held = json.loads((xr.REPO_ROOT / "experiments" / "heldout_seeds.json").read_text())
    lo, hi = held["reserved_range"]
    for line in (xr.REPO_ROOT / "experiments" / "registry.jsonl").read_text().splitlines():
        r = json.loads(line)
        if "-D-expert" not in r["run_id"]:
            continue
        s = r["seeds"]
        seeds = list(range(*s["range"])) if isinstance(s, dict) else s
        assert seeds and all(isinstance(v, int) for v in seeds), r["run_id"]
        assert not [v for v in seeds if 20000 <= v < 22000 or lo <= v < hi], r["run_id"]
        assert r["config"]["cloth"] == sweep.TRAINING_CLOTH and r["phase"] == "D" and r["gate"] is None


def test_render_records_the_commit_fields_read_before_it_writes_its_clips(monkeypatch, tmp_path):
    """cmd_render writes its clips and manifest rows into the repo before its registry line, so the line must carry the
    commit fields (bimanual_fold_commit, dirty) read before the run. Read again after the writes, every render line
    says dirty: true by construction, as the three 6-7 Dec render lines on record do (PR #34's review)."""
    import argparse

    from training.cloth import render as rd
    from training.cloth import scene as scene_mod

    reads = []

    def record_fields():  # clean before the run; dirty once the run has written into the repo
        reads.append(1)
        return {"bimanual_fold_commit": "c" * 40, "dirty": len(reads) > 1, "robot_sim_commit": "r" * 40}

    lines = []
    monkeypatch.setattr(fr, "record_fields", record_fields)
    monkeypatch.setattr(fr, "_append_registry", lines.append)
    monkeypatch.setattr(fr, "_raw_root", lambda: tmp_path / "raw")
    monkeypatch.setattr(xr, "REPO_ROOT", tmp_path / "repo")
    (tmp_path / "repo" / "media" / "clips").mkdir(parents=True)
    monkeypatch.setattr(sweep, "power_state", lambda: None)
    result = {"metric": {"iou": 0.5, "success": False}, "steps_taken": 1, "steps": [{"step": "left_side"}],
              "done": "probe", "layering_after_fold": {}, "grasp_log": []}
    monkeypatch.setattr(xr, "expert_episode", lambda *a, **k: dict(result))
    monkeypatch.setattr(xr, "episode_scene", lambda seed, material: (SceneConfig(), None))
    monkeypatch.setattr(sf, "seeded_garment", lambda *a, **k: None)
    monkeypatch.setattr(scene_mod, "build_scene", lambda mesh, cfg: None)
    monkeypatch.setattr(rd, "write_view", lambda *a, **k: 0)
    args = argparse.Namespace(seed=7125, sequence="band", planner=None, every=4, noise="off", material="nominal",
                              source_run=None, clip_name="probe", what="probe", no_record=False, supersedes=None)
    assert xr.cmd_render(args) == 0
    [line] = lines
    assert line["dirty"] is False and line["bimanual_fold_commit"] == "c" * 40
    assert (tmp_path / "repo" / "media" / "manifest.csv").read_text().count("probe") >= len(rd.VIEWS)
