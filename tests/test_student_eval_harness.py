"""The student's evaluation harness (training/eval/gates/student.py, heldout_draws.py): its guard, its held-out draw twins
(pinned equal to the training samplers on training seeds), S3's scoring, the summary, and who may import it.

No held-out seed's episode runs here, and no held-out draw is made: the refusal tests pass seeds that are not members of
the named set, and the twins are compared on training seeds only. The rehearsal (`student.py rehearse`, expert v1 on
a few training seeds) runs under heavylock as a smoke run, outside pytest."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from real.stereo_render import appearance as ap
from training.cloth import gate_b
from training.cloth import scripted_fold as sf
from training.cloth import sweep
from training.eval import heldout_sampler as hs
from training.eval.gates import heldout_draws as HD
from training.eval.gates import student as G
from training.expert import run as XR
from training.student import nets as N
from training.student import observation as O
from training.student.rollout import EpisodeSpec, training_draws

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_SEEDS = [0, 1, 7, 1000, 123456, 19999, 22000]


@pytest.fixture(scope="module")
def onnx_bytes():
    import torch

    torch.manual_seed(0)
    return N.export_onnx(N.PickPlaceNet(width=4))


def clean():
    return ""


# ---------------------------------------------------------------------------------------------------------------------
# The twins equal the training samplers on training seeds
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("s", TRAIN_SEEDS)
def test_the_stream_twins_equal_the_training_samplers(s):
    np.testing.assert_array_equal(HD._episode_rng(s).random(8), sf.episode_rng(s).random(8))
    np.testing.assert_array_equal(HD._observation_rng(s).random(8), O.observation_rng(s).random(8))
    assert HD._material(s) == gate_b.sample_material(s)
    assert HD._appearance(s) == ap.sample_appearance(s)


def test_the_texture_twins_equal_the_renderers_on_every_table_kind():
    kinds = {}
    for s in range(200):
        a = ap.sample_appearance(s)
        kinds.setdefault(a.table_kind, a)
        if len(kinds) == len(ap.TABLE_KINDS):
            break
    assert set(kinds) == set(ap.TABLE_KINDS)
    for a in kinds.values():
        np.testing.assert_array_equal(HD._table_texture(a, 128), ap.table_texture(a, 128))
        np.testing.assert_array_equal(HD._step_texture(a, 64), ap.step_texture(a, 64))
        np.testing.assert_array_equal(HD._shirt_texture(a, 128), ap.shirt_texture(a, 128))


def test_the_renderer_twin_overrides_set_appearance_only():
    from real.stereo_render.renderer import RigStereoRenderer

    R = HD.heldout_renderer_factory()
    assert issubclass(R, RigStereoRenderer) and set(R.__dict__) - {"__module__", "__qualname__", "__doc__"} == {"set_appearance"}


@pytest.mark.parametrize("noise,material,obs", [("on", "randomized", True), ("off", "nominal", False)])
def test_the_draws_twin_equals_training_draws(noise, material, obs):
    s = 1234
    spec = EpisodeSpec(s, "full_arm", noise, material, 0.0, 0, obs)
    a = training_draws(spec, O.ObsRandomization())
    mesh = hs._garment_for_seed(s, sweep.candidate_mesh(XR.CLOTH))
    b = HD._draws(s, mesh, spec, O.ObsRandomization())
    np.testing.assert_array_equal(np.asarray(a.mesh.initial), np.asarray(b.mesh.initial))
    assert a.cfg == b.cfg and a.material == b.material and asdict(a.noise) == asdict(b.noise)
    assert a.appearance == b.appearance and a.obs_draw == b.obs_draw and a.seed == b.seed
    np.testing.assert_array_equal(a.rng.random(4), b.rng.random(4))
    np.testing.assert_array_equal(a.obs_rng.random(4), b.obs_rng.random(4))


@pytest.mark.parametrize("seed", [1000, 20000, 2**31, "x"])
def test_heldout_draws_take_only_a_member_of_the_named_set(seed, onnx_bytes, tmp_path):
    run = G.EvaluationRun.open("S2", "20261207-120000-D-eval-S2", onnx_bytes, registry=tmp_path / "r.jsonl",
                               status=clean, conditions_status="FROZEN")
    with pytest.raises((hs.HeldOutSeedError, G.EvaluationRefused)):
        HD.heldout_draws(run, seed, EpisodeSpec(0), O.ObsRandomization())
    t2 = json.loads(hs.HELDOUT_PATH.read_text())["sets"]["T2"]["seeds"][0]
    if t2 not in json.loads(hs.HELDOUT_PATH.read_text())["sets"]["S2"]["seeds"]:
        with pytest.raises((hs.HeldOutSeedError, G.EvaluationRefused)):  # another set's seed (refused before any draw)
            HD.heldout_draws(run, t2, EpisodeSpec(0), O.ObsRandomization())


@pytest.mark.parametrize("not_a_run", ["S2", None, object()])
def test_heldout_draws_exist_only_inside_an_evaluation_run(not_a_run):
    """The held-out draws take the evaluation run itself, not a set's name: no caller outside an EvaluationRun reaches
    them (a set member is passed here, and refused before any draw)."""
    member = hs.heldout_seeds("S2")[0]
    with pytest.raises(G.EvaluationRefused):
        HD.heldout_draws(not_a_run, member, EpisodeSpec(0), O.ObsRandomization())


# ---------------------------------------------------------------------------------------------------------------------
# The guard
# ---------------------------------------------------------------------------------------------------------------------

def test_an_evaluation_run_is_refused_unless_every_condition_holds(tmp_path, onnx_bytes):
    rid = "20261207-120000-D-eval-S2"
    kw = dict(registry=tmp_path / "reg.jsonl", status=clean, conditions_status="FROZEN")
    with pytest.raises(G.EvaluationRefused):
        G.EvaluationRun.open("S9", rid, onnx_bytes, **kw)
    for bad in ("20261207-120000-D-expert-S2", "20261207-120000-D-eval-S1", "eval-S2"):
        with pytest.raises(G.EvaluationRefused):
            G.EvaluationRun.open("S2", bad, onnx_bytes, **kw)
    with pytest.raises(G.EvaluationRefused, match="dirty"):
        G.EvaluationRun.open("S2", rid, onnx_bytes, **{**kw, "status": lambda: " M training/x.py\n"})
    with pytest.raises(G.EvaluationRefused):
        G.EvaluationRun.open("S2", rid, onnx_bytes, policy_kind="expert", **kw)
    with pytest.raises(G.EvaluationRefused):
        G.EvaluationRun.open("S2", rid, b"not onnx", **kw)
    with pytest.raises(G.EvaluationRefused):
        G.EvaluationRun.open("S2", rid, G.ExpertActs(), **kw)
    with pytest.raises(G.EvaluationRefused, match="PROPOSED"):
        G.EvaluationRun.open("S2", rid, onnx_bytes, registry=tmp_path / "reg.jsonl", status=clean)
    run = G.EvaluationRun.open("S2", rid, onnx_bytes, **kw)
    assert len(run.seeds) == 500 and run.seeds == hs.heldout_seeds("S2") and run.record_block()["gate"] == "S2"
    (tmp_path / "reg.jsonl").write_text(json.dumps({"run_id": rid, "metrics": {"evaluation": run.record_block()}}) + "\n")
    with pytest.raises(G.EvaluationRefused, match="once per policy"):
        G.EvaluationRun.open("S2", "20261207-130000-D-eval-S2", onnx_bytes, **kw)
    again = G.EvaluationRun.open("S2", "20261207-130000-D-eval-S2", onnx_bytes, rerun_reason="crash in episode 17", **kw)
    assert again.record_block()["rerun_reason"] == "crash in episode 17"
    assert len(G.EvaluationRun.open("S1", "20261207-120000-D-eval-S1", onnx_bytes, **kw).seeds) == 50


def test_a_held_out_episode_runs_only_inside_an_evaluation_run(onnx_bytes, tmp_path):
    kw = dict(registry=tmp_path / "r.jsonl", status=clean, conditions_status="FROZEN")
    with pytest.raises(G.EvaluationRefused):
        G.gate_episode(object(), 1000)
    run = G.EvaluationRun.open("S2", "20261207-120000-D-eval-S2", onnx_bytes, **kw)
    with pytest.raises(G.EvaluationRefused):
        G.gate_episode(run, 1000)  # a training seed is not in S2
    s1 = G.EvaluationRun.open("S1", "20261207-120000-D-eval-S1", onnx_bytes, **kw)
    with pytest.raises(NotImplementedError, match="PolicyRunner"):
        G.gate_episode(s1, s1.seeds[0])  # Simulo's runner is robot-sim's: refused before any draw
    with pytest.raises(NotImplementedError, match="crumpled"):
        G.crumpled_start()


def test_a_rehearsal_refuses_held_out_seeds():
    first = hs.heldout_seeds("S2")[0]
    with pytest.raises(D_SeedError):
        G.rehearse([1000, first])
    with pytest.raises(D_SeedError):
        G.rehearse([20500])


from training.student.dataset import DatasetSeedError as D_SeedError  # noqa: E402


# ---------------------------------------------------------------------------------------------------------------------
# S3 and the summary
# ---------------------------------------------------------------------------------------------------------------------

def arm_record(**kw):
    rec = {"env": "full_arm", "metric": {"success": True},
           "contacts": {"arm_arm_steps": 0, "arm_table_nonfinger_steps": 0, "finger_table_steps": 0,
                        "finger_table_steps_by_finger": {"lower": 0, "upper": 0}, "arm_platform_steps": 0},
           "servo_load": {s: {"joints": {"shoulder_pan": {"max_frac_stall": 0.4}, "gripper": {"max_frac_stall": 0.55}}}
                          for s in ("left", "right")},
           "joint_limit_hit_steps": {"left": 0, "right": 0}}
    for k, v in kw.items():
        if k in rec["contacts"]:
            rec["contacts"][k] = v
        else:
            rec[k] = v
    return rec


def test_s3_scores_each_condition():
    assert G.s3_episode(arm_record())["pass"] is True
    assert G.s3_episode(arm_record(arm_arm_steps=1))["pass"] is False
    assert G.s3_episode(arm_record(arm_table_nonfinger_steps=3))["pass"] is False
    hot = arm_record()
    hot["servo_load"]["right"]["joints"]["gripper"]["max_frac_stall"] = 0.61
    assert G.s3_episode(hot)["pass"] is False and G.s3_episode(hot)["servo_max_frac_stall"] == 0.61
    assert G.s3_episode(arm_record(joint_limit_hit_steps={"left": 2, "right": 0}))["pass"] is False
    tip = arm_record(finger_table_steps_by_finger={"lower": 4, "upper": 0})
    assert G.s3_episode(tip)["pass"] is None  # no pinch-rule record: undecided, never a pass
    assert G.s3_episode({**tip, "pinch_rule": {"ok": True, "violation_steps": 0}})["pass"] is True
    assert G.s3_episode({**tip, "pinch_rule": {"ok": False, "violation_steps": 9}})["pass"] is False
    assert G.s3_episode({"env": "floating", "metric": {}})["applies"] is False
    assert G.s3_episode(arm_record(servo_load={}))["pass"] is False


def test_a_crashed_or_unlabelled_arm_episode_counts_in_s3_as_undecided():
    """Spec 1's S3 covers every sim evaluation episode: only a floating-gripper episode (no arms) is outside it. A
    full-arm episode that crashed carries none of S3's fields, so it applies and is undecided, never dropped."""
    crashed = {"seed": 7623, "env": "full_arm", "error": "RuntimeError: x", "metric": {"success": False}}
    for rec in (crashed, {k: v for k, v in crashed.items() if k != "env"},  # no env: unknown, so it applies
                {"seed": 7623, "spec": {"env": "full_arm"}, "ok": False, "error": "x", "metric": {"success": False}}):
        v = G.s3_episode(rec)
        assert v["applies"] is True and v["pass"] is None, v
    assert G.s3_episode({"seed": 7620, "env": "floating", "error": "x", "metric": {}})["applies"] is False
    assert G.s3_episode({"spec": {"env": "floating"}, "error": "x"})["applies"] is False
    s = G.summarize("S2", [arm_record() for _ in range(3)] + [crashed])
    assert s["s3"]["applies_to"] == 4 and s["s3"]["undecided"] == 1 and s["s3"]["verdict"] is None
    for drop in ("contacts", "servo_load", "joint_limit_hit_steps"):  # any of S3's fields absent: undecided
        rec = arm_record()
        del rec[drop]
        assert G.s3_episode(rec)["pass"] is None, drop
        assert G.s3_episode({**rec, "contacts": {**arm_record()["contacts"], "arm_arm_steps": 1}})["pass"] is False


def test_a_crashed_full_arm_rehearsal_episode_is_undecided_in_s3(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("the episode crashed")

    monkeypatch.setattr(G, "training_draws", boom)
    rec = G.rehearsal_episode((7623, "full_arm", None, "policy2"))
    assert rec["error"].startswith("RuntimeError") and rec["s3"]["applies"] is True and rec["s3"]["pass"] is None
    rec = G.rehearsal_episode((7620, "floating", None, "policy2"))
    assert rec["s3"]["applies"] is False


def test_the_summary_counts_and_bars_only_a_full_set():
    recs = [arm_record() for _ in range(4)] + [arm_record(metric={"success": False}, arm_arm_steps=2)]
    s = G.summarize("S2", recs)
    assert s["successes"] == 4 and s["success"] == 0.8 and s["s3"]["fail"] == 1 and s["s3"]["verdict"] is False
    lo, hi = s["success_wilson95"]
    assert 0.3 < lo < 0.8 < hi <= 1.0 and "meets_bar" not in s  # five episodes are not S2's 500


# ---------------------------------------------------------------------------------------------------------------------
# Who may reach the held-out sampler and the harness
# ---------------------------------------------------------------------------------------------------------------------

ALLOWED_SAMPLER_IMPORTERS = {"training/eval/heldout_sampler.py", "training/eval/flex_parity.py",
                             "training/eval/gates/heldout_draws.py", "training/eval/gates/student.py"}


def test_only_the_evaluation_runners_import_the_held_out_sampler_anywhere_under_training():
    pat = re.compile(r"\bheldout_sampler\b")
    found = {str(p.relative_to(REPO_ROOT)) for p in (REPO_ROOT / "training").rglob("*.py") if pat.search(p.read_text())}
    assert found <= ALLOWED_SAMPLER_IMPORTERS, found - ALLOWED_SAMPLER_IMPORTERS


def test_no_training_code_imports_the_gate_harness():
    pat = re.compile(r"^\s*(from|import)\s+training\.eval\.gates\b|^\s*from\s+training\.eval\s+import\s+.*\bgates\b", re.M)
    found = {str(p.relative_to(REPO_ROOT)) for d in ("training", "real", "tools") for p in (REPO_ROOT / d).rglob("*.py")
             if pat.search(p.read_text())}
    assert {f for f in found if not f.startswith("training/eval/gates/")} == set()


def test_the_rehearsal_pool_is_sized_by_the_measured_episode_peak():
    from training.student import rollout as RO

    with pytest.raises(ValueError):
        G.rehearse([7620] * (RO.MAX_RENDER_PROCESSES + 1), processes=RO.MAX_RENDER_PROCESSES + 1)
