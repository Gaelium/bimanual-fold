"""The student's evaluation harness (training/eval/gates/student.py, heldout_draws.py): its guard, its held-out draw twins
(pinned equal to the training samplers on training seeds), S3's scoring, the summary, and who may import it.

No held-out seed's episode runs here, and no held-out draw is made: the refusal tests pass seeds that are not members of
the named set, and the twins are compared on training seeds only. Every test that hands a held-out seed (or an open
evaluation run) to the harness first makes the draw itself fail (`no_heldout_draw`: the garment, the draws and the
episode raise), so a regression in the order of the checks fails the test without drawing anything (review round 2).
The gate runner is tested with a fake episode in place of `gate_episode`. The rehearsal (`student.py rehearse`, expert
v1 on a few training seeds) runs under heavylock as a smoke run, outside pytest."""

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


class HeldOutDrawAttempted(AssertionError):
    pass


@pytest.fixture
def no_heldout_draw(monkeypatch):
    """A held-out garment, a held-out episode's draws or an episode itself raise: whatever a test passes in, nothing
    held-out is drawn or simulated (review round 2)."""
    def refuse(*a, **k):
        raise HeldOutDrawAttempted("a held-out draw or episode was attempted")

    monkeypatch.setattr(hs, "heldout_garment", refuse)
    monkeypatch.setattr(HD, "_draws", refuse)
    monkeypatch.setattr(G, "episode_from_draws", refuse)


@pytest.fixture
def frozen_clean(monkeypatch, tmp_path):
    """The guard's tree and conditions checks, as an evaluation would find them (a clean tree, frozen conditions), and a
    temporary registry. They are module state the guard and the runner read at call time (`git_status`,
    `CONDITIONS_STATUS`, `REGISTRY`); neither takes an override (review round 2)."""
    monkeypatch.setattr(G, "git_status", lambda *a, **k: "")
    monkeypatch.setattr(G, "CONDITIONS_STATUS", "FROZEN")
    monkeypatch.setattr(G, "REGISTRY", tmp_path / "registry.jsonl")
    return tmp_path / "registry.jsonl"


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
def test_heldout_draws_take_only_a_member_of_the_named_set(seed, onnx_bytes, tmp_path, frozen_clean, no_heldout_draw):
    run = G.EvaluationRun.open("S2", "20261207-120000-D-eval-S2", onnx_bytes)
    with pytest.raises((hs.HeldOutSeedError, G.EvaluationRefused)):
        HD.heldout_draws(run, seed, EpisodeSpec(0), O.ObsRandomization())
    t2 = json.loads(hs.HELDOUT_PATH.read_text())["sets"]["T2"]["seeds"][0]
    if t2 not in json.loads(hs.HELDOUT_PATH.read_text())["sets"]["S2"]["seeds"]:
        with pytest.raises((hs.HeldOutSeedError, G.EvaluationRefused)):  # another set's seed (refused before any draw)
            HD.heldout_draws(run, t2, EpisodeSpec(0), O.ObsRandomization())


@pytest.mark.parametrize("not_a_run", ["S2", None, object()])
def test_heldout_draws_exist_only_inside_an_evaluation_run(not_a_run, no_heldout_draw):
    """The held-out draws take the evaluation run itself, not a set's name: no caller outside an EvaluationRun reaches
    them (a set member is passed here, and refused before any draw)."""
    member = hs.heldout_seeds("S2")[0]
    with pytest.raises(G.EvaluationRefused):
        HD.heldout_draws(not_a_run, member, EpisodeSpec(0), O.ObsRandomization())


# ---------------------------------------------------------------------------------------------------------------------
# The guard
# ---------------------------------------------------------------------------------------------------------------------

def test_an_evaluation_run_is_refused_unless_every_condition_holds(tmp_path, onnx_bytes, frozen_clean, monkeypatch):
    rid = "20261207-120000-D-eval-S2"
    kw = {}
    with pytest.raises(G.EvaluationRefused):
        G.EvaluationRun.open("S9", rid, onnx_bytes, **kw)
    for bad in ("20261207-120000-D-expert-S2", "20261207-120000-D-eval-S1", "eval-S2"):
        with pytest.raises(G.EvaluationRefused):
            G.EvaluationRun.open("S2", bad, onnx_bytes, **kw)
    with monkeypatch.context() as mp:
        mp.setattr(G, "git_status", lambda *a, **k: " M training/x.py\n")
        with pytest.raises(G.EvaluationRefused, match="dirty"):
            G.EvaluationRun.open("S2", rid, onnx_bytes, **kw)
    with pytest.raises(G.EvaluationRefused):
        G.EvaluationRun.open("S2", rid, onnx_bytes, policy_kind="expert", **kw)
    with pytest.raises(G.EvaluationRefused):
        G.EvaluationRun.open("S2", rid, b"not onnx", **kw)
    with pytest.raises(G.EvaluationRefused):
        G.EvaluationRun.open("S2", rid, G.ExpertActs(), **kw)
    with monkeypatch.context() as mp:
        mp.setattr(G, "CONDITIONS_STATUS", "PROPOSED")
        with pytest.raises(G.EvaluationRefused, match="PROPOSED"):
            G.EvaluationRun.open("S2", rid, onnx_bytes, **kw)
    run = G.EvaluationRun.open("S2", rid, onnx_bytes, **kw)
    assert len(run.seeds) == 500 and run.seeds == hs.heldout_seeds("S2") and run.record_block()["gate"] == "S2"
    G.REGISTRY.write_text(json.dumps({"run_id": rid, "metrics": {"evaluation": run.record_block()}}) + "\n")
    with pytest.raises(G.EvaluationRefused, match="once per policy"):
        G.EvaluationRun.open("S2", "20261207-130000-D-eval-S2", onnx_bytes, **kw)
    again = G.EvaluationRun.open("S2", "20261207-130000-D-eval-S2", onnx_bytes, rerun_reason="crash in episode 17", **kw)
    assert again.record_block()["rerun_reason"] == "crash in episode 17"
    assert len(G.EvaluationRun.open("S1", "20261207-120000-D-eval-S1", onnx_bytes, **kw).seeds) == 50


def test_a_held_out_episode_runs_only_inside_an_evaluation_run(onnx_bytes, tmp_path, frozen_clean, no_heldout_draw):
    kw = {}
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


def test_the_guard_takes_no_override_and_a_run_is_made_only_by_open(onnx_bytes, tmp_path, frozen_clean):
    """The tree, conditions and registry checks have no keyword to switch them off, and an EvaluationRun built without
    its guard is refused (heldout_draws accepts an EvaluationRun, so one must not be made around `open`). An opened run
    pickles, as the gate runner's worker processes receive it (review round 2)."""
    import inspect
    import pickle

    params = set(inspect.signature(G.EvaluationRun.open).parameters)
    assert not params & {"status", "conditions_status", "registry"}, params
    run = G.EvaluationRun.open("S2", "20261207-120000-D-eval-S2", onnx_bytes)
    fields = {k: getattr(run, k) for k in ("gate", "run_id", "onnx", "onnx_sha256", "policy_kind", "seeds", "conditions")}
    with pytest.raises(G.EvaluationRefused, match="open"):
        G.EvaluationRun(**fields)
    back = pickle.loads(pickle.dumps(run))
    assert isinstance(back, G.EvaluationRun) and back.seeds == run.seeds and back.onnx_sha256 == run.onnx_sha256


def test_an_opened_run_cannot_be_copied_into_another_gate_or_policy(onnx_bytes, tmp_path, frozen_clean):
    """`dataclasses.replace` builds a new EvaluationRun from an opened one without running `open`, which would skip the
    once-per-policy, frozen-conditions and set-size checks (review round 3); it is refused, and an opened run's fields
    cannot be reassigned."""
    import dataclasses

    import torch

    run = G.EvaluationRun.open("S2", "20261207-120000-D-eval-S2", onnx_bytes)
    torch.manual_seed(1)
    other = N.export_onnx(N.PickPlaceNet(width=4))
    with pytest.raises(G.EvaluationRefused, match="open"):
        dataclasses.replace(run, gate=G.GATES["T2"])
    with pytest.raises(G.EvaluationRefused, match="open"):
        dataclasses.replace(run, onnx=other)
    with pytest.raises(dataclasses.FrozenInstanceError):
        run.seeds = [1000]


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


def test_s2s_bar_says_it_also_needs_s1():
    """Spec 1's S2 bar is ">= 80%, and within 10 points of S1"; S1 runs in Simulo's worker, so S2's summary marks
    `meets_bar` as the first half only and names the second."""
    s = G.summarize("S2", [arm_record() for _ in range(500)])
    assert s["meets_bar"] is True and "S1" in s["bar_also_needs"]
    assert "bar_also_needs" not in G.summarize("S1", [arm_record() for _ in range(50)])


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



# ---------------------------------------------------------------------------------------------------------------------
# The gate runner (S2 natively): a fake episode in place of gate_episode, a temporary registry
# ---------------------------------------------------------------------------------------------------------------------

CLEAN_FIELDS = {"bimanual_fold_commit": "a" * 40, "robot_sim_commit": "b" * 40, "robot_sim_matches_lock": True,
                "dirty": False}


@pytest.fixture
def runner_env(monkeypatch, frozen_clean, no_heldout_draw):
    """The runner's commit fields, power state and sleep check fixed (no git, pmset or registry outside tmp)."""
    monkeypatch.setattr(G, "record_fields", lambda: dict(CLEAN_FIELDS))
    monkeypatch.setattr(G, "power_state", lambda: "AC Power; 100%; charged")
    monkeypatch.setattr(G, "clock_check", lambda a, b: {"start": "s", "end": "e", "system_sleep_events": [],
                                                        "timing_valid": True})


def fake_episode(fail_seeds=(), crash_seeds=()):
    def gate_episode(run, seed):
        assert isinstance(run, G.EvaluationRun) and seed in run.seeds
        if seed in crash_seeds:
            raise RuntimeError("the episode crashed")
        rec = arm_record(seed=int(seed), metric={"success": seed not in fail_seeds})
        rec["s3"] = G.s3_episode(rec)
        return rec

    return gate_episode


def test_the_gate_runner_writes_the_line_the_once_per_policy_guard_reads(onnx_bytes, tmp_path, runner_env, monkeypatch):
    """S2's runner runs every seed of the set, writes the episodes, the summary and one registry line whose
    metrics.evaluation is the run's record block; a second evaluation of the same bytes on S2 is then refused, which
    pins the key the guard reads to the key the runner writes. Another gate's evaluation is not refused."""
    reg = G.REGISTRY
    run = G.EvaluationRun.open("S2", "20261207-120000-D-eval-S2", onnx_bytes)
    fails = set(run.seeds[:60])
    monkeypatch.setattr(G, "gate_episode", fake_episode(fail_seeds=fails))
    summ = G.run_gate(run, tmp_path / "out", processes=1)
    lines = [json.loads(x) for x in reg.read_text().splitlines()]
    assert len(lines) == 1
    line = lines[0]
    assert line["metrics"][G.EVALUATION_KEY] == json.loads(json.dumps(run.record_block()))
    assert G.EVALUATION_KEY == "evaluation" and G.evaluation_block(line)["onnx_sha256"] == run.onnx_sha256
    assert line["run_id"] == run.run_id and line["kind"] == "eval" and line["phase"] == "D" and line["gate"] == "S2"
    assert line["seeds"] == {"set": "S2"} and line["power"]["start"].startswith("AC")
    assert {"run_id", "date", "kind", "phase", "bimanual_fold_commit", "robot_sim_commit", "dirty", "metrics",
            "config_hash", "config", "wall_time_s", "logs", "notes"} <= set(line)
    s = line["metrics"]["summary"]
    assert s["episodes"] == 500 and s["successes"] == 440 and s["meets_bar"] is True and s == summ
    eps = [json.loads(x) for x in (tmp_path / "out" / "episodes.jsonl").read_text().splitlines()]
    assert [e["seed"] for e in eps] == run.seeds
    assert json.loads((tmp_path / "out" / "summary.json").read_text())["successes"] == 440
    with pytest.raises(G.EvaluationRefused, match="once per policy"):
        G.EvaluationRun.open("S2", "20261207-130000-D-eval-S2", onnx_bytes)
    G.EvaluationRun.open("S1", "20261207-130000-D-eval-S1", onnx_bytes)  # S1 is another gate


def test_a_crashed_gate_episode_is_a_failure_and_undecided_in_s3(onnx_bytes, tmp_path, runner_env, monkeypatch):
    reg = G.REGISTRY
    run = G.EvaluationRun.open("S2", "20261207-120000-D-eval-S2", onnx_bytes)
    monkeypatch.setattr(G, "gate_episode", fake_episode(crash_seeds={run.seeds[3]}))
    s = G.run_gate(run, tmp_path / "out", processes=1)
    assert s["episodes"] == 500 and s["successes"] == 499 and s["errors"] == 1
    assert s["s3"]["undecided"] == 1 and s["s3"]["verdict"] is None
    eps = [json.loads(x) for x in (tmp_path / "out" / "episodes.jsonl").read_text().splitlines()]
    bad = [e for e in eps if e.get("error")]
    assert len(bad) == 1 and bad[0]["seed"] == run.seeds[3] and bad[0]["env"] == "full_arm"


def test_a_dirty_tree_decides_no_gate(onnx_bytes, tmp_path, runner_env, monkeypatch):
    reg = G.REGISTRY
    run = G.EvaluationRun.open("S2", "20261207-120000-D-eval-S2", onnx_bytes)
    monkeypatch.setattr(G, "gate_episode", fake_episode())
    monkeypatch.setattr(G, "record_fields", lambda: {**CLEAN_FIELDS, "dirty": True})
    G.run_gate(run, tmp_path / "out", processes=1)
    line = json.loads(reg.read_text())
    assert line["dirty"] is True and line["gate"] is None and G.evaluation_block(line)["gate"] == "S2"


def test_an_aborted_gate_run_keeps_its_line_and_still_counts_as_read(onnx_bytes, tmp_path, runner_env, monkeypatch):
    """A run that stops part-way (a refusal, a kill) has read held-out seeds: its line is written with `aborted`, decides
    nothing, and the guard refuses the same bytes again without a recorded reason."""
    reg = G.REGISTRY
    run = G.EvaluationRun.open("S2", "20261207-120000-D-eval-S2", onnx_bytes)
    inner = fake_episode()

    def stops(r, seed):
        if seed == run.seeds[10]:
            raise KeyboardInterrupt()
        return inner(r, seed)

    monkeypatch.setattr(G, "gate_episode", stops)
    with pytest.raises(KeyboardInterrupt):
        G.run_gate(run, tmp_path / "out", processes=1)
    line = json.loads(reg.read_text())
    assert line["gate"] is None and "KeyboardInterrupt" in line["aborted"]
    assert line["metrics"]["summary"]["episodes"] == 10
    with pytest.raises(G.EvaluationRefused, match="once per policy"):
        G.EvaluationRun.open("S2", "20261207-130000-D-eval-S2", onnx_bytes)
    again = G.EvaluationRun.open("S2", "20261207-130000-D-eval-S2", onnx_bytes,
                                 rerun_reason="the first run was interrupted at episode 10")
    assert again.rerun_reason


def test_the_repos_registry_takes_only_the_default_output_folder(onnx_bytes, tmp_path, runner_env, monkeypatch):
    """With the repo's registry, `out=` is refused before anything runs: its paths would reach the registry's `logs` as
    absolute /Users/... paths in a committed file (review round 3). The default folder's are written relative to the raw
    root."""
    monkeypatch.setattr(G, "REPO_REGISTRY", G.REGISTRY)  # the temporary registry stands for experiments/registry.jsonl
    run = G.EvaluationRun.open("S2", "20261207-120000-D-eval-S2", onnx_bytes)
    calls = []
    monkeypatch.setattr(G, "gate_episode", lambda r, s: calls.append(s))
    with pytest.raises(ValueError, match="raw"):
        G.run_gate(run, tmp_path / "out", processes=1)
    assert calls == [] and not G.REGISTRY.exists() and not (tmp_path / "out").exists()
    monkeypatch.setattr(G, "_raw_run_dir", lambda rid: tmp_path / "raw" / "runs" / rid)
    monkeypatch.setattr(G, "gate_episode", fake_episode())
    G.run_gate(run, processes=1)
    line = json.loads(G.REGISTRY.read_text())
    assert line["logs"] == [f"../bimanual-fold-raw/runs/{run.run_id}/episodes.jsonl",
                            f"../bimanual-fold-raw/runs/{run.run_id}/summary.json"]


def test_the_gate_line_is_written_when_power_or_the_sleep_check_fails(onnx_bytes, tmp_path, runner_env, monkeypatch):
    """A run that has read held-out seeds always leaves its line for the once-per-policy guard, even when `pmset` fails
    at its start or end (review round 3)."""
    def fails(*a, **k):
        raise OSError("pmset failed")

    monkeypatch.setattr(G, "power_state", fails)
    monkeypatch.setattr(G, "clock_check", fails)
    run = G.EvaluationRun.open("S2", "20261207-120000-D-eval-S2", onnx_bytes)
    monkeypatch.setattr(G, "gate_episode", fake_episode())
    G.run_gate(run, tmp_path / "out", processes=1)
    line = json.loads(G.REGISTRY.read_text())
    assert "pmset failed" in json.dumps(line["power"]) and line["sleeps_during_run"] is None
    with pytest.raises(G.EvaluationRefused, match="once per policy"):
        G.EvaluationRun.open("S2", "20261207-130000-D-eval-S2", onnx_bytes)


def test_the_gate_runner_refuses_simulos_gates_and_bad_pools(onnx_bytes, tmp_path, runner_env):
    from training.student.rollout import MAX_RENDER_PROCESSES

    reg = G.REGISTRY
    s1 = G.EvaluationRun.open("S1", "20261207-120000-D-eval-S1", onnx_bytes)
    with pytest.raises(NotImplementedError, match="PolicyRunner"):
        G.run_gate(s1, tmp_path / "s1", processes=1)
    s2 = G.EvaluationRun.open("S2", "20261207-120000-D-eval-S2", onnx_bytes)
    for bad in (0, MAX_RENDER_PROCESSES + 1):
        with pytest.raises(ValueError):
            G.run_gate(s2, tmp_path / "s2", processes=bad)
    with pytest.raises(G.EvaluationRefused):
        G.run_gate(object(), tmp_path / "x", processes=1)
    assert not reg.exists()  # nothing ran, nothing was recorded


def test_the_pool_runs_one_task_per_spawned_worker_in_order():
    """The gate runner's and the rehearsal's pool (`_map`): spawned workers, results in job order."""
    recs = [arm_record(), arm_record(arm_arm_steps=1), {"env": "full_arm", "error": "x", "metric": {}}]
    got = list(G._map(G.s3_episode, recs, 2))
    assert [g["pass"] for g in got] == [True, False, None]
    assert got == [G.s3_episode(r) for r in recs]
