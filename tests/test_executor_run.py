"""The full-arm executor's run script (training/executor/run.py; decision 045): the seed guard, the servo-load
summary and the run config. No physics runs here: every refusal happens before a scene is built."""

from __future__ import annotations

import os

import pytest

from training.cloth.scene import config_hash
from training.executor import run as R
from training.executor import scene as S
from training.seeds import ReservedSeedError


@pytest.mark.parametrize("seed", [7000, 7001, 7100, 7199])
def test_check_seeds_refuses_expert_v1s_confirmation_seeds(seed):
    with pytest.raises(ValueError, match="confirmation"):
        R.check_seeds([1000, seed])


def test_check_seeds_keeps_the_training_seeds_around_the_confirmation_set_and_refuses_gate_b_and_reserved():
    assert R.check_seeds([1000, 1049, 6999, 7200]) == [1000, 1049, 6999, 7200]
    with pytest.raises(ValueError, match="Gate B"):
        R.check_seeds([20000])
    with pytest.raises(ValueError, match="Gate B"):
        R.check_seeds([21999])
    with pytest.raises(ReservedSeedError):
        R.check_seeds([2_000_000_000])


def test_parse_seeds_refuses_a_span_that_touches_the_confirmation_set():
    assert R.parse_seeds("1000:1003") == [1000, 1001, 1002]
    with pytest.raises(ValueError, match="confirmation"):
        R.parse_seeds("1000:1050,7199:7200")
    with pytest.raises(ValueError, match="confirmation"):
        R.parse_seeds("6990:7010")


def test_sim_render_and_episode_refuse_confirmation_seeds_before_anything_runs(monkeypatch):
    def no_run(*a, **k):
        raise AssertionError("nothing may run on a refused seed")

    monkeypatch.setenv("MUJOCO_GL", os.environ.get("MUJOCO_GL", "cgl"))  # cmd_render sets it if unset
    monkeypatch.setattr(R, "run", no_run)
    monkeypatch.setattr(R, "run_full_arm_episode", no_run)
    monkeypatch.setattr(R.fr, "_append_registry", no_run)
    with pytest.raises(ValueError, match="confirmation"):
        R.main(["sim", "--seeds", "7000:7200", "--processes", "1", "--no-record"])
    with pytest.raises(ValueError, match="confirmation"):
        R.main(["render", "--seed", "7000", "--clip-name", "x", "--what", "y"])
    with pytest.raises(ValueError, match="confirmation"):
        R.episode(7199, "off")


def test_audit_refuses_a_floating_run_on_confirmation_seeds_before_anything_runs(monkeypatch):
    rows = [{"seed": 1000, "steps": [{"action": {}}]}, {"seed": 7005, "steps": [{"action": {}}]}]
    monkeypatch.setattr(R, "_load_episodes", lambda run_id: rows)
    monkeypatch.setattr(R.fr, "_append_registry", lambda *a, **k: pytest.fail("no registry line"))
    monkeypatch.setattr(R.mp, "get_context", lambda *a, **k: pytest.fail("no worker pool"))
    with pytest.raises(ValueError, match="confirmation"):
        R.main(["audit", "--runs", "some-floating-run", "--processes", "1"])


def _episode(side_joints: dict) -> dict:
    sl = {}
    for side in ("left", "right"):
        joints = {j: {"max_frac_stall": 0.1, "max_demand_frac_stall": 0.1, "steps_failed": 0, "steps_at_cap": 0}
                  for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", *R.WRIST_GRIPPER)}
        for j, v in side_joints.get(side, {}).items():
            joints[j].update(v)
        sl[side] = {"steps": 100, "joints": joints}
    return {"servo_load": sl}


def test_servo_summary_counts_a_wrist_pinned_at_its_cap_although_it_never_reads_0p60():
    # the wrist and gripper cap is 0.59993 of stall: a servo held at its cap reads 0.5999, never 0.60
    pinned = _episode({"right": {"wrist_flex": {"max_frac_stall": 0.5999, "max_demand_frac_stall": 1.4,
                                                "steps_failed": 7, "steps_at_cap": 7}}})
    calm = _episode({})
    out = R.servo_summary([pinned, calm])
    wf = out["right"]["wrist_flex"]
    assert wf["episodes_ge_0p60"] == 0
    assert out["wrist_gripper_episodes_ge_0p60"] == 0
    assert wf["steps_at_cap"] == 7 and wf["steps_failed"] == 7 and wf["episodes_with_failed_steps"] == 1
    assert out["wrist_gripper_episodes_failed"] == 1
    assert out["left"]["wrist_flex"]["steps_at_cap"] == 0
    assert R.servo_summary([calm])["wrist_gripper_episodes_failed"] == 0


def test_the_run_config_carries_the_flexure_model_so_its_hash_tracks_the_scene(monkeypatch):
    rec = R.scene_record(0.005)
    assert rec["flex_omega_dt"] == S.FLEX_OMEGA_DT
    assert set(rec["flexure_params"]) == {st for _, st, _ in S.FLEXURES}
    for p in rec["flexure_params"].values():
        assert p["armature_kg"] > 0 and p["stiffness_N_m"] > 0
    h = config_hash({"scene": rec})
    monkeypatch.setattr(S, "FLEX_OMEGA_DT", 0.83)  # decision 031's 2 g tip at 1 ms, the superseded exercise's model
    assert config_hash({"scene": R.scene_record(0.005)}) != h
