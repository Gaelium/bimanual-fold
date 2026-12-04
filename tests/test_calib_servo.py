"""real.calibration.servo_fit / servo_log: recover known actuator parameters from simulated logs (spec 9 E3, "Servos").

The truth is Simulo's actuator model (decision 003: profile kp, dampratio 1, armature and frictionloss 0.1) with
one joint's gain, speed cap and deadband changed; the log is what capture.py would record (25 ms reads with
2 ms jitter, dated at the round trip's midpoint, rounded to encoder ticks).
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from real.calibration import servo_fit as sf
from real.calibration import servo_log as sl
from tools.arm_model import JOINTS, profile_path

J = JOINTS.index("elbow_flex")


@pytest.fixture(scope="module")
def model():
    return sf.ActuatorModel("left")


@pytest.fixture(scope="module")
def plan(model):
    return sf.excitation_plan(sf.excitation_pose("left"), [J], model.names)


@pytest.fixture(scope="module")
def truth(model):
    return sf.with_params(model.prior, J, kp=model.prior.kp[J] * 0.6, speed_cap=1.4, deadband=0.004)


def test_prior_is_simulos_actuator(model):
    prof = json.loads(profile_path("left").read_text())
    cfg = prof["actuatorConfig"]
    kp = [cfg["perJoint"][f"left_{j}"]["kp"] if f"left_{j}" in cfg.get("perJoint", {}) else cfg["defaultKp"] for j in JOINTS]
    assert np.allclose(model.prior.kp, kp)
    assert np.all(model.inertia > 0)
    assert np.allclose(model.prior.speed_cap, sf.PRIOR_SPEED_CAP)
    m = model.model
    assert np.allclose(m.dof_frictionloss[model.dadr], model.prior.kp * model.prior.deadband)


def test_set_params_keeps_dampratio(model):
    p = sf.with_params(model.prior, J, kp=4 * model.prior.kp[J])
    model.set_params(p)
    kv = -model.model.actuator_biasprm[model.aid[J], 2]
    assert kv == pytest.approx(2 * model.dampratio * math.sqrt(p.kp[J] * model.inertia[J]))
    model.set_params(model.prior)


def test_excitation_plan_is_slow_and_one_joint_at_a_time(model, plan):
    q, t = plan["q"], plan["t"]
    v = np.abs(np.diff(q, axis=0)) / np.diff(t)[:, None]
    assert v.max() <= sf.PRIOR_SPEED_CAP * (1 + 1e-9)
    moving = np.flatnonzero(np.ptp(q, axis=0) > 0)
    assert moving.tolist() == [J]
    assert [s["joint"] for s in plan["segments"]] == [model.names[J]]
    assert np.ptp(q[:, J]) == pytest.approx(0.6)  # +-0.3 rad ramps


def test_recovers_known_parameters(model, plan, truth):
    log = sf.synthetic_log(model, truth, plan, rng=np.random.default_rng(0))
    f = sf.fit_joint(model, log, model.names[J])
    assert f.params["kp"] == pytest.approx(truth.kp[J], rel=0.03)
    assert f.params["speed_cap"] == pytest.approx(1.4, rel=0.02)
    assert f.params["deadband"] == pytest.approx(0.004, abs=5e-4)
    assert f.speed_cap_binding
    assert f.match_prior > sf.MATCH_BAR  # the prior does not match this servo ...
    assert f.passes and f.match_fit < 0.02  # ... the fit does


def test_unmodelled_acceleration_limit_still_meets_the_bar(model, plan, truth):
    """The servo's own acceleration ramp (bridge default, ~7.7 rad/s^2) is not in the model: the fit absorbs it."""
    log = sf.synthetic_log(model, truth, plan, rng=np.random.default_rng(1), accel_cap=sf.BRIDGE_ACCEL_RAD_S2)
    f = sf.fit_joint(model, log, model.names[J])
    assert f.passes, f.match_fit


def test_log_file_round_trip_and_fit(model, plan, truth, tmp_path):
    prof = json.loads(profile_path("left").read_text())
    log = sf.synthetic_log(model, truth, plan, rng=np.random.default_rng(2))
    path = sl.write_log(tmp_path / "left-servo.jsonl", log, prof, arm="left", created="2026-12-04T00:00:00")
    back = sl.load(path)
    assert back.joint_names == model.names
    assert np.allclose(back.read_t, log.read_t, atol=2e-6)
    tick = 1.0 / min(j["ticksPerRadian"] for j in prof["joints"])
    assert np.nanmax(np.abs(back.meas_rad - log.meas_rad)) <= tick
    assert [(s["joint"], round(s["t_start"], 6)) for s in back.segments] == [(s["joint"], round(s["t_start"], 6)) for s in log.segments]
    f = sf.fit_joint(model, back, model.names[J])
    assert f.passes and f.params["speed_cap"] == pytest.approx(1.4, rel=0.03)


def test_log_reader_rejects_time_going_backwards(tmp_path):
    prof = json.loads(profile_path("left").read_text())
    p = tmp_path / "bad.jsonl"
    with sl.ServoLogWriter(p, arm="left", profile=prof, bridge=None, created="x") as w:
        w.cmd(1.0, [{"id": prof["joints"][0]["servoId"], "ticks": 2048}])
        w.cmd(0.5, [{"id": prof["joints"][0]["servoId"], "ticks": 2048}])
    with pytest.raises(ValueError, match="backwards"):
        sl.load(p)


def test_writer_never_overwrites(tmp_path):
    prof = json.loads(profile_path("left").read_text())
    p = tmp_path / "x.jsonl"
    p.write_text("keep")
    with pytest.raises(FileExistsError):
        sl.ServoLogWriter(p, arm="left", profile=prof, bridge=None, created="x")
    assert p.read_text() == "keep"


def test_ticks_mapping_matches_robot_sim():
    m = {"jointName": "j", "servoId": 1, "sign": -1, "zeroOffsetTicks": 2048, "ticksPerRadian": 651.9, "minTick": 0, "maxTick": 4095}
    assert sl.ticks_to_rad(2048 - 652, m) == pytest.approx(652 / 651.9)
    assert sl.rad_to_ticks(1.0, m) == 2048 - 652
    assert sl.rad_to_ticks(100.0, m) == 0  # clamped


@pytest.mark.parametrize("side", ["left", "right"])
def test_hardware_plan_is_collision_free_and_capped(side):
    p = sf.hardware_plan(side)
    q, t, lim = np.array(p["q"]), np.array(p["t"]), np.array(p["limits"])
    assert np.all(q >= lim[:, 0]) and np.all(q <= lim[:, 1])
    assert (np.abs(np.diff(q, axis=0)) / np.diff(t)[:, None]).max() <= 2.0 + 1e-6
    assert p["collision"]["min_arm_table_m"] > 0.005 and p["collision"]["min_arm_arm_m"] > 0.010
    assert {s["joint"] for s in p["segments"]} == {f"{side}_{j}" for j in JOINTS}
    park = json.loads((profile_path(side).parents[1] / "rig" / "park_poses.json").read_text())["arms"][side]
    assert np.allclose(q[0], np.r_[park["q_rad"], park["gripper_rad"]], atol=1e-6) and np.allclose(q[-1], q[0], atol=1e-6)


@pytest.mark.parametrize("side", ["left", "right"])
def test_hardware_plan_file_passes_the_capture_tools_checks(side, tmp_path):
    """The plan as written to disk loads with a matching checksum and inside models/joint-limits.json (capture.verify_plan)."""
    from real.calibration import capture as cap

    path = tmp_path / "plan.json"
    path.write_text(json.dumps(sf.hardware_plan(side), indent=1) + "\n")
    plan = cap.load_plan(path)
    assert plan["checksum_ok"]
    cap.verify_plan(plan, side)
    with pytest.raises(ValueError, match="arm"):
        cap.verify_plan(cap.load_plan(path), "right" if side == "left" else "left")


@pytest.mark.parametrize("cmd", [["plan", "--arm", "left"], ["fit", "--arm", "left", "--log", "missing.jsonl"]], ids=["plan", "fit"])
def test_servo_fit_cli_never_overwrites(cmd, tmp_path):
    """Review round 2 of PR #22: servo_fit's outputs are session records too (docs/hardware/calibration.md)."""
    out = tmp_path / "out.json"
    out.write_text("keep")
    with pytest.raises(FileExistsError):
        sf.main([*cmd, "--out", str(out)])
    assert out.read_text() == "keep"
