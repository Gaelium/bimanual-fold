"""Rig servo profiles: robot-sim schema v2, IDs 1-7 per bus, priors from models/servos.json."""

from __future__ import annotations

import json
import shutil
import xml.etree.ElementTree as ET

import pytest

from tools import arm_model
from tools.arm_model import JOINTS, SIDES, profile_path

# Keys robot-sim's parser keeps (src/types/robotProfile.ts RobotServoProfile and
# packages/robot-sim-bridge/src/realrobot/profileDefaults.ts parseRobotServoProfile at 00447662).
# Anything else is silently dropped there, so it must not carry meaning here.
TOP_KEYS = {"profileId", "robotName", "busProtocol", "defaultBaudRate", "joints", "actuatorConfig",
            "calibrated", "connection", "motion", "display", "profileVersion"}
JOINT_KEYS = {"jointName", "servoId", "servoModel", "sign", "zeroOffsetTicks", "ticksPerRadian",
              "encoderTicks", "minTick", "maxTick", "simJointRange", "homingOffsetRef"}
ACTUATOR_KEYS = {"mode", "defaultKp", "defaultDampratio", "defaultForcerange", "defaultArmature",
                 "defaultFrictionloss", "homeQpos", "perJoint"}
PER_JOINT_KEYS = {"kp", "forcerange", "range"}
MOTION_KEYS = {"maxVelocityRadS", "rampMaxDeltaRad", "sendIntervalMs", "heartbeatMs", "pollIntervalMs",
               "farFromSimRad", "rampSettleMs", "rampGroups"}
BUNDLED_KP = {"shoulder_pan": 100, "shoulder_lift": 120, "elbow_flex": 120, "wrist_flex": 90,
              "wrist_yaw_joint": 80, "wrist_roll": 80, "gripper": 80}
BUNDLED_SIGN = {"shoulder_pan": 1, "shoulder_lift": -1, "elbow_flex": -1, "wrist_flex": 1,
                "wrist_yaw_joint": 1, "wrist_roll": 1, "gripper": 1}


def _load(side: str) -> dict:
    return json.loads(profile_path(side).read_text())


def _servos() -> dict:
    return json.loads((arm_model.MODELS_DIR / "servos.json").read_text())


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


@pytest.mark.parametrize("side", SIDES)
def test_schema_v2_and_no_unknown_keys(side: str) -> None:
    p = _load(side)
    assert set(p) <= TOP_KEYS
    assert p["profileVersion"] == 2
    assert p["busProtocol"] == "feetech-sts" and p["defaultBaudRate"] == 1000000
    assert p["profileId"] == f"am-arm200-rig-{side}" and p["robotName"] == "am-arm200"
    assert p["calibrated"] is False  # dropped by the parser (it keeps only true), documents intent
    assert set(p["motion"]) <= MOTION_KEYS
    assert set(p["actuatorConfig"]) <= ACTUATOR_KEYS
    for j in p["joints"]:
        assert set(j) <= JOINT_KEYS
        assert isinstance(j["jointName"], str) and j["jointName"]
        assert isinstance(j["servoId"], int) and j["servoId"] >= 0
        assert j["sign"] in (1, -1)
        assert all(_is_num(j[k]) for k in ("zeroOffsetTicks", "ticksPerRadian", "minTick", "maxTick"))
        assert j["ticksPerRadian"] != 0
        assert len(j["simJointRange"]) == 2 and all(_is_num(x) for x in j["simJointRange"])
        assert "homingOffsetRef" not in j  # set only by a real calibration
    for name, e in p["actuatorConfig"]["perJoint"].items():
        assert set(e) <= PER_JOINT_KEYS
        assert name in {j["jointName"] for j in p["joints"]}


@pytest.mark.parametrize("side", SIDES)
def test_ids_names_and_order_match_the_model(side: str) -> None:
    p = _load(side)
    names = [j["jointName"] for j in p["joints"]]
    # ctrl / profile order = ascending joint id = URDF revolute order
    root = ET.parse(arm_model.urdf_path(side)).getroot()
    urdf = [j.get("name") for j in root.findall("joint") if j.get("type") == "revolute"]
    assert names == urdf == [f"{side}_{n}" for n in JOINTS]
    assert [j["servoId"] for j in p["joints"]] == [1, 2, 3, 4, 5, 6, 7]
    groups = [n for g in p["motion"]["rampGroups"] for n in g]
    assert sorted(groups) == sorted(names)


@pytest.mark.parametrize("side", SIDES)
def test_signs_scale_and_placeholders(side: str) -> None:
    p = _load(side)
    servos = _servos()
    for j, name in zip(p["joints"], JOINTS):
        assert j["sign"] == BUNDLED_SIGN[name]
        assert j["servoModel"] == servos["joint_servo_models"][name]
        assert j["zeroOffsetTicks"] == 2048  # placeholder, not calibrated
        assert j["ticksPerRadian"] == 651.9
        assert (j["minTick"], j["maxTick"]) == (0, 4096)
        assert j["simJointRange"] == [-3.14, 3.14]


@pytest.mark.parametrize("side", SIDES)
def test_force_ranges_are_stall_times_bridge_cap(side: str) -> None:
    p = _load(side)
    s = _servos()
    cap = s["bridge_torque_cap"]["torque_limit_frac"]
    k = s["unit_conversion"]["N_m_per_kgf_cm"]
    ac = p["actuatorConfig"]
    for j, name in zip(p["joints"], JOINTS):
        stall = s["servos"][j["servoModel"]]["stall_torque_kgf_cm"]["value"] * k
        e = ac["perJoint"][j["jointName"]]
        assert e["forcerange"] == [-round(stall * cap, 3), round(stall * cap, 3)]
        assert e["forcerange"][1] < stall  # never above datasheet stall
        assert e["kp"] == BUNDLED_KP[name]
    assert ac["mode"] == "position" and ac["defaultDampratio"] == 1
    assert ac["defaultArmature"] == 0.1 and ac["defaultFrictionloss"] == 0.1
    assert ac["homeQpos"] == [0] * 7


def test_left_and_right_differ_only_in_names() -> None:
    a = json.dumps(_load("left")).replace("left_", "X_").replace("-rig-left", "-rig-X")
    b = json.dumps(_load("right")).replace("right_", "X_").replace("-rig-right", "-rig-X")
    assert a == b


def test_robot_sim_parser_accepts_profiles(robot_sim_dir) -> None:
    from tools import validate_profiles_ts as v

    if shutil.which("node") is None:
        pytest.skip("node not on PATH")
    try:
        paths = [profile_path(s) for s in SIDES]
        res = v.parse_with_robot_sim(paths)
    except v.ToolchainMissing as e:
        pytest.skip(str(e))
    for p in paths:
        r = res[str(p.resolve())]
        assert r["ok"], r
        assert v.dropped_keys(json.loads(p.read_text()), r["profile"]) == ["calibrated"]
