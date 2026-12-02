"""Decision 003 evidence: the rig arm holds and tracks under the capped force ranges."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from tools import actuator_study, arm_model, robot_sim
from tools.arm_model import JOINTS
from tools.build_arm_models import SOURCE_COMMIT

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "models" / "actuator-study.json"


def test_native_actuator_recipe_matches_robot_sim_fixture(robot_sim_dir) -> None:
    """kv from dampratio must equal the compiled reach-v1 fixture (robot-sim training/tests/fixtures)."""
    scene = robot_sim.show_file(robot_sim_dir, SOURCE_COMMIT, "training/tests/fixtures/reach-v1/scene.xml").decode()
    fixture = {
        m.group(1): (float(m.group(2)), float(m.group(3)), float(m.group(4)))
        for m in re.finditer(r'<general name="([^"]+)"[^>]*forcerange="-?[\d.]+ ([\d.]+)"[^>]*gainprm="([\d.]+)" biasprm="0 -[\d.]+ -([\d.]+)"', scene)
    }
    assert len(fixture) == 7
    m = actuator_study.load_models()["bundled"]
    for i, j in enumerate(JOINTS):
        fr, kp, kv = fixture[f"left_{j}"]
        assert m.actuator_forcerange[i, 1] == fr
        assert m.actuator_gainprm[i, 0] == kp
        assert -m.actuator_biasprm[i, 2] == pytest.approx(kv, abs=2e-5), j


def test_study_outputs() -> None:
    d = json.loads(STUDY.read_text())
    assert re.fullmatch(r"\d{8}-\d{6}-A-arm-actuator-priors", d["run_id"])
    assert set(actuator_study.MODELS) <= set(d)
    rig, bundled, cad = d["rig"], d["bundled"], d["rig_cad_mass"]
    cap = 0.6
    # Under the cap, gravity alone never needs more than the capped torque anywhere in the limits.
    for j in JOINTS:
        assert rig["gravity_max_frac_stall"][j] < cap, j
    # "tracks" (actuator_study.CONFIG tracks_criterion): per joint, worst tracking and hold error
    # no larger than the bundled model's, and no actuator saturated at the end of any hold.
    assert rig["tracking"]["tracks"] is True
    assert rig["tracking"]["saturated_at_end_of_hold_moves"] == 0
    step = actuator_study.ENCODER_STEP_RAD
    servos = json.loads((ROOT / "models" / "servos.json").read_text())["servos"]
    for model in ("STS3215", "STS3095"):
        assert step == pytest.approx(2 * np.pi / servos[model]["encoder_steps_per_rev"]["value"])
    for key in ("max_tracking_error_rad", "max_hold_error_rad"):
        for j in JOINTS:
            assert rig["tracking"][key][j] <= bundled["tracking"][key][j] + step, (key, j)
    # The phantom mass is what made the bundled wrist look loaded.
    assert bundled["gravity_max_frac_stall"]["wrist_flex"] > 3 * rig["gravity_max_frac_stall"]["wrist_flex"]
    # The datasheet servo masses load every joint above the wrist roll more than the CAD shells do.
    for j in ("shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw_joint"):
        assert rig["gravity_max_frac_stall"][j] > cad["gravity_max_frac_stall"][j], j
    assert rig["Fixed_Jaw_body_mass_kg"] == pytest.approx(0.0743538 + 0.030, abs=1e-5)
    assert np.isclose(rig["forcerange_N_m"]["shoulder_lift"], 5.59)
    lines = [json.loads(x) for x in (ROOT / "experiments" / "registry.jsonl").read_text().splitlines() if x.strip()]
    assert sum(1 for x in lines if x["run_id"] == d["run_id"]) == 1


def test_study_is_current_with_models_and_profiles() -> None:
    """The committed study used today's rig URDF, both rig profiles and the planning limits."""
    d = json.loads(STUDY.read_text())
    m = arm_model.compile_arm("left")
    assert d["rig"]["total_moving_mass_kg"] == pytest.approx(float(m.body_subtreemass[1]), abs=5e-5)
    assert d["rig_mass"]["total_moving_mass_kg"] == d["rig"]["total_moving_mass_kg"]
    for side in ("left", "right"):
        per_joint = json.loads(arm_model.profile_path(side).read_text())["actuatorConfig"]["perJoint"]
        for j in JOINTS:
            pj = per_joint[f"{side}_{j}"]
            assert d["rig"]["forcerange_N_m"][j] == pytest.approx(pj["forcerange"][1], abs=5e-4), (side, j)
            assert d["rig"]["kp"][j] == pytest.approx(pj["kp"]), (side, j)
    limits = json.loads((ROOT / "models" / "joint-limits.json").read_text())
    lines = [json.loads(x) for x in (ROOT / "experiments" / "registry.jsonl").read_text().splitlines() if x.strip()]
    study = next(x for x in lines if x["run_id"] == d["run_id"])
    sweep = next(x for x in lines if x["run_id"] == limits["run_id"])
    assert study["date"] > sweep["date"], "the study must run after the joint-limit sweep it reads"
