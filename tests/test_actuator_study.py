"""Decision 003 evidence: the rig arm holds and tracks under the capped force ranges."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from tools import actuator_study, robot_sim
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
    rig, bundled = d["rig"], d["bundled"]
    cap = 0.6
    # Under the cap, gravity alone never needs more than the capped torque anywhere in the limits.
    for j in JOINTS:
        assert rig["gravity_max_frac_stall"][j] < cap, j
    # The rig model tracks: every move ends within tolerance and unsaturated.
    assert rig["tracking"]["tracks"] is True
    assert rig["tracking"]["saturated_at_end_of_hold_moves"] == 0
    # The phantom mass is what made the bundled wrist look loaded.
    assert bundled["gravity_max_frac_stall"]["wrist_flex"] > 5 * rig["gravity_max_frac_stall"]["wrist_flex"]
    assert rig["Fixed_Jaw_body_mass_kg"] == pytest.approx(0.0743538 + 0.030, abs=1e-5)
    assert np.isclose(rig["forcerange_N_m"]["shoulder_lift"], 5.59)
    lines = [json.loads(x) for x in (ROOT / "experiments" / "registry.jsonl").read_text().splitlines() if x.strip()]
    assert sum(1 for x in lines if x["run_id"] == d["run_id"]) == 1
