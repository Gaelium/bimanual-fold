"""models/joint-limits.json: planning joint-limit priors from tools/joint_limit_sweep.py."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from tools import joint_limit_sweep as sweep
from tools.arm_model import JOINTS

ROOT = Path(__file__).resolve().parents[1]
LIMITS = ROOT / "models" / "joint-limits.json"


def _load() -> dict:
    return json.loads(LIMITS.read_text())


def test_schema() -> None:
    d = _load()
    assert d["schema_version"] == 1
    assert d["status"].startswith("prior")
    assert d["units"] == "rad"
    assert d["applies_to"] == ["am-arm200-left", "am-arm200-right"]
    assert list(d["joints"]) == list(JOINTS)
    assert d["config"]["margin_rad"] == sweep.MARGIN_RAD
    for name, j in d["joints"].items():
        assert set(j) >= {"lower", "upper", "mechanical_stop_rad", "mechanical_stop_by", "free_space_projection_rad"}
        assert -sweep.SERVO_RANGE_RAD < j["lower"] < j["upper"] < sweep.SERVO_RANGE_RAD, name
        assert len(j["mechanical_stop_rad"]) == 2 and len(j["mechanical_stop_by"]) == 2


def test_limits_sit_inside_stops_and_projection_with_margin() -> None:
    d = _load()
    m = d["config"]["margin_rad"]
    for name, j in d["joints"].items():
        lo_stop, hi_stop = j["mechanical_stop_rad"]
        lo_bound = max(x for x in (lo_stop, j["free_space_projection_rad"][0], -sweep.SERVO_RANGE_RAD) if x is not None)
        hi_bound = min(x for x in (hi_stop, j["free_space_projection_rad"][1], sweep.SERVO_RANGE_RAD) if x is not None)
        assert j["lower"] == pytest.approx(lo_bound + m, abs=1e-3), name
        assert j["upper"] == pytest.approx(hi_bound - m, abs=1e-3), name


def test_gripper_closing_stop_agrees_with_robot_sim_mesh_contact() -> None:
    """robot-sim src/cloth/foldPreset.ts:188-192: pad meets the fin at about 1.11 rad (mesh level)."""
    stop = _load()["joints"]["gripper"]["mechanical_stop_rad"][1]
    assert 1.11 <= stop <= 1.11 + sweep.MARGIN_RAD


def test_run_is_in_the_registry() -> None:
    d = _load()
    assert re.fullmatch(r"\d{8}-\d{6}-A-joint-limit-sweep", d["run_id"])
    lines = [json.loads(x) for x in (ROOT / "experiments" / "registry.jsonl").read_text().splitlines() if x.strip()]
    rec = [x for x in lines if x["run_id"] == d["run_id"]]
    assert len(rec) == 1
    rec = rec[0]
    assert rec["kind"] == "study" and rec["phase"] == "A" and rec["gate"] is None
    assert re.fullmatch(r"[0-9a-f]{40}", rec["bimanual_fold_commit"])
    assert re.fullmatch(r"[0-9a-f]{40}", rec["robot_sim_commit"])
    assert rec["config"] == d["config"]


def test_voxel_geometry_detects_known_contact() -> None:
    """The overlap test sees the bundled gripper's pad entering the fin just past 1.11 rad, not before."""
    arm = sweep.Arm()
    jid = JOINTS.index("gripper")
    q = [0.0] * 7
    q[jid] = 1.10
    assert arm.adjacent_overlap(jid, q)[0] <= sweep.N_MIN
    q[jid] = 1.25
    assert arm.adjacent_overlap(jid, q)[0] > 10 * sweep.N_MIN
