"""The kinematics parity fixture generator (training/kinematics/parity_fixture.py, decision 006).

robot-sim's TypeScript twin is held to the fixture this writes, so the
generator itself must be deterministic, cover the branches it claims to, and
record results that follow from the reference implementation. These tests
run it at a reduced size; the committed fixture's hash is checked against its
registry run.
"""

from __future__ import annotations

import json
import math

import mujoco
import numpy as np
import pytest

from tools.arm_model import REPO_ROOT
from training.kinematics import parity_fixture as pf
from training.kinematics.collision import ARM_ARM_MARGIN_M
from training.seeds import ReservedSeedError

SMALL = pf.Counts(
    grasp=6, near_limit=3, far=2, init=2, accept=3, colliding=6, near_margin=4, clear=8,
    straddle_margin=1, straddle_contact=1, trajectories=5,
)


@pytest.fixture(scope="module")
def small(robot_sim_dir):
    return pf.build_fixture(robot_sim_dir, counts=SMALL)


def test_small_build_is_deterministic(robot_sim_dir, small):
    again = pf.build_fixture(robot_sim_dir, counts=SMALL)
    assert pf.dumps(again) == pf.dumps(small)


def test_model_is_two_stock_arms_at_yawed_bases(small):
    model = mujoco.MjModel.from_xml_string(small["model_xml"])
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    for arm, placement in zip(small["arms"], pf.ARMS):
        assert arm["name"] == placement.side
        base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{placement.side}_Base")
        # MuJoCo's MJCF writer keeps 6 significant digits.
        np.testing.assert_allclose(data.xpos[base], placement.base_pos, atol=1e-6)
        yaw = math.atan2(data.xmat[base][3], data.xmat[base][0])
        assert abs(yaw - placement.base_yaw) < 1e-5
        assert len(arm["joints"]) == 6 and arm["tool_body"] == f"{placement.side}_Fixed_Jaw"
        assert len(arm["geoms"]) == 12 and len(arm["table_check_geoms"]) == 11
        assert all(model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX for g in arm["geoms"])
    assert small["arms"][0]["levers"] == pytest.approx(small["arms"][1]["levers"], abs=1e-12)


def test_reference_results_follow_from_the_starts(small):
    """The solver's verdict and start index are the first converged start's (accept aside)."""
    for t in small["ik_targets"]:
        assert len(t["starts"]) == 32
        converged = [i for i, s in enumerate(t["starts"]) if s[0] == "converged"]
        res = t["result"]
        if t["accept"] is None:
            assert res["success"] == bool(converged)
            assert res["start_index"] == (converged[0] if converged else -1)
            assert res["rejected"] == 0
        else:
            assert res["rejected"] == sum(1 for i in converged if res["start_index"] < 0 or i < res["start_index"])
        if res["success"]:
            assert t["starts"][res["start_index"]][4] == res["q"]


def test_cases_reach_the_branches(small):
    kinds = {t["kind"] for t in small["ik_targets"]}
    assert kinds == {"grasp", "near-limit", "far", "init", "accept"}
    stops = {s[0] for t in small["ik_targets"] for s in t["starts"]}
    assert stops == {"converged", "max_iters", "stall"}
    assert any(t["result"]["success"] for t in small["ik_targets"])
    assert not any(t["result"]["success"] for t in small["ik_targets"] if t["kind"] == "far")
    assert sum(t["result"]["rejected"] for t in small["ik_targets"]) > 0
    clipped = [t for t in small["ik_targets"] if t["kind"] == "init"]
    assert any(any(x < lo or x > hi for x, (lo, hi) in zip(t["q_init"], small["arms"][0]["limits"])) for t in clipped)
    by_kind: dict[str, list[dict]] = {}
    for c in small["configurations"]:
        by_kind.setdefault(c["kind"], []).append(c)
    assert all(c["arm_arm"]["min_distance"] < 0 for c in by_kind["colliding"])
    assert all(0 <= c["arm_arm"]["min_distance"] < 2 * ARM_ARM_MARGIN_M for c in by_kind["near-margin"])
    assert all(c["arm_arm"]["min_distance"] >= 2 * ARM_ARM_MARGIN_M for c in by_kind["clear"])
    for kind, target in (("straddle-margin", ARM_ARM_MARGIN_M), ("straddle-contact", 0.0)):
        above, below = by_kind[kind]
        assert 0 < above["arm_arm"]["min_distance"] - target < 1e-6
        assert 0 <= target - below["arm_arm"]["min_distance"] < 1e-6
    assert {len(c["q"]["left"]) for c in small["configurations"]} == {6, 7}
    assert any(c["allowed"] for c in small["configurations"])
    for t in small["trajectories"]:
        assert t["result"]["n_samples"] == 1 + sum(t["steps_per_segment"])
    assert {t["result"]["ok"] for t in small["trajectories"]} == {True, False}


def test_fixture_is_valid_json_without_infinities(small):
    text = pf.dumps(small)
    assert "Infinity" not in text and "NaN" not in text
    assert json.loads(text)["schema"] == pf.SCHEMA


def test_reserved_seed_is_refused(robot_sim_dir):
    with pytest.raises(ReservedSeedError):
        pf.build_fixture(robot_sim_dir, seed=2_000_000_000, counts=SMALL)


def test_lock_names_a_registered_run_with_the_same_hash():
    lock = json.loads(pf.LOCK_PATH.read_text())
    assert lock["fixture"] == pf.FIXTURE_NAME and lock["robot_sim_path"] == pf.ROBOT_SIM_PATH
    assert len(lock["sha256"]) == 64 and len(lock["bimanual_fold_commit"]) == 40 and len(lock["robot_sim_commit"]) == 40
    lines = [json.loads(x) for x in (REPO_ROOT / "experiments" / "registry.jsonl").read_text().splitlines() if x.strip()]
    run = [x for x in lines if x["run_id"] == lock["run_id"]]
    assert len(run) == 1
    assert run[0]["dirty"] is False
    assert run[0]["metrics"]["fixture_sha256"] == lock["sha256"]
    assert run[0]["metrics"]["fixture_bytes"] == lock["bytes"]
    assert run[0]["bimanual_fold_commit"] == lock["bimanual_fold_commit"]
