"""The kinematics parity fixture generator (training/kinematics/parity_fixture.py, decision 006).

robot-sim's TypeScript twin is held to the fixture this writes, so the
generator itself must be deterministic, reach the branches it claims to (and
declare the ones it does not), and record results that follow from the
reference implementation. These tests run it at a reduced size; the committed
fixture's hash is checked against its registry run and against the robot-sim
commit that holds it, and its coverage against what the records say.
BF_SLOW=1 also regenerates the full fixture and checks its hash
(machine-dependent; about 20 s).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os

import mujoco
import numpy as np
import pytest

from tools import robot_sim
from tools.arm_model import REPO_ROOT
from training.kinematics import parity_fixture as pf
from training.kinematics.collision import ARM_ARM_MARGIN_M
from training.kinematics.ik import ArmIK, load_planning_limits
from training.seeds import ReservedSeedError

SMALL = pf.Counts(
    grasp=6, near_limit=3, far=2, init=2, accept=3, colliding=6, near_margin=4, clear=8,
    straddle_margin=1, straddle_contact=1, trajectories=5,
)

# Coverage of the committed v1 fixture (run 20261202-083250-A-kinematics-parity-fixture), as the journal reports it.
# allowed_geoms_in_band, accept_targets_with_allowed, allowed_trajectories_below_margin and
# trajectories_checked_past_segment_0 at 0 are the fixture's two known gaps.
V1_COVERAGE = {
    "configurations_with_allowed": 68,
    "allowed_geoms": 136,
    "allowed_geoms_below_min": 27,
    "allowed_geoms_in_band": 0,
    "allowed_geoms_clear": 109,
    "unallowed_fingertips_in_band": 3,
    "accept_targets_with_allowed": 0,
    "allowed_trajectories_below_margin": 0,
    "multi_segment_trajectories": 3,
    "trajectories_checked_past_segment_0": 0,
    "first_bad_segments": [0, 0, 0, 0, 0],
}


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
    assert run[0]["robot_sim_commit"] == lock["robot_sim_commit"]


def test_lock_names_the_robot_sim_commit_that_holds_the_fixture_and_its_gate(robot_sim_dir):
    """robot-sim PR #52 merged the fixture and its gate; the lock names that merge and the PR head it merged."""
    lock = json.loads(pf.LOCK_PATH.read_text())
    gate = lock["robot_sim_gate"]
    assert len(gate["commit"]) == 40 and len(gate["pr_head"]) == 40
    if not robot_sim.has_commit(robot_sim_dir, gate["commit"]):
        pytest.skip(f"robot-sim commit {gate['commit']} not in the checkout")
    fixture = robot_sim.show_file(robot_sim_dir, gate["commit"], lock["robot_sim_path"])
    assert hashlib.sha256(fixture).hexdigest() == lock["sha256"] and len(fixture) == lock["bytes"]
    test = robot_sim.show_file(robot_sim_dir, gate["commit"], gate["test"]).decode()
    assert f"const FIXTURE_SHA256 = '{lock['sha256']}'" in test
    assert f"expect(fx.run_id).toBe('{lock['run_id']}')" in test
    assert robot_sim.is_ancestor(robot_sim_dir, gate["pr_head"], gate["commit"])


def test_coverage_sorts_allowed_geoms_into_the_allowance_band():
    """coverage() counts where the scoop allowance (allowed geoms >= -3 mm instead of >= 5 mm) changes a verdict."""
    arm = {"name": "left", "table_check_geoms": [3, 4, 5], "lower_fingertip_geom": 5}
    cfg = {"allowed_table_min": -0.003, "arm_table_margin": 0.005}

    def config(d_fin: float, allowed: bool) -> dict:
        return {"allowed": {"left": [5]} if allowed else None, "plane_distances": {"left": [0.1, 0.1, d_fin]}}

    fx = {
        "arms": [arm],
        "collision_config": cfg,
        "configurations": [
            config(-0.0031, True), config(-0.003, True), config(0.0049, True), config(0.005, True),
            config(0.0, False), config(-0.004, False), config(0.005, False),
        ],
        "ik_targets": [{"accept": None}, {"accept": {"allowed": []}}, {"accept": {"allowed": [5]}}],
        "trajectories": [
            {"allowed": {"left": [5]}, "steps_per_segment": [3], "result": {"ok": True, "first_bad_segment": None, "min_arm_table": 0.004}},
            {"allowed": None, "steps_per_segment": [3, 4], "result": {"ok": False, "first_bad_segment": 0, "min_arm_table": 0.02}},
            {"allowed": None, "steps_per_segment": [3, 4, 2], "result": {"ok": False, "first_bad_segment": 2, "min_arm_table": None}},
            {"allowed": None, "steps_per_segment": [3, 4], "result": {"ok": True, "first_bad_segment": None, "min_arm_table": 0.02}},
        ],
    }
    assert pf.coverage(fx) == {
        "configurations_with_allowed": 4,
        "allowed_geoms": 4,
        "allowed_geoms_below_min": 1,
        "allowed_geoms_in_band": 2,
        "allowed_geoms_clear": 1,
        "unallowed_fingertips_in_band": 1,
        "accept_targets_with_allowed": 1,
        "allowed_trajectories_below_margin": 1,
        "multi_segment_trajectories": 3,
        "trajectories_checked_past_segment_0": 2,
        "first_bad_segments": [0, 2],
    }


def test_committed_fixture_reaches_what_the_records_say_and_no_more(robot_sim_dir):
    """The coverage of the fixture robot-sim's gate reads, at the commit the lock names.

    The zeros are the two gaps the journal lists under Not verified: the scoop
    allowance never changes a verdict (no allowed fingertip in [-3, 5) mm, no
    `accept` predicate allows a geom), and no trajectory sample after segment 0
    is collision-checked. A fixture that closes them is a new version with new
    expected values here.
    """
    lock = json.loads(pf.LOCK_PATH.read_text())
    commit = lock["robot_sim_gate"]["commit"]
    if not robot_sim.has_commit(robot_sim_dir, commit):
        pytest.skip(f"robot-sim commit {commit} not in the checkout")
    fx = json.loads(robot_sim.show_file(robot_sim_dir, commit, lock["robot_sim_path"]))
    assert pf.coverage(fx) == V1_COVERAGE


def test_solve_case_refuses_results_that_do_not_follow_from_the_starts(robot_sim_dir, monkeypatch):
    """A RuntimeError, not an assert, so `python -O` cannot write a wrong fixture."""
    model = mujoco.MjModel.from_xml_string(pf.model_xml(robot_sim_dir))
    a, b = pf.ARMS
    ik = ArmIK(model, a.name_prefix, limits=load_planning_limits())
    ctx = pf.ArmContext(a, ik, b.name_prefix)
    q = 0.5 * (ik.lo + ik.hi) + 0.1
    p, r = ik.fk(q)
    tgt = {"q": q, "p": p, "R": r}
    case = pf._solve_case(ctx, "near-limit", tgt, None, None, None)
    assert case["result"]["success"]
    solve = ik.solve
    monkeypatch.setattr(ik, "solve", lambda *args, **kw: dataclasses.replace(solve(*args, **kw), q=np.zeros(6)))
    with pytest.raises(RuntimeError, match="does not follow from the starts"):
        pf._solve_case(ctx, "near-limit", tgt, None, None, None)


def _registered_stock_model(lock: dict) -> dict:
    run = [json.loads(x) for x in (REPO_ROOT / "experiments" / "registry.jsonl").read_text().splitlines() if lock["run_id"] in x]
    return run[0]["config"]["stock_model"]


def test_provenance_matches_the_registered_stock_model(robot_sim_dir):
    # The fixture records the robot-sim commit its stock model was checked against (the pin when it was generated,
    # 0044766). The pin has since moved (Gate A records, 3 Dec 2026), so the registered commit is passed in; the default
    # call checks the checkout against today's pin, so the stock model is still byte-identical there too.
    lock = json.loads(pf.LOCK_PATH.read_text())
    registered = _registered_stock_model(lock)
    rec = {"bimanual_fold_commit": lock["bimanual_fold_commit"], "robot_sim_commit": lock["robot_sim_commit"], "dirty": False}
    assert pf.provenance(robot_sim_dir, rec, stock_commit=registered["same_as_robot_sim_commit"])["stock_model"] == registered
    assert pf.provenance(robot_sim_dir, rec)["stock_model"]["same_as_robot_sim_commit"] == robot_sim.load_lock()["commit"]


def test_provenance_refuses_meshes_that_differ_from_the_pinned_commit(robot_sim_dir, monkeypatch):
    """The meshes set the box sizes, so they are checked against the pinned commit as well as the URDF."""
    show = robot_sim.show_file

    def tampered(path, commit, rel):
        data = show(path, commit, rel)
        return data + b"\0" if rel.endswith(".STL") else data

    monkeypatch.setattr(robot_sim, "show_file", tampered)
    rec = {"bimanual_fold_commit": "0" * 40, "robot_sim_commit": "0" * 40, "dirty": False}
    with pytest.raises(RuntimeError, match="differs from the pinned commit"):
        pf.provenance(robot_sim_dir, rec)


@pytest.mark.skipif(os.environ.get("BF_SLOW") != "1", reason="opt-in (BF_SLOW=1): regenerates the full fixture, about 20 s")
def test_full_fixture_regenerates_the_locked_hash(robot_sim_dir):
    """Machine-dependent: numpy/scipy/BLAS round-off on another machine can move the last digits."""
    lock = json.loads(pf.LOCK_PATH.read_text())
    rec = {"bimanual_fold_commit": lock["bimanual_fold_commit"], "robot_sim_commit": lock["robot_sim_commit"], "dirty": False}
    prov = pf.provenance(robot_sim_dir, rec, stock_commit=_registered_stock_model(lock)["same_as_robot_sim_commit"])
    fx = pf.with_provenance(pf.build_fixture(robot_sim_dir), lock["run_id"], prov)
    text = pf.dumps(fx)
    assert len(text.encode()) == lock["bytes"]
    assert hashlib.sha256(text.encode()).hexdigest() == lock["sha256"]
