"""models/joint-limits.json: planning joint-limit priors from tools/joint_limit_sweep.py."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from tools import joint_limit_sweep as sweep
from tools.arm_model import JOINTS, asset_dir, stl_triangles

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
        assert set(j) >= {
            "lower", "upper", "mechanical_stop_rad", "mechanical_stop_by", "stop_onset_points",
            "free_space_projection_rad", "rejected_onsets",
        }
        assert -sweep.SERVO_RANGE_RAD < j["lower"] < j["upper"] < sweep.SERVO_RANGE_RAD, name
        assert len(j["mechanical_stop_rad"]) == 2 and len(j["mechanical_stop_by"]) == 2
        for stop, pts in zip(j["mechanical_stop_rad"], j["stop_onset_points"]):
            # A confirmed stop grew from its onset: at least doubled after 5 deg, then no shrink.
            assert (stop is None) == (pts is None), name
            if pts is not None:
                assert pts[0] > sweep.N_MIN and pts[1] >= 2 * pts[0] and pts[1] <= pts[2] <= pts[3], (name, pts)
        for side in ("lower", "upper"):
            r = j["rejected_onsets"][side]
            assert set(r) == {"count", "max_overlap_points", "max_overlap_at_deg", "by_pair", "first"}, (name, side)
            assert r["count"] == sum(p["count"] for p in r["by_pair"].values()), (name, side)
            assert len(r["first"]) == min(3, r["count"]), (name, side)


def test_rejected_onsets_match_the_method_text() -> None:
    """The docstring (copied into 'method') says the current geometry rejects no onset; the run must agree."""
    d = _load()
    counts = {n: (j["rejected_onsets"]["lower"]["count"], j["rejected_onsets"]["upper"]["count"]) for n, j in d["joints"].items()}
    assert all(c == (0, 0) for c in counts.values()), counts
    assert "rejects no onset" in d["method"]
    lines = [json.loads(x) for x in (ROOT / "experiments" / "registry.jsonl").read_text().splitlines() if x.strip()]
    rec = next(x for x in lines if x["run_id"] == d["run_id"])
    assert rec["metrics"]["rejected_onsets"] == {n: list(c) for n, c in counts.items()}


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
    # This run corrects the first sweep, whose text claimed rejected onsets it did not record.
    assert rec["supersedes"] == d["supersedes"] == "20261201-184009-A-joint-limit-sweep"
    assert rec["metrics"]["reassigned"] == {
        "gripper_servo": {"from_link": "wrist_yaw", "to_body": "Fixed_Jaw", "shells": 7, "volume_cm3": 11.854}
    }


def test_voxel_geometry_detects_known_contact() -> None:
    """The overlap test sees the bundled gripper's pad entering the fin just past 1.11 rad, not before."""
    arm = sweep.Arm()
    jid = JOINTS.index("gripper")
    q = [0.0] * 7
    q[jid] = 1.10
    assert arm.adjacent_overlap(jid, q)[0] <= sweep.N_MIN
    q[jid] = 1.25
    assert arm.adjacent_overlap(jid, q)[0] > 10 * sweep.N_MIN


def _cube(c: np.ndarray, half: float, outward: bool) -> np.ndarray:
    v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * half + c
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
             (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    tris = np.array([[v[i] for i in f] for f in faces])
    for t in tris:
        n = np.cross(t[1] - t[0], t[2] - t[0])
        if (np.dot(n, t.mean(0) - c) < 0) == outward:
            t[[1, 2]] = t[[2, 1]]
    return tris


def test_voids_are_not_filled() -> None:
    """An inward-facing closed shell is a void: not solid, unless fill_voids (the first run's behaviour)."""
    solid = _cube(np.zeros(3), 0.005, outward=True)
    void = _cube(np.array([0.03, 0.0, 0.0]), 0.005, outward=False)
    tris = np.concatenate([solid, void])
    grid, _ = sweep.voxelize(tris, 0.001)
    assert grid.sum() == 1000  # the 10 mm solid cube only
    grid_old, _ = sweep.voxelize(tris, 0.001, fill_voids=True)
    assert grid_old.sum() == 2000


def test_wrist_roll_overlaps_of_the_first_run_were_cad_artifacts() -> None:
    """Run 20261201-184009 rejected 256/275 wrist_roll onsets. They came from two CAD artifacts:

    - the gripper servo, which the CAD puts in wrist_yaw (tools/servo_shells.py), against the
      Fixed_Jaw that carries it on the arm (roll -180 to -79.5 deg and 43 to 180 deg);
    - an inward-facing void shell in wrist_yaw (4 x 10 x 10 mm) filled as a solid, against
      the camera (roll -29.5 to -3 deg).
    """
    jid = JOINTS.index("wrist_roll")

    def overlap(arm: sweep.Arm, deg: float) -> tuple[int, str]:
        q = np.zeros(7)
        q[jid] = np.deg2rad(deg)
        return arm.adjacent_overlap(jid, q)

    fixed = sweep.Arm()
    assert fixed.moved["gripper_servo"]["to_body"] == "Fixed_Jaw"
    old = sweep.Arm(reassign=False)
    old.geom["wrist_yaw"] = sweep.LinkGeom(
        stl_triangles((asset_dir("left") / "left_wrist_yaw.STL").read_bytes()), sweep.VOXEL_M, fill_voids=True
    )
    for deg in (-180, -120, 90, 120, 180):
        n, pair = overlap(old, deg)
        assert n > sweep.N_MIN and pair == "wrist_yaw/Fixed_Jaw", deg
        assert overlap(fixed, deg)[0] <= sweep.N_MIN, deg
    n, pair = overlap(old, -20)
    assert n > sweep.N_MIN and pair == "wrist_yaw/camera"
    assert overlap(fixed, -20)[0] <= sweep.N_MIN
    for deg in np.arange(-180, 180.1, 10):
        assert overlap(fixed, deg)[0] <= sweep.N_MIN, deg


def test_wrist_flex_range_depends_on_wrist_yaw() -> None:
    """joint-limits.json notes: the per-joint box is not sufficient (Lower_Arm/wrist_yaw)."""
    arm = sweep.Arm()
    jf, jy = JOINTS.index("wrist_flex"), JOINTS.index("wrist_yaw_joint")

    def free(flex: float, yaw: float) -> tuple[bool, str]:
        q = np.zeros(7)
        q[jf], q[jy] = flex, yaw
        return arm.free(q)

    assert free(1.4, 0.5) == (True, "") and free(-1.3, 0.0) == (True, "")
    assert free(1.4, 1.4) == (False, "Lower_Arm/wrist_yaw")
    assert free(-1.3, -1.4) == (False, "Lower_Arm/wrist_yaw")
