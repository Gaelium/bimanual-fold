"""models/rig/camera.json, models/rig/park_poses.json and the template's platform keep-out (decision 008).

These re-check the published records from their own numbers: the camera
covers Gate A's placement zone with both arms parked (ray casting on the CAD
meshes), the platform keep-out clears both arms' guaranteed envelopes, the
park poses are out of view, on the planning limits, clear of the table and
each other, below the servos' rated torque and hold under gravity, and the
1:1 template draws the platform footprint from camera.json.
"""

from __future__ import annotations

import json
import math
import re

import numpy as np
import pytest

from tools.arm_model import REPO_ROOT
from training.kinematics.collision import CollisionChecker
from training.kinematics.ik import load_planning_limits
from training.kinematics.rig import ArmPlacement, compose_rig
from training.studies.camera import coverage as cv
from training.studies.camera import park as pk
from training.studies.camera import platform as pf
from training.studies.camera import zed
from training.studies.camera.pose import StereoPose, position_corners

RIG = REPO_ROOT / "models" / "rig"


@pytest.fixture(scope="module")
def placement() -> dict:
    return json.loads((RIG / "placement.json").read_text())


@pytest.fixture(scope="module")
def camera() -> dict:
    return json.loads((RIG / "camera.json").read_text())


@pytest.fixture(scope="module")
def parks() -> dict:
    return json.loads((RIG / "park_poses.json").read_text())


def _pose(cam: dict) -> StereoPose:
    p = cam["pose"]
    return StereoPose(np.array(p["centre_m"]), np.array(p["R_world_from_camera"]), p["baseline_m"])


def test_camera_json_is_consistent(camera):
    assert camera["status"].startswith("Accepted")
    p = _pose(camera)
    assert np.allclose(p.R.T @ p.R, np.eye(3), atol=1e-6) and np.linalg.det(p.R) == pytest.approx(1.0, abs=1e-6)
    assert np.allclose(p.left, camera["pose"]["left_optical_centre_m"], atol=1e-4)
    assert np.allclose(p.right, camera["pose"]["right_optical_centre_m"], atol=1e-4)
    assert np.linalg.norm(p.right - p.left) == pytest.approx(zed.BASELINE_M, abs=1e-4)
    mode = zed.MODES[camera["capture"]["resolution"]]
    assert (camera["capture"]["width"], camera["capture"]["height"]) == (mode.width, mode.height)
    assert camera["capture"]["fps"] in mode.fps
    k = camera["intrinsics_prior"]
    assert (k["fx"], k["fy"]) == (mode.focal_px, mode.focal_px) and k["cx"] == (mode.width - 1) / 2
    assert set(camera["citations"]) >= {"datasheet", "focal_fov", "intel_bkm", "opencv_sgbm"}
    assert camera["run_id"] and camera["gate_a_camera_coverage"]["verdict"] in ("PASS", "FAIL")


def test_keepout_clears_both_arm_envelopes(camera, placement):
    k = camera["platform_keepout"]
    env = k["arm_envelope"]
    margin = k["margin_m"]
    boxes = {b["name"]: b for b in k["boxes"]}
    # Everything above the table footprint's column is above every arm, whatever its joints do.
    for name in ("camera_and_clamp", "boom"):
        b = boxes[name]
        zmin = b["centre_m"][2] - np.abs(np.array(b["R_world_from_box"])[2]) @ np.array(b["half_size_m"])
        assert zmin >= env["height_bound_m"] + margin, name
    # The footprint (and the post inside it) stays outside both radius bounds plus the margin.
    fp = np.array(k["table_footprint"])
    edge = np.vstack([fp[i] + t * (fp[(i + 1) % 4] - fp[i]) for i in range(4) for t in np.linspace(0, 1, 101)])
    for a in placement["arms"].values():
        d = np.hypot(edge[:, 0] - a["base_xy"][0], edge[:, 1] - a["base_xy"][1]).min()
        assert d >= env["radius_bound_m"] + margin - 1e-9
        assert math.hypot(k["post_xy_m"][0] - a["base_xy"][0], k["post_xy_m"][1] - a["base_xy"][1]) > env["radius_bound_m"] + margin
    # The footprint lies outside the region the camera must see.
    region = cv.region_raster(placement, cv.REGION_MARGIN_M)
    assert not cv.raster_contains(region, edge).any()


def test_gate_a_camera_coverage_recomputes(camera, parks, placement):
    """Gate A: every placement-zone cell is covered with both arms parked (ray casting on the CAD meshes and the platform)."""
    pose = _pose(camera)
    mode = zed.MODES[camera["capture"]["resolution"]]
    m = camera["stereo"]["sgbm"]
    matcher = cv.MatcherSetup(m["min_disparity"], m["num_disparities"], m["block"], tuple(m["valid_roi_xywh"]))
    boxes = [pf.Box(b["name"], tuple(b["centre_m"]), tuple(b["half_size_m"]), tuple(tuple(r) for r in b["R_world_from_box"]))
             for b in camera["platform_keepout"]["boxes"] if b["name"] != "camera_and_clamp"]
    occ = cv.Occluder(placement, "mesh", boxes)
    occ.set_arms({s: np.array(a["q_rad"]) for s, a in parks["arms"].items()})
    zone = cv.raster_points(cv.region_raster(placement, 0.0))
    c = cv.coverage(pose, mode, zone, occ, matcher=matcher)
    g = camera["gate_a_camera_coverage"]
    assert g["cells"] == len(zone)
    assert g["depth_fraction"] == round(float(c["depth_ok"].mean()), 6)
    assert (g["verdict"] == "PASS") == bool(c["depth_ok"].all())
    region = cv.raster_points(cv.region_raster(placement, cv.REGION_MARGIN_M))
    assert cv.coverage(pose, mode, region, occ, matcher=matcher)["depth_ok"].all()
    # Every SGBM disparity of the region (table up to 10 cm above it) is inside the matcher's search range.
    K = zed.intrinsics(mode)
    for dz in (0.0, cv.MATCH_Z_ABOVE_TABLE_M):
        z = pose.project(region + [0.0, 0.0, dz], K, "left")[2]
        d = zed.disparity_px(z, mode.focal_px, pose.baseline)
        assert d.min() >= m["min_disparity"] and d.max() <= m["min_disparity"] + m["num_disparities"] - 1


def test_park_poses(parks, camera, placement):
    assert "placement.json" in parks["supersedes"]["file"]
    lim = load_planning_limits()
    tester = pk.ShadowTester(cv.raster_points(cv.region_raster(placement, cv.REGION_MARGIN_M + pk.SHADOW_MARGIN_M))[:, :2],
                             position_corners(_pose(camera), camera["pose"]["mounting_tolerance"]["pos_m"]))
    rated, _ = pk.servo_ratings()
    arms = [ArmPlacement(s, (a["base_xy"][0], a["base_xy"][1], 0.0), math.radians(a["base_yaw_deg"])) for s, a in placement["arms"].items()]
    rig = compose_rig(arms, "box")
    cc = CollisionChecker(rig)
    qs = {f"{s}_": np.array(a["q_rad"]) for s, a in parks["arms"].items()}
    assert cc.arm_table(qs).ok
    aa = cc.arm_arm(qs)
    assert aa.ok and aa.min_distance == pytest.approx(parks["both_parked_arm_arm_min_m"], abs=1e-4)
    from training.studies.camera.platform import box_corners

    for side, a in parks["arms"].items():
        q = np.array(a["q_rad"])
        assert np.all(q >= lim[:, 0]) and np.all(q <= lim[:, 1]), side
        cc.set_config(qs)
        assert tester.hits(box_corners(rig.model, cc.data, cc.table_check_geoms[f"{side}_"])) == 0, side
        g = pk.gravity_torque(pk.actuated_arm(side, ground=False), q)[:6]
        assert np.all(np.abs(g) <= rated), side
        assert pk.hold_test(side, q)["holds"], side
        assert a["hold"]["holds"]


def test_registry_line(camera):
    lines = [json.loads(x) for x in (REPO_ROOT / "experiments" / "registry.jsonl").read_text().splitlines() if x.strip()]
    rec = [x for x in lines if x["run_id"] == camera["run_id"]]
    assert len(rec) == 1
    r = rec[0]
    assert r["gate"] == "A-camera-coverage" and r["dirty"] is False and r["robot_sim_commit"]
    assert r["metrics"]["gate_a_camera_coverage"]["verdict"] == camera["gate_a_camera_coverage"]["verdict"]


def test_template_draws_the_platform_footprint(camera):
    """The placement drawing and template show camera.json's footprint, not placement.json's placeholder."""
    import matplotlib.pyplot as plt

    from training.studies.placement import drawing as dr

    L = dr.load_layout()
    assert np.allclose(L.camera, np.array(camera["platform_keepout"]["table_footprint"]) * 1000.0)
    fig, ax = plt.subplots()
    ax.set_xlim(-1500, 1500)
    ax.set_ylim(-1500, 1500)
    dr.draw_content(ax, L)
    txt = "\n".join(t.get_text() for t in ax.texts)
    plt.close(fig)
    assert "PLACEHOLDER" not in txt and "CAMERA PLATFORM" in txt and "decision 008" in txt
    assert "camera.json" in L.tag
    # The title block prints placement.json's status without its "placeholder" sentence, and names camera.json instead.
    assert "placeholder" not in L.status.lower() and "camera.json" in L.status and L.status.startswith("Accepted")


def test_committed_drawing_was_made_from_this_camera_json():
    """The regenerated drawing (and the templates made with it) prints camera.json's sha256: no stale placeholder."""
    import hashlib

    sha = hashlib.sha256((RIG / "camera.json").read_bytes()).hexdigest()[:12]
    svg = (REPO_ROOT / "hardware" / "template" / "placement-drawing.svg").read_text()
    # Matplotlib writes each wrapped line of the title block as its own <text> element: join them.
    text = " ".join(" ".join(re.findall(r"<text[^>]*>([^<]*)</text>", svg)).split())
    assert f"camera.json {json.loads((RIG / 'camera.json').read_text())['run_id']} sha256 {sha}" in text
    assert "PLACEHOLDER" not in svg


def test_records_say_the_clearances_hold_for_the_stock_jaws(camera, parks):
    """The envelope, the footprint and the park search used the stock gripper jaws; Phase C's jaws re-run them (decision 008)."""
    for status in (camera["platform_keepout"]["status"], parks["status"]):
        assert "stock" in status and "jaws" in status and "Phase C" in status, status
    # A consumer loading the parks into Simulo is told they do not hold with the default box self-contacts.
    assert "self-contact" in parks["status"] or "own boxes" in parks["status"]
    d008 = (REPO_ROOT / "docs" / "decisions" / "008-camera-placement-and-park-poses.md").read_text()
    reverse = d008.split("## What would reverse it", 1)[1]
    assert "Phase C" in reverse and "jaws" in reverse
    readme = (REPO_ROOT / "hardware" / "template" / "README.md").read_text()
    assert "stock" in readme.split("**Camera platform.**", 1)[1].split("\n", 1)[0]


def test_template_text_follows_the_footprint_source(placement):
    """The title block qualifies the reach claim for the stock jaws; cover step 6 matches the footprint's source."""
    from training.studies.placement import drawing as dr

    L = dr.load_layout()
    assert "stock" in dr.camera_line(L) and "jaws" in dr.camera_line(L)
    assert any("post and base stand in the hatched footprint" in s for s in dr.cover_steps(L))
    placeholder = dr.load_layout(camera_path=None)
    steps = dr.cover_steps(placeholder)
    assert placeholder.post is None and not any("decision 008" in s for s in steps)
    assert any("keep-out" in s for s in steps)
    assert len(steps) == len(dr.cover_steps(L))


def test_mounting_tolerance_is_labelled_a_design_tolerance(camera):
    """The +-10 mm / +-1 deg box is decision 008's design choice: not a cited prior for spec 8's pose randomization."""
    tol = camera["pose"]["mounting_tolerance"]
    assert (tol["pos_m"], tol["rot_deg"]) == (0.01, 1.0)
    status = tol["status"]
    assert status.startswith("DESIGN TOLERANCE, not a prior") and "decision 008" in status
    assert "neither cited nor measured" in status and "Spec 8" in status


def test_park_status_names_each_arm_that_does_not_hold():
    """park_status() on synthetic results: no sentence when both hold, one arm's wording, both arms' wording."""
    from training.studies.camera import study as st

    parks = {"left": {}, "right": {}}
    held = {"holds": True, "max_final_offset_rad": 0.001}

    def status(left: dict, right: dict) -> str:
        return st.park_status({"parks": parks, "park_hold_with_box_self_contacts": {"left": left, "right": right}})

    both_hold = status(held, held)
    assert both_hold == st.park_status({"parks": parks})  # no self-contact result: the same base text
    assert "not hold" not in both_hold and "own boxes" not in both_hold
    assert "stock AM-ARM200 gripper jaws" in both_hold and "Supersedes the park_q_rad entries" in both_hold

    right_fails = status(held, {"holds": False, "max_final_offset_rad": 0.304})
    assert right_fails.startswith(both_hold)
    assert "the wrist saturates and the right park does not hold (largest offset after 3 s: 0.30 rad (right))" in right_fails
    assert "left park" not in right_fails and "parks do" not in right_fails

    left_fails = status({"holds": False, "max_final_offset_rad": 0.2249}, held)
    assert "the left park does not hold (largest offset after 3 s: 0.22 rad (left))" in left_fails

    both_fail = status({"holds": False, "max_final_offset_rad": 0.2249}, {"holds": False, "max_final_offset_rad": 0.304})
    assert ("the left and right parks do not hold (largest offset after 3 s: 0.22 rad (left), 0.30 rad (right))"
            in both_fail)
    assert "does not hold" not in both_fail


def test_run_seeds_list_both_textures_and_stay_in_the_training_range():
    """The registry line lists every seed the study draws from, the step block's texture (8) included."""
    from training.studies.camera import sgbm_sim as ss
    from training.studies.camera import study as st

    seeds = st.run_seeds()
    assert seeds == [0, ss.TEXTURE_SEED, ss.STEP_TEXTURE_SEED] == [0, 7, 8]
    lo, hi = json.loads((REPO_ROOT / "experiments" / "heldout_seeds.json").read_text())["training_range"]
    assert all(lo <= s < hi for s in seeds)
