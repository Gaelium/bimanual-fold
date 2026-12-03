"""Camera pose, projection, coverage and ray-cast occlusion (decision 008)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from tools.arm_model import REPO_ROOT
from training.studies.camera import coverage as cv
from training.studies.camera import platform as pf
from training.studies.camera import pose as ps
from training.studies.camera import zed


@pytest.fixture(scope="module")
def placement() -> dict:
    return json.loads((REPO_ROOT / "models" / "rig" / "placement.json").read_text())


def test_nadir_pose_projects_like_a_top_view():
    p = ps.nadir(0.1, -0.2, 0.9)
    K = zed.intrinsics(zed.MODES["HD2K"])
    # The optical centres straddle the centre along world +x, the right one at +x.
    assert p.right[0] - p.left[0] == pytest.approx(zed.BASELINE_M) and p.left[2] == pytest.approx(0.9)
    # The point straight below the left optical centre lands on the principal point at depth h.
    u, v, z = p.project(np.array([[p.left[0], p.left[1], 0.0]]), K, "left")
    assert (u[0], v[0], z[0]) == pytest.approx((K[0, 2], K[1, 2], 0.9))
    # +x on the table is +u, +y on the table is -v (collar up in the image).
    u2, v2, _ = p.project(np.array([[p.left[0] + 0.1, p.left[1] + 0.1, 0.0]]), K, "left")
    assert u2[0] > K[0, 2] and v2[0] < K[1, 2]
    # Disparity of a table point = f B / h.
    uR, _, _ = p.project(np.array([[p.left[0], p.left[1], 0.0]]), K, "right")
    assert u[0] - uR[0] == pytest.approx(K[0, 0] * zed.BASELINE_M / 0.9)


def test_pitch_tilts_the_axis_toward_minus_y():
    p = ps.nadir(0.0, 0.3, 0.9, pitch_deg=20)
    assert p.axis[1] == pytest.approx(-math.sin(math.radians(20))) and p.axis[2] == pytest.approx(-math.cos(math.radians(20)))
    assert np.allclose(p.R.T @ p.R, np.eye(3))


def test_tolerance_poses():
    p = ps.nadir(0.0, 0.0, 0.9)
    poses = ps.tolerance_poses(p, 0.01, 1.0)
    assert len(poses) == 65 and poses[0] is p
    shifts = np.array([q.centre - p.centre for q in poses[1:]])
    assert np.allclose(np.abs(shifts), 0.01)
    for q in poses[1:]:
        ang = math.degrees(math.acos(np.clip((np.trace(p.R.T @ q.R) - 1) / 2, -1, 1)))
        assert 1.0 < ang < 1.8  # three 1-deg turns about x, y and z
    assert len(ps.position_corners(p, 0.01)) == 18


def test_region_contains_every_fold_point_and_the_zone(placement):
    zone = cv.region_raster(placement, 0.0)
    region = cv.region_raster(placement, cv.REGION_MARGIN_M)
    assert np.all(region[zone])
    fold = cv.fold_points(placement)
    assert cv.raster_contains(region, fold).all()
    # The bases clear the region (the 2 cm keep-out of decision 020 leaves >= 22.8 mm to the swept shirt).
    assert min(placement["base_clearance_to_shirt_m"]["canonical_square"].values()) > cv.REGION_MARGIN_M


def test_coverage_of_a_far_camera_and_of_a_blocked_view(placement):
    pts = cv.raster_points(cv.region_raster(placement, cv.REGION_MARGIN_M))
    mode = zed.MODES["HD2K"]
    far = ps.nadir(-0.005, 0.0, 1.10)
    c = cv.coverage(far, mode, pts, None)
    assert c["depth_ok"].all() and c["mask_ok"].all()
    s = cv.summarize(c)
    assert s["depth_fraction"] == 1.0 and s["max_mm_per_px"] == pytest.approx(1.10 / mode.focal_px * 1000, rel=1e-3)
    near = ps.nadir(-0.005, 0.0, 0.60)
    assert not cv.coverage(near, mode, pts, None)["depth_ok"].all()
    # A platform box right under the camera blocks the cells below it.
    block = pf.Box("blocker", (0.0, 0.0, 0.5), (0.05, 0.05, 0.01))
    occ = cv.Occluder(placement, "box", [block])
    occ.set_arms({s: np.array([0.0, -2.8, 2.9, 0.0, 0.0, 0.0]) for s in placement["arms"]})
    cb = cv.coverage(far, mode, pts, occ)
    under = np.hypot(pts[:, 0], pts[:, 1]) < 0.03
    assert cb["occluded_left"][under].all() and not cb["depth_ok"][under].any()
    assert {occ.geom_owner(g) for g in cb["occluder_left"][under]} == {"platform"}


def test_mesh_and_box_occluders_agree_on_ownership(placement):
    pts = cv.raster_points(cv.region_raster(placement, cv.REGION_MARGIN_M))
    cam = ps.nadir(-0.005, 0.0, 0.94)
    for kind in ("mesh", "box"):
        occ = cv.Occluder(placement, kind)
        occ.set_arms({s: np.zeros(6) for s in placement["arms"]})  # both arms reaching in at q = 0
        hit, gid = occ.blocked(cam.left, pts)
        assert hit.sum() > 100, kind
        assert {occ.geom_owner(g) for g in gid[hit]} <= {"left", "right"}
    # Boxes contain the meshes: whatever the meshes block, the boxes block too.
    mesh, box = cv.Occluder(placement, "mesh"), cv.Occluder(placement, "box")
    for occ in (mesh, box):
        occ.set_arms({s: np.zeros(6) for s in placement["arms"]})
    hm, _ = mesh.blocked(cam.left, pts)
    hb, _ = box.blocked(cam.left, pts)
    assert np.all(hb[hm])
