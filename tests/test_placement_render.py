"""Placement renders (decision 007): the shirt prism triangulation and a small offscreen render."""

from __future__ import annotations

import os

import numpy as np
import pytest

from training.garment import flat_shirt as fs
from training.studies.placement import geometry as geo
from training.studies.placement import render as rd


def _tri_area(poly, tris):
    a = 0.0
    for i, j, k in tris:
        p, q, r = poly[i], poly[j], poly[k]
        a += 0.5 * ((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))
    return a


@pytest.mark.parametrize("name", ["gildan_5000B_youth_XS", "gildan_5000_adult_S"])
def test_ear_clip_tiles_the_shirt_outline(name):
    poly = fs.outline(fs.size_candidates()[name].params)
    tris = rd.ear_clip(poly)
    assert len(tris) == len(poly) - 2
    assert _tri_area(poly, tris) == pytest.approx(geo.polygon_signed_area(poly), rel=1e-12)
    assert all(_tri_area(poly, [t]) > 0 for t in tris)  # every triangle CCW, none flipped


def test_prism_is_closed():
    poly = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    v, f = rd.prism(poly, 0.0, 0.1)
    edges = {}
    for a, b, c in f:
        for e in ((a, b), (b, c), (c, a)):
            edges[e] = edges.get(e, 0) + 1
    assert all(edges.get((b, a), 0) == 1 for (a, b) in edges)  # every edge shared once, opposite direction


@pytest.mark.skipif(os.environ.get("BF_SKIP_RENDER") == "1", reason="rendering disabled")
def test_offscreen_render_of_the_committed_placement():
    import json

    pl = json.loads(rd.PLACEMENT_PATH.read_text())
    qs = {s: np.array(a["park_q_rad"]) for s, a in pl["arms"].items()}
    try:
        img = rd.render(pl, qs, "top", width=320, height=240)
    except Exception as e:  # no GL context on this machine
        pytest.skip(f"offscreen rendering unavailable: {e}")
    assert img.shape == (240, 320, 3)
    assert img.std() > 5  # not a blank frame


def test_extreme_outlines_are_the_zone_corners_at_both_size_extremes():
    import json
    import math

    pl = json.loads(rd.PLACEMENT_PATH.read_text())
    ext = rd.extreme_outlines(pl)
    assert len(ext) == 16
    pr = pl["zone"]["position_range_m"]
    yr = pl["zone"]["yaw_range_deg"]
    assert {e["scale"] for e in ext} == {0.9, 1.1}
    assert {(abs(e["dx"]), abs(e["dy"]), abs(e["dyaw_deg"])) for e in ext} == {(pr, pr, yr)}
    params = fs.ShirtParams(**pl["shirt"]["params_m"])
    for e in ext:
        area = geo.polygon_signed_area(np.asarray(e["outline"]))
        assert area == pytest.approx(fs.polygon_area(fs.outline(params.scaled(e["scale"]))), rel=1e-9)
    # every extreme outline lies inside the zone hull placement.json carries (rounded there to 0.1 mm)
    from matplotlib.path import Path

    h = np.array(pl["zone"]["footprint_hull"])
    pts = np.vstack([e["outline"] for e in ext])
    out = pts[~Path(h).contains_points(pts)]
    assert len(out) == 0 or geo.segment_point_distance(out, h, np.roll(h, -1, axis=0)).min(axis=1).max() < 2e-4
    assert math.isclose(ext[0]["dyaw_deg"] if ext[0]["dyaw_deg"] > 0 else -ext[0]["dyaw_deg"], yr)


def test_the_render_poses_each_arm_where_the_analysis_rig_does():
    """The render must show the joint values it is given (the provisional renders did not: their lookup failed silently)."""
    import json
    import math

    import mujoco

    from training.kinematics.rig import ArmPlacement, compose_rig

    pl = json.loads(rd.PLACEMENT_PATH.read_text())
    m = rd.build_scene(pl, 64, 48)
    d = mujoco.MjData(m)
    q = np.array(pl["arms"]["left"]["park_q_rad"]) + np.array([0.3, -0.2, 0.1, 0.2, -0.4, 0.5])
    rd.set_arm_q(m, d, {"left": q, "right": q})
    mujoco.mj_kinematics(m, d)
    for side in ("left", "right"):
        a = pl["arms"][side]
        rig = compose_rig([ArmPlacement(side, (a["base_xy"][0], a["base_xy"][1], 0.0), math.radians(a["base_yaw_deg"]))], "box")
        rd_ = mujoco.MjData(rig.model)
        for k, n in enumerate(("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw_joint", "wrist_roll")):
            j = mujoco.mj_name2id(rig.model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{n}")
            rd_.qpos[rig.model.jnt_qposadr[j]] = q[k]
        mujoco.mj_kinematics(rig.model, rd_)
        want = rd_.xpos[mujoco.mj_name2id(rig.model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_Fixed_Jaw")]
        got = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"/{side}_Fixed_Jaw")]
        np.testing.assert_allclose(got, want, atol=1e-9)
    with pytest.raises(KeyError):
        rd.joint_qposadr(m, "left", "no_such_joint")
