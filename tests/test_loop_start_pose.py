"""The trial runner's Tier-1 start and its outline on the camera image (real/loop/start_pose.py; decision 046)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from real.depth.geometry import nominal_left_pose
from real.loop import start_pose as S
from real.stereo_render.renderer import nominal_rig
from training.garment import flat_shirt as fs
from training.seeds import ReservedSeedError


def test_the_draw_is_the_seeds_tier1_start_within_decision_020s_ranges():
    st = S.draw_start(1000)
    assert abs(st.x) <= 0.02 and abs(st.y) <= 0.02 and abs(st.yaw) <= math.radians(7.5) + 1e-12
    assert 0.9 <= st.size_scale <= 1.1
    again = S.draw_start(1000)
    assert (again.x, again.y, again.yaw) == (st.x, st.y, st.yaw)
    rec = S.start_record(st)
    assert rec["seed"] == 1000 and rec["pos_range_m"] == 0.02


def test_reserved_seeds_are_refused():
    with pytest.raises(ReservedSeedError):
        S.draw_start(2_000_000_123)


def test_the_cloth_scenes_place_the_garment_at_the_same_draw():
    from training.cloth import scripted_fold as sf

    st = S.draw_start(1003)
    mesh = sf.seeded_garment(1003)
    t = mesh.meta["tier1"]
    assert (t["x"], t["y"], t["yaw"]) == (st.x, st.y, st.yaw)


def test_projection_of_the_table_centre_lands_where_the_nominal_camera_looks():
    rig = nominal_rig()
    pose = nominal_left_pose().to_dict()
    uv = S.project_table_points(np.array([[0.0, 0.0], [0.1, 0.0]]), rig.K, pose)
    assert 0 < uv[0, 0] < rig.width and 0 < uv[0, 1] < rig.height
    # 10 cm on the table at about 0.94 m is about fx * 0.1 / 0.94 px
    d = float(np.linalg.norm(uv[1] - uv[0]))
    assert 0.7 * rig.fx * 0.1 / 0.94 < d < 1.3 * rig.fx * 0.1 / 0.94


def test_outline_drawing_and_iou():
    img = np.zeros((100, 120, 3), np.uint8)
    poly = np.array([[10, 10], [60, 10], [60, 60], [10, 60]], float)
    out = S.draw_outline(img, poly)
    assert out.sum() > 0 and img.sum() == 0
    m = np.zeros((100, 120), bool)
    m[10:61, 10:61] = True
    assert S.outline_iou(poly, m) > 0.95
    assert S.outline_iou(poly, np.zeros_like(m)) == 0.0
    assert len(fs.outline(S.draw_start(1000).params)) > 10
