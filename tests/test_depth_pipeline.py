"""The depth pipeline's memory bound (real/depth/pipeline.py, sgbm.py; decision 034).

The frozen matcher (MODE_HH) allocates buffers of about 4 x W x H x numDisparities bytes, and numDisparities comes from
the camera pose. A pose that puts the camera too close to the table (a bad or mis-scaled calibration) must be rejected
when the pipeline is built, never clipped (that would silently change the frozen pipeline's output) and never allocated.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from real.depth import sgbm
from real.depth.calibration import ideal_calibration, make_rectifier
from real.depth.geometry import CameraPose
from real.depth.pipeline import DepthPipeline
from real.stereo_render import renderer as rr

HD2K_W, HD2K_H = 2208, 1242


@pytest.fixture(scope="module")
def rig_and_rectifier():
    rig = rr.nominal_rig()
    return rig, make_rectifier(ideal_calibration("HD2K", rig.fx, rig.fx, rig.cx, rig.cy, rig.baseline_m))


def at_height(pose: CameraPose, height_m: float) -> CameraPose:
    return CameraPose(np.asarray(pose.R), np.array([pose.t[0], pose.t[1], height_m]))


def test_the_disparity_bound_is_a_constant_that_caps_the_matchers_buffer() -> None:
    assert sgbm.MAX_NUM_DISPARITIES == 128
    # MODE_HH's cost and path buffers on the whole HD2K image at the bound: about 1.4 GB, under memguard's 6 GB per process
    assert 4 * HD2K_W * HD2K_H * sgbm.MAX_NUM_DISPARITIES < 1.5e9
    assert sgbm.FROZEN.matcher(0, sgbm.MAX_NUM_DISPARITIES).getNumDisparities() == sgbm.MAX_NUM_DISPARITIES
    with pytest.raises(ValueError, match="numDisparities"):
        sgbm.FROZEN.matcher(0, sgbm.MAX_NUM_DISPARITIES + 16)


def test_compute_disparity_refuses_an_unbounded_range_before_matching() -> None:
    a = np.zeros((32, 64), np.uint8)
    with pytest.raises(ValueError, match="numDisparities"):
        sgbm.compute_disparity(a, a, sgbm.FROZEN, 0, 1472)


@pytest.mark.parametrize("height_m", [0.25, 0.2, 0.42])
def test_a_camera_too_close_to_the_table_is_rejected_when_the_pipeline_is_built(rig_and_rectifier, height_m) -> None:
    """0.25 m asks for 608 disparities (about 6.7 GB in MODE_HH), 0.2 m for 1472; 0.42 m for 144, just over the bound."""
    rig, rect = rig_and_rectifier
    with pytest.raises(ValueError, match="disparities"):
        DepthPipeline(rect, at_height(rig.pose, height_m))


def test_the_rig_poses_still_construct_with_the_runs_ranges(rig_and_rectifier) -> None:
    rig, rect = rig_and_rectifier
    p = DepthPipeline(rect, rig.pose)
    assert (p.min_disparity, p.num_disparities) == (95, 32)  # the nominal pose (decision 008: 0.94 m)
    nums = []
    for dp in itertools.product((-0.01, 0.01), repeat=3):  # decision 008's mounting tolerance, the renders' pose range
        for dr in itertools.product((-1.0, 1.0), repeat=3):
            q = DepthPipeline(rect, rig.perturbed(dp, dr).pose)
            nums.append(q.num_disparities)
    assert set(nums) == {32}  # every pose of the E1 runs (tuning and evaluation seeds) also asks for 32
    for h in (0.6, 0.94, 1.5):  # a rig moved well away from 0.94 m still builds
        assert DepthPipeline(rect, at_height(rig.pose, h)).num_disparities <= sgbm.MAX_NUM_DISPARITIES
