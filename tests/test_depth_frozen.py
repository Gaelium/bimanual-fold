"""The frozen depth pipeline (decision 034). Changing any value here needs a new decision record (spec 3: the depth
pipeline is frozen once set; the one planned change is the hardware-phase refit)."""

from __future__ import annotations

from real.depth import pipeline, sgbm
from real.depth.grid import DEFAULT_GRID

# Chosen by run 20261204-093848-E-depth-tune (16 training seeds, 20 candidates; decision 034's rule).
FROZEN_PARAMS = {
    "block_size": 5,
    "p1_factor": 8,
    "p2_factor": 32,
    "mode": "HH",
    "uniqueness_ratio": 10,
    "speckle_window": 100,
    "speckle_range": 2,
    "disp12_max_diff": 1,
    "pre_filter_cap": 0,
    "colour": False,
    "shifts": 4,
    "refine": "none",
    "refine_window": 9,
    "refine_iterations": 2,
    "refine_min_grad": 2.0,
}
FROZEN_DIGEST = "c40d351001c398fcc4e754c26c0bb9d0963a6e90a61657743a344d263c4f10e2"


def test_frozen_matcher_is_decision_034s() -> None:
    assert sgbm.FROZEN.to_dict() == FROZEN_PARAMS
    assert sgbm.FROZEN.digest() == FROZEN_DIGEST


def test_the_pipeline_defaults_to_the_frozen_matcher() -> None:
    assert pipeline.DepthPipeline.__dataclass_fields__["params"].default == sgbm.FROZEN


def test_frozen_grid_and_disparity_bounds() -> None:
    assert DEFAULT_GRID.to_dict() == {"cell_m": 0.005, "x_min": -0.42, "x_max": 0.42, "y_min": -0.34, "y_max": 0.34,
                                      "h_max_m": 0.15, "mask_threshold": 0.5, "height_outside_mask": "zero",
                                      "fill_passes": 12, "shape": [136, 168]}
    assert (pipeline.H_LO_M, pipeline.H_HI_M, pipeline.DISPARITY_MARGIN_PX, pipeline.CROP_MARGIN_PX) == (-0.02, 0.15, 2.0, 16)
