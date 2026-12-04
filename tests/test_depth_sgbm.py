"""SGBM wrapper, sub-pixel options and disparity range (real/depth/sgbm.py; decision 034), on synthetic pairs."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from real.depth import sgbm

SS = 8  # texture supersampling: shifts in 1/8 px are exact


def pair(frac_eighths: int, d_int: int = 40, h: int = 200, w: int = 360, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A fronto-parallel textured pair with disparity d_int + frac_eighths / 8 px, area-averaged from 8x."""
    rng = np.random.default_rng(seed)
    base = cv2.resize(rng.random((h // 2, (w + 2 * d_int) // 2)).astype(np.float32), ((w + 2 * d_int) * SS, h * SS),
                      interpolation=cv2.INTER_CUBIC)
    shift = d_int * SS + frac_eighths
    L = base[:, 0:w * SS]
    R = base[:, shift:shift + w * SS]  # R(x) = L(x + d): the right image sees each point d px further left
    down = lambda a: cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)  # noqa: E731
    to8 = lambda a: np.clip(40 + 175 * (a - base.min()) / (base.max() - base.min()), 0, 255).astype(np.uint8)  # noqa: E731
    return to8(down(L)), to8(down(R))


def median_error(params: sgbm.SGBMParams, frac: int) -> float:
    L, R = pair(frac)
    d = sgbm.compute_disparity(L, R, params, 32, 32)
    core = d[20:-20, 100:-20]
    v = core[np.isfinite(core)]
    assert v.size > 0.8 * core.size
    return float(np.median(v) - (40 + frac / 8))


def test_params_validate_and_build_a_matcher() -> None:
    with pytest.raises(ValueError):
        sgbm.SGBMParams(block_size=4)
    with pytest.raises(ValueError):
        sgbm.SGBMParams(shifts=3)
    with pytest.raises(ValueError):
        sgbm.SGBMParams(mode="nope")
    with pytest.raises(ValueError):
        sgbm.BASELINE.matcher(0, 20)
    m = sgbm.SGBMParams(block_size=7, colour=True).matcher(16, 32)
    assert m.getP1() == 8 * 3 * 49 and m.getP2() == 32 * 3 * 49


def test_disparity_range_covers_the_depths() -> None:
    lo, n = sgbm.disparity_range(1492.0, 0.063, 0.79, 0.96, 2.0)
    assert n % 16 == 0
    assert lo <= 1492 * 0.063 / 0.96 - 2 and lo + n >= 1492 * 0.063 / 0.79 + 2


def test_invalid_pixels_are_nan() -> None:
    """OpenCV marks pixels it cannot match ((minDisparity - 1) * 16); the wrapper turns them into NaN. The left border,
    where no disparity in range has a partner in the right image, is always invalid."""
    L, R = pair(0)
    for p in (sgbm.BASELINE, sgbm.BASELINE.with_(shifts=4)):
        d = sgbm.compute_disparity(L, R, p, 32, 32)
        assert np.isnan(d[:, :40]).all()
        assert np.isfinite(d[:, 120:]).mean() > 0.9


def test_shift_averaging_cuts_pixel_locking() -> None:
    """Plain SGBM is biased toward whole pixels between them (decision 008); four shifted passes cancel most of it."""
    fracs = (2, 3, 4, 5, 6)
    plain = max(abs(median_error(sgbm.BASELINE, f)) for f in fracs)
    four = max(abs(median_error(sgbm.BASELINE.with_(shifts=4), f)) for f in fracs)
    assert plain > 0.08
    assert four < 0.5 * plain and four < 0.08


def test_frozen_matcher_cuts_pixel_locking() -> None:
    """Decision 034 credits the frozen matcher (four shifts, MODE_HH) with cutting the synthetic locking from 0.31 px to
    0.06 px; this pins that for FROZEN itself, not only for the MODE_SGBM variant above."""
    fracs = (2, 3, 4, 5, 6)
    plain = max(abs(median_error(sgbm.BASELINE, f)) for f in fracs)
    frozen = max(abs(median_error(sgbm.FROZEN, f)) for f in fracs)
    assert sgbm.FROZEN.shifts == 4 and sgbm.FROZEN.mode == "HH"
    assert plain > 0.25
    assert frozen < 0.25 * plain and frozen < 0.08


def test_lk_refinement_cuts_bias_on_texture() -> None:
    fracs = (2, 3, 5, 6)
    plain = max(abs(median_error(sgbm.BASELINE, f)) for f in fracs)
    lk = max(abs(median_error(sgbm.BASELINE.with_(refine="lk", refine_min_grad=0.5), f)) for f in fracs)
    assert lk < 0.5 * plain


def test_shift_right_moves_content_right() -> None:
    img = np.zeros((4, 10), np.float32)
    img[:, 4] = 1.0
    out = sgbm.shift_right(img, 1.0)
    assert out[0, 5] == pytest.approx(1.0) and out[0, 4] == pytest.approx(0.0)
