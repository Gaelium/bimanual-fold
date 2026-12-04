"""OpenCV SGBM on a rectified pair, with an optional sub-pixel refinement (spec 9 E1; decision 034).

Spec 9 E1: "Depth from OpenCV SGBM as the baseline." Decision 008 found SGBM's sub-pixel interpolation biased toward
whole pixels on noise-free renders ("pixel locking": up to +-0.25 px, a 2.13 mm plane residual at HD2K) and listed "SGBM's
other sub-pixel settings and post-filters" to try first. Two are implemented, both OpenCV and NumPy only:

- `shifts=k` (1, 2 or 4): run SGBM k times, the right image moved right by j/k px (j = 0..k-1, bilinear), add j/k back
  to each result and average the valid values per pixel. Pixel locking is periodic in the true disparity's fractional
  part, so shifting the match by 1/2 (or by 1/4, 1/2, 3/4) puts the passes at opposite phases of that error and the
  mean cancels its first (and second) harmonic. Cost: k SGBM passes. Where only some passes are valid, the mean is over
  those, so the cancellation there is partial. Requiring all k passes, or flagging such pixels, is a candidate for the
  hardware-phase refit only (decision 034); FROZEN keeps this rule.
- `refine="lk"`: after SGBM, each pixel's
disparity is moved by the least-squares shift that best aligns a `refine_window` square of the left image with the right
image warped by the current disparities (one Lucas-Kanade step along x, `refine_iterations` times):

    delta = sum(g e) / sum(g^2),  e = R(x - d) - L(x),  g = dR/dx (x - d)

over the window, applied only where sum(g^2) >= window^2 refine_min_grad^2 (enough texture), and clipped to +-0.5 px.
SGBM's own invalid pixels stay invalid (with shifts, a pixel is invalid only if every pass marks it so).

The parameters are FROZEN once chosen (spec 3: the depth pipeline is frozen once set; the one planned change is the
hardware-phase refit, with its own decision record). `FROZEN` below is decision 034's choice, made on a tuning set of
training-range seeds (real/depth/e1_sim.py) and pinned by tests/test_depth_frozen.py.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace

import cv2
import numpy as np

MODES = {"SGBM": cv2.STEREO_SGBM_MODE_SGBM, "HH": cv2.STEREO_SGBM_MODE_HH, "SGBM_3WAY": cv2.STEREO_SGBM_MODE_SGBM_3WAY,
         "HH4": cv2.STEREO_SGBM_MODE_HH4}

# Memory bound (decision 034). OpenCV documents MODE_HH as using O(W x H x numDisparities) bytes; our estimate, not
# measured by allocation, is 4 x W x H x numDisparities (2-byte cost and path buffers). The pipeline takes numDisparities
# from the camera pose. 128 allows about 1.4 GB on the whole HD2K image; the rig at 0.94 m needs 32 (every pose of the E1
# runs, within +-10 mm / +-1 deg), and a camera 0.45 m above the table needs 128. A range above the bound (a bad or
# mis-scaled pose) is refused, never clipped: clipping would silently change the frozen output.
MAX_NUM_DISPARITIES = 128


@dataclass(frozen=True)
class SGBMParams:
    block_size: int = 5
    p1_factor: int = 8  # P1 = p1_factor * channels * block^2 (OpenCV's documented recipe uses 8 and 32)
    p2_factor: int = 32
    mode: str = "SGBM"
    uniqueness_ratio: int = 10
    speckle_window: int = 100
    speckle_range: int = 2
    disp12_max_diff: int = 1
    pre_filter_cap: int = 0
    colour: bool = False  # match on RGB (3 channels) instead of grey
    shifts: int = 1  # 1, 2 or 4 SGBM passes at right-image shifts of j / shifts px, averaged (module docstring)
    refine: str = "none"  # "none" | "lk"
    refine_window: int = 9
    refine_iterations: int = 2
    refine_min_grad: float = 2.0  # grey levels per pixel

    def __post_init__(self) -> None:
        if self.block_size < 1 or self.block_size % 2 == 0:
            raise ValueError("block_size must be odd")
        if self.mode not in MODES:
            raise ValueError(f"mode is one of {sorted(MODES)}")
        if self.shifts not in (1, 2, 4):
            raise ValueError("shifts is 1, 2 or 4")
        if self.refine not in ("none", "lk"):
            raise ValueError("refine is 'none' or 'lk'")
        if self.refine_window < 3 or self.refine_window % 2 == 0:
            raise ValueError("refine_window must be odd and >= 3")

    def matcher(self, min_disparity: int, num_disparities: int) -> cv2.StereoSGBM:
        if num_disparities <= 0 or num_disparities % 16:
            raise ValueError("numDisparities must be a positive multiple of 16 (OpenCV)")
        if num_disparities > MAX_NUM_DISPARITIES:
            raise ValueError(f"numDisparities {num_disparities} exceeds the memory bound MAX_NUM_DISPARITIES = "
                             f"{MAX_NUM_DISPARITIES}")
        cn = 3 if self.colour else 1
        b2 = self.block_size * self.block_size
        return cv2.StereoSGBM.create(minDisparity=int(min_disparity), numDisparities=int(num_disparities),
                                     blockSize=self.block_size, P1=self.p1_factor * cn * b2, P2=self.p2_factor * cn * b2,
                                     disp12MaxDiff=self.disp12_max_diff, preFilterCap=self.pre_filter_cap,
                                     uniquenessRatio=self.uniqueness_ratio, speckleWindowSize=self.speckle_window,
                                     speckleRange=self.speckle_range, mode=MODES[self.mode])

    def to_dict(self) -> dict:
        return asdict(self)

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()

    def with_(self, **kw) -> "SGBMParams":
        return replace(self, **kw)


BASELINE = SGBMParams()  # decision 008's camera-study matcher (block 5, P1 8 b^2, P2 32 b^2, uniqueness 10, speckle 100/2)

# Decision 034: chosen by run 20261204-093848-E-depth-tune (16 training seeds, 20 candidates): four shifted passes of
# OpenCV's full two-pass SGBM (MODE_HH), decision 008's other values. Pinned by tests/test_depth_frozen.py; never
# edit outside a decision record.
FROZEN = BASELINE.with_(mode="HH", shifts=4)


def disparity_range(fx: float, baseline_m: float, z_near: float, z_far: float, margin_px: float) -> tuple[int, int]:
    """(minDisparity, numDisparities) covering depths z_near..z_far plus margin_px either side; a multiple of 16."""
    if not 0 < z_near < z_far:
        raise ValueError("need 0 < z_near < z_far")
    d_lo = fx * baseline_m / z_far - margin_px
    d_hi = fx * baseline_m / z_near + margin_px
    min_d = int(math.floor(d_lo))
    num = int(math.ceil((d_hi - min_d) / 16.0)) * 16
    return min_d, max(num, 16)


def _grey(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img


def refine_lk(left: np.ndarray, right: np.ndarray, disp: np.ndarray, window: int, iterations: int,
              min_grad: float) -> np.ndarray:
    """Sub-pixel refinement of a disparity map (module docstring). left, right: grey (h, w); disp float32 with NaN."""
    L = _grey(left).astype(np.float32)
    R = _grey(right).astype(np.float32)
    h, w = L.shape
    gx = cv2.Sobel(R, cv2.CV_32F, 1, 0, ksize=3, scale=1.0 / 8.0)
    valid = np.isfinite(disp)
    vf = valid.astype(np.float32)
    d = np.where(valid, disp, 0.0).astype(np.float32)
    u = np.broadcast_to(np.arange(w, dtype=np.float32)[None, :], (h, w))
    v = np.broadcast_to(np.arange(h, dtype=np.float32)[:, None], (h, w)).copy()
    ksize = (int(window), int(window))
    min_den = float(window * window) * float(min_grad) ** 2
    for _ in range(int(iterations)):
        mx = (u - d).astype(np.float32)
        Rw = cv2.remap(R, mx, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        Gw = cv2.remap(gx, mx, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        g = Gw * vf
        e = (Rw - L) * vf
        num = cv2.boxFilter(g * e, -1, ksize, normalize=False, borderType=cv2.BORDER_CONSTANT)
        den = cv2.boxFilter(g * g, -1, ksize, normalize=False, borderType=cv2.BORDER_CONSTANT)
        ok = valid & (den >= min_den)
        delta = np.zeros_like(d)
        np.divide(num, den, out=delta, where=ok)
        d += np.clip(delta, -0.5, 0.5)
    return np.where(valid, d, np.nan).astype(np.float32)


def shift_right(img: np.ndarray, dx: float) -> np.ndarray:
    """img moved right by dx px (bilinear; dst(x) = src(x - dx)), edges replicated."""
    M = np.float32([[1.0, 0.0, dx], [0.0, 1.0, 0.0]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def compute_disparity(left: np.ndarray, right: np.ndarray, params: SGBMParams, min_disparity: int,
                      num_disparities: int) -> np.ndarray:
    """Disparity (px, float32) of the left image of a rectified pair; NaN where SGBM marks it invalid."""
    a, b = (left, right) if params.colour else (_grey(left), _grey(right))
    matcher = params.matcher(min_disparity, num_disparities)
    acc = np.zeros(a.shape[:2], np.float32)
    cnt = np.zeros(a.shape[:2], np.float32)
    for j in range(params.shifts):
        dx = j / params.shifts
        raw = matcher.compute(a, b if j == 0 else shift_right(b, dx))
        ok = raw >= (min_disparity * 16)  # OpenCV writes (minDisparity - 1) * 16 at invalid pixels
        acc += np.where(ok, raw.astype(np.float32) / 16.0 + np.float32(dx), 0.0)
        cnt += ok
    disp = np.full(a.shape[:2], np.nan, np.float32)
    np.divide(acc, cnt, out=disp, where=cnt > 0)
    if params.refine == "lk":
        disp = refine_lk(left, right, disp, params.refine_window, params.refine_iterations, params.refine_min_grad)
    return disp
