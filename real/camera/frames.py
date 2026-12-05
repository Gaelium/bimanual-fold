"""One raw stereo frame as the ZED Mini delivers it over UVC: a side-by-side image, left eye first.

Stereolabs' own OpenCV capture sample (zed-opencv-native, `python/zed_opencv_native.py`; SOURCES in sources.py) opens
the camera with `cv2.VideoCapture`, asks for twice the eye's width, and splits each frame in two halves along the width,
the left eye first. The service keeps frames in RGB (OpenCV reads BGR; the live source converts once), the channel order
decision 034's pipeline and renders use.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from real.depth.calibration import RESOLUTIONS


def sbs_size(mode: str) -> tuple[int, int]:
    """(width, height) of the side-by-side frame of a capture mode: twice the eye's width."""
    if mode not in RESOLUTIONS:
        raise ValueError(f"unknown mode {mode!r}; one of {sorted(RESOLUTIONS)}")
    _, w, h = RESOLUTIONS[mode]
    return 2 * w, h


def mode_of_sbs(width: int, height: int) -> str | None:
    """The capture mode whose side-by-side frame is width x height, else None."""
    for mode in RESOLUTIONS:
        if sbs_size(mode) == (int(width), int(height)):
            return mode
    return None


@dataclass(frozen=True)
class StereoFrame:
    """A raw side-by-side frame (unrectified on the live camera; already rectified in a render) and its capture times.

    mask: the cloth mask in the RECTIFIED left image, carried only by recordings of rendered pairs (spec 8: in sim the
    mask comes from the render); None on live frames."""

    index: int
    t_mono: float  # time.monotonic() when the frame was captured (live) or produced by the replay
    t_wall: float  # time.time() at the same moment
    sbs: np.ndarray  # (H, 2W, 3) uint8, RGB
    mask: np.ndarray | None = None  # (H, W) bool
    source_t_s: float | None = None  # a replayed frame's time in its recording (s from the first frame)

    def __post_init__(self) -> None:
        a = self.sbs
        if a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3 or a.shape[1] % 2:
            raise ValueError(f"a side-by-side frame is (H, 2W, 3) uint8, got {a.shape} {a.dtype}")
        if self.mask is not None and self.mask.shape != (a.shape[0], a.shape[1] // 2):
            raise ValueError(f"mask {self.mask.shape} does not match the eye {(a.shape[0], a.shape[1] // 2)}")

    @property
    def eye_size(self) -> tuple[int, int]:
        return self.sbs.shape[1] // 2, self.sbs.shape[0]

    @property
    def left(self) -> np.ndarray:
        return self.sbs[:, : self.sbs.shape[1] // 2]

    @property
    def right(self) -> np.ndarray:
        return self.sbs[:, self.sbs.shape[1] // 2:]


def side_by_side(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Left and right RGB images (H, W, 3) uint8 -> one (H, 2W, 3) frame, left first."""
    if left.shape != right.shape or left.ndim != 3 or left.dtype != np.uint8:
        raise ValueError("left and right must be (H, W, 3) uint8 of one shape")
    return np.ascontiguousarray(np.concatenate([left, right], axis=1))
