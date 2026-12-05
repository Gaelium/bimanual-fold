"""The cloth mask in the rectified left image, the grid's first channel (spec 8).

Spec 8: "Real: mask from the left RGB image (background subtraction against an empty-table capture; a segmentation model
only if needed) ... Sim: ... the mask comes from the render."

- RecordedMask: the mask a recording of rendered pairs carries (the render's segmentation; spec 8's sim mask).
- BackgroundSubtraction: spec 8's real method. A reference is the per-pixel median of one or more rectified left images
  of the empty table. A pixel is cloth when its colour differs from the reference by more than `threshold` in OpenCV's
  8-bit CIE L*a*b* (L scaled to 0..255, a and b offset by 128), then an opening and a closing remove specks and fill
  pinholes, and connected parts smaller than `min_area_px` are dropped.

The background-subtraction defaults (DEFAULTS) are UNVERIFIED design values, chosen only so that decision 034's
appearance rule (a shirt at least 0.15 in luminance from the table, about 38 grey levels) clears the threshold with
margin. Real lighting, shadows next to a folded stack, a shirt close to the table's colour and the camera's auto exposure
are not modelled; the hardware phase's Measure session (empty surface, flat and folded shirt captures) sets them, and
Phase D's mask-noise randomization (spec 8) covers the error. Neither is done here.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from real.camera.errors import MaskUnavailable
from real.camera.frames import StereoFrame

DEFAULTS = {"threshold": 25.0, "open_px": 3, "close_px": 7, "min_area_px": 400}  # UNVERIFIED design values
MAX_REFERENCE_FRAMES = 9


class RecordedMask:
    name = "recorded"
    uses_frame_mask = True  # Processor.precheck asks the source whether the next frame has one

    def __call__(self, frame: StereoFrame, left_rect: np.ndarray, roi: tuple[int, int, int, int] | None = None) -> np.ndarray:
        if frame.mask is None:
            raise MaskUnavailable("this frame carries no recorded mask (only recordings of rendered pairs do)")
        return np.asarray(frame.mask, bool)

    def describe(self) -> dict:
        return {"name": self.name, "source": "the render's segmentation, carried by the recording (spec 8, sim)"}


@dataclass
class BackgroundSubtraction:
    threshold: float = DEFAULTS["threshold"]
    open_px: int = DEFAULTS["open_px"]
    close_px: int = DEFAULTS["close_px"]
    min_area_px: int = DEFAULTS["min_area_px"]
    name: str = "background"

    def __post_init__(self) -> None:
        self._ref: np.ndarray | None = None  # (H, W, 3) float32 Lab
        self._ref_rgb: np.ndarray | None = None  # (H, W, 3) uint8 RGB, the median itself (a trial log keeps it)
        self.reference_frames = 0
        self.reference_source: str | None = None

    @property
    def ready(self) -> bool:
        return self._ref is not None

    @property
    def reference_rgb(self) -> np.ndarray | None:
        """The reference as a rectified left RGB image (the per-pixel median), or None before one is set."""
        return self._ref_rgb

    def set_reference(self, images: list[np.ndarray], *, source: str = "set_background",
                      frames: int | None = None) -> None:
        """Rectified left RGB images of the empty table (one or more; the per-pixel median is kept). `source` says where
        they came from; `frames` overrides the count when one stored median stands for several frames (a trial log's)."""
        if not 1 <= len(images) <= MAX_REFERENCE_FRAMES:
            raise ValueError(f"need 1 to {MAX_REFERENCE_FRAMES} images")
        shape = images[0].shape
        if any(im.shape != shape or im.dtype != np.uint8 or im.ndim != 3 for im in images):
            raise ValueError("reference images must share one shape and be uint8 RGB")
        if len(images) == 1:
            med = images[0]
        else:  # the median in bands of rows, so the float64 temporaries stay small (memory rule)
            stack = np.stack(images)
            med = np.empty(shape, np.uint8)
            for r0 in range(0, shape[0], 64):
                med[r0:r0 + 64] = np.median(stack[:, r0:r0 + 64], axis=0)
        self._ref_rgb = np.array(med, np.uint8, copy=True)
        self._ref = cv2.cvtColor(self._ref_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        self.reference_frames = len(images) if frames is None else int(frames)
        self.reference_source = str(source)

    def __call__(self, frame: StereoFrame, left_rect: np.ndarray, roi: tuple[int, int, int, int] | None = None) -> np.ndarray:
        """Mask (H, W) bool of a rectified left RGB image; outside `roi` (u0, v0, u1, v1) it is False."""
        if self._ref is None:
            raise MaskUnavailable("background subtraction has no empty-table reference yet (op set_background)")
        if left_rect.shape != self._ref.shape:
            raise MaskUnavailable(f"reference {self._ref.shape[:2]} and image {left_rect.shape[:2]} differ in size")
        h, w = left_rect.shape[:2]
        u0, v0, u1, v1 = roi if roi is not None else (0, 0, w, h)
        lab = cv2.cvtColor(np.ascontiguousarray(left_rect[v0:v1, u0:u1]), cv2.COLOR_RGB2LAB).astype(np.float32)
        d = np.linalg.norm(lab - self._ref[v0:v1, u0:u1], axis=2)
        m = (d > self.threshold).astype(np.uint8)
        if self.open_px > 1:
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.open_px,) * 2))
        if self.close_px > 1:
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.close_px,) * 2))
        if self.min_area_px > 0:
            n, lab_img, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            keep = np.zeros(n, bool)
            keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= self.min_area_px
            m = keep[lab_img].astype(np.uint8)
        out = np.zeros((h, w), bool)
        out[v0:v1, u0:u1] = m > 0
        return out

    def describe(self) -> dict:
        return {"name": self.name, "threshold_lab8": self.threshold, "open_px": self.open_px, "close_px": self.close_px,
                "min_area_px": self.min_area_px, "reference_frames": self.reference_frames,
                "reference_source": self.reference_source,
                "status": "UNVERIFIED design defaults (masks.py); set in the hardware phase"}
