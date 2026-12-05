"""One frame through decision 034's frozen pipeline, and the arrays the service can send back.

    raw side-by-side -> split (left first) -> rectify with the unit's factory .conf (identity for a rendered pair)
    -> cloth mask in the rectified left image -> DepthPipeline.process (SGBM FROZEN, depth, heights, the grid)

The depth pipeline is used as merged (real/depth/pipeline.py: frozen matcher, grid, memory bound); nothing here changes
its output. What a client may ask for (`include`):

    grid        (2, ny, nx) float32: [mask, height (m)], the policy's input (spec 8)
    grid_aux    coverage float32, n_valid int32, filled uint8, seen uint8, each (ny, nx)
    raw         the side-by-side frame as captured, RGB uint8 (H, 2W, 3)
    left/right  the rectified images, RGB uint8 (H, W, 3)
    mask        the cloth mask in the rectified left image, uint8 0/1 (H, W)
    disparity   float32 px over the pipeline's crop (NaN invalid)
    depth       float32 m along the optical axis over the crop (NaN invalid)
    height_map  float32 m above the table (or the session's fitted plane) over the crop (NaN invalid)

Images (raw, left, right, mask) may be scaled down by 2, 4 or 8; the float maps never are. Every array is sized by the
capture mode or the grid, both constants of the session.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from real.camera.errors import BadRequest, CalibrationError, MaskUnavailable, PoseMissing
from real.camera.frames import StereoFrame
from real.depth.calibration import StereoCalibration, make_rectifier
from real.depth.geometry import CameraPose, TablePlane, backproject
from real.depth.grid import DEFAULT_GRID, GridObservation, GridSpec
from real.depth.pipeline import DepthPipeline
from real.depth.sgbm import FROZEN

INCLUDES = ("grid", "grid_aux", "raw", "left", "right", "mask", "disparity", "depth", "height_map")
IMAGE_INCLUDES = ("raw", "left", "right", "mask")
PIPELINE_INCLUDES = ("grid", "grid_aux", "disparity", "depth", "height_map")
MASK_INCLUDES = ("grid", "grid_aux", "mask")
SCALES = (1, 2, 4, 8)


@dataclass
class Observation:
    frame: StereoFrame
    arrays: dict[str, np.ndarray]
    timings_s: dict[str, float]
    roi: tuple[int, int, int, int] | None
    grid: GridObservation | None = None
    extra: dict = field(default_factory=dict)


def _scale(img: np.ndarray, s: int, nearest: bool = False) -> np.ndarray:
    if s == 1:
        return img
    h, w = img.shape[:2]
    return cv2.resize(img, (w // s, h // s), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)


class Processor:
    def __init__(self, calibration: StereoCalibration, pose: CameraPose | None, masker, *, grid: GridSpec = DEFAULT_GRID,
                 plane: TablePlane | None = None):
        self.calibration = calibration
        self.rectifier = make_rectifier(calibration)
        self.pose = pose
        self.masker = masker
        self.grid_spec = grid
        self.plane = plane
        self.pipeline = DepthPipeline(self.rectifier, pose, grid=grid, plane=plane) if pose is not None else None

    def precheck(self, include, next_has_mask: bool | None = None) -> None:
        """The errors a request can be refused with before a frame is taken (a replay's frame is not consumed).
        next_has_mask: whether the frame the source gives next carries a recorded mask (a step replay knows; None where
        the source cannot tell)."""
        if any(x in PIPELINE_INCLUDES for x in include) and self.pipeline is None:
            raise PoseMissing("no camera pose in the table frame: start the service with --camera-json (E3's camera.json) "
                              "or --pose nominal")
        if any(x in MASK_INCLUDES for x in include):
            if not getattr(self.masker, "ready", True):
                raise MaskUnavailable("background subtraction has no empty-table reference yet (op set_background)")
            if getattr(self.masker, "uses_frame_mask", False) and next_has_mask is False:
                raise MaskUnavailable("the next frame carries no recorded mask (only recordings of rendered pairs do)")

    def check_frame(self, frame: StereoFrame) -> None:
        if frame.eye_size != self.calibration.size:
            raise CalibrationError(f"frames of {frame.eye_size[0]}x{frame.eye_size[1]} per eye, calibration for "
                                   f"{self.calibration.mode} {self.calibration.size[0]}x{self.calibration.size[1]}")

    def rectified(self, frame: StereoFrame) -> tuple[np.ndarray, np.ndarray]:
        self.check_frame(frame)
        return self.rectifier.rectify(np.ascontiguousarray(frame.left), np.ascontiguousarray(frame.right))

    def process(self, frame: StereoFrame, include: tuple[str, ...] | list[str] = ("grid",), scale: int = 1) -> Observation:
        inc = tuple(dict.fromkeys(include))
        bad = [x for x in inc if x not in INCLUDES]
        if bad or not inc:
            raise BadRequest(f"include must name some of {INCLUDES}; got {list(include)}")
        if scale not in SCALES:
            raise BadRequest(f"scale must be one of {SCALES}")
        self.check_frame(frame)
        need_pipe = any(x in PIPELINE_INCLUDES for x in inc)
        if need_pipe and self.pipeline is None:
            raise PoseMissing("no camera pose in the table frame: start the service with --camera-json (E3's camera.json) "
                              "or --pose nominal")
        need_mask = any(x in MASK_INCLUDES for x in inc)
        t: dict[str, float] = {}
        arrays: dict[str, np.ndarray] = {}
        left_raw = np.ascontiguousarray(frame.left)
        right_raw = np.ascontiguousarray(frame.right)
        lr = rr = None
        if need_mask or "left" in inc or "right" in inc:
            t0 = time.perf_counter()
            lr, rr = self.rectifier.rectify(left_raw, right_raw)
            t["rectify_view"] = time.perf_counter() - t0
        mask = None
        roi = self.pipeline.grid_roi if self.pipeline is not None else None
        if need_mask:
            t0 = time.perf_counter()
            mask = self.masker(frame, lr, roi)
            t["mask"] = time.perf_counter() - t0
        res = None
        if need_pipe:
            m = mask if mask is not None else np.zeros(lr_shape(frame), bool)  # depth only: the grid is not sent
            res = self.pipeline.process(left_raw, right_raw, m)
            t.update({k: float(v) for k, v in res.timings_s.items() if k != "total"})
            g = res.grid
            if "grid" in inc:
                arrays["grid"] = g.channels()
            if "grid_aux" in inc:
                arrays["coverage"] = g.coverage.astype(np.float32)
                arrays["n_valid"] = g.n_valid.astype(np.int32)
                arrays["filled"] = g.filled.astype(np.uint8)
                arrays["seen"] = g.seen.astype(np.uint8)
            if "disparity" in inc:
                arrays["disparity"] = res.disparity.astype(np.float32)
            if "depth" in inc:
                arrays["depth"] = res.depth.astype(np.float32)
            if "height_map" in inc:
                t0 = time.perf_counter()
                z = res.depth
                valid = np.isfinite(z)
                P = backproject(np.where(valid, z, np.float32(1.0)), self.rectifier.K, self.pose, res.roi[:2])
                h = self.plane.height(P) if self.plane is not None else P[..., 2]
                arrays["height_map"] = np.where(valid, h, np.nan).astype(np.float32)
                t["height_map"] = time.perf_counter() - t0
        if "raw" in inc:
            arrays["raw"] = _scale(frame.sbs, scale)
        if "left" in inc:
            arrays["left"] = _scale(lr, scale)
        if "right" in inc:
            arrays["right"] = _scale(rr, scale)
        if "mask" in inc:
            arrays["mask"] = _scale(mask.astype(np.uint8), scale, nearest=True)
        t["process"] = sum(t.values())
        return Observation(frame, arrays, t, res.roi if res is not None else roi, res.grid if res is not None else None)

    def describe(self) -> dict:
        c = self.calibration
        out = {"mode": c.mode, "eye_size": list(c.size), "serial": c.serial, "calibration_source": c.source,
               "K_rect": self.rectifier.K.round(6).tolist(), "baseline_m": self.rectifier.baseline_m,
               "pose": None if self.pose is None else self.pose.to_dict(), "grid": self.grid_spec.to_dict(),
               "sgbm_digest": FROZEN.digest(), "mask": self.masker.describe(),
               "plane": None if self.plane is None else {"n": np.asarray(self.plane.n).tolist(), "d": self.plane.d}}
        if self.pipeline is not None:
            out["pipeline"] = self.pipeline.describe()
        return out


def lr_shape(frame: StereoFrame) -> tuple[int, int]:
    w, h = frame.eye_size
    return h, w
