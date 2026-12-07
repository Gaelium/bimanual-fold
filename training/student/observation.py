"""Spec 8's observation in simulation: the ZED Mini's stereo pair rendered with both arms parked, through decision 034's
frozen depth pipeline, into the two-channel grid the student reads; plus joint states and gripper feedback.

Spec 8, Observation: "One ZED Mini capture per step from the fixed camera, with both arms parked out of view, plus joint
states and gripper feedback. Policy input: a top-down grid aligned to the table, <= 6 mm per cell, covering the placement
zone, with two channels: cloth mask and height above the table. ... Sim: ... render ... the ZED Mini's intrinsics and a
stereo-pair mode, then run the same depth pipeline as the real camera (Phase E1); the mask comes from the render."

The path, one capture per step (the same as decision 046's replayed stream, real/loop/stream.py):

    cloth vertex state --(RigStereoRenderer.set_cloth, render)--> left, right RGB and the rendered cloth mask
      --(policy_input: StereoFrame, the camera service's Processor with RecordedMask: rectify, SGBM FROZEN, grid)-->
      grid (2, 136, 168): mask, height --(the episode's height scale and offset)--> LoopObservation

`policy_input` is the only route from a capture to what a policy sees, and it reads the capture's `left`, `right` and
`mask` only: the render's ground-truth depth never reaches the grid (a test pins it). The vertex state reaches the
policy only through the renderer (a test pins it with a renderer that ignores the state). The observation is the real
loop's own type (`real.loop.policy.LoopObservation`: step, grid, grid spec, frame metadata, joint readback, gripper
feedback), so a student trained here drops into the real loop unchanged (decision 046).

The arms: the renderer draws the rig's arms at their park keyframe (decision 034's renders), which is where the executor
leaves them before every observation (spec 8: "parks the arms and re-observes"). Joint states: the full-arm executor's
commanded joints at the observation (`FullArmEpisode.current_q7`, the stand-in for readback in sim); with floating
grippers, the park pose with the jaw open (`park_joints`). Gripper feedback: none in sim yet (decision 046's loop logs
the servo's reading, and spec 7's grasp check is a stub), so it is an empty mapping, as the real loop's
`LoopObservation.gripper` is when no reading is taken.

Randomization (spec 8: "camera pose error ..., depth and mask noise"; decision 036: "Phase D randomizes a height scale and
offset"), `ObsRandomization`, drawn once per episode except the mask edge, drawn per capture:
- the camera pose error: the camera is rendered moved from the pose the pipeline is given (the calibrated pose), so the
  grid is reprojected with a wrong pose, as a calibration error does;
- a height scale and offset on the grid's cloth cells (decision 036; decision 034 measured deep stacks reading about
  2.4 mm low);
- the mask's edge moved in or out by up to `mask_edge_px` pixels in the rectified left image before the grid is built.
The appearance (table, shirt, light, sensor) is decision 034's per-seed draw, and its camera pose variation is a
variation known to the pipeline (decision 034). **Every range in `ObsRandomization` is a PROPOSED design range
(UNVERIFIED), not frozen**: Phase D's data-generation item records them in its decision and freezes them before its first
collection run; nothing here has been collected with them. Spec 8 sets the camera pose error to "twice the calibration
residual" after the hardware phase; until then `pose_error_m` is twice E3's 3 mm camera residual bar (decision 035), a
stand-in for a residual not yet measured.

Memory: every buffer is sized by the image resolution (HD2K, decision 008) or the grid (decision 034), never by the state.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass

os.environ.setdefault("MUJOCO_GL", "cgl")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from real.camera.frames import StereoFrame, side_by_side  # noqa: E402
from real.camera.masks import RecordedMask  # noqa: E402
from real.camera.processor import Processor  # noqa: E402
from real.depth.calibration import ideal_calibration  # noqa: E402
from real.depth.grid import DEFAULT_GRID  # noqa: E402
from real.loop.policy import LoopObservation  # noqa: E402
from training.seeds import training_seed  # noqa: E402

OBS_STREAM = 8  # spawn key of the observation-randomization stream (spec 8), apart from the episode and appearance streams
GRID = DEFAULT_GRID  # decision 034's grid: 5 mm cells, x -0.42..0.42 m, y -0.34..0.34 m, (136, 168)
CAPTURE_KEYS = ("left", "right", "mask")  # what policy_input reads from a capture; nothing else
VISIBLE_TOL_M = 0.0015  # a point is seen by the left camera when no surface lies more than this in front of it (label)


@dataclass(frozen=True)
class ObsRandomization:
    """Spec 8's observation randomization; PROPOSED design ranges, UNVERIFIED (module docstring)."""

    height_scale: tuple[float, float] = (0.9, 1.1)
    height_offset_m: tuple[float, float] = (-0.003, 0.003)
    pose_error_m: float = 0.006  # each axis, uniform +-: twice E3's 3 mm camera residual bar (decision 035)
    pose_error_deg: float = 0.3  # each axis, uniform +-: 0.3 deg tilts the 0.94 m ray by about 4.9 mm on the table
    mask_edge_px: int = 2  # per capture, the mask's edge moved by k px, k uniform in [-n, n] (0.63 mm per px at 0.94 m)

    def draw(self, rng: np.random.Generator) -> "ObsDraw":
        return ObsDraw(float(rng.uniform(*self.height_scale)), float(rng.uniform(*self.height_offset_m)),
                       tuple(float(v) for v in rng.uniform(-self.pose_error_m, self.pose_error_m, 3)),
                       tuple(float(v) for v in rng.uniform(-self.pose_error_deg, self.pose_error_deg, 3)),
                       int(self.mask_edge_px))

    def to_dict(self) -> dict:
        return {**asdict(self), "status": "PROPOSED design ranges, UNVERIFIED; frozen by Phase D's data-generation item"}


@dataclass(frozen=True)
class ObsDraw:
    """One episode's draw (NOMINAL: no randomization)."""

    height_scale: float = 1.0
    height_offset_m: float = 0.0
    pose_error_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    pose_error_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    mask_edge_px: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


NOMINAL = ObsDraw()


def observation_rng(seed: object) -> np.random.Generator:
    """The observation-randomization stream of a training seed (rejects every reserved-range seed)."""
    s = training_seed(seed)
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(s, spawn_key=(OBS_STREAM,))))


def park_joints() -> dict[str, np.ndarray]:
    """The arms' joint states at an observation with floating grippers: decision 008's park pose, the jaw slide open
    (0 m), seven values per arm as `FullArmEpisode.current_q7` gives them."""
    from training.executor.scene import park_q

    return {s: np.r_[q, 0.0].astype(np.float64) for s, q in park_q().items()}


def cloth_uv(mesh) -> np.ndarray:
    """Texture coordinates of the cloth (real/stereo_render/cloth_logs.py's layout, as decision 046's stream uses)."""
    from real.stereo_render.cloth_logs import SHIRT_TEX_M
    from training.garment.mesh import BACK

    rest = np.asarray(mesh.rest, np.float64)
    c = 0.5 * (rest[:, :2].min(0) + rest[:, :2].max(0))
    uv = (rest[:, :2] - c) / SHIRT_TEX_M + 0.5
    uv[np.asarray(mesh.vertex_panel) == BACK, 0] += 0.5
    return uv.astype(np.float32)


# ---------------------------------------------------------------------------------------------------------------------
# The policy input: a capture through the frozen pipeline
# ---------------------------------------------------------------------------------------------------------------------

def move_mask_edge(mask: np.ndarray, k: int) -> np.ndarray:
    """Dilate (k > 0) or erode (k < 0) a boolean mask by |k| pixels (a 3 x 3 cross, |k| times); k = 0 returns it."""
    m = np.asarray(mask, bool)
    if k == 0:
        return m
    se = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    u8 = m.astype(np.uint8)
    out = cv2.dilate(u8, se, iterations=k) if k > 0 else cv2.erode(u8, se, iterations=-k)
    return out.astype(bool)


def randomize_heights(grid: np.ndarray, draw: ObsDraw, h_max_m: float = GRID.h_max_m) -> np.ndarray:
    """The episode's height scale and offset on the cloth cells, clipped to the grid's [0, h_max]; off the mask stays 0."""
    g = np.array(grid, dtype=np.float32, copy=True)
    if draw.height_scale == 1.0 and draw.height_offset_m == 0.0:
        return g
    on = g[0] >= GRID.mask_threshold
    g[1] = np.where(on, np.clip(g[1] * draw.height_scale + draw.height_offset_m, 0.0, h_max_m), 0.0).astype(np.float32)
    return g


def policy_input(capture: dict, processor: Processor, draw: ObsDraw, rng: np.random.Generator | None, step: int,
                 joints: dict, gripper: dict) -> LoopObservation:
    """The only route from a capture to a policy's input (module docstring). Reads capture["left"], ["right"] and
    ["mask"] (the rendered cloth mask, spec 8), nothing else; `rng` draws the capture's mask edge (None: no draw)."""
    k = int(rng.integers(-draw.mask_edge_px, draw.mask_edge_px + 1)) if (rng is not None and draw.mask_edge_px) else 0
    left, right, mask = (capture[key] for key in CAPTURE_KEYS)
    frame = StereoFrame(int(step), float(step), 0.0, side_by_side(left, right), move_mask_edge(mask, k))
    ob = processor.process(frame, ("grid",))
    grid = randomize_heights(ob.arrays["grid"], draw)
    meta = {"index": int(step), "source": "render", "mask_edge_px": k}
    return LoopObservation(int(step), grid, processor.grid_spec.to_dict(), meta,
                           {s: np.asarray(q, np.float64).copy() for s, q in joints.items()}, dict(gripper))


class SimCamera:
    """The fixed ZED Mini over the rig, in simulation, for one episode (one cloth topology, one appearance, one draw).

    `renderer_factory(triangles, uv, init_vertices)` builds the renderer (real.stereo_render.renderer.RigStereoRenderer
    by default; tests pass a fake)."""

    def __init__(self, triangles: np.ndarray, uv: np.ndarray, init_vertices: np.ndarray, appearance,
                 draw: ObsDraw = NOMINAL, rng: np.random.Generator | None = None, renderer_factory=None):
        if renderer_factory is None:
            from real.stereo_render.renderer import RigStereoRenderer as renderer_factory
        self.R = renderer_factory(np.asarray(triangles, np.int64), np.asarray(uv, np.float32), init_vertices)
        self.appearance, self.draw, self.rng = appearance, draw, rng
        known = self.R.rig0.perturbed(appearance.pose_dpos_m, appearance.pose_drot_deg)  # the pose the pipeline uses
        self.true_rig = known.perturbed(draw.pose_error_m, draw.pose_error_deg)  # where the rendered camera is
        self.known_rig = known
        self.R.set_camera(self.true_rig)
        self.R.set_appearance(appearance)
        self.R.set_step(None)
        calib = ideal_calibration("HD2K", known.fx, known.fx, known.cx, known.cy, known.baseline_m)
        self.processor = Processor(calib, known.pose, RecordedMask(), grid=GRID)
        self.n = 0
        self.last_capture: dict | None = None
        self.last_positions: np.ndarray | None = None

    def capture(self, positions: np.ndarray) -> dict:
        self.R.set_cloth(positions)
        noise = int(self.rng.integers(0, 2**31 - 1)) if self.rng is not None else int(self.appearance.seed) * 100 + self.n
        self.n += 1
        cap = self.R.render(noise_seed=noise)
        self.last_capture = cap
        self.last_positions = np.array(positions, dtype=np.float64, copy=True)
        return cap

    def keypoint_labels(self, vertex_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Policy 1's label for the last capture (privileged; a training target, never an input): the keypoint
        vertices' positions in the state that capture rendered (n, 3), and whether the camera that rendered it sees
        each one (`visible_from_camera` on the capture's depth, from the pose it was rendered at)."""
        if self.last_capture is None or self.last_positions is None:
            raise RuntimeError("no capture yet: a keypoint label belongs to a rendered observation")
        P = self.last_positions[np.asarray(vertex_ids, np.int64)]
        return P.copy(), visible_from_camera(P, self.last_capture["depth"], self.true_rig)

    def observe(self, positions: np.ndarray, step: int, joints: dict, gripper: dict | None = None) -> LoopObservation:
        return policy_input(self.capture(positions), self.processor, self.draw, self.rng, step, joints, gripper or {})

    def describe(self) -> dict:
        return {"appearance": self.appearance.to_dict(), "draw": self.draw.to_dict(),
                "pipeline": self.processor.describe(), "pose_given": self.known_rig.pose.to_dict(),
                "pose_rendered": self.true_rig.pose.to_dict()}

    def close(self) -> None:
        close = getattr(self.R, "close", None)
        if close is not None:
            close()

    def __enter__(self) -> "SimCamera":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ---------------------------------------------------------------------------------------------------------------------
# Labels (privileged; for training targets and reports, never for the policy's input)
# ---------------------------------------------------------------------------------------------------------------------

def keypoint_vertices(mesh) -> np.ndarray:
    """The vertex of each of `flat_shirt.FOLD_KEYPOINTS`, in that order (policy 1's keypoints, spec 8): its front
    vertex, else its back one (the collar's back point has only a back vertex)."""
    from training.garment.flat_shirt import FOLD_KEYPOINTS

    ids = []
    for name in FOLD_KEYPOINTS:
        v = mesh.keypoints[name]
        ids.append(v["front"] if v.get("front") is not None else v["back"])
    if any(i is None for i in ids):
        raise ValueError(f"a keypoint has no vertex: {dict(zip(FOLD_KEYPOINTS, ids))}")
    return np.asarray(ids, np.int64)


def visible_from_camera(points: np.ndarray, depth: np.ndarray, rig) -> np.ndarray:
    """For table-frame points (n, 3): True where the left camera sees the point itself, i.e. its depth along the optical
    axis is within VISIBLE_TOL_M of the rendered depth at its pixel (no other surface in front of it). A label: it reads
    the render's ground-truth depth, which `policy_input` never does. Points outside the image are not visible."""
    P = np.atleast_2d(np.asarray(points, float))
    u, v, z = rig.pose.project(P, rig.K)
    h, w = depth.shape
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    inside = (z > 0) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    out = np.zeros(len(P), bool)
    idx = np.flatnonzero(inside)
    out[idx] = z[idx] <= depth[vi[idx], ui[idx]] + VISIBLE_TOL_M
    return out
