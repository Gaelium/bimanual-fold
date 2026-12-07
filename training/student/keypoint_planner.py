"""Policy 1's planner: the expert's planning code run on the observation grid and predicted keypoints (spec 8, policy 1;
decision 042 option 6, decision 047 answer 3).

Spec 8: "Keypoint detector + planner: a network predicts keypoints and their visibility from the grid; the expert's
planning code runs on the predicted keypoints." Expert v1 (decision 042) plans from the whole vertex array, which Connor
accepted on 7 Dec 2026 (decision 047), so its code cannot run on keypoints unchanged; decision 042's option 6 lists what
an adapter must supply from the grid instead. This module is that adapter, built on the expert's own `Planner` (the
same fold sequence, redo, re-check and correction logic, the same line geometry and arm assignment), with:

- **the start frame** from the first observation's predicted keypoints: a weighted 2-D similarity fit (Umeyama) of the
  target shirt's flat keypoints (`flat_shirt.keypoints(randomize.target_params())`) to the predicted ones, weighted by
  their predicted visibility, gives the shirt's pose (x, y, yaw) and its size scale; the shirt's parameters are the
  target's scaled by it. The frame is held over the episode (decision 042: "the start frame: the shirt's pose in the
  first observation ..., held over the episode"), and the flat footprint is the fitted shirt's outline in place of the
  rest shape;
- **the cloth** as the grid's mask cells (their centres, at their heights) in place of the vertices: the grasps are the
  mask cells farthest past each fold line toward each end (`planner.support_grasps` on cells), a fold's residual is the
  share of mask cells past its line, and spec 1's IoU and the cloth past each target edge are read from the mask's
  footprint (`GridFrame.metric`, `GridFrame.extra_by_edge`). The mask is the top layer seen from above, so the residual
  threshold (`PlannerConfig.redo_fraction`, the expert's 2% of vertices) is a share of a different quantity: it is
  **not chosen** here and has to be chosen again on development runs (decision 042 says so);
- **the observation** only: `act(LoopObservation)`, the real loop's interface; nothing privileged.

What is built and what is not: the adapter is complete code and is tested on synthetic grids (rasterised flat shirts):
the frame fit recovers a known pose and size, and on a flat shirt its first grasps are the sleeve end and the hem corner
the expert takes. It has **not** been run on cloth episodes, developed or tuned: that needs development runs of policy 1
with a trained keypoint network, which come after the expert's >= 90% gate (spec 8). Whether policy 1 is trained at all
is not decided here (decision 047: "it is built when policy 1 is trained, if it is"; spec 8: "train both, compare").
"""

from __future__ import annotations

import math

import numpy as np

from real.depth.grid import DEFAULT_GRID, GridSpec
from real.loop.policy import LoopObservation
from training.eval import fold_metric
from training.expert.planner import EDGES, Planner, PlannerConfig, fold_lines, sequence_folds
from training.expert.primitive import Action
from training.garment import flat_shirt as fs
from training.garment import randomize as rz

KEYPOINTS = tuple(fs.FOLD_KEYPOINTS)
RASTER_M = 0.0025  # the footprint raster in the shirt frame (half a grid cell)
MIN_VISIBLE = 0.5


def umeyama_2d(src: np.ndarray, dst: np.ndarray, w: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Weighted similarity dst ~ s R(theta) src + t; returns (s, theta, t)."""
    w = np.asarray(w, float)
    w = w / w.sum()
    ms, md = (w[:, None] * src).sum(0), (w[:, None] * dst).sum(0)
    a, b = src - ms, dst - md
    cov = (w[:, None, None] * (b[:, :, None] * a[:, None, :])).sum(0)
    var = float((w * (a ** 2).sum(1)).sum())
    theta = math.atan2(cov[1, 0] - cov[0, 1], cov[0, 0] + cov[1, 1])
    c, s_ = math.cos(theta), math.sin(theta)
    R = np.array([[c, -s_], [s_, c]])
    scale = float(np.trace(R.T @ cov) / var) if var > 0 else 1.0
    return scale, theta, md - scale * R @ ms


def fit_frame(keypoints: dict[str, np.ndarray], visibility: dict[str, float] | None = None,
              base: fs.ShirtParams | None = None) -> tuple[fold_metric.Pose2D, fs.ShirtParams, dict]:
    """The shirt's pose and size from predicted keypoints (table frame); visibility weights the fit (keypoints under
    MIN_VISIBLE count at 0.05, or all count when fewer than three are visible)."""
    base = base or rz.target_params()
    canon = fs.keypoints(base)
    names = [n for n in KEYPOINTS if n in keypoints and n in canon]
    if len(names) < 3:
        raise ValueError(f"need at least three keypoints, got {names}")
    src = np.array([canon[n] for n in names], float)
    dst = np.array([np.asarray(keypoints[n], float)[:2] for n in names])
    vis = np.array([1.0 if visibility is None else float(visibility.get(n, 1.0)) for n in names])
    w = np.where(vis >= MIN_VISIBLE, 1.0, 0.05) if (vis >= MIN_VISIBLE).sum() >= 3 else np.ones(len(names))
    s, theta, t = umeyama_2d(src, dst, w)
    if not (math.isfinite(s) and 0.5 < s < 2.0):
        raise ValueError(f"keypoint fit gave a size scale of {s}")
    params = base.scaled(s)
    resid = dst - (s * np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]]) @ src.T).T - t
    return fold_metric.Pose2D(float(t[0]), float(t[1]), float(theta)), params, {
        "scale": s, "rms_m": float(np.sqrt((resid ** 2).sum(1).mean())), "used": names, "weights": w.tolist()}


class GridFrame:
    """Decision 042's Frame interface (lines, rect, to_shirt, to_world, metric, extra_by_edge) from a fitted pose and
    size instead of the privileged start pose and rest shape."""

    def __init__(self, pose: fold_metric.Pose2D, params: fs.ShirtParams, grid: GridSpec = DEFAULT_GRID):
        self.pose, self.params, self.grid = pose, params, grid
        self.lines = fold_lines(params)
        self.rect = fs.target_rect(params)
        self.flat_area = fs.polygon_area(fs.outline(params))
        hx = max(params.body_width, params.body_width / 2 + params.sleeve_length) + 0.05
        hy = params.body_length / 2 + 0.05
        self.origin = (-hx, -hy)
        self.shape = (int(math.ceil(2 * hy / RASTER_M)), int(math.ceil(2 * hx / RASTER_M)))  # by the shirt's size

    def to_shirt(self, xw: np.ndarray) -> np.ndarray:
        return self.pose.world_to_frame(np.atleast_2d(xw))

    def to_world(self, xs: np.ndarray) -> np.ndarray:
        c, s = math.cos(self.pose.yaw), math.sin(self.pose.yaw)
        v = np.atleast_2d(np.asarray(xs, dtype=float))
        return np.column_stack([self.pose.x + c * v[:, 0] - s * v[:, 1], self.pose.y + s * v[:, 0] + c * v[:, 1]])

    def footprint(self, xw: np.ndarray) -> np.ndarray:
        """The mask cells' footprint on the shirt-frame raster: each cell's four quarter points, so a turned cell
        leaves no holes. Points outside the raster are dropped (the raster is sized by the shirt, not the state)."""
        h = 0.25 * self.grid.cell_m
        q = np.array([[-h, -h], [-h, h], [h, -h], [h, h]])
        pts = (np.atleast_2d(xw)[:, None, :2] + q[None]).reshape(-1, 2)
        loc = self.to_shirt(pts)
        c = np.floor((loc[:, 0] - self.origin[0]) / RASTER_M).astype(int)
        r = np.floor((loc[:, 1] - self.origin[1]) / RASTER_M).astype(int)
        ok = (r >= 0) & (r < self.shape[0]) & (c >= 0) & (c < self.shape[1])
        m = np.zeros(self.shape, bool)
        m[r[ok], c[ok]] = True
        return m

    def _centres(self) -> tuple[np.ndarray, np.ndarray]:
        xs = self.origin[0] + (np.arange(self.shape[1]) + 0.5) * RASTER_M
        ys = self.origin[1] + (np.arange(self.shape[0]) + 0.5) * RASTER_M
        return np.meshgrid(xs, ys)

    def metric(self, xw: np.ndarray, steps: int) -> dict:
        """Spec 1's footprint IoU and area ratio, read from the mask (a footprint seen from above, as spec 1 measures)."""
        fold = self.footprint(xw)
        X, Y = self._centres()
        r = self.rect
        tgt = (X >= r.xmin) & (X <= r.xmax) & (Y >= r.ymin) & (Y <= r.ymax)
        inter, union = float((fold & tgt).sum()), float((fold | tgt).sum())
        area = float(fold.sum()) * RASTER_M ** 2
        return {"iou": inter / union if union else 0.0, "area_ratio": area / self.flat_area, "steps": int(steps)}

    def extra_by_edge(self, xw: np.ndarray) -> dict[str, float]:
        fold = self.footprint(xw)
        X, Y = self._centres()
        r = self.rect
        beyond = np.stack([r.xmin - X, X - r.xmax, r.ymin - Y, Y - r.ymax])
        tgt = (X >= r.xmin) & (X <= r.xmax) & (Y >= r.ymin) & (Y <= r.ymax)
        extra = fold & ~tgt
        edge = np.argmax(beyond, axis=0)
        return {e: float((extra & (edge == k)).sum()) * RASTER_M ** 2 for k, e in enumerate(EDGES)}


def mask_points(obs: LoopObservation, threshold: float = 0.5) -> np.ndarray:
    """(n, 3) table-frame centres of the grid's cloth cells, at their observed heights (n <= the grid's cell count)."""
    spec = obs.grid_spec
    g = np.asarray(obs.grid)
    ny, nx = g.shape[1:]
    c = float(spec["cell_m"])
    xs = float(spec["x_min"]) + (np.arange(nx) + 0.5) * c
    ys = float(spec["y_max"]) - (np.arange(ny) + 0.5) * c
    r, k = np.nonzero(g[0] >= threshold)
    return np.column_stack([xs[k], ys[r], g[1][r, k]])


class GridPlanner(Planner):
    """The expert's Planner on mask cells, its frame from keypoints (module docstring)."""

    def __init__(self, pose: fold_metric.Pose2D, params: fs.ShirtParams, pcfg: PlannerConfig = PlannerConfig(),
                 grid: GridSpec = DEFAULT_GRID):
        pcfg.validate()
        self.f = GridFrame(pose, params, grid)
        self.p = pcfg
        self.folds = sequence_folds(pcfg.sequence)
        self.fold_i = 0
        self.attempts = 0
        self.total_attempts: dict[str, int] = {}
        self.corrections = 0
        self.last_iou: float | None = None
        self.phase_end: dict[str, int] = {}
        self.log: list[dict] = []


class KeypointPolicy:
    """Policy 1: `keypoints_fn(observation) -> (keypoints, visibility)` (the keypoint network, or a stub) on the first
    observation fixes the frame; then the GridPlanner plans every step from the observed mask."""

    name = "policy1-keypoint-planner"

    def __init__(self, keypoints_fn, pcfg: PlannerConfig = PlannerConfig()):
        self.keypoints_fn = keypoints_fn
        self.pcfg = pcfg
        self.planner: GridPlanner | None = None
        self.fit: dict | None = None

    def reset(self) -> None:
        self.planner = None
        self.fit = None

    def act(self, obs: LoopObservation) -> Action:
        from training.expert.primitive import done

        if self.fit is not None and "error" in self.fit:
            return done("policy 1: no keypoint fit", {"why": self.fit["error"]})
        if self.planner is None:
            kp, vis = self.keypoints_fn(obs)
            try:
                pose, params, info = fit_frame(kp, vis)
            except ValueError as e:  # keypoints no shirt fits: the policy cannot plan, so it ends the episode itself
                self.fit = {"error": str(e)}
                return done("policy 1: keypoint fit failed", {"why": str(e)})
            self.planner = GridPlanner(pose, params, self.pcfg)
            self.fit = {"pose": [pose.x, pose.y, pose.yaw], **info}
        pts = mask_points(obs)
        if len(pts) == 0:
            return done("policy 1: no cloth seen")
        return self.planner.next_action(pts, int(obs.step))

    def step_infeasible(self, action: Action, report: dict) -> Action | None:
        return None
