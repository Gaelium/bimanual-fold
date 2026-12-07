"""Spec 8's step primitive as arrays over the observation grid: what the dataset stores and the networks predict.

Spec 8: "One step is a bimanual pick-and-place primitive. For each arm: act or wait, pick point, grasp yaw, grasp mode
(scoop along the table or pinch from above), place point and lift height. A "done" output ends the episode; the limit is
12 steps." The primitive itself is `training.expert.primitive.Action`; this module maps it to and from arrays:

- `encode(action)` -> `Encoded`: done; per arm (left, right) act, pick and place (x, y) in the table frame (m), yaw (rad),
  mode (0 pinch, 1 scoop) and lift (m); and the grid cells of the pick and place, the yaw bin, and whether a point lay
  outside the grid (then its cell is the nearest one, and `outside` says so: the dataset reports these and the loss
  still uses the nearest cell).
- `decode(...)` -> `Action`: cell centres for pick and place, the yaw bin's centre, the mode, the lift clipped to
  [0, MAX_LIFT_M], act and done; at least one arm acts when the step is not done (the arm with the higher act score).

Yaw bins: YAW_BINS bins of equal width over [-pi, pi), bin k centred at -pi + (k + 0.5) 2 pi / YAW_BINS. With 32 bins
the quantization error is at most 5.625 deg. A parallel jaw's closing axis turned by pi is a different grasp here (the
cloth jaw's fixed and moving fingers differ, decision 031), so the bins cover the full circle.

Arrays are sized by the grid (decision 034's constant shape) and the arm count, never by a state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from real.depth.grid import DEFAULT_GRID, GridSpec
from training.expert.primitive import ARMS, MAX_LIFT_M, MAX_STEPS, MODES, Action, ArmAction, done

YAW_BINS = 32
N_ARMS = len(ARMS)


def yaw_to_bin(yaw: float, bins: int = YAW_BINS) -> int:
    w = 2 * math.pi / bins
    a = (float(yaw) + math.pi) % (2 * math.pi)
    return int(min(bins - 1, math.floor(a / w)))


def bin_to_yaw(k: int, bins: int = YAW_BINS) -> float:
    return -math.pi + (int(k) + 0.5) * 2 * math.pi / bins


def xy_to_rc(xy, grid: GridSpec = DEFAULT_GRID) -> tuple[int, int, bool]:
    """The grid cell (row, col) of a table point, the nearest cell if it is outside, and whether it was outside."""
    ny, nx = grid.shape
    c = int(math.floor((float(xy[0]) - grid.x_min) / grid.cell_m))
    r = int(math.floor((grid.y_max - float(xy[1])) / grid.cell_m))
    outside = not (0 <= r < ny and 0 <= c < nx)
    return min(max(r, 0), ny - 1), min(max(c, 0), nx - 1), outside


def rc_to_xy(r: int, c: int, grid: GridSpec = DEFAULT_GRID) -> tuple[float, float]:
    return grid.x_min + (int(c) + 0.5) * grid.cell_m, grid.y_max - (int(r) + 0.5) * grid.cell_m


@dataclass
class Encoded:
    """One step's action as arrays (module docstring); per-arm arrays are in ARMS order."""

    done: float
    act: np.ndarray  # (2,) float32, 1 acting
    pick_xy: np.ndarray  # (2, 2) float32
    place_xy: np.ndarray  # (2, 2)
    yaw: np.ndarray  # (2,)
    mode: np.ndarray  # (2,) int64, 0 pinch 1 scoop
    lift: np.ndarray  # (2,)
    pick_rc: np.ndarray  # (2, 2) int64
    place_rc: np.ndarray  # (2, 2)
    yaw_bin: np.ndarray  # (2,) int64
    outside: np.ndarray  # (2, 2) bool: pick, place outside the grid

    FIELDS = ("done", "act", "pick_xy", "place_xy", "yaw", "mode", "lift", "pick_rc", "place_rc", "yaw_bin", "outside")

    def arrays(self) -> dict[str, np.ndarray]:
        return {k: np.asarray(getattr(self, k)) for k in self.FIELDS}


def encode(action: Action, grid: GridSpec = DEFAULT_GRID, bins: int = YAW_BINS) -> Encoded:
    action.validate()
    e = Encoded(float(action.done), np.zeros(N_ARMS, np.float32), np.zeros((N_ARMS, 2), np.float32),
                np.zeros((N_ARMS, 2), np.float32), np.zeros(N_ARMS, np.float32), np.zeros(N_ARMS, np.int64),
                np.zeros(N_ARMS, np.float32), np.zeros((N_ARMS, 2), np.int64), np.zeros((N_ARMS, 2), np.int64),
                np.zeros(N_ARMS, np.int64), np.zeros((N_ARMS, 2), bool))
    for i, arm in enumerate(ARMS):
        a = action.arms[arm]
        if not a.act:
            continue
        e.act[i] = 1.0
        e.pick_xy[i], e.place_xy[i] = a.pick, a.place
        e.yaw[i], e.mode[i], e.lift[i] = float(a.yaw), MODES.index(a.mode), float(a.lift)
        r, c, o = xy_to_rc(a.pick, grid)
        e.pick_rc[i], e.outside[i, 0] = (r, c), o
        r, c, o = xy_to_rc(a.place, grid)
        e.place_rc[i], e.outside[i, 1] = (r, c), o
        e.yaw_bin[i] = yaw_to_bin(a.yaw, bins)
    return e


def decode(done_p: float, act_p, pick_rc, place_rc, yaw_bin, mode_p, lift, grid: GridSpec = DEFAULT_GRID,
           bins: int = YAW_BINS, label: str = "student") -> Action:
    """An Action from per-arm decisions (probabilities for done, act and scoop; cells; bins; lifts)."""
    if float(done_p) > 0.5:
        return done(f"{label}: done")
    act_p = np.asarray(act_p, float)
    acting = act_p > 0.5
    if not acting.any():
        acting[int(np.argmax(act_p))] = True
    arms = {}
    for i, arm in enumerate(ARMS):
        if not acting[i]:
            arms[arm] = ArmAction()
            continue
        lf = float(lift[i])
        lf = min(max(lf if math.isfinite(lf) else 0.0, 0.0), MAX_LIFT_M)
        arms[arm] = ArmAction(True, rc_to_xy(*pick_rc[i], grid), bin_to_yaw(int(yaw_bin[i]), bins),
                              MODES[1] if float(mode_p[i]) > 0.5 else MODES[0], rc_to_xy(*place_rc[i], grid), lf)
    a = Action(arms, label=label)
    a.validate()
    return a


def aux_features(steps_taken: int) -> np.ndarray:
    """The networks' second input beside the grid: the steps taken so far over the limit (spec 8's 12 steps)."""
    return np.array([float(steps_taken) / MAX_STEPS], np.float32)


AUX_DIM = 1
