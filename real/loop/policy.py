"""The real loop's policy interface and its plumbing stand-in (spec 9 E4 readiness gate; decision 046).

**A policy** is any object with `act(observation) -> Action` (spec 8's step, `training.expert.primitive.Action`, or a
done action) and, optionally, decision 045's `step_infeasible(action, report) -> Action | None` hook. The loop gives it
a `LoopObservation`: only what the real robot has (spec 3: "the ZED Mini capture, joint readings and gripper
feedback"): the camera service's observation grid and its spec (decision 034's two channels, cloth mask and height,
5 mm cells over the placement zone), the frame's metadata from the service, the arms' joint readback and the gripper
feedback, and how many steps have been taken. No simulator state is in it. The student policy (Phase D) is a drop-in
replacement: the loop does not change.

**The stand-in** (no student exists yet) is plumbing, not a folding policy. It applies decision 045's executor exercise
recipe to the observed grid: an arm picks its own hem corner and carries it CARRY_M (8 cm) along its grasp yaw toward
the cloth's centre, with expert v1's lift rule (lift_ratio 0.8 x half the carry; decision 028). Decision 045's exercise
takes the corners from the simulator's vertices; here they come from the grid's cloth mask:

- the cloth: the mask's largest connected region (8-connected) of cells at or over 0.5;
- the hem corners: the mask cells that minimise y + |x - x_c| * CORNER_X_WEIGHT on each side of the mask's centroid
  x_c (the hem is at -y: the shirt lies collar away from the arms, models/rig placement frame);
- the pick: the corner moved PICK_INSET_M (1.5 cm) toward the centroid, so the jaw closes on cloth, not on the edge;
- the yaw: from the pick toward the centroid; the place: the pick plus CARRY_M along the yaw.

One arm acts per step, in `order` (left, then right), and the stand-in is done after `len(order)` steps (or at once
when it sees no cloth). Why one arm per step: robot-sim's mock servos heat with the ticks they travel while powered
and never cool under torque (bridge/drivers/mock.py: each read adds 5 C x |goal - position| / 2000 ticks, so about
6.25 mC per tick travelled), and the cloth gripper's stroke is 48 mm x 52152 ticks/m (models/profiles, decision 031);
two strokes per jaw in a trial stay under the bridge's 65 C trip from the mock's 30 C, four do not (decision 046). Its
answer to an infeasible step is None (stop): it has no other step to offer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from training.expert.primitive import ARMS, MAX_STEPS, Action, ArmAction, done

CARRY_M = 0.08  # decision 045's EXERCISE_SHIFT_M (training/executor/episode.py)
LIFT_RATIO = 0.8  # expert v1's PlannerConfig.lift_ratio (decision 028's arc)
PICK_INSET_M = 0.015
CORNER_X_WEIGHT = 0.5
MIN_CLOTH_CELLS = 200  # 0.005 m^2 at 5 mm cells: less than that is not a shirt
MASK_THRESHOLD = 0.5


@dataclass
class LoopObservation:
    """What the real loop hands a policy at each step (module docstring)."""

    step: int  # steps taken so far
    grid: np.ndarray  # (2, ny, nx) float32: cloth mask, height above the table (m)
    grid_spec: dict  # the service's header["grid"] (cell_m, x_min, x_max, y_min, y_max, ...)
    frame: dict  # the service's header["frame"] (index, source, times)
    joints: dict = field(default_factory=dict)  # arm -> q7 readback (rad; the jaw slide in m)
    gripper: dict = field(default_factory=dict)  # arm -> the gripper servo's last reading (ticks, load, ...)


def check_policy(policy) -> None:
    if not callable(getattr(policy, "act", None)):
        raise TypeError(f"{type(policy).__name__} is not a policy: it has no act(observation)")


def cell_centres(spec: dict, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """(x of each column, y of each row): rows from y_max down, columns from x_min (PROTOCOL.md)."""
    ny, nx = shape
    c = float(spec["cell_m"])
    xs = float(spec["x_min"]) + (np.arange(nx) + 0.5) * c
    ys = float(spec["y_max"]) - (np.arange(ny) + 0.5) * c
    return xs, ys


def cloth_cells(grid: np.ndarray, spec: dict) -> np.ndarray | None:
    """(n, 2) table-frame centres of the largest connected cloth region's cells, or None."""
    m = np.asarray(grid[0]) >= MASK_THRESHOLD
    lab, n = ndimage.label(m, structure=np.ones((3, 3), bool))
    if n == 0:
        return None
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    k = int(np.argmax(sizes)) + 1
    if sizes[k - 1] < MIN_CLOTH_CELLS:
        return None
    xs, ys = cell_centres(spec, m.shape)
    r, c = np.nonzero(lab == k)
    return np.column_stack([xs[c], ys[r]])


def hem_corner(pts: np.ndarray, side: str) -> np.ndarray:
    xc = float(pts[:, 0].mean())
    half = pts[pts[:, 0] < xc] if side == "left" else pts[pts[:, 0] >= xc]
    score = half[:, 1] + CORNER_X_WEIGHT * -np.abs(half[:, 0] - xc)
    return half[int(np.argmin(score))]


class StandInPolicy:
    """The plumbing stand-in (module docstring). Not a folding policy; reads only the observation grid."""

    name = "plumbing-stand-in"

    def __init__(self, order: tuple[str, ...] = ARMS):
        for a in order:
            if a not in ARMS:
                raise ValueError(f"unknown arm {a!r}")
        self.order = tuple(order)

    def config(self) -> dict:
        return {"name": self.name, "order": list(self.order), "carry_m": CARRY_M, "lift_ratio": LIFT_RATIO,
                "pick_inset_m": PICK_INSET_M, "corner_x_weight": CORNER_X_WEIGHT, "min_cloth_cells": MIN_CLOTH_CELLS,
                "mask_threshold": MASK_THRESHOLD}

    def act(self, obs: LoopObservation) -> Action:
        if obs.step >= min(len(self.order), MAX_STEPS):
            return done("stand-in: done after its exercise steps", {"steps": obs.step})
        pts = cloth_cells(obs.grid, obs.grid_spec)
        if pts is None:
            return done("stand-in: no cloth seen", {"steps": obs.step})
        side = self.order[obs.step]
        centre = pts.mean(axis=0)
        corner = hem_corner(pts, side)
        v = centre - corner
        yaw = math.atan2(float(v[1]), float(v[0]))
        u = np.array([math.cos(yaw), math.sin(yaw)])
        pick = corner + PICK_INSET_M * u
        place = pick + CARRY_M * u
        arms = {a: ArmAction() for a in ARMS}
        arms[side] = ArmAction(True, (float(pick[0]), float(pick[1])), float(yaw), "pinch",
                               (float(place[0]), float(place[1])), float(LIFT_RATIO * 0.5 * CARRY_M))
        a = Action(arms, label=f"stand-in:{side}_hem_corner",
                   note={"corner": [float(corner[0]), float(corner[1])], "centroid": [float(centre[0]), float(centre[1])],
                         "cloth_cells": int(len(pts))})
        a.validate()
        return a

    def step_infeasible(self, action: Action, report: dict) -> Action | None:
        return None
