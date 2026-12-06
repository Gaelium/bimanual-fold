"""The expert v1: a re-planning keypoint planner for the Tier-1 fold, floating grippers (spec 8; decision 042).

Spec 8: "a scripted planner that reads keypoint vertices from the simulator, plans the three folds (plus un-tuck
moves, and flattening moves for Tier 2), and re-plans after every step."

What it reads (privileged; spec 3 allows simulator ground truth for the expert, labels and metrics): the cloth's
vertex positions now, the garment's rest shape and its shirt parameters (W = body width, L = body length), and the
episode's starting pose (the frame spec 1's target lives in). It never reads the grasp noise, the material or the
episode's seed.

Where this departs from spec 8's wording (decision 042, option 6). Spec 8's expert "reads keypoint vertices", and
its policy 1 runs "the expert's planning code ... on the predicted keypoints". This planner does not plan from named
keypoints: it plans from the whole N x 3 vertex array. Its grasps are support points over all vertices
(`support_grasps`), a fold's residual is a share of all vertices (`Planner.residual`), its corrections score spec 1's
full-mesh raster IoU and per-edge overflow (`Frame.metric`, `Frame.extra_by_edge`), and its frame comes from the
privileged start pose and rest shape (`Frame`). So this code cannot run unchanged on predicted keypoints: policy 1
would need an adapter, and decision 042 says what that adapter would have to predict.

How it plans. Every step is planned from the cloth as it lies now, in the shirt's starting frame:

- A **fold** is a line of decision 005's plan with the side that moves: left side x = -W/4 (x < -W/4 moves), right
  side x = +W/4, hem y = 0 (y < 0 moves); sequence `sleeves_first` adds the sleeve lines x = -/+W/2 before them.
- **Grasps** are read off the cloth now, not off the rest shape: among the vertices past the line by more than
  `tol_m`, the two that lie farthest past it toward the two ends of the line (support points along
  (dist past the line) +/- `end_weight` x (coordinate along the line)). For a side fold that is the sleeve end and
  the hem corner; with a sleeve or hem corner tucked under, it is the tuck's fold edge, so the tucked flap is folded
  with the side as it lies, which is how an ideal fold of a tucked start passes (fold-rate study, section 2). When
  the two points are closer than `min_separation_m`, one arm folds and the other waits.
- **Places** mirror each grasp's current position across the line (the fold's own geometry: a rigid flap turned
  over its line). Sequence `band` (Connor's candidate, 5 Dec 2026: "fold the sleeves back into the band") folds a
  side-fold place that lands past the far side of the band [-W/4, W/4] back into it, as `flat_shirt.fold_map` does.
- **Arms** as decision 028 assigns them: on a side fold the side's own arm takes the upper (sleeve) grasp and the
  other arm the lower (hem) grasp; on the hem fold each arm takes its own corner; a single grasp goes to the arm on
  its side of the shirt.
- **Yaw** points the closing axis from the pick toward the cloth's centroid (decision 028), so the jaw volume covers
  cloth. **Lift** is decision 028's arc: `lift_ratio` x half the pick-place distance.

Re-planning. After every step the planner reads the cloth again. A fold is done when fewer than `redo_fraction` of
the vertices lie more than `tol_m` past its line; else the same fold is planned again from the new state (a missed or
slipped grasp, a flap that slid back), up to `max_attempts` steps per fold. With `recheck`, before a new fold's first
step the planner first redoes an earlier fold whose cloth has come back past its line by the same measure (the right
side fold pushing the left side out, as the fold-rate study found), within `max_attempts` steps per fold over the
episode; once the hem fold has started, side folds are not redone. After the last fold, if `corrections` is on, it
folds back the cloth that lies past an edge of spec 1's target rectangle, the edge with the most cloth outside
it first (the same fold primitive across that edge), while the footprint IoU (spec 1's metric on the current state)
is under `iou_done`, there is at least `min_extra_m2` of cloth past an edge, the last correction raised the IoU, and
steps remain. Then it says "done". It never takes more than spec 8's 12 steps.

Un-tuck moves: none in v1. A tucked sleeve or corner is folded with its side (see Grasps); the study reports tucked
and untucked starts apart, and decision 042 says what would bring an un-tuck move in.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

from training.cloth import scripted_fold as sf
from training.cloth.scene import SceneConfig
from training.eval import fold_metric
from training.expert.primitive import ARMS, MAX_STEPS, Action, ArmAction, done
from training.garment import flat_shirt as fs
from training.garment.mesh import GarmentMesh

SEQUENCES = ("mirror", "band", "sleeves_first")
EDGES = ("left", "right", "bottom", "top")  # spec 1's target rectangle: x = -W/4, x = +W/4, y = 0, y = L/2


@dataclass(frozen=True)
class PlannerConfig:
    sequence: str = "band"
    tol_m: float = 0.015  # cloth this far past a fold line is not folded yet
    redo_fraction: float = 0.02  # a fold is redone while more than this fraction of the vertices lie tol_m past its line
    max_attempts: int = 3  # steps per fold, first attempt included (redos after a re-check count too)
    recheck: bool = True  # before each fold, redo an earlier fold whose cloth has come back past its line
    end_weight: float = 0.5  # how far toward the ends of the line the two grasps are drawn
    min_separation_m: float = 0.08  # two grasps closer than this: one arm folds, the other waits
    lift_ratio: float = 0.8  # decision 028's arc: peak height / half the pick-place distance
    corrections: bool = True
    # corrections run only while spec 1's IoU on the current state is under this: spec 1's bar (0.70) plus 2 points.
    # A correction is a gamble (on the development seeds its IoU change averaged +0.003, sd 0.038, and took three
    # folded starts below the bar when run up to 0.80), worth taking only when the fold is failing (decision 042)
    iou_done: float = 0.72
    min_extra_m2: float = 0.0015  # 15 cm^2: less cloth than this past every edge stops the corrections
    max_corrections: int = 4
    min_gain: float = 0.0  # a correction that does not raise the IoU by more than this ends the corrections

    def validate(self) -> None:
        if self.sequence not in SEQUENCES:
            raise ValueError(f"sequence must be one of {SEQUENCES}, got {self.sequence!r}")
        if not (self.tol_m >= 0 and 0 <= self.redo_fraction < 1 and self.max_attempts >= 1 and self.lift_ratio >= 0):
            raise ValueError(f"bad planner settings {self}")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Line:
    """A fold line in the shirt frame: coordinate `axis` (0 = x, 1 = y) equal to `value`; `side` +1 moves the part
    above the value, -1 the part below it."""

    name: str
    axis: int
    value: float
    side: float

    def past(self, xs: np.ndarray) -> np.ndarray:
        """Signed distance past the line toward the moving side (positive: on the moving side), per point."""
        return self.side * (np.asarray(xs)[:, self.axis] - self.value)

    def mirror(self, p: np.ndarray) -> np.ndarray:
        q = np.array(p, dtype=float, copy=True)
        q[..., self.axis] = 2.0 * self.value - q[..., self.axis]
        return q


def fold_lines(p: fs.ShirtParams) -> dict[str, Line]:
    """Decision 005's three fold lines, the target's other edge, and the sequence sleeves_first's sleeve lines."""
    q, w2, l2 = p.body_width / 4, p.body_width / 2, p.body_length / 2
    return {
        "left_side": Line("left_side", 0, -q, -1.0),
        "right_side": Line("right_side", 0, q, 1.0),
        "hem_up": Line("hem_up", 1, 0.0, -1.0),
        "collar": Line("collar", 1, l2, 1.0),
        "left_sleeve": Line("left_sleeve", 0, -w2, -1.0),
        "right_sleeve": Line("right_sleeve", 0, w2, 1.0),
    }


EDGE_LINE = {"left": "left_side", "right": "right_side", "bottom": "hem_up", "top": "collar"}


def sequence_folds(sequence: str) -> list[tuple[str, ...]]:
    """The folds of a sequence, in order; a fold of several lines folds them in one step (one arm each)."""
    main = [("left_side",), ("right_side",), ("hem_up",)]
    if sequence == "sleeves_first":
        return [("left_sleeve", "right_sleeve"), *main]
    return main


@dataclass
class Frame:
    """The episode's shirt frame, its target and its rest shape (all privileged, read once)."""

    mesh: GarmentMesh
    cfg: SceneConfig
    pose: fold_metric.Pose2D = field(init=False)
    rest_shirt: np.ndarray = field(init=False)
    lines: dict[str, Line] = field(init=False)
    rect: fs.Rect = field(init=False)

    def __post_init__(self) -> None:
        self.pose = sf.start_pose(self.mesh)
        c, s = math.cos(self.pose.yaw), math.sin(self.pose.yaw)
        d = self.mesh.rest[:, :2] - np.array([self.pose.x, self.pose.y])
        self.rest_shirt = np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], self.mesh.rest[:, 2]])
        self.lines = fold_lines(self.mesh.params)
        self.rect = fs.target_rect(self.mesh.params)

    def to_shirt(self, xw: np.ndarray) -> np.ndarray:
        return self.pose.world_to_frame(np.atleast_2d(xw))

    def to_world(self, xs: np.ndarray) -> np.ndarray:
        c, s = math.cos(self.pose.yaw), math.sin(self.pose.yaw)
        v = np.atleast_2d(np.asarray(xs, dtype=float))
        return np.column_stack([self.pose.x + c * v[:, 0] - s * v[:, 1], self.pose.y + s * v[:, 0] + c * v[:, 1]])

    def table_bounds(self) -> tuple[float, float, float, float]:
        hx, hy = self.cfg.table_half
        cx, cy = self.cfg.table_center
        return (cx - hx, cx + hx, cy - hy, cy + hy)

    def metric(self, xw: np.ndarray, steps: int) -> dict:
        """Spec 1's metric on a state, exactly as run_episode scores the final one."""
        return fold_metric.evaluate(np.asarray(xw, dtype=float), self.mesh.triangles, self.rest_shirt, self.mesh.params,
                                    self.pose, self.table_bounds(), steps)

    def extra_by_edge(self, xw: np.ndarray) -> dict[str, float]:
        """Cloth area (m^2) outside the target, charged to the edge it lies farthest beyond (fold_rate.iou_loss's rule),
        on fold_metric's own raster (sized by the table, the flat footprint and the target, never by the state)."""
        prm = fold_metric.MetricParams()
        origin, shape = fold_metric._grid_for(fold_metric._table_in_frame(self.pose, self.table_bounds()),
                                              self.rest_shirt[:, :2], self.rect.polygon(), cell=prm.cell)
        local = self.pose.world_to_frame(np.asarray(xw, dtype=float))
        fold = fold_metric.raster(local, self.mesh.triangles, origin, shape, prm.cell)
        target = fold_metric.rect_mask(self.rect, origin, shape, prm.cell)
        xs = origin[0] + (np.arange(shape[1]) + 0.5) * prm.cell
        ys = origin[1] + (np.arange(shape[0]) + 0.5) * prm.cell
        r = self.rect
        beyond = np.stack([r.xmin - xs[None, :] + 0 * ys[:, None], xs[None, :] - r.xmax + 0 * ys[:, None],
                           r.ymin - ys[:, None] + 0 * xs[None, :], ys[:, None] - r.ymax + 0 * xs[None, :]])
        extra = fold & ~target
        edge = np.argmax(beyond, axis=0)
        cell2 = prm.cell * prm.cell
        return {e: float((extra & (edge == k)).sum()) * cell2 for k, e in enumerate(EDGES)}


def support_grasps(xs: np.ndarray, line: Line, cfg: PlannerConfig) -> list[int]:
    """Vertex ids to grasp for folding across `line`: the points past it by more than tol_m that lie farthest past it
    toward each end of the line (two, ordered low end then high end along the line), or the one farthest past it when
    those two are closer than min_separation_m; none when nothing lies tol_m past the line."""
    d = line.past(xs)
    cand = np.flatnonzero(d > cfg.tol_m)
    if cand.size == 0:
        return []
    along = xs[cand, 1 - line.axis]
    lo = int(cand[np.argmax(d[cand] - cfg.end_weight * along)])
    hi = int(cand[np.argmax(d[cand] + cfg.end_weight * along)])
    if lo == hi or float(np.linalg.norm(xs[lo, :2] - xs[hi, :2])) < cfg.min_separation_m:
        return [int(cand[np.argmax(d[cand])])]
    return [lo, hi]


def assign_arms(line: Line, ids: list[int], xs: np.ndarray) -> dict[str, int]:
    """Decision 028's arm assignment: a side fold's own arm takes the upper (sleeve) grasp, the other arm the lower (hem)
    one; a fold along y gives each arm the grasp on its own side; a single grasp goes to the arm on its side."""
    if len(ids) == 1:
        return {"left" if xs[ids[0], 0] < 0 else "right": ids[0]}
    lo, hi = ids  # ordered along the line: lower y for a side fold, lower x for a fold along y
    if line.axis == 0:
        own = "left" if line.side < 0 else "right"
        other = "right" if own == "left" else "left"
        return {own: hi, other: lo}
    return {"left": lo, "right": hi}


class Planner:
    """Re-plans every step from the cloth's state. Call `next_action(positions_world, steps_taken)` until it is done."""

    def __init__(self, mesh: GarmentMesh, cfg: SceneConfig, pcfg: PlannerConfig = PlannerConfig()):
        pcfg.validate()
        self.f = Frame(mesh, cfg)
        self.p = pcfg
        self.folds = sequence_folds(pcfg.sequence)
        self.fold_i = 0
        self.attempts = 0
        self.total_attempts: dict[str, int] = {}
        self.corrections = 0
        self.last_iou: float | None = None
        self.phase_end: dict[str, int] = {}  # fold name -> steps taken when the planner moved past it
        self.log: list[dict] = []

    # -- state -------------------------------------------------------------------------------------------------------
    def residual(self, xs: np.ndarray, names: tuple[str, ...]) -> float:
        """Fraction of the vertices more than tol_m past any of the lines (the cloth a fold still has to move)."""
        past = np.zeros(len(xs), dtype=bool)
        for n in names:
            past |= self.f.lines[n].past(xs) > self.p.tol_m
        return float(past.mean())

    def fold_name(self, names: tuple[str, ...]) -> str:
        return "sleeves" if names == ("left_sleeve", "right_sleeve") else names[0]

    # -- one fold step -----------------------------------------------------------------------------------------------
    def plan_fold(self, xw: np.ndarray, names: tuple[str, ...], label: str, band: bool) -> Action | None:
        xs = self.f.to_shirt(xw)
        centroid = xw[:, :2].mean(axis=0)
        arms: dict[str, ArmAction] = {}
        note: dict = {"lines": list(names), "grasps": {}}
        for n in names:
            line = self.f.lines[n]
            ids = support_grasps(xs, line, self.p)
            if not ids:
                continue
            if len(names) > 1:  # several lines in one step: one arm each, the farthest point past its own line
                ids = [int(max(ids, key=lambda i: line.past(xs[[i]])[0]))]
                own = "left" if line.side < 0 else "right"
                pairs = {own: ids[0]}
            else:
                pairs = assign_arms(line, ids, xs)
            for arm, v in pairs.items():
                if arm in arms:
                    continue
                pick_s = xs[v, :2]
                place_s = line.mirror(pick_s)
                if band and line.axis == 0 and n in ("left_side", "right_side"):
                    place_s = np.array([fs._fold_into_band(float(place_s[0]), self.f.rect.xmin, self.f.rect.xmax), place_s[1]])
                pick_w = xw[v, :2]
                place_w = self.f.to_world(place_s)[0]
                inward = centroid - pick_w
                yaw = math.atan2(inward[1], inward[0]) if np.linalg.norm(inward) > 1e-6 else 0.0
                lift = self.p.lift_ratio * 0.5 * float(np.linalg.norm(place_w - pick_w))
                arms[arm] = ArmAction(True, (float(pick_w[0]), float(pick_w[1])), float(yaw), "pinch",
                                      (float(place_w[0]), float(place_w[1])), float(lift))
                note["grasps"][arm] = {"vertex": int(v), "line": n, "pick_shirt": [float(c) for c in pick_s],
                                       "place_shirt": [float(c) for c in place_s],
                                       "past_m": float(line.past(xs[[v]])[0])}
        if not arms:
            return None
        for a in ARMS:
            arms.setdefault(a, ArmAction())
        act = Action(arms, label=label, note=note)
        act.validate()
        return act

    # -- the policy --------------------------------------------------------------------------------------------------
    def next_action(self, xw: np.ndarray, steps_taken: int) -> Action:
        xw = np.asarray(xw, dtype=float)
        if steps_taken >= MAX_STEPS:
            return self._done("step limit", steps_taken)
        xs = self.f.to_shirt(xw)
        band = self.p.sequence in ("band", "sleeves_first")
        while self.fold_i < len(self.folds):
            names = self.folds[self.fold_i]
            name = self.fold_name(names)
            if self.p.recheck and self.attempts == 0 and self.fold_i > 0:
                # before a new fold starts: the right side fold can push the left side back out past its line
                # (fold-rate study, section 3), and the hem fold would then lay that overflow onto the upper half
                act = self._recheck(xw, xs, steps_taken, band)
                if act is not None:
                    return act
            res = self.residual(xs, names)
            if self.attempts == 0 or (res > self.p.redo_fraction and self.attempts < self.p.max_attempts):
                act = self.plan_fold(xw, names, name, band)
                if act is not None:
                    self.attempts += 1
                    self.total_attempts[name] = self.attempts
                    self.log.append({"step": steps_taken, "fold": name, "attempt": self.attempts, "residual": res})
                    return act
            self.log.append({"step": steps_taken, "fold": name, "finished_after": self.attempts, "residual": res})
            self.phase_end[name] = steps_taken
            self.fold_i += 1
            self.attempts = 0
        if not self.p.corrections:
            return self._done("folds finished", steps_taken)
        m = self.f.metric(xw, steps_taken)
        iou = float(m["iou"])
        if self.last_iou is not None and iou <= self.last_iou + self.p.min_gain:
            return self._done("last correction did not help", steps_taken, iou)
        if iou >= self.p.iou_done:
            return self._done("IoU reached", steps_taken, iou)
        if self.corrections >= self.p.max_corrections:
            return self._done("correction limit", steps_taken, iou)
        extra = self.f.extra_by_edge(xw)
        for edge in sorted(EDGES, key=lambda e: -extra[e]):
            if extra[edge] < self.p.min_extra_m2:
                break
            act = self.plan_fold(xw, (EDGE_LINE[edge],), f"correct_{edge}", band=False)
            if act is not None:
                self.corrections += 1
                self.last_iou = iou
                self.log.append({"step": steps_taken, "correction": edge, "iou": iou, "extra_m2": extra})
                return act
        return self._done("nothing past an edge", steps_taken, iou)

    def _recheck(self, xw: np.ndarray, xs: np.ndarray, steps_taken: int, band: bool) -> Action | None:
        """Redo an earlier fold whose cloth is back past its line (more than redo_fraction of the vertices), within
        max_attempts for that fold over the episode."""
        for names in self.folds[:self.fold_i]:
            name = self.fold_name(names)
            res = self.residual(xs, names)
            if res > self.p.redo_fraction and self.total_attempts.get(name, 0) < self.p.max_attempts:
                act = self.plan_fold(xw, names, name, band)
                if act is not None:
                    self.total_attempts[name] = self.total_attempts.get(name, 0) + 1
                    self.log.append({"step": steps_taken, "fold": name, "recheck": True,
                                     "attempt": self.total_attempts[name], "residual": res})
                    return act
        return None

    def _done(self, why: str, steps_taken: int, iou: float | None = None) -> Action:
        while self.fold_i < len(self.folds):  # folds never reached (step limit) end here
            self.phase_end.setdefault(self.fold_name(self.folds[self.fold_i]), steps_taken)
            self.fold_i += 1
        self.log.append({"step": steps_taken, "done": why, **({"iou": iou} if iou is not None else {})})
        return done(why, {"iou": iou} if iou is not None else {})
