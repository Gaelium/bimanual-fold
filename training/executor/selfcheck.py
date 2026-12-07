"""One arm against itself on decision 031's cloth arm: which geom pairs the self check covers, and the runtime count
(decision 045's addendum; decision 006's open item: "The executor, or B3, must add a per-arm self-collision check
before anything is reported against S3").

The check itself is decision 006's machinery (`training.kinematics.collision.CollisionChecker.self_now`: exact signed
distances, bounding-sphere screening, the trajectory's sweep-bound sampling) on the arm's own collision geoms: the
stock links' boxes (Simulo's mesh bounding boxes), decision 031's CAD jaw primitives, and in the cloth scene the
sprung fingertips (spec C2's flexures). This module decides which pairs it covers, by measurement, and counts
self-contacts while a scene runs.

**The pairs.** Every pair of one arm's collision geoms gets one class (`self_collision.json`, written by
`python -m training.executor.selfcheck measure`, a registered run):

- `contact_everywhere` (exempt): in contact (signed distance <= 0) at every configuration of the joints between the two
  geoms, over their ranges (the six arm joints' planning limits, models/joint-limits.json; the jaw slide from open to
  pads touching, 0 to 48 mm; each fingertip flexure over its travel). Measured on a dense grid over those joints (1, 2
  or 3 of them) and on random configurations of all nine; the grid's step and the joints' levers bound how much the
  distance can change between grid points, and the file says whether that bound proves it. These are the adjacent
  links whose boxes overlap by construction, and the jaw's rails.
- `gripper_internal` (checked for contact only, no margin: option (e) of decision 045's addendum, point 3, decided
  in Connor's place on 7 Dec, decision 048; it replaces departure 3, which exempted them): both geoms are on the
  gripper (Fixed_Jaw, Moving_Jaw and the sprung tips), so no arm joint moves one against the other; only the jaw's
  slide and the tip flexures do (decision 031's mechanism: the pads meet when the jaw closes, the rack rides 0.45 mm
  over the jaw's base). Five sit within the 5 mm margin at every configuration, so checking them at the margin would
  reject every sample; instead each fails a sample only when it touches. The jaw's two designed contacts are exempt
  (DESIGNED_CONTACTS: the pads meeting at the close, `lower_wedge_grip` / `upper_tip_block`, and the upper tip block
  on the upper stage at the end of its flexure's travel, `upper_stage` / `upper_tip_block`): they are the
  gripper-internal pairs the measurement saw touch, and touching is what they are built to do.
- `collider_artefact` (exempt; a departure from the rule "exempt only pairs in contact at every configuration", made
  in Connor's place, decision 045's addendum, departure 1): below the margin at decision 008's park pose of either
  arm, which decision 008 found free of self-collision on the CAD meshes. The boxes cannot check these pairs: checking them
  rejects the park itself, so every step. Each is wrist_yaw's box against a jaw part, moved only by wrist_roll and the
  jaw's slide; the file carries the evidence that the box overlap is the gripper servo, which the CAD export put in
  wrist_yaw although it rides on the jaw (decision 003): wrist_yaw's box without the servo's shells stays clear of the
  part over the pair's joints. `measure` refuses any other pair below the margin at a park, and a wrist_yaw pair
  whose servo-free box is not clear (`require_artefact_evidence`), so a changed arm cannot exempt a real
  near-contact without evidence.
- `cad_map` (checked on the CAD meshes, not on the boxes, with no margin: decision 045's addendum, departure 2):
  every pair of two stock links (Simulo's mesh bounding boxes) that two arm joints move, unless it is in contact
  everywhere. Their boxes are not the links: link:Lower_Arm /
  link:wrist_yaw overlap at both parks (the gripper servo again) although the CAD meshes collide only at the ends of
  wrist_flex's range with wrist_yaw turned, and link:Base / link:Upper_Arm come within the margin over a third of the
  shoulder's range where the CAD meshes never touch. Such a pair moves with its two joints only, so the measurement maps
  decision 003's CAD rule (tools.joint_limit_sweep.Arm.overlap > N_MIN, 1 mm voxels, gripper servo reassigned) over a
  grid of the two joints' planning ranges with cells of at most CAD_MAP_CELL_RAD, and the check fails a configuration
  when any grid node of its cell, or of a neighbouring cell, overlaps (`cad_map_hits`). Trajectory samples are at most
  0.02 rad apart per joint, less than a cell, so the neighbouring cells cover the path between samples. Pairs that
  three or more joints move stay on the boxes (a map over three joints at this resolution is out of reach here).
- `checked`: everything else. Each has a recorded witness configuration where it is at least the margin apart.

**Runtime.** `SelfContactMonitor` runs the same distance query on the executed joint states of the cloth scene every
control step (every 5 ms physics step), on the checked pairs and the contact-only pairs, without touching the physics
(it reads geom poses). MuJoCo's geom poses after a step are those of the state the step's contacts were computed at,
the same state the scene's other contact counts use. **One step apart:** the CAD-map check and the sweep read the
joint positions (qpos), which mj_step has already advanced, so they belong to the state one physics step (5 ms) later
than the distances (PR #37's review). It reports contact steps per arm, per segment and per geom pair, the smallest
distance seen per arm (pairs closer than the margin are evaluated exactly; others are known to be farther), and the
largest per-step sweep (decision 006's lever bound on the executed joint changes plus the jaw's and the tips' slides:
how far any geom point moved between two checks).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import itertools
import json
import math
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

from training.kinematics.collision import SELF_MARGIN_M, box_box_distance, joint_levers

SELF_JSON = Path(__file__).with_name("self_collision.json")
CLASSES = ("contact_everywhere", "gripper_internal", "collider_artefact", "cad_map", "checked")
EXEMPT_CLASSES = CLASSES[:3]
CAD_MAP_PAIR = ("link:Lower_Arm", "link:wrist_yaw")  # the wrist folding into the forearm: a cad_map pair
CAD_MAP_CELL_RAD = 0.025  # the CAD maps' largest cell; more than decision 006's 0.02 rad between trajectory samples
GRIPPER_DOFS = ("gripper", "lower_z", "upper_z")
SPRUNG = "_sprung"
_BOX = mujoco.mjtGeom.mjGEOM_BOX


def geom_label(model: mujoco.MjModel, g: int, prefix: str) -> str:
    """A geom's name in the exemption file: its own name without the arm prefix (a sprung fingertip copy takes the
    rigid geom's name), or link:<body> for the stock links' unnamed boxes."""
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(g))
    if name:
        lab = name[len(prefix):] if name.startswith(prefix) else name
        return lab[: -len(SPRUNG)] if lab.endswith(SPRUNG) else lab
    body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[g])) or ""
    return "link:" + (body[len(prefix):] if body.startswith(prefix) else body)


def pair_key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


@lru_cache(maxsize=1)
def load() -> dict:
    return json.loads(SELF_JSON.read_text())


def file_sha256() -> str:
    return hashlib.sha256(SELF_JSON.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def classes() -> dict[tuple[str, str], str]:
    return {pair_key(p["a"], p["b"]): p["class"] for p in load()["pairs"]}


@lru_cache(maxsize=1)
def _cad_maps() -> list[tuple[tuple[str, str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Per cad_map pair: (pair, joint indices in the six arm joints, lo, step, blocked); blocked[i, j] is True when
    grid node (i, j) or a node next to it (3 x 3) overlaps on the CAD meshes. Maps without an overlapping node are
    left out (they never fail)."""
    from training.kinematics.ik import ARM_JOINTS

    out = []
    for rec in load()["pairs"]:
        if rec["class"] != "cad_map":
            continue
        m = rec["cad_map"]
        over = np.array([[c == "1" for c in row] for row in m["rows"]], bool)
        if not over.any():
            continue
        pad = np.pad(over, 1)
        blocked = np.zeros_like(over)
        for di in range(3):
            for dj in range(3):
                blocked |= pad[di:di + over.shape[0], dj:dj + over.shape[1]]
        out.append(((rec["a"], rec["b"]), np.array([ARM_JOINTS.index(j) for j in m["joints"]]),
                    np.asarray(m["lo"], float), np.asarray(m["step"], float), blocked))
    return out


def cad_map_hits(q6) -> list[tuple[str, str]]:
    """The cad_map pairs that collide on the CAD meshes at q6 (six arm joints), or next to it (module docstring): any
    node of the grid cell holding the pair's two joints, after the 3 x 3 dilation, overlaps. Outside the planning
    ranges the edge cell is used."""
    q6 = np.asarray(q6, float)
    out = []
    for pair, k, lo, step, blocked in _cad_maps():
        i = np.clip(np.floor((q6[k] - lo) / step).astype(int), 0, np.array(blocked.shape) - 2)
        if blocked[i[0]:i[0] + 2, i[1]:i[1] + 2].any():
            out.append(pair)
    return out


def cad_map_hit(q6) -> bool:
    return bool(cad_map_hits(q6))


def checked_pairs(model: mujoco.MjModel, geoms, prefix: str) -> list[tuple[int, int]]:
    """The pairs of one arm's collision geoms that the self check covers (class `checked`). Every pair must be in the
    file: a geom the measurement did not see raises, so a changed arm cannot pass unmeasured."""
    cls = classes()
    out = []
    for a, b in itertools.combinations(sorted(int(g) for g in geoms), 2):
        key = pair_key(geom_label(model, a, prefix), geom_label(model, b, prefix))
        if key not in cls:
            raise KeyError(f"geom pair {key} of arm {prefix!r} is not in {SELF_JSON.name}: re-measure the exemptions")
        if cls[key] == "checked":
            out.append((a, b))
    return out


# The jaw's designed contacts (option (e), decision 048): exempt from the contact-only check of the gripper-internal pairs.
DESIGNED_CONTACTS = frozenset({("lower_wedge_grip", "upper_tip_block"), ("upper_stage", "upper_tip_block")})


@lru_cache(maxsize=1)
def contact_only_labels() -> frozenset[tuple[str, str]]:
    """The pairs checked for contact only (no margin): every gripper_internal pair but the designed contacts."""
    return frozenset(k for k, c in classes().items() if c == "gripper_internal" and k not in DESIGNED_CONTACTS)


def contact_only_pairs(model: mujoco.MjModel, geoms, prefix: str) -> list[tuple[int, int]]:
    """checked_pairs for the contact-only pairs (contact_only_labels); every pair must be in the file."""
    cls = classes()
    want = contact_only_labels()
    out = []
    for a, b in itertools.combinations(sorted(int(g) for g in geoms), 2):
        key = pair_key(geom_label(model, a, prefix), geom_label(model, b, prefix))
        if key not in cls:
            raise KeyError(f"geom pair {key} of arm {prefix!r} is not in {SELF_JSON.name}: re-measure the exemptions")
        if key in want:
            out.append((a, b))
    return out


def distance(model: mujoco.MjModel, data: mujoco.MjData, a: int, b: int) -> float:
    """decision 006's signed distance (CollisionChecker.geom_distance) on any model and data."""
    if model.geom_type[a] == _BOX and model.geom_type[b] == _BOX:
        return box_box_distance(data.geom_xpos[a], data.geom_xmat[a].reshape(3, 3), model.geom_size[a],
                                data.geom_xpos[b], data.geom_xmat[b].reshape(3, 3), model.geom_size[b])
    return float(mujoco.mj_geomDistance(model, data, a, b, 1.0, None))


# ---------------------------------------------------------------------------
# The measurement model: one cloth arm with every degree of freedom
# ---------------------------------------------------------------------------


@dataclass
class MeasurementModel:
    """One cloth arm at the origin (no table) with the jaw's slide free and decision 031's sprung fingertips (the
    cloth scene's construction): nine degrees of freedom, `dofs` (unprefixed), with their ranges [lo, hi]."""

    side: str
    model: mujoco.MjModel
    data: mujoco.MjData
    dofs: tuple[str, ...]
    qadr: np.ndarray
    jids: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    geoms: list[int]
    labels: dict[str, int]

    @property
    def prefix(self) -> str:
        return f"{self.side}_"

    def random_q(self, rng: np.random.Generator) -> np.ndarray:
        return self.lo + rng.random(len(self.dofs)) * (self.hi - self.lo)

    def q_at(self, q6, jaw: float = 0.0, flex=(0.0, 0.0)) -> np.ndarray:
        return np.r_[np.asarray(q6, float), jaw, flex]

    def set(self, q) -> None:
        self.data.qpos[self.qadr] = np.asarray(q, float)
        mujoco.mj_kinematics(self.model, self.data)

    def geom(self, label: str) -> int:
        return self.labels[label]

    def distance(self, a: int, b: int) -> float:
        return distance(self.model, self.data, a, b)

    def path_dofs(self, a: int, b: int) -> list[str]:
        """The degrees of freedom that move geom a against geom b: the joints of the bodies below their common
        ancestor, on either side."""
        m = self.model

        def chain(g: int) -> list[int]:
            out, bd = [], int(m.geom_bodyid[g])
            while bd > 0:
                out.append(bd)
                bd = int(m.body_parentid[bd])
            return out

        ca, cb = chain(a), chain(b)
        common = set(ca) & set(cb)
        bodies = [x for x in ca + cb if x not in common]
        names = []
        for bd in bodies:
            for j in range(m.body_jntadr[bd], m.body_jntadr[bd] + m.body_jntnum[bd]):
                names.append((mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "")[len(self.prefix):])
        return [d for d in self.dofs if d in names]


@lru_cache(maxsize=2)
def measurement_model(side: str) -> MeasurementModel:
    from hardware.gripper import model as M
    from training.executor import motion as MO
    from training.executor.scene import FLEXURES, _add_flexures, flexure_params
    from training.kinematics.ik import ARM_JOINTS, load_planning_limits

    parent = mujoco.MjSpec()
    parent.modelname = f"selfcheck_{side}"
    parent.compiler.fusestatic = False
    parent.option.timestep = 0.005
    frame = parent.worldbody.add_frame(pos=[0.0, 0.0, 0.0])
    parent.attach(M.variant_arm_spec(side, jaw_q=None), frame=frame, prefix="")
    _add_flexures(parent, side)
    m = parent.compile()
    d = mujoco.MjData(m)
    p = f"{side}_"
    dofs = (*ARM_JOINTS, "gripper", *(st for _, st, _ in FLEXURES))
    jids = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, p + n) for n in dofs])
    if jids.min() < 0:
        raise KeyError(f"measurement model lacks one of {dofs}")
    lim = load_planning_limits()
    travel = [flexure_params(st)["travel_m"] for _, st, _ in FLEXURES]
    lo = np.r_[lim[:, 0], MO.JAW_OPEN_Q, [-t for t in travel]]
    hi = np.r_[lim[:, 1], MO.JAW_CLOSED_Q, [0.0] * len(travel)]
    bodies = {b for b in range(m.nbody) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith(p)}
    geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies and (m.geom_contype[g] or m.geom_conaffinity[g])]
    labels = {geom_label(m, g, p): g for g in geoms}
    if len(labels) != len(geoms):
        raise ValueError("two collision geoms of one arm share a label")
    mm = MeasurementModel(side, m, d, dofs, np.array([m.jnt_qposadr[j] for j in jids]), jids, lo, hi, geoms, labels)
    mm.set(mm.q_at(np.zeros(6)))
    return mm


# ---------------------------------------------------------------------------
# Runtime count
# ---------------------------------------------------------------------------


@lru_cache(maxsize=2)
def _pre_run_levers(side: str) -> np.ndarray:
    """The pre-run check's levers for one cloth arm (decision 006's joint_levers on compose_cloth_rig's boxes, six arm
    joints), the larger of jaw open and closed."""
    from hardware.gripper import model as M
    from training.executor import motion as MO
    from training.kinematics.collision import CollisionChecker
    from training.kinematics.rig import ArmPlacement

    out = np.zeros(6)
    for jaw_q in (MO.JAW_OPEN_Q, MO.JAW_CLOSED_Q):
        cc = CollisionChecker(M.compose_cloth_rig([ArmPlacement(side)], table=False, jaw_q=jaw_q))
        out = np.maximum(out, cc.levers[f"{side}_"][:6])
    return out


class SelfContactMonitor:
    """Counts self-contacts of each arm on the checked pairs and the contact-only pairs, every call (module docstring).
    `arms` are the cloth scene's ArmIndex records (training.executor.scene).

    One step apart (PR #37's review): called after mj_step, the distances use the geom poses of the state the step
    started from, while `_state` (the CAD maps and the sweep) reads the joint positions the step has already advanced."""

    def __init__(self, model: mujoco.MjModel, arms: dict, margin: float = SELF_MARGIN_M):
        self.model = model
        self.arms = arms
        self.margin = float(margin)
        self.sides = list(arms)
        self.pairs: dict[str, np.ndarray] = {}
        self.names: dict[str, list[str]] = {}
        for s in self.sides:
            pr = checked_pairs(model, arms[s].geoms, f"{s}_")
            self.pairs[s] = np.array(pr, dtype=int).reshape(-1, 2)
            self.names[s] = [f"{s}: {' / '.join(pair_key(geom_label(model, a, f'{s}_'), geom_label(model, b, f'{s}_')))}"
                             for a, b in pr]
        self.contact_pairs: dict[str, np.ndarray] = {}
        self.contact_names: dict[str, list[str]] = {}
        for s in self.sides:
            pr = contact_only_pairs(model, arms[s].geoms, f"{s}_")
            self.contact_pairs[s] = np.array(pr, dtype=int).reshape(-1, 2)
            self.contact_names[s] = [
                f"{s}: {' / '.join(pair_key(geom_label(model, a, f'{s}_'), geom_label(model, b, f'{s}_')))} (contact only)"
                for a, b in pr]
        self.min_contact_only = {s: math.inf for s in self.sides}
        self.levers = {s: _pre_run_levers(s) for s in self.sides}
        self.steps = 0
        self.contact_steps = {s: 0 for s in self.sides}
        self.by_segment: dict[str, dict[str, int]] = {}
        self.by_pair: dict[str, int] = {}
        self.min_distance = {s: math.inf for s in self.sides}
        self.max_sweep = {s: 0.0 for s in self.sides}
        self._prev: dict[str, np.ndarray] = {}

    def _state(self, data: mujoco.MjData, s: str) -> np.ndarray:
        a = self.arms[s]
        return np.r_[data.qpos[a.qadr], data.qpos[a.flex_qadr]] if len(a.flex_qadr) else data.qpos[a.qadr].copy()

    def update(self, data: mujoco.MjData, segment: str) -> None:
        m = self.model
        self.steps += 1
        for s in self.sides:
            st = self._state(data, s)
            if s in self._prev:
                dq = np.abs(st - self._prev[s])
                self.max_sweep[s] = max(self.max_sweep[s], float(dq[:6] @ self.levers[s] + dq[6:].sum()))
            self._prev[s] = st
            pr = self.pairs[s]
            g1, g2 = pr[:, 0], pr[:, 1]
            lb = np.linalg.norm(data.geom_xpos[g1] - data.geom_xpos[g2], axis=1) - m.geom_rbound[g1] - m.geom_rbound[g2]
            near = np.flatnonzero(lb < self.margin)
            hit = []
            for i in near:
                dist = distance(m, data, int(g1[i]), int(g2[i]))
                self.min_distance[s] = min(self.min_distance[s], dist)
                if dist < 0.0:
                    hit.append(int(i))
            if not len(near) and len(lb):
                self.min_distance[s] = min(self.min_distance[s], max(float(lb.min()), self.margin))
            names = [self.names[s][i] for i in hit]
            names += self._contact_only(data, s)
            names += [f"{s}: {' / '.join(pair)} (CAD map)" for pair in cad_map_hits(st[:6])]
            if names:
                self.contact_steps[s] += 1
                seg = self.by_segment.setdefault(segment, {x: 0 for x in self.sides})
                seg[s] += 1
                for n in names:
                    self.by_pair[n] = self.by_pair.get(n, 0) + 1

    def _contact_only(self, data: mujoco.MjData, s: str) -> list[str]:
        """The contact-only pairs of arm s in contact now (signed distance < 0); tracks their smallest distance."""
        m, pr = self.model, self.contact_pairs[s]
        if not len(pr):
            return []
        g1, g2 = pr[:, 0], pr[:, 1]
        lb = np.linalg.norm(data.geom_xpos[g1] - data.geom_xpos[g2], axis=1) - m.geom_rbound[g1] - m.geom_rbound[g2]
        out = []
        best = math.inf
        for i in np.argsort(lb, kind="stable"):
            if lb[i] >= 0.0 and lb[i] >= best:
                break
            dist = distance(m, data, int(g1[i]), int(g2[i]))
            best = min(best, dist)
            if dist < 0.0:
                out.append(self.contact_names[s][int(i)])
        self.min_contact_only[s] = min(self.min_contact_only[s], best)
        return out

    def result(self) -> dict:
        return {"steps": self.steps, "margin_m": self.margin, "contact_steps": dict(self.contact_steps),
                "contact_steps_by_segment": {k: dict(v) for k, v in self.by_segment.items()},
                "contact_steps_by_pair": dict(sorted(self.by_pair.items())),
                "min_distance_m": {s: (None if not math.isfinite(v) else round(v, 6)) for s, v in self.min_distance.items()},
                "max_step_sweep_m": {s: round(v, 6) for s, v in self.max_sweep.items()},
                "pairs_checked": {s: int(len(self.pairs[s])) for s in self.sides},
                "contact_only_pairs_checked": {s: int(len(self.contact_pairs[s])) for s in self.sides},
                "min_contact_only_distance_m": {s: (None if not math.isfinite(v) else round(v, 6))
                                                for s, v in self.min_contact_only.items()},
                "designed_contacts_exempt": sorted(map(list, DESIGNED_CONTACTS)),
                "min_distance_note": "the smallest distance evaluated; a value equal to the margin means no checked pair "
                                     "came within the margin (pairs farther than the margin by their bounding spheres "
                                     "are not evaluated)"}


# ---------------------------------------------------------------------------
# The measurement (a registered run)
# ---------------------------------------------------------------------------

GRID_POINTS = {1: 721, 2: 81, 3: 21}  # points per joint for a grid over 1, 2 or 3 joints


def _lever_slack(mm: MeasurementModel, a: int, b: int, dofs: list[str], steps: dict[str, float]) -> float:
    """How much the pair's distance can change between neighbouring grid points: half a step of each joint times its
    lever (decision 006's joint_levers over the two geoms; 1 for a slide)."""
    m, d = mm.model, mm.data
    out = 0.0
    for name in dofs:
        j = int(mm.jids[mm.dofs.index(name)])
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
            lev = float(joint_levers(m, d, [j], [a, b])[0])
        else:
            lev = 1.0
        out += lev * steps[name] / 2
    return out


def _grid(mm: MeasurementModel, dofs: list[str]) -> tuple[np.ndarray, dict[str, float]]:
    n = GRID_POINTS[len(dofs)]
    axes, steps = [], {}
    for name in dofs:
        k = mm.dofs.index(name)
        axes.append(np.linspace(mm.lo[k], mm.hi[k], n))
        steps[name] = float((mm.hi[k] - mm.lo[k]) / (n - 1))
    base = mm.q_at(np.zeros(6))
    qs = np.repeat(base[None, :], n ** len(dofs), axis=0)
    combos = np.array(list(itertools.product(*axes)))
    for i, name in enumerate(dofs):
        qs[:, mm.dofs.index(name)] = combos[:, i]
    return qs, steps


def _servo_free_wrist_box(side: str) -> tuple[np.ndarray, np.ndarray]:
    """(centre, half-sizes) in the wrist_yaw body frame of the AABB of wrist_yaw's mesh without the gripper servo's
    shells (decision 003: the CAD export put the gripper servo in wrist_yaw although it rides on Fixed_Jaw; the
    joint-limit sweep's reassignment rule, tools.joint_limit_sweep.REASSIGN_RADIUS_MM around its shaft)."""
    from tools import servo_shells
    from tools.arm_model import asset_dir, shell_ids, stl_triangles
    from tools.joint_limit_sweep import REASSIGN_RADIUS_MM

    t = stl_triangles((asset_dir(side) / f"{side}_wrist_yaw.STL").read_bytes())
    lab = shell_ids(t)
    sel = np.zeros(len(t), bool)
    srv = [s for s in servo_shells.find_servos() if s.joint == "gripper"]
    if len(srv) != 1 or srv[0].link != "wrist_yaw":
        raise RuntimeError("expected the gripper servo in wrist_yaw (decision 003)")
    for i in np.unique(lab):
        pts = t[lab == i].reshape(-1, 3)
        if np.linalg.norm((pts.max(0) + pts.min(0)) / 2 * 1000 - srv[0].shaft.center_mm) <= REASSIGN_RADIUS_MM:
            sel |= lab == i
    v = t[~sel].reshape(-1, 3)
    return (v.min(0) + v.max(0)) / 2, (v.max(0) - v.min(0)) / 2


def _servo_free_distance(mm: MeasurementModel, wy: int, other: int, box: tuple[np.ndarray, np.ndarray]) -> float:
    """Distance from the servo-free wrist_yaw box to the other geom (a box, or a cylinder's bounding box: a lower
    bound on the distance to the cylinder)."""
    m, d = mm.model, mm.data
    b = int(m.geom_bodyid[wy])
    r = d.xmat[b].reshape(3, 3)
    c = d.xpos[b] + r @ box[0]
    if m.geom_type[other] == _BOX:
        s2 = m.geom_size[other]
    elif m.geom_type[other] == mujoco.mjtGeom.mjGEOM_CYLINDER:
        s2 = np.array([m.geom_size[other][0], m.geom_size[other][0], m.geom_size[other][1]])
    else:
        raise NotImplementedError(f"geom type {m.geom_type[other]}")
    return box_box_distance(c, r, box[1], d.geom_xpos[other], d.geom_xmat[other].reshape(3, 3), s2)


def require_artefact_evidence(rec: dict) -> None:
    """Refuse a `collider_artefact` without its evidence (module docstring; review of PR #37). Exempt as a box artefact
    only: wrist_yaw's box against another geom, with wrist_yaw's box without the gripper servo's shells clear of that
    geom (distance > 0) over the pair's configurations. Anything else below the margin at a park may be a real
    near-contact of a changed arm: raise, and classify it by hand."""
    a, b = rec["a"], rec["b"]
    if "link:wrist_yaw" not in (a, b):
        raise RuntimeError(f"{a}/{b}: below the margin at a park but not wrist_yaw's box, so not a known "
                           "collider_artefact: classify by hand")
    ev = (rec.get("evidence") or {}).get("servo_free_wrist_box")
    if ev is None or not float(ev["min_m"]) > 0.0:
        got = None if ev is None else ev["min_m"]
        raise RuntimeError(f"{a}/{b}: wrist_yaw's box without the gripper servo is not clear of the part (min {got} m), "
                           "so not a collider_artefact: classify by hand")


def _measure_cad_map(mm: MeasurementModel, la: str, lb: str, joints: list[str]) -> dict:
    """decision 003's CAD rule for two stock links over a grid of the two joints that move them (their planning
    ranges, cells of at most CAD_MAP_CELL_RAD; the other joints do not move the pair), with the box distance alongside
    for comparison."""
    from tools.joint_limit_sweep import N_MIN, VOXEL_M, Arm

    arm = Arm("left")
    k = [mm.dofs.index(j) for j in joints]
    lo, hi = mm.lo[k], mm.hi[k]
    n = [int(math.ceil((hi[i] - lo[i]) / CAD_MAP_CELL_RAD)) + 1 for i in range(2)]
    axes = [np.linspace(lo[i], hi[i], n[i]) for i in range(2)]
    over = np.zeros(n, bool)
    box = np.zeros(n)
    a, b = mm.geom(la), mm.geom(lb)
    for i, x in enumerate(axes[0]):
        for j, y in enumerate(axes[1]):
            q7 = np.zeros(7)
            q7[k[0]], q7[k[1]] = x, y
            over[i, j] = arm.overlap(la[len("link:"):], lb[len("link:"):], arm.poses(q7)) > N_MIN
            q = mm.q_at(np.zeros(6))
            q[k[0]], q[k[1]] = x, y
            mm.set(q)
            box[i, j] = mm.distance(a, b)
    mm.set(mm.q_at(np.zeros(6)))
    step = (hi - lo) / (np.array(n) - 1)
    return {"joints": list(joints), "points": n, "lo": [float(x) for x in lo],
            "step": [float(x) for x in step], "rule": f"Arm.overlap > N_MIN = {N_MIN} points, voxel {VOXEL_M} m, "
            "gripper servo reassigned to Fixed_Jaw (tools.joint_limit_sweep, decision 003)",
            "overlapping_nodes": int(over.sum()), "nodes": int(over.size),
            "box_m_at_overlap": {"max": round(float(box[over].max()), 6)} if over.any() else None,
            "box_m_where_clear": {"min": round(float(box[~over].min()), 6),
                                  "fraction_below_margin": round(float(np.mean(box[~over] < SELF_MARGIN_M)), 4)},
            "rows": ["".join("1" if v else "0" for v in row) for row in over]}


def measure(samples: int, seed: int) -> dict:
    """Classify every pair of one cloth arm's collision geoms (module docstring)."""
    from training.executor.scene import park_q
    from training.seeds import training_rng

    park = park_q()
    out_pairs = []
    per_side: dict[str, dict] = {}
    for side in ("left", "right"):
        mm = measurement_model(side)
        rng = training_rng(seed)
        rand = np.array([mm.random_q(rng) for _ in range(samples)])
        labels = sorted(mm.labels)
        pairs = list(itertools.combinations(labels, 2))
        dist_r = np.zeros((samples, len(pairs)))
        for i, q in enumerate(rand):
            mm.set(q)
            for k, (la, lb) in enumerate(pairs):
                dist_r[i, k] = mm.distance(mm.geom(la), mm.geom(lb))
        parks = {}
        for s2 in ("left", "right"):
            mm.set(mm.q_at(park[s2]))
            parks[s2] = [mm.distance(mm.geom(la), mm.geom(lb)) for la, lb in pairs]
        recs = {}
        for k, (la, lb) in enumerate(pairs):
            a, b = mm.geom(la), mm.geom(lb)
            dofs = mm.path_dofs(a, b)
            rec: dict = {"a": la, "b": lb, "path_dofs": dofs, "random_samples": samples}
            vals = dist_r[:, k]
            qs = rand
            if 1 <= len(dofs) <= 3:
                gq, steps = _grid(mm, dofs)
                gv = np.empty(len(gq))
                for i, q in enumerate(gq):
                    mm.set(q)
                    gv[i] = mm.distance(a, b)
                mm.set(mm.q_at(np.zeros(6)))
                rec["grid"] = {"joints": dofs, "points_per_joint": GRID_POINTS[len(dofs)],
                               "step": {n: round(v, 6) for n, v in steps.items()}, "points": int(len(gq)),
                               "max_m": round(float(gv.max()), 6), "slack_m": round(_lever_slack(mm, a, b, dofs, steps), 6)}
                vals = np.r_[gv, vals]
                qs = np.vstack([gq, rand])
            elif not dofs:
                mm.set(mm.q_at(np.zeros(6)))
                v0 = mm.distance(a, b)
                rec["grid"] = {"joints": [], "points": 1, "max_m": round(v0, 6), "slack_m": 0.0}
                vals = np.r_[v0, vals]
                qs = np.vstack([mm.q_at(np.zeros(6)), rand])
            i_max = int(np.argmax(vals))
            rec.update({"contact_fraction": round(float(np.mean(vals <= 0.0)), 4),
                        "below_margin_fraction": round(float(np.mean(vals < SELF_MARGIN_M)), 4),
                        "min_m": round(float(vals.min()), 6), "max_m": round(float(vals.max()), 6),
                        "park_m": {s2: round(float(parks[s2][k]), 10) for s2 in ("left", "right")}})
            if vals.max() <= 0.0:
                rec["class"] = "contact_everywhere"
                g = rec.get("grid")
                rec["proven"] = bool(g is not None and g["max_m"] + g["slack_m"] <= 0.0)
            elif set(dofs) <= set(GRIPPER_DOFS):
                rec["class"] = "gripper_internal"
            elif la.startswith("link:") and lb.startswith("link:") and len(dofs) == 2 and set(dofs) <= set(mm.dofs[:6]):
                rec["class"] = "cad_map"
                rec["cad_map"] = _measure_cad_map(mm, la, lb, dofs) if side == "left" else None
            elif min(rec["park_m"].values()) < SELF_MARGIN_M:
                rec["class"] = "collider_artefact"
            else:
                rec["class"] = "checked"
                if vals.max() < SELF_MARGIN_M:
                    raise RuntimeError(f"{la}/{lb}: never at the margin, yet not at a park: classify by hand")
                rec["witness_q"] = [round(float(x), 9) for x in qs[i_max]]
                mm.set(rec["witness_q"])
                if mm.distance(a, b) < SELF_MARGIN_M:  # the rounding moved it
                    rec["witness_q"] = [float(x) for x in qs[i_max]]
                mm.set(mm.q_at(np.zeros(6)))
            if rec["class"] == "collider_artefact":
                ev: dict = {}
                if "link:wrist_yaw" in (la, lb):
                    other = b if la == "link:wrist_yaw" else a
                    box = _servo_free_wrist_box(side)
                    gq = _grid(mm, dofs)[0] if 1 <= len(dofs) <= 3 else rand
                    sv = []
                    for q in np.vstack([gq, rand]):
                        mm.set(q)
                        sv.append(_servo_free_distance(mm, mm.geom("link:wrist_yaw"), other, box))
                    mm.set(mm.q_at(np.zeros(6)))
                    ev["servo_free_wrist_box"] = {
                        "min_m": round(float(min(sv)), 6), "configurations": len(sv),
                        "box_centre_m": [round(float(x), 6) for x in box[0]], "box_half_m": [round(float(x), 6) for x in box[1]],
                        "note": "wrist_yaw's box without the gripper servo's shells (decision 003); a cylinder is taken "
                                "as its bounding box, so the distance is a lower bound"}
                rec["evidence"] = ev
                require_artefact_evidence(rec)
            recs[pair_key(la, lb)] = rec
        per_side[side] = recs
    left, right = per_side["left"], per_side["right"]
    if set(left) != set(right) or any(left[k]["class"] != right[k]["class"] for k in left):
        raise RuntimeError("the two arms classify differently: decision 002 says they are copies")
    for k, rec in left.items():
        rec["right"] = {x: right[k][x] for x in ("contact_fraction", "below_margin_fraction", "min_m", "max_m")}
        if rec["class"] == "cad_map":
            rec["cad_map_note"] = ("measured on the left arm's CAD meshes; the right arm is a byte copy (decision 002) "
                                   "with the same joint conventions, and its box distances over the pair's grid equal "
                                   "the left's (right.min_m, right.max_m)")
        if "evidence" in right[k] and "servo_free_wrist_box" in right[k]["evidence"]:
            rec.setdefault("evidence", {})["servo_free_wrist_box_right_min_m"] = \
                right[k]["evidence"]["servo_free_wrist_box"]["min_m"]
        out_pairs.append(rec)
    out_pairs.sort(key=lambda r: (CLASSES.index(r["class"]), r["a"], r["b"]))
    mm = measurement_model("left")
    return {"margin_m": SELF_MARGIN_M, "classes": list(CLASSES), "exempt_classes": list(EXEMPT_CLASSES),
            "dofs": list(mm.dofs), "lo": [round(float(x), 6) for x in mm.lo], "hi": [round(float(x), 6) for x in mm.hi],
            "samples": samples, "seed": seed, "grid_points_per_joint": {str(k): v for k, v in GRID_POINTS.items()},
            "counts": {c: sum(1 for p in out_pairs if p["class"] == c) for c in CLASSES}, "pairs": out_pairs}


def cmd_measure(args) -> int:
    from training.cloth import fold_rate as fr
    from training.cloth import sweep
    from training.executor import run as xr

    rec0 = fr.record_fields()
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + f"-D-{args.slug}"
    power = {"start": sweep.power_state()}
    t0 = time.perf_counter()
    data = measure(args.samples, args.seed)
    wall = time.perf_counter() - t0
    power["end"] = sweep.power_state()
    data = {"run_id": run_id, "generated_by": "python -m training.executor.selfcheck measure", **data}
    text = json.dumps(data, indent=1) + "\n"
    SELF_JSON.write_text(text)
    out = xr.REPO_ROOT / "runs" / run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "self_collision.json").write_text(text)
    cfg = {"stage": "executor-selfcheck-exemptions", "samples": args.samples, "seed": args.seed,
           "margin_m": SELF_MARGIN_M, "grid_points_per_joint": GRID_POINTS, "cad_map_cell_rad": CAD_MAP_CELL_RAD,
           "model": "models/rig-cloth arms (decision 031), jaw slide free, sprung tips (decision 045 option 9)"}
    metrics = {"counts": data["counts"], "pairs": len(data["pairs"]),
               "exempt": {c: [f"{p['a']} / {p['b']}" for p in data["pairs"] if p["class"] == c] for c in EXEMPT_CLASSES}}
    notes = ("Decision 045 addendum: every pair of the cloth arm's collision geoms classified for the per-arm self check "
             "(contact everywhere, gripper-internal, collider artefact at a park, two-joint stock-link pairs on decision "
             "003's CAD map, checked on the boxes). No cloth, no physics. Not a gate run.")
    if args.notes:
        notes += " " + args.notes
    fr._append_registry(xr._line(rec0, run_id, now, cfg, [args.seed], wall, power, metrics,
                                 [f"runs/{run_id}/self_collision.json", "training/executor/self_collision.json"], notes,
                                 args.supersedes))
    fr._copy_raw(out, run_id)
    print(json.dumps(data["counts"]), f"wrote {SELF_JSON.name}, registry line {run_id}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m training.executor.selfcheck")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("measure")
    s.add_argument("--samples", type=int, default=3000)
    s.add_argument("--seed", type=int, default=4500)  # training range (decision 001)
    s.add_argument("--slug", default="executor-selfcheck-exemptions")
    s.add_argument("--supersedes", default=None)
    s.add_argument("--notes", default=None)
    args = ap.parse_args(argv)
    return {"measure": cmd_measure}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
