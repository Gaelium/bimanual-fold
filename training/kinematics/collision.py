"""Arm-arm and arm-table collision checks on a native rig (decision 006).

Geometry is whatever the rig model collides (training.kinematics.rig: "box" =
Simulo's URDF bounding boxes plus the gripper's explicit boxes; "hull" =
convex-hull meshes plus the gripper's boxes).

Distances (signed: negative = penetration depth):
- box-box: EXACT. Separated boxes: the Euclidean distance between the two
  solids, the unique minimum of |c1 + R1 u1 - c2 - R2 u2| over |u1| <= s1,
  |u2| <= s2 (a 6-variable bounded least-squares problem, solved here by
  scipy's BVLS). Overlapping boxes: minus the smallest overlap of their
  projections over the 15 separating-axis-theorem axes (the 6 face normals and
  the 9 non-degenerate edge cross products), which is the penetration depth.
- any pair involving a non-box geom (hull meshes): mujoco.mj_geomDistance
  with distmax = CLEARANCE_QUERY_MAX_M.
- geom-table: EXACT against the plane z = 0 (the table top): the lowest point
  of the geom (box corners, mesh vertices, or the analytic support of a
  sphere/capsule/cylinder) minus 0.

Why not mj_geomDistance everywhere: in MuJoCo 3.7.0 with its default native
CCD it returns 0.0 for some clearly separated box pairs (for example a 15 cm
gap between a gripper box and the table box), and libccd (mjDSBL_NATIVECCD)
is worse; decision 006 has the measurements.

Pairs are screened with bounding spheres (MuJoCo geom_rbound): |c1 - c2| -
rb1 - rb2 is a lower bound on the distance, so pairs are evaluated in
ascending order of that bound and the scan stops once the bound exceeds both
the margin and the smallest distance found. The reported minimum is exact.

Rules (constants frozen in decision 006):
- arm-arm: a configuration passes when the smallest signed distance between
  any geom of one arm and any geom of another arm (bases included) is >=
  ARM_ARM_MARGIN_M. Distances below 0 are contacts.
- arm-table: passes when every non-base geom of each arm has signed distance
  >= ARM_TABLE_MARGIN_M to the table plane, except geoms the caller allows
  (the lower fingertip during a scoop, spec gate S3), which must have signed
  distance >= ALLOWED_TABLE_MIN_M (-3 mm: at most spec C2's 3 mm of give).
- every call sets every arm of the rig (no arm keeps a configuration from an
  earlier call).
- trajectory: waypoints are joined by straight lines in joint space, sampled
  (both ends included) so that between consecutive samples no joint moves
  more than TRAJ_MAX_STEP_RAD and sum over arms and joints of |dq_j| L_j <=
  TRAJ_MAX_SWEEP_M, where the lever L_j bounds the distance from joint j's
  anchor to any point of any collision geom it moves. That sum bounds how far
  any geom point moves between samples, so a trajectory whose samples all
  pass keeps arm-arm clearance >= ARM_ARM_MARGIN_M - TRAJ_MAX_SWEEP_M / 2
  (5 mm) and table clearance >= ARM_TABLE_MARGIN_M - TRAJ_MAX_SWEEP_M / 2
  (0 mm; allowed geoms >= ALLOWED_TABLE_MIN_M - TRAJ_MAX_SWEEP_M / 2) along
  every segment, not only at the samples.

Per-arm self-collision (decision 045's addendum; decision 006's open item), only when the caller gives the pairs:
- self: a configuration passes when every given pair of geoms of one arm (`self_pairs`, by name prefix; the caller
  leaves out the pairs it exempts) has signed distance >= SELF_MARGIN_M, with the same exact distances and the same
  bounding-sphere screening as arm-arm (the reported minimum and violations equal a brute-force scan).
- trajectory(check_self=True) checks it at every sample. Within one arm (a serial chain) the joints above both geoms
  move them rigidly together, and the others move one geom, in the other's frame, by at most sum_j |dq_j| L_j <=
  TRAJ_MAX_SWEEP_M between samples. So a passing trajectory keeps every checked pair >= SELF_MARGIN_M -
  TRAJ_MAX_SWEEP_M / 2 = 0 apart along every segment: no self-contact between samples either.
- Without self_pairs (every earlier caller) nothing changes: no self check, and every arm-arm and arm-table result is
  the same.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import mujoco
import numpy as np
from scipy.optimize import lsq_linear

from training.kinematics.ik import ARM_JOINTS
from training.kinematics.rig import Rig

ARM_ARM_MARGIN_M = 0.010
ARM_TABLE_MARGIN_M = 0.005
ALLOWED_TABLE_MIN_M = -0.003  # allowed geoms (scoop fingertip) may go at most 3 mm into the table (spec C2)
CLEARANCE_QUERY_MAX_M = 1.0  # distmax for mj_geomDistance (non-box pairs only)
TRAJ_MAX_STEP_RAD = 0.02
TRAJ_MAX_SWEEP_M = 0.010  # bound on how far any geom point (summed over arms) moves between samples
# One arm against itself (decision 045's addendum): the smallest margin at which decision 006's sampling guarantees no
# self-contact between samples (SELF_MARGIN_M - TRAJ_MAX_SWEEP_M / 2 = 0, as for the table), and spec E3's per-arm
# 5 mm tip-error threshold for refitting joint offsets.
SELF_MARGIN_M = 0.005
ARM_JOINTS_WITH_GRIPPER = (*ARM_JOINTS, "gripper")
_BOX = mujoco.mjtGeom.mjGEOM_BOX
_MESH = mujoco.mjtGeom.mjGEOM_MESH


# ---------------------------------------------------------------------------
# Exact distances
# ---------------------------------------------------------------------------


def box_box_distance(
    c1: np.ndarray, r1: np.ndarray, s1: np.ndarray, c2: np.ndarray, r2: np.ndarray, s2: np.ndarray
) -> float:
    """Signed distance between two solid boxes (centre, rotation, half-sizes)."""
    a = np.hstack([r1, -r2])
    b = np.asarray(c2, float) - np.asarray(c1, float)
    lo = np.concatenate([-s1, -s2])
    sol = lsq_linear(a, b, bounds=(lo, -lo), method="bvls", tol=1e-14)
    if sol.status < 1:  # 0: iteration limit; -1: no progress. Never seen (decision 006), but this is a safety check.
        raise RuntimeError(f"box-box distance: BVLS did not converge (status {sol.status}: {sol.message})")
    dist = float(np.linalg.norm(a @ sol.x - b))
    if dist > 1e-9:
        return dist
    axes = [r1[:, i] for i in range(3)] + [r2[:, i] for i in range(3)]
    for i in range(3):
        for j in range(3):
            v = np.cross(r1[:, i], r2[:, j])
            n = float(np.linalg.norm(v))
            if n > 1e-9:
                axes.append(v / n)
    overlap = math.inf
    for ax in axes:
        ov = float(np.abs(r1.T @ ax) @ s1 + np.abs(r2.T @ ax) @ s2 - abs(b @ ax))
        overlap = min(overlap, ov)
    return -max(overlap, 0.0)


def joint_levers(model: mujoco.MjModel, data: mujoco.MjData, joints: Sequence[int], geoms: Sequence[int]) -> np.ndarray:
    """Per hinge joint j, an upper bound L_j on |p - anchor_j| over every point p of the given geoms that j moves.

    For a geom g on a body below j, with a_k the anchor of the nearest jointed
    body at or above g's body and a_j ... a_k the anchors of the jointed bodies
    on the path from j down to it:
        L_j(g) = |x_g - a_k| + rbound_g + sum of |a_(i+1) - a_i| along the path,
    and L_j = max over g (0 if j moves none of them). Each term joins two points
    fixed in one body's frame, so L_j does not depend on the configuration.
    Then a straight joint-space move dq displaces every geom point by at most
    sum_j |dq_j| L_j. `data` must hold kinematics (any configuration).
    """
    jset = {int(j) for j in joints}
    for j in jset:
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(f"joint {j} is not a hinge")
    out = np.zeros(len(joints))
    for g in geoms:
        anchors: list[tuple[int, np.ndarray]] = []  # (joint, anchor) from g's body upward
        b = int(model.geom_bodyid[g])
        while b > 0:
            for j in range(model.body_jntadr[b], model.body_jntadr[b] + model.body_jntnum[b]):
                anchors.append((j, data.xanchor[j].copy()))
            b = int(model.body_parentid[b])
        if not anchors:
            continue
        reach = float(np.linalg.norm(data.geom_xpos[g] - anchors[0][1])) + float(model.geom_rbound[g])
        for i, (j, a) in enumerate(anchors):
            if i > 0:
                reach += float(np.linalg.norm(a - anchors[i - 1][1]))
            if j in jset:
                k = list(joints).index(j)
                out[k] = max(out[k], reach)
    return out


def plane_distance(model: mujoco.MjModel, data: mujoco.MjData, g: int, plane_z: float = 0.0) -> float:
    """Signed distance from geom g to the horizontal plane z = plane_z (lowest point minus plane_z)."""
    c = data.geom_xpos[g]
    r = data.geom_xmat[g].reshape(3, 3)
    s = model.geom_size[g]
    t = model.geom_type[g]
    if t == _BOX:
        low = c[2] - float(np.abs(r[2]) @ s)
    elif t == _MESH:
        mid = model.geom_dataid[g]
        v = model.mesh_vert[model.mesh_vertadr[mid] : model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
        low = float((c[2] + v @ r[2]).min())
    elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
        low = c[2] - s[0]
    elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        low = c[2] - abs(r[2, 2]) * s[1] - s[0]
    elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        low = c[2] - abs(r[2, 2]) * s[1] - s[0] * math.sqrt(max(0.0, 1.0 - r[2, 2] ** 2))
    else:
        raise NotImplementedError(f"plane distance for geom type {t}")
    return float(low - plane_z)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GeomPair:
    geom_a: int
    geom_b: int  # -1 for the table plane
    body_a: str
    body_b: str
    distance: float


@dataclass
class CheckResult:
    ok: bool
    min_distance: float
    closest: GeomPair | None
    violations: list[GeomPair] = field(default_factory=list)  # distance < margin

    @property
    def contacts(self) -> list[GeomPair]:
        return [v for v in self.violations if v.distance < 0]


@dataclass
class TrajectoryResult:
    ok: bool
    n_samples: int
    first_bad_sample: int | None  # index into the sample sequence
    first_bad_segment: int | None  # the sample lies between waypoints i and i + 1
    min_arm_arm: float  # over the samples checked (all of them when ok)
    min_arm_table: float
    min_self: float = math.inf  # one arm against itself, when the trajectory was checked with check_self
    min_self_contact: float = math.inf  # the contact-only self pairs (no margin), when checked with check_self


class CollisionChecker:
    def __init__(
        self,
        rig: Rig,
        *,
        arm_margin: float = ARM_ARM_MARGIN_M,
        table_margin: float = ARM_TABLE_MARGIN_M,
        allowed_min: float = ALLOWED_TABLE_MIN_M,
        self_pairs: Mapping[str, Iterable[tuple[int, int]]] | None = None,
        self_margin: float = SELF_MARGIN_M,
        self_contact_pairs: Mapping[str, Iterable[tuple[int, int]]] | None = None,
        geom_table_margins: Mapping[int, float] | None = None,
    ) -> None:
        """geom_table_margins: a table margin of its own for some geoms (geom id -> metres) in place of table_margin
        (decision 051: the cloth executor's upper post, a parameter of the executor); allowed geoms keep allowed_min."""
        self.rig = rig
        self.geom_table_margins = {int(g): float(v) for g, v in (geom_table_margins or {}).items()}
        self.model = rig.model
        self.data = mujoco.MjData(rig.model)
        self.arm_margin = arm_margin
        self.table_margin = table_margin
        self.allowed_min = allowed_min
        self.self_margin = self_margin
        self.prefixes = [a.name_prefix for a in rig.arms]
        self.arm_geoms = {p: rig.geom_ids(p) for p in self.prefixes}
        self.table_check_geoms = {p: rig.geom_ids(p, exclude_bodies=("Base",)) for p in self.prefixes}
        self.qadr: dict[str, np.ndarray] = {}
        self._jids: dict[str, list[int]] = {}
        for p in self.prefixes:
            ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, p + n) for n in ARM_JOINTS_WITH_GRIPPER]
            if min(ids) < 0:
                raise KeyError(f"arm {p!r} lacks joints {ARM_JOINTS_WITH_GRIPPER}")
            self.qadr[p] = np.array([self.model.jnt_qposadr[j] for j in ids])
            self._jids[p] = ids
        self._pairs = np.array(
            [
                (g1, g2)
                for a, b in itertools.combinations(self.prefixes, 2)
                for g1 in self.arm_geoms[a]
                for g2 in self.arm_geoms[b]
            ],
            dtype=int,
        ).reshape(-1, 2)
        mujoco.mj_kinematics(self.model, self.data)
        # Levers (m) per arm, in ARM_JOINTS_WITH_GRIPPER order (decision 006, trajectory sampling).
        self.levers = {p: joint_levers(self.model, self.data, self._jids[p], self.arm_geoms[p]) for p in self.prefixes}
        # One arm against itself: the caller's pairs (geom ids of that arm), none by default; self_pairs at
        # self_margin, self_contact_pairs for contact only (no margin: they fail when they touch).
        self.self_pairs = self._own_pairs(self_pairs, "self pairs")
        self.self_contact_pairs = self._own_pairs(self_contact_pairs, "self contact pairs")

    def _own_pairs(self, given: Mapping[str, Iterable[tuple[int, int]]] | None, what: str) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for p, pairs in (given or {}).items():
            if p not in self.arm_geoms:
                raise ValueError(f"{what} for unknown arm {p!r}; rig arms {self.prefixes}")
            arr = np.array([(int(a), int(b)) for a, b in pairs], dtype=int).reshape(-1, 2)
            own = set(self.arm_geoms[p])
            if not all(int(g) in own for g in arr.ravel()) or np.any(arr[:, 0] == arr[:, 1]):
                raise ValueError(f"{what} of arm {p!r} must be two different geoms of that arm")
            out[p] = arr
        return out

    # -- state ------------------------------------------------------------

    def set_config(self, qs: Mapping[str, Sequence[float]]) -> None:
        """Set every arm's joints (6 values, or 7 with the gripper last) by name prefix, then run kinematics.

        Every arm of the rig must be given, and 6 values put the gripper at
        its qpos0 (0 rad), so no joint keeps a value from an earlier call.
        """
        missing = [p for p in self.prefixes if p not in qs]
        unknown = [p for p in qs if p not in self.qadr]
        if missing or unknown:
            raise ValueError(f"every call sets every arm: missing {missing}, unknown {unknown}; rig arms {self.prefixes}")
        for p, q in qs.items():
            q = np.asarray(q, dtype=float)
            if q.shape not in ((6,), (7,)):
                raise ValueError(f"arm {p!r}: expected 6 or 7 joint values, got shape {q.shape}")
            adr = self.qadr[p]
            self.data.qpos[adr] = np.r_[q, self.model.qpos0[adr[6]]] if len(q) == 6 else q
        mujoco.mj_kinematics(self.model, self.data)

    def _body(self, g: int) -> str:
        if g < 0:
            return "table"
        return mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[g]) or ""

    def geom_distance(self, g1: int, g2: int) -> float:
        """Signed distance between two geoms at the current state (exact for box-box)."""
        m, d = self.model, self.data
        if m.geom_type[g1] == _BOX and m.geom_type[g2] == _BOX:
            return box_box_distance(
                d.geom_xpos[g1], d.geom_xmat[g1].reshape(3, 3), m.geom_size[g1],
                d.geom_xpos[g2], d.geom_xmat[g2].reshape(3, 3), m.geom_size[g2],
            )
        return float(mujoco.mj_geomDistance(m, d, g1, g2, CLEARANCE_QUERY_MAX_M, None))

    # -- checks on the current state -------------------------------------

    def arm_arm_now(self) -> CheckResult:
        if len(self._pairs) == 0:
            return CheckResult(True, math.inf, None)
        m, d = self.model, self.data
        g1, g2 = self._pairs[:, 0], self._pairs[:, 1]
        lb = np.linalg.norm(d.geom_xpos[g1] - d.geom_xpos[g2], axis=1) - m.geom_rbound[g1] - m.geom_rbound[g2]
        best: GeomPair | None = None
        bad: list[GeomPair] = []
        for i in np.argsort(lb, kind="stable"):
            if best is not None and lb[i] >= self.arm_margin and lb[i] >= best.distance:
                break
            a, b = int(g1[i]), int(g2[i])
            dist = self.geom_distance(a, b)
            pair = GeomPair(a, b, self._body(a), self._body(b), dist)
            if best is None or dist < best.distance:
                best = pair
            if dist < self.arm_margin:
                bad.append(pair)
        bad.sort(key=lambda p: p.distance)
        return CheckResult(not bad, math.inf if best is None else best.distance, best, bad)

    def arm_table_now(self, allowed: Mapping[str, Iterable[int]] | None = None) -> CheckResult:
        """Every non-base geom >= table_margin from the table (or its own geom_table_margins entry), allowed geoms >=
        allowed_min.

        min_distance and closest cover every checked geom, allowed ones included.
        """
        allow = {g for gs in (allowed or {}).values() for g in gs}
        best: GeomPair | None = None
        bad: list[GeomPair] = []
        for p in self.prefixes:
            for g in self.table_check_geoms[p]:
                dist = plane_distance(self.model, self.data, g)
                pair = GeomPair(g, -1, self._body(g), "table", dist)
                if best is None or dist < best.distance:
                    best = pair
                if dist < (self.allowed_min if g in allow else self.geom_table_margins.get(g, self.table_margin)):
                    bad.append(pair)
        bad.sort(key=lambda p: p.distance)
        return CheckResult(not bad, math.inf if best is None else best.distance, best, bad)

    def self_now(self, prefixes: Iterable[str] | None = None) -> CheckResult:
        """One arm against itself over the caller's self pairs (all arms, or the given ones): passes when every pair is
        >= self_margin apart. Exact distances with arm_arm_now's screening, so the minimum, the closest pair and the
        violations equal a brute-force scan over the pairs."""
        return self._pairs_now(self.self_pairs, prefixes, self.self_margin)

    def self_contact_now(self, prefixes: Iterable[str] | None = None) -> CheckResult:
        """self_now over the contact-only self pairs: passes when no pair is in contact (signed distance < 0), with the
        same exact minimum, closest pair and violations."""
        return self._pairs_now(self.self_contact_pairs, prefixes, 0.0)

    def _pairs_now(self, table: dict[str, np.ndarray], prefixes: Iterable[str] | None, margin: float) -> CheckResult:
        keys = list(table) if prefixes is None else [p for p in prefixes if p in table]
        pairs = [table[p] for p in keys]
        if not pairs or sum(len(p) for p in pairs) == 0:
            return CheckResult(True, math.inf, None)
        arr = np.vstack(pairs)
        m, d = self.model, self.data
        g1, g2 = arr[:, 0], arr[:, 1]
        lb = np.linalg.norm(d.geom_xpos[g1] - d.geom_xpos[g2], axis=1) - m.geom_rbound[g1] - m.geom_rbound[g2]
        best: GeomPair | None = None
        bad: list[GeomPair] = []
        for i in np.argsort(lb, kind="stable"):
            if best is not None and lb[i] >= margin and lb[i] >= best.distance:
                break
            a, b = int(g1[i]), int(g2[i])
            dist = self.geom_distance(a, b)
            pair = GeomPair(a, b, self._body(a), self._body(b), dist)
            if best is None or dist < best.distance:
                best = pair
            if dist < margin:
                bad.append(pair)
        bad.sort(key=lambda p: p.distance)
        return CheckResult(not bad, math.inf if best is None else best.distance, best, bad)

    def arm_arm_contacts_mujoco(self) -> list[GeomPair]:
        """Cross-check only: MuJoCo's own contacts (mj_collision) between geoms of different arms."""
        mujoco.mj_collision(self.model, self.data)
        owner = {g: p for p, gs in self.arm_geoms.items() for g in gs}
        out = []
        for c in self.data.contact[: self.data.ncon]:
            a, b = owner.get(c.geom1), owner.get(c.geom2)
            if a is not None and b is not None and a != b:
                out.append(GeomPair(c.geom1, c.geom2, self._body(c.geom1), self._body(c.geom2), float(c.dist)))
        return out

    # -- checks on given configurations -----------------------------------

    def arm_arm(self, qs: Mapping[str, Sequence[float]]) -> CheckResult:
        self.set_config(qs)
        return self.arm_arm_now()

    def arm_table(self, qs: Mapping[str, Sequence[float]], allowed: Mapping[str, Iterable[int]] | None = None) -> CheckResult:
        self.set_config(qs)
        return self.arm_table_now(allowed)

    def trajectory_samples(
        self,
        waypoints: Sequence[Mapping[str, Sequence[float]]],
        *,
        max_step: float = TRAJ_MAX_STEP_RAD,
        max_sweep: float = TRAJ_MAX_SWEEP_M,
    ) -> list[tuple[int, dict[str, np.ndarray]]]:
        """(segment index, configuration) samples along straight joint-space segments, both ends included.

        Segment i (waypoint i to i + 1) gets n = max(1, ceil(max|dq| / max_step),
        ceil(sum over arms of sum_j |dq_j| L_j / max_sweep)) equal steps, and
        sample j of it is a + (j / n)(b - a) for j = 1..n.
        """
        if not waypoints:
            raise ValueError("need at least one waypoint")
        keys = list(waypoints[0].keys())
        arrs = []
        for w in waypoints:
            if set(w.keys()) != set(keys):
                raise ValueError("every waypoint must name the same arms")
            arrs.append({k: np.asarray(w[k], dtype=float) for k in keys})
        samples: list[tuple[int, dict[str, np.ndarray]]] = [(0, arrs[0])]
        for i in range(len(arrs) - 1):
            a, b = arrs[i], arrs[i + 1]
            span = max(float(np.max(np.abs(b[k] - a[k]))) for k in keys)
            sweep = sum(float(np.abs(b[k] - a[k]) @ self.levers[k][: len(a[k])]) for k in keys)
            n = max(1, math.ceil(span / max_step), math.ceil(sweep / max_sweep))
            for j in range(1, n + 1):
                t = j / n
                samples.append((i, {k: a[k] + t * (b[k] - a[k]) for k in keys}))
        return samples

    def trajectory(
        self,
        waypoints: Sequence[Mapping[str, Sequence[float]]],
        *,
        max_step: float = TRAJ_MAX_STEP_RAD,
        max_sweep: float = TRAJ_MAX_SWEEP_M,
        check_table: bool = True,
        allowed: Mapping[str, Iterable[int]] | None = None,
        check_self: bool = False,
    ) -> TrajectoryResult:
        """Check straight joint-space segments between waypoints (every waypoint names every arm of the rig).

        Stops at the first failing sample. check_self adds the per-arm self check (self_now, and self_contact_now on
        the contact-only pairs) at every sample.
        """
        if not waypoints:
            raise ValueError("need at least one waypoint")
        missing = [p for p in self.prefixes if p not in waypoints[0]]
        if missing:
            raise ValueError(f"every call sets every arm: missing {missing}; rig arms {self.prefixes}")
        samples = self.trajectory_samples(waypoints, max_step=max_step, max_sweep=max_sweep)
        min_aa, min_t, min_s, min_c = math.inf, math.inf, math.inf, math.inf
        none = CheckResult(True, math.inf, None)
        for idx, (seg, q) in enumerate(samples):
            self.set_config(q)
            aa = self.arm_arm_now()
            tb = self.arm_table_now(allowed) if check_table else none
            sf = self.self_now() if check_self else none
            sc = self.self_contact_now() if check_self else none
            min_aa, min_t, min_s = min(min_aa, aa.min_distance), min(min_t, tb.min_distance), min(min_s, sf.min_distance)
            min_c = min(min_c, sc.min_distance)
            if not (aa.ok and tb.ok and sf.ok and sc.ok):
                return TrajectoryResult(False, len(samples), idx, seg, min_aa, min_t, min_s, min_c)
        return TrajectoryResult(True, len(samples), None, None, min_aa, min_t, min_s, min_c)
