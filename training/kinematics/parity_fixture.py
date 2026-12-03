"""Parity fixture for robot-sim's TypeScript kinematics twin (decision 006, spec 5.6).

Spec 5.6 allows the per-arm IK and the arm-arm check to exist twice, "with a
parity test". This script runs the reference implementation in this package
(ik.py, grasp.py, collision.py) on the cases below and writes each case's
inputs and results to one JSON file. robot-sim's twin (src/physics/kinematics/)
re-runs every case from that file and compares (its
kinematicsParity.mujoco.test.ts gate). The cases do not reach every branch:
coverage() reports what they decide, and the v1 cases leave two gaps (below).

Model. Two STOCK AM-ARM200 arms: robot-sim's bundled
public/models/am-arm200/am-arm200.urdf, read from the robot-sim checkout
(tools.robot_sim), and a right copy renamed left_ -> right_ in memory, the way
robot-sim's own multi-robot tests make it. Each gets the box colliders Simulo's
worker builds from a URDF's meshes (tools.arm_model.simulo_box_urdf: every mesh
becomes its bounding box) and is attached at a fixed, yawed, non-origin base
pose next to a table box whose top face is z = 0. The match with Simulo covers
box geometry only, not body structure: Simulo's composeRobots folds the camera
link into <side>_Fixed_Jaw, so its geom order and body ids differ, and its
world geom is a floor rather than this table box. Geom ids and body names in
the fixture therefore do not carry over to Simulo's composed scene (robot-sim's
kinematicsComposedScene.mujoco.test.ts maps them by body, type and size). The
composed spec is written out as MJCF
(MjSpec.to_xml, which keeps 6 significant digits) and recompiled from that
text; every result here is computed on the recompiled model, and the text is
stored in the fixture, so both implementations compile the same MJCF. Nothing
rig-specific is baked into robot-sim: the planning limits, TCP, margins and IK
constants are inputs, recorded in the fixture as data.

Cases (seeded from a training-range seed, training.seeds):
- IK targets, per arm: grasp-family targets (top-down, tilted 75/60/45 deg and
  a 30 deg scoop, at random positions and yaws; reachable or not), round trips
  of joint vectors with joints near their planning limits, far (unreachable)
  targets, targets solved from a given initial guess (some outside the limits,
  so the guess is clipped), and low targets solved with an `accept` predicate
  (the arm-table check, the other arm parked) that rejects some converged
  starts. Each target records the solver's result and, for every one of the 32
  starts run on its own, its convergence flag, stop reason, iteration count,
  final errors and (when it converged) its joint vector.
- Collision configurations: both arms (7 or 6 values each), sorted into
  colliding, near-margin and clear by the arm-arm distance, plus pairs that
  straddle the 10 mm margin and the contact boundary by less than 1 um (found
  by bisection along a joint-space segment). Each records the arm-arm and
  arm-table results and every cross-arm geom-pair distance and every table
  distance.
- Trajectories: straight joint-space segments sampled by the sweep bound, with
  their per-segment sample counts and results.

Gaps of the v1 cases (coverage(); journal 2026-12-02, Not verified):
- The scoop allowance (allowed geoms >= ALLOWED_TABLE_MIN_M instead of
  >= ARM_TABLE_MARGIN_M; decision 006, gate S3) never changes a verdict: no
  allowed fingertip sits in [-3, 5) mm and every `accept` predicate allows
  nothing.
- No trajectory sample after segment 0 is collision-checked: every
  multi-segment plan fails in segment 0 and the passing plan has one segment.

Usage:
    python -m training.kinematics.parity_fixture [--out PATH] [--seed N] [--record]

--record (clean trees only) appends a registry line and writes
parity_fixture.lock.json (the fixture's sha256 and run). Copy the fixture to
robot-sim's ROBOT_SIM_PATH unchanged; its gate checks the schema and that the
fixture came from a clean tree. Once robot-sim merges the fixture with its
gate, add the lock's "robot_sim_gate" block by hand (the merge commit, the PR
head it merged and the gate's test file); a new fixture starts without one.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import mujoco
import numpy as np
import scipy

from tools import arm_model as am
from tools import robot_sim
from training.kinematics import grasp
from training.kinematics.collision import (
    ALLOWED_TABLE_MIN_M,
    ARM_ARM_MARGIN_M,
    ARM_JOINTS_WITH_GRIPPER,
    ARM_TABLE_MARGIN_M,
    CLEARANCE_QUERY_MAX_M,
    TRAJ_MAX_STEP_RAD,
    TRAJ_MAX_SWEEP_M,
    CollisionChecker,
    plane_distance,
)
from training.kinematics.ik import ARM_JOINTS, JOINT_LIMITS_PATH, TOOL_BODY, ArmIK, IKConfig, load_planning_limits
from training.kinematics.rig import TABLE_GEOM, TABLE_HALF_EXTENTS, ArmPlacement, Rig
from training.seeds import training_rng, training_seed

SCHEMA = "robot-sim/kinematics-parity"
SCHEMA_VERSION = 1
FIXTURE_NAME = "kinematics-parity.v1.json"
# Where robot-sim keeps the fixture (its parity gate reads it from there).
ROBOT_SIM_PATH = "src/physics/kinematics/fixtures/" + FIXTURE_NAME
# sha256 and run of the fixture committed in robot-sim.
LOCK_PATH = Path(__file__).with_name("parity_fixture.lock.json")
SEED = 20261202
STOCK_URDF = "public/models/am-arm200/am-arm200.urdf"
STOCK_ASSETS = "public/models/am-arm200/assets"
MODEL_NAME = "kinematics_parity"

# Fixed, yawed, non-origin bases on the table plane, about 0.58 m apart and
# facing each other, so collisions are common within reach. Not the rig's
# placement (decision 007): any pose serves a parity test.
ARMS = (
    ArmPlacement("left", (-0.28, 0.04, 0.0), 1.35),
    ArmPlacement("right", (0.30, -0.03, 0.0), -1.75),
)
# Park pose of the other arm for the `accept` targets (models/rig/placement.json park_q_rad).
PARK_Q = (0.0, -0.375168, 1.626051, -0.686677, -0.035482, 1.769972)

# Grasp families of decision 006 (tilt in rad; top-down is pi/2).
# Layout of each entry of a target's "starts" list.
# A converged start is [stop, iterations, pos_err, rot_err, q]; any other start is [stop, iterations].
START_FIELDS = ("stop", "iterations", "pos_err", "rot_err", "q")  # stop: converged | max_iters | stall
# Cross-arm geom pairs listed per configuration: those closer than this (m); every other pair is at least this far.
PAIR_LIST_MAX_M = 0.15

FAMILIES = (
    ("top-down", math.pi / 2),
    ("tilt75", math.radians(75.0)),
    ("tilt60", math.radians(60.0)),
    ("tilt45", math.radians(45.0)),
    ("scoop30", math.radians(30.0)),
)


@dataclass(frozen=True)
class Counts:
    """How many cases of each kind (per arm for IK targets)."""

    grasp: int = 70
    near_limit: int = 20
    far: int = 12
    init: int = 8
    accept: int = 10
    colliding: int = 40
    near_margin: int = 40
    clear: int = 40
    straddle_margin: int = 5  # bisections; each gives 2 configurations
    straddle_contact: int = 5
    trajectories: int = 6


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def stock_arm(robot_sim_dir: Path, side: str) -> tuple[str, dict[str, bytes]]:
    """(URDF text, mesh bytes by basename) of the stock AM-ARM200, renamed left_ -> right_ for the right copy."""
    urdf = (robot_sim_dir / STOCK_URDF).read_text()
    assets = {p.name: p.read_bytes() for p in sorted((robot_sim_dir / STOCK_ASSETS).glob("*.STL"))}
    if side == "left":
        return urdf, assets
    return urdf.replace("left_", "right_"), {n.replace("left_", "right_"): b for n, b in assets.items()}


def stock_digest(robot_sim_dir: Path) -> dict[str, str]:
    """sha256 of the stock URDF and of its meshes (name + bytes, sorted)."""
    h = hashlib.sha256()
    for p in sorted((robot_sim_dir / STOCK_ASSETS).glob("*.STL")):
        h.update(p.name.encode())
        h.update(hashlib.sha256(p.read_bytes()).digest())
    return {
        "urdf_sha256": hashlib.sha256((robot_sim_dir / STOCK_URDF).read_bytes()).hexdigest(),
        "meshes_sha256": h.hexdigest(),
    }


def model_xml(robot_sim_dir: Path) -> str:
    """MJCF text of the two stock arms at ARMS and the table (each mesh's bounding box as its collider, as Simulo's worker builds them)."""
    parent = mujoco.MjSpec()
    parent.modelname = MODEL_NAME
    hx, hy, hz = TABLE_HALF_EXTENTS
    parent.worldbody.add_geom(name=TABLE_GEOM, type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, hy, hz], pos=[0.0, 0.0, -hz])
    for a in ARMS:
        urdf, assets = stock_arm(robot_sim_dir, a.side)
        bounds = {name: am.stl_bounds(data) for name, data in assets.items()}
        child = mujoco.MjSpec.from_string(am.simulo_box_urdf(urdf, bounds))
        half = a.base_yaw / 2
        frame = parent.worldbody.add_frame(pos=list(a.base_pos), quat=[math.cos(half), 0.0, 0.0, math.sin(half)])
        parent.attach(child, frame=frame, prefix=a.prefix)
    parent.compile()
    # to_xml writes each attached URDF's (empty) main default class as an
    # unnamed nested <default/>, which the MJCF parser refuses; robot-sim's
    # dumpComposedScene drops them the same way.
    return re.sub(r"\n[ \t]*<default/>", "", parent.to_xml())


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _f(x: float) -> float:
    x = float(x)
    if not math.isfinite(x):
        raise ValueError(f"non-finite number in the fixture: {x}")
    return x


def _v(a) -> list[float]:
    return [_f(x) for x in np.asarray(a, dtype=float).ravel()]


@dataclass
class ArmContext:
    placement: ArmPlacement
    ik: ArmIK
    other: str  # name prefix of the other arm

    @property
    def prefix(self) -> str:
        return self.placement.name_prefix


# ---------------------------------------------------------------------------
# IK targets
# ---------------------------------------------------------------------------


def _grasp_target(rng: np.random.Generator, arm: ArmPlacement, r_range, z_range) -> dict:
    """A grasp-family target around the arm: bearing within 100 deg of the arm's forward direction
    (base -y at q = 0); a tilted or scoop approach heads within 30 deg of outward, a top-down yaw is uniform."""
    r = rng.uniform(*r_range)
    bearing = arm.base_yaw - math.pi / 2 + rng.uniform(-math.radians(100.0), math.radians(100.0))
    z = rng.uniform(*z_range)
    fam, tilt = FAMILIES[int(rng.integers(len(FAMILIES)))]
    yaw = rng.uniform(-math.pi, math.pi) if fam == "top-down" else bearing + rng.uniform(-math.radians(30.0), math.radians(30.0))
    p = np.array(arm.base_pos) + np.array([r * math.cos(bearing), r * math.sin(bearing), 0.0])
    p[2] = z
    return {"family": fam, "yaw": _f(yaw), "tilt": _f(tilt), "p": p, "R": grasp.grasp_rotation(yaw, tilt)}


def _solve_case(ctx: ArmContext, kind: str, tgt: dict, q_init, accept: Callable | None, accept_desc) -> dict:
    ik = ctx.ik
    p, rot = np.asarray(tgt["p"], float), np.asarray(tgt["R"], float)
    res = ik.solve(p, rot, q_init=q_init, accept=accept)
    cfg = ik.config
    starts = []
    for q0 in ik.starts(None if q_init is None else np.asarray(q_init, float)):
        q, ok, ep, er, k = ik._run(q0, p, rot)  # every start on its own (the solver stops at the first accepted one)
        stop = "converged" if ok else ("max_iters" if k == cfg.max_iters else "stall")
        starts.append([stop, int(k), _f(ep), _f(er), _v(q)] if ok else [stop, int(k)])  # START_FIELDS
    # The solver's result must follow from the starts (the first converged start that `accept` approves).
    # RuntimeError, not assert: `python -O` must not be able to write a wrong fixture.
    if res.success:
        follows = starts[res.start_index][0] == "converged" and np.array_equal(np.asarray(starts[res.start_index][4]), res.q)
    else:
        follows = all(s[0] != "converged" for s in starts) or res.rejected > 0
    follows = follows and len(res.errors) == (res.start_index + 1 if res.success else len(starts))
    follows = follows and all(st[0] != "converged" or (ep, er) == (st[2], st[3]) for (ep, er), st in zip(res.errors, starts))
    if not follows:
        raise RuntimeError(f"{kind} target on {ctx.prefix}: the solver's result does not follow from the starts")
    return {
        "arm": ctx.prefix.rstrip("_"),
        "kind": kind,
        "family": tgt.get("family"),
        "yaw": tgt.get("yaw"),
        "tilt": tgt.get("tilt"),
        "q_generating": _v(tgt["q"]) if "q" in tgt else None,
        "p": _v(p),
        "R": _v(rot),  # row-major; columns are x_F, y_F, z_F in world
        "q_init": None if q_init is None else _v(q_init),
        "accept": accept_desc,
        "result": {
            "success": bool(res.success),
            "q": _v(res.q),
            "pos_err": _f(res.pos_err),
            "rot_err": _f(res.rot_err),
            "iterations": int(res.iterations),
            "start_index": int(res.start_index),
            "total_iterations": int(res.total_iterations),
            "rejected": int(res.rejected),
        },
        "starts": starts,
    }


def ik_cases(rng: np.random.Generator, arms: list[ArmContext], checker: CollisionChecker, counts: Counts) -> list[dict]:
    out: list[dict] = []
    for ctx in arms:
        ik, arm = ctx.ik, ctx.placement
        for _ in range(counts.grasp):
            out.append(_solve_case(ctx, "grasp", _grasp_target(rng, arm, (0.12, 0.40), (0.02, 0.15)), None, None, None))
        for _ in range(counts.near_limit):
            q = ik.lo + rng.random(6) * (ik.hi - ik.lo)
            for j in rng.choice(6, size=int(rng.integers(1, 4)), replace=False):
                f = rng.uniform(0.0, 0.02)
                q[j] = ik.lo[j] + f * (ik.hi[j] - ik.lo[j]) if rng.random() < 0.5 else ik.hi[j] - f * (ik.hi[j] - ik.lo[j])
            p, r = ik.fk(q)
            out.append(_solve_case(ctx, "near-limit", {"q": q, "p": p, "R": r}, None, None, None))
        for _ in range(counts.far):
            out.append(_solve_case(ctx, "far", _grasp_target(rng, arm, (0.60, 0.90), (-0.05, 0.40)), None, None, None))
        for _ in range(counts.init):
            tgt = _grasp_target(rng, arm, (0.10, 0.45), (0.0, 0.15))
            q_init = ik.lo - 0.5 + rng.random(6) * (ik.hi - ik.lo + 1.0)
            out.append(_solve_case(ctx, "init", tgt, q_init, None, None))
        for _ in range(counts.accept):
            tgt = _grasp_target(rng, arm, (0.12, 0.34), (0.012, 0.05))
            other = ctx.other

            def accept(q: np.ndarray, _p=ctx.prefix, _o=other) -> bool:
                return checker.arm_table({_p: q, _o: PARK_Q}).ok

            desc = {"type": "arm-table", "other_arm": other.rstrip("_"), "other_q": _v(PARK_Q), "allowed": []}
            out.append(_solve_case(ctx, "accept", tgt, None, accept, desc))
    return out


# ---------------------------------------------------------------------------
# Collision configurations
# ---------------------------------------------------------------------------


def _random_config(rng: np.random.Generator, lo7: np.ndarray, hi7: np.ndarray, n_values: int) -> dict[str, np.ndarray]:
    return {p: (lo7 + rng.random(7) * (hi7 - lo7))[:n_values] for p in ("left_", "right_")}


def _config_case(checker: CollisionChecker, kind: str, qs: dict[str, np.ndarray], allowed: dict[str, list[int]] | None) -> dict:
    aa = checker.arm_arm(qs)
    pairs = []
    for i, g1 in enumerate(checker.arm_geoms["left_"]):
        for j, g2 in enumerate(checker.arm_geoms["right_"]):
            d = checker.geom_distance(g1, g2)
            if d < PAIR_LIST_MAX_M:
                pairs.append([i, j, _f(d)])
    tb = checker.arm_table_now(allowed)
    plane = {
        p.rstrip("_"): [_f(plane_distance(checker.model, checker.data, g)) for g in checker.table_check_geoms[p]] for p in checker.prefixes
    }
    return {
        "kind": kind,
        "q": {p.rstrip("_"): _v(q) for p, q in qs.items()},
        "allowed": None if allowed is None else {p.rstrip("_"): list(map(int, gs)) for p, gs in allowed.items()},
        "arm_arm": {
            "ok": bool(aa.ok),
            "min_distance": _f(aa.min_distance),
            "closest": [int(aa.closest.geom_a), int(aa.closest.geom_b)],
            "violations": [[int(v.geom_a), int(v.geom_b), _f(v.distance)] for v in aa.violations],
        },
        "pair_distances": pairs,  # [index in left geoms, index in right geoms, distance], pairs under PAIR_LIST_MAX_M
        "arm_table": {
            "ok": bool(tb.ok),
            "min_distance": _f(tb.min_distance),
            "closest": int(tb.closest.geom_a),
            "violations": [[int(v.geom_a), _f(v.distance)] for v in tb.violations],
        },
        "plane_distances": plane,
    }


def _straddle(checker, rng, lo7, hi7, target: float, max_tries: int = 4000) -> tuple[dict, dict] | None:
    """Two configurations on one joint-space segment whose arm-arm distances bracket `target` within 1 um."""

    def d(qs):
        return checker.arm_arm(qs).min_distance

    for _ in range(max_tries):
        a, b = _random_config(rng, lo7, hi7, 7), _random_config(rng, lo7, hi7, 7)
        da, db = d(a), d(b)
        if not (da > target + 0.002 and db < target - 0.002):
            continue
        lo_t, hi_t = 0.0, 1.0  # d(lo_t) > target > d(hi_t)
        for _ in range(60):
            t = 0.5 * (lo_t + hi_t)
            qt = {k: a[k] + t * (b[k] - a[k]) for k in a}
            if d(qt) > target:
                lo_t = t
            else:
                hi_t = t
            qa = {k: a[k] + lo_t * (b[k] - a[k]) for k in a}
            qb = {k: a[k] + hi_t * (b[k] - a[k]) for k in a}
            if d(qa) - target < 1e-6 and target - d(qb) < 1e-6:
                return qa, qb
    return None


def collision_cases(rng: np.random.Generator, checker: CollisionChecker, counts: Counts) -> list[dict]:
    joints = json.loads(JOINT_LIMITS_PATH.read_text())["joints"]
    lo7 = np.array([joints[n]["lower"] for n in ARM_JOINTS_WITH_GRIPPER])
    hi7 = np.array([joints[n]["upper"] for n in ARM_JOINTS_WITH_GRIPPER])
    fins = {p: [grasp.lower_fingertip_geom(checker.model, p)] for p in checker.prefixes}
    want = {"colliding": counts.colliding, "near-margin": counts.near_margin, "clear": counts.clear}
    got: dict[str, list[dict]] = {k: [] for k in want}
    i = 0
    tries = 0
    while any(len(got[k]) < want[k] for k in want):
        tries += 1
        if tries > 200_000:
            raise RuntimeError(f"collision sampling did not fill its buckets: {[(k, len(v)) for k, v in got.items()]}")
        n_values = 6 if i % 3 == 2 else 7
        qs = _random_config(rng, lo7, hi7, n_values)
        dmin = checker.arm_arm(qs).min_distance
        kind = "colliding" if dmin < 0 else ("near-margin" if dmin < 2 * ARM_ARM_MARGIN_M else "clear")
        if len(got[kind]) >= want[kind]:
            continue
        allowed = fins if i % 2 == 1 else None
        got[kind].append(_config_case(checker, kind, qs, allowed))
        i += 1
    out = [c for k in want for c in got[k]]
    for kind, target, n in (("straddle-margin", ARM_ARM_MARGIN_M, counts.straddle_margin), ("straddle-contact", 0.0, counts.straddle_contact)):
        for j in range(n):
            pair = _straddle(checker, rng, lo7, hi7, target)
            if pair is None:
                raise RuntimeError(f"no {kind} pair found")
            for qs in pair:
                out.append(_config_case(checker, kind, qs, fins if j % 2 == 1 else None))
    return out


# ---------------------------------------------------------------------------
# Trajectories
# ---------------------------------------------------------------------------


def trajectory_cases(rng: np.random.Generator, checker: CollisionChecker, counts: Counts, collision: list[dict]) -> list[dict]:
    joints = json.loads(JOINT_LIMITS_PATH.read_text())["joints"]
    lo7 = np.array([joints[n]["lower"] for n in ARM_JOINTS_WITH_GRIPPER])
    hi7 = np.array([joints[n]["upper"] for n in ARM_JOINTS_WITH_GRIPPER])
    fins = {p: [grasp.lower_fingertip_geom(checker.model, p)] for p in checker.prefixes}
    park7 = np.r_[PARK_Q, 0.0]
    sevens = [c for c in collision if len(c["q"]["left"]) == 7]
    clear = [c for c in sevens if c["kind"] == "clear"]
    colliding = [c for c in sevens if c["kind"] == "colliding"]
    if len(clear) < 4 or len(colliding) < 2:
        raise RuntimeError("trajectory cases need at least 4 clear and 2 colliding 7-value configurations")
    plans: list[tuple[str, list[dict], bool, dict | None]] = []
    # 1. park -> a clear configuration -> park (both arms, 7 values). Despite clear end points this plan
    #    FAILS arm-arm in segment 0 (sample 140 of the v1 fixture: 9.4 mm between left_Moving_Jaw and right_Fixed_Jaw).
    c = clear[0]["q"]
    plans.append(("park-clear-park", [{"left_": park7, "right_": park7}, {k + "_": np.array(v) for k, v in c.items()}, {"left_": park7, "right_": park7}], True, None))
    # 2. clear -> colliding: fails partway.
    plans.append(("clear-to-colliding", [{k + "_": np.array(v) for k, v in clear[1]["q"].items()}, {k + "_": np.array(v) for k, v in colliding[0]["q"].items()}], True, None))
    # 3. same, arm-arm only (no table check).
    plans.append(("clear-to-colliding-no-table", [{k + "_": np.array(v) for k, v in clear[2]["q"].items()}, {k + "_": np.array(v) for k, v in colliding[1]["q"].items()}], False, None))
    # 4. six-value waypoints with the fins allowed.
    plans.append(("six-values-fins-allowed", [{p: park7[:6] for p in ("left_", "right_")}, {k + "_": np.array(v)[:6] for k, v in clear[3]["q"].items()}], True, fins))
    # 5. and 6. random multi-segment plans.
    for j in range(max(0, counts.trajectories - 4)):
        wps = [_random_config(rng, lo7, hi7, 7) for _ in range(4)]
        plans.append((f"random-{j + 1}", wps, j % 2 == 0, None))
    out = []
    for name, wps, check_table, allowed in plans:
        samples = checker.trajectory_samples(wps)
        per_segment = [0] * (len(wps) - 1)
        for seg, _ in samples[1:]:
            per_segment[seg] += 1
        res = checker.trajectory(wps, check_table=check_table, allowed=allowed)
        out.append(
            {
                "name": name,
                "waypoints": [{k.rstrip("_"): _v(v) for k, v in w.items()} for w in wps],
                "check_table": check_table,
                "allowed": None if allowed is None else {p.rstrip("_"): list(map(int, gs)) for p, gs in allowed.items()},
                "steps_per_segment": per_segment,
                "result": {
                    "ok": bool(res.ok),
                    "n_samples": int(res.n_samples),
                    "first_bad_sample": res.first_bad_sample,
                    "first_bad_segment": res.first_bad_segment,
                    "min_arm_arm": _f(res.min_arm_arm),
                    # inf (nothing checked: check_table false) is written as null; JSON has no infinity.
                    "min_arm_table": _f(res.min_arm_table) if math.isfinite(res.min_arm_table) else None,
                },
            }
        )
    return out


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------


def build_fixture(robot_sim_dir: Path, seed: int = SEED, counts: Counts = Counts()) -> dict:
    """The parity fixture as a JSON-ready dict (provenance fields are added by `main`)."""
    seed = training_seed(seed)
    rng = training_rng(seed)
    xml = model_xml(robot_sim_dir)
    model = mujoco.MjModel.from_xml_string(xml)
    rig = Rig(model, ARMS, "box")
    checker = CollisionChecker(rig)
    limits = load_planning_limits()
    arms = [ArmContext(a, ArmIK(model, a.name_prefix, limits=limits), [b for b in ARMS if b is not a][0].name_prefix) for a in ARMS]
    targets = ik_cases(rng, arms, checker, counts)
    configs = collision_cases(rng, checker, counts)
    trajectories = trajectory_cases(rng, checker, counts, configs)
    gripper_limits = json.loads(JOINT_LIMITS_PATH.read_text())["joints"]["gripper"]
    arm_entries = []
    for ctx in arms:
        p = ctx.prefix
        arm_entries.append(
            {
                "name": p.rstrip("_"),
                "base_pos": _v(ctx.placement.base_pos),
                "base_yaw": _f(ctx.placement.base_yaw),
                "joints": [p + n for n in ARM_JOINTS],
                "gripper_joint": p + "gripper",
                "tool_body": p + TOOL_BODY,
                "tcp": _v(ctx.ik.tcp),
                "limits": [[_f(a), _f(b)] for a, b in zip(ctx.ik.lo, ctx.ik.hi)],
                "gripper_limits": [_f(gripper_limits["lower"]), _f(gripper_limits["upper"])],
                "geoms": [int(g) for g in checker.arm_geoms[p]],
                "table_check_geoms": [int(g) for g in checker.table_check_geoms[p]],
                "table_check_excludes_bodies": [p + "Base"],
                "lower_fingertip_geom": int(grasp.lower_fingertip_geom(model, p)),
                "levers": _v(checker.levers[p]),
            }
        )
    ik_ok = sum(t["result"]["success"] for t in targets)
    return {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "model_xml": xml,
        "table_z": 0.0,
        "ik_config": asdict(IKConfig()),
        "start_fields": list(START_FIELDS),
        "pair_list_max": PAIR_LIST_MAX_M,
        "collision_config": {
            "arm_arm_margin": ARM_ARM_MARGIN_M,
            "arm_table_margin": ARM_TABLE_MARGIN_M,
            "allowed_table_min": ALLOWED_TABLE_MIN_M,
            "clearance_query_max": CLEARANCE_QUERY_MAX_M,
            "traj_max_step": TRAJ_MAX_STEP_RAD,
            "traj_max_sweep": TRAJ_MAX_SWEEP_M,
        },
        "arms": arm_entries,
        "ik_targets": targets,
        "configurations": configs,
        "trajectories": trajectories,
        "summary": {
            "ik_targets": len(targets),
            "ik_success": int(ik_ok),
            "ik_by_kind": {k: [sum(t["result"]["success"] for t in targets if t["kind"] == k), sum(t["kind"] == k for t in targets)] for k in dict.fromkeys(t["kind"] for t in targets)},
            "starts_converged": sum(s[0] == "converged" for t in targets for s in t["starts"]),
            "starts_stalled": sum(s[0] == "stall" for t in targets for s in t["starts"]),
            "starts_total": sum(len(t["starts"]) for t in targets),
            "accept_rejections": sum(t["result"]["rejected"] for t in targets),
            "configurations": len(configs),
            "configurations_by_kind": {k: sum(c["kind"] == k for c in configs) for k in dict.fromkeys(c["kind"] for c in configs)},
            "arm_arm_fail": sum(not c["arm_arm"]["ok"] for c in configs),
            "arm_table_fail": sum(not c["arm_table"]["ok"] for c in configs),
            "pair_distances": sum(len(c["pair_distances"]) for c in configs),
            "trajectories": len(trajectories),
            "trajectory_samples": sum(t["result"]["n_samples"] for t in trajectories),
        },
    }


def check_stock_model(robot_sim_dir: Path, commit: str) -> None:
    """Raise unless the checkout's stock URDF and meshes (which set the box sizes) are byte for byte those at `commit`."""
    if robot_sim.show_file(robot_sim_dir, commit, STOCK_URDF) != (robot_sim_dir / STOCK_URDF).read_bytes():
        raise RuntimeError(f"{STOCK_URDF} in the robot-sim checkout differs from the pinned commit's: not the stock model")
    here = sorted(p.name for p in (robot_sim_dir / STOCK_ASSETS).glob("*.STL"))
    there = sorted(n for n in robot_sim.list_dir(robot_sim_dir, commit, STOCK_ASSETS) if n.endswith(".STL"))
    if here != there:
        raise RuntimeError(f"{STOCK_ASSETS} in the robot-sim checkout differs from the pinned commit's: {here} != {there}")
    for name in here:
        if robot_sim.show_file(robot_sim_dir, commit, f"{STOCK_ASSETS}/{name}") != (robot_sim_dir / STOCK_ASSETS / name).read_bytes():
            raise RuntimeError(f"{STOCK_ASSETS}/{name} in the robot-sim checkout differs from the pinned commit's: not the stock model")


def provenance(robot_sim_dir: Path, rec: dict, stock_commit: str | None = None) -> dict:
    """Where the fixture came from: both commits, the stock model's digest and the library versions.

    `stock_commit` is the robot-sim commit the checkout's stock model must equal byte for byte, recorded as
    `same_as_robot_sim_commit`: by default the pin (`robot_sim.lock.json`) for a new fixture. To reproduce a registered
    fixture after the pin moved, pass the commit that fixture recorded.
    """
    commit = stock_commit or robot_sim.load_lock()["commit"]
    check_stock_model(robot_sim_dir, commit)
    return {
        "generator": "bimanual-fold training/kinematics/parity_fixture.py",
        "bimanual_fold_commit": rec["bimanual_fold_commit"],
        "robot_sim_commit": rec["robot_sim_commit"],
        "dirty": rec["dirty"],
        "stock_model": {"urdf": STOCK_URDF, **stock_digest(robot_sim_dir), "same_as_robot_sim_commit": commit},
        "mujoco": {"python": mujoco.__version__, "engine": mujoco.mj_versionString()},
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }


def with_provenance(fixture: dict, run_id: str, prov: dict) -> dict:
    """The fixture as written: schema, run id and provenance first, then build_fixture's fields."""
    rest = dict(fixture)
    head = {"schema": rest.pop("schema"), "schema_version": rest.pop("schema_version"), "run_id": run_id, "provenance": prov}
    return {**head, **rest}


def dumps(fixture: dict) -> str:
    return json.dumps(fixture, separators=(",", ":"), allow_nan=False) + "\n"


def coverage(fixture: dict) -> dict:
    """Which branches of the table and trajectory checks the fixture's cases decide.

    The scoop allowance (decision 006: allowed geoms need >= allowed_table_min,
    others >= arm_table_margin) changes a geom's verdict only when its table
    distance lies in [allowed_table_min, arm_table_margin): the "band".
    A trajectory checks a sample after segment 0 only if it has more than one
    segment and passes, or first fails after segment 0.
    """
    cc = fixture["collision_config"]
    lo, hi = cc["allowed_table_min"], cc["arm_table_margin"]
    arms = {a["name"]: a for a in fixture["arms"]}
    allowed_d: list[float] = []
    unallowed_fin_in_band = 0
    for c in fixture["configurations"]:
        allowed = c["allowed"] or {}
        for name, arm in arms.items():
            dist = dict(zip(arm["table_check_geoms"], c["plane_distances"][name]))
            allowed_d += [dist[g] for g in allowed.get(name, [])]
            fin = arm["lower_fingertip_geom"]
            if fin not in allowed.get(name, []) and lo <= dist[fin] < hi:
                unallowed_fin_in_band += 1
    trajs = fixture["trajectories"]
    multi = [t for t in trajs if len(t["steps_per_segment"]) > 1]
    return {
        "configurations_with_allowed": sum(bool(c["allowed"]) for c in fixture["configurations"]),
        "allowed_geoms": len(allowed_d),
        "allowed_geoms_below_min": sum(d < lo for d in allowed_d),
        "allowed_geoms_in_band": sum(lo <= d < hi for d in allowed_d),
        "allowed_geoms_clear": sum(d >= hi for d in allowed_d),
        "unallowed_fingertips_in_band": unallowed_fin_in_band,
        "accept_targets_with_allowed": sum(bool(t["accept"] and t["accept"]["allowed"]) for t in fixture["ik_targets"]),
        "allowed_trajectories_below_margin": sum(
            bool(t["allowed"]) and t["result"]["min_arm_table"] is not None and t["result"]["min_arm_table"] < hi for t in trajs
        ),
        "multi_segment_trajectories": len(multi),
        "trajectories_checked_past_segment_0": sum(t["result"]["ok"] or t["result"]["first_bad_segment"] >= 1 for t in multi),
        "first_bad_segments": [t["result"]["first_bad_segment"] for t in trajs if t["result"]["first_bad_segment"] is not None],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=None, help=f"default runs/<run_id>/{FIXTURE_NAME}")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--record", action="store_true", help=f"append a registry line and write {LOCK_PATH.name} (clean trees only)")
    args = ap.parse_args(argv)
    seed = training_seed(args.seed)
    rs = robot_sim.find_robot_sim()
    now = dt.datetime.now()
    run_id = now.strftime("%Y%m%d-%H%M%S") + "-A-kinematics-parity-fixture"
    rec = robot_sim.run_record_fields()
    if args.record and rec["dirty"]:
        raise SystemExit("refusing to record a fixture generated from a dirty tree")
    out = args.out or am.REPO_ROOT / "runs" / run_id / FIXTURE_NAME
    t0 = time.time()
    fx = build_fixture(rs, seed)
    wall = time.time() - t0
    fx = with_provenance(fx, run_id, provenance(rs, rec))
    text = dumps(fx)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    sha = hashlib.sha256(text.encode()).hexdigest()
    print(json.dumps({"out": str(out), "sha256": sha, "bytes": len(text), "wall_s": round(wall, 1), "summary": fx["summary"]}, indent=1))
    if not args.record:
        return 0
    cfg = {
        "seed": seed,
        "counts": asdict(Counts()),
        "arms": [asdict(a) for a in ARMS],
        "park_q": list(PARK_Q),
        "ik_config": asdict(IKConfig()),
        "stock_model": fx["provenance"]["stock_model"],
    }
    line = {
        "run_id": run_id,
        "date": now.isoformat(timespec="seconds"),
        "kind": "bench",
        "phase": "A",
        "gate": None,
        **rec,
        "config_hash": hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "config": cfg,
        "seeds": [seed],
        "wall_time_s": round(wall, 1),
        "metrics": {**fx["summary"], "fixture_sha256": sha, "fixture_bytes": len(text)},
        "logs": [str(out.relative_to(am.REPO_ROOT)) if out.is_relative_to(am.REPO_ROOT) else out.name],
        "media": [],
        "notes": "Parity fixture for robot-sim's TypeScript kinematics twin (decision 006, spec 5.6): IK, collision and trajectory cases on two stock AM-ARM200 arms.",
    }
    with (am.REPO_ROOT / "experiments" / "registry.jsonl").open("a") as f:
        f.write(json.dumps(line, separators=(",", ":")) + "\n")
    lock = {
        "fixture": FIXTURE_NAME,
        "robot_sim_path": ROBOT_SIM_PATH,
        "run_id": run_id,
        "sha256": sha,
        "bytes": len(text),
        "bimanual_fold_commit": rec["bimanual_fold_commit"],
        "robot_sim_commit": rec["robot_sim_commit"],
    }
    LOCK_PATH.write_text(json.dumps(lock, indent=1) + "\n")
    print(f"registry line {run_id}; wrote {LOCK_PATH.relative_to(am.REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
