"""Grasping by attachment for floating grippers (spec 6; decision 028).

Spec 6: "On close, vertices inside the real jaw volume (from Phase C) attach
to the jaw; geometry decides which layers are caught; release detaches.
Randomize miss and slip rates widely until the hardware-phase grasp test
measures them."

Jaw volume (a PRIOR until Phase C's gripper): the box between the stock
AM-ARM200 jaws at the opening used for a pinch from above, in the TCP frame
(axes of the Fixed_Jaw frame F: +x closing, +y hinge side, +z approach):
- closing axis: from the fin's grip face, x_F = -0.0100 (URDF), to the
  moving jaw's inner face at the open angle GRIPPER_OPEN_RAD = 0.5 rad,
  x_F = +0.0417 (compiled URDF boxes; at that angle the moving tip is level
  with the fin's tip within 1.1 mm);
- hinge axis: the fin's width, 24 mm (URDF box 0.0244 x 0.024 x 0.0614);
- approach axis: the last 10 mm before the fingertip plane z_F = 0.104
  (UNVERIFIED: how deep cloth enters a closing pinch), plus 1 mm past it.
A vertex is caught if its position lies in that box when the jaws close.
Which layers that is depends only on where the fingertips are: with the
tips on the table every layer under the footprint is caught; held higher,
only the layers above the tips.

Gathering. A closing pinch sweeps the caught cloth into the gap between the
jaws. While the jaws close (`AttachmentGrasp.set_closure`), each held
vertex's offset along the closing axis shrinks linearly to 0 (the TCP, the
closed-gap midpoint); its offsets along the hinge and approach axes stay.
Without this a non-rotating gripper would carry the caught patch (up to
4.5 cm deep) unflipped through a fold and drag the flap past its fold line.
Gathering two vertices joined by an (inextensible) edge onto the same line
would ask the solver for an edge shorter than its rest length, which no
configuration satisfies, so a gathering grasp holds an independent set of the
caught vertices: greedily, nearest the TCP first, no two sharing an edge
(`independent=True`). Vertices two edges apart can still be gathered: the
free vertex between them buckles out of the way.

Mechanisms (`SceneConfig.attach`):
- "connect": each caught vertex takes one of the gripper's pre-declared
  inactive connect equalities: `eq_obj2id` <- the vertex body, `eq_data[0:3]`
  <- the vertex's offset in the gripper frame (body1 anchor), `eq_data[3:6]`
  <- 0 (the vertex body's origin is the vertex), `eq_active` <- 1. The
  constraint is soft (solref) and goes through MuJoCo's solver. Release sets
  `eq_active` <- 0.
- "kinematic": before every step the caught vertices' qpos are written to
  the gripper pose times their offsets and their qvel to the gripper's
  velocity at that point. Exact, but invisible to the solver.

Miss and slip (`GraspNoise`): a grasp misses (catches nothing) with
probability p_miss. A grasp that holds slips (releases everything) with
probability p_slip at a time drawn uniformly over its carry. Both are drawn
from the episode's own RNG stream, so an episode is deterministic per seed.
Their ranges are PRIORS (UNVERIFIED); spec 6 asks for them to be wide.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from training.cloth.scene import ClothScene
from training.kinematics import grasp as kgrasp

# Jaw volume in the TCP frame (metres): see the module docstring.
TCP = np.asarray(kgrasp.TCP_FIXED_JAW)
JAW_X_F = (kgrasp.FIXED_GRIP_FACE_X_F, 0.0417)
JAW_Y_HALF = 0.012
JAW_Z_F = (kgrasp.FINGERTIP_PLANE_Z_F - 0.010, kgrasp.FINGERTIP_PLANE_Z_F + 0.001)
# Spec 6: "randomize miss and slip rates widely". PRIOR ranges, UNVERIFIED until the hardware-phase grasp test.
MISS_RATE_RANGE = (0.0, 0.3)
SLIP_RATE_RANGE = (0.0, 0.3)


@dataclass(frozen=True)
class JawVolume:
    """An axis-aligned box in the TCP frame."""

    lo: tuple[float, float, float] = (JAW_X_F[0] - TCP[0], -JAW_Y_HALF, JAW_Z_F[0] - TCP[2])
    hi: tuple[float, float, float] = (JAW_X_F[1] - TCP[0], JAW_Y_HALF, JAW_Z_F[1] - TCP[2])

    def contains(self, local: np.ndarray) -> np.ndarray:
        local = np.atleast_2d(local)
        return np.all((local >= np.asarray(self.lo)) & (local <= np.asarray(self.hi)), axis=1)

    @property
    def tip_below_tcp(self) -> float:
        """How far the fingertip plane lies below the TCP along the approach axis (m)."""
        return kgrasp.FINGERTIP_PLANE_Z_F - TCP[2]


@dataclass(frozen=True)
class GraspNoise:
    p_miss: float = 0.0
    p_slip: float = 0.0

    def validate(self) -> None:
        if not (0 <= self.p_miss <= 1 and 0 <= self.p_slip <= 1):
            raise ValueError("rates must be in [0, 1]")


@dataclass(frozen=True)
class GraspDraw:
    """One close's noise draws: whether it misses, and the carry fraction at which a grasp that holds slips (or None)."""

    missed: bool
    slip_at: float | None


def draw_grasp(rng: np.random.Generator, noise: GraspNoise) -> GraspDraw:
    """The grasp-noise model of one close (every backend's): exactly three uniforms from the episode's stream, whatever
    the outcome, in this order: u_miss, u_slip and the slip's carry fraction. It misses if u_miss < p_miss; it slips
    (if it holds) at that fraction of its carry if u_slip < p_slip."""
    u_miss, u_slip = rng.uniform(), rng.uniform()
    slip_frac = rng.uniform()
    return GraspDraw(bool(u_miss < noise.p_miss), float(slip_frac) if u_slip < noise.p_slip else None)


@dataclass
class Attachment:
    gripper: str
    vertices: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    offsets: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # in the gripper (TCP) frame, now
    offsets0: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # at the moment of closing
    slots: list[int] = field(default_factory=list)
    missed: bool = False
    slip_at: float | None = None  # carry fraction at which it slips, or None
    overflow: int = 0  # caught vertices beyond the slot count (connect mode)

    @property
    def held(self) -> bool:
        return len(self.vertices) > 0


def gripper_pose(scene: ClothScene, name: str) -> tuple[np.ndarray, np.ndarray]:
    d = scene.data
    mid = scene.gripper_mocap[name]
    r = np.zeros(9)
    mujoco.mju_quat2Mat(r, d.mocap_quat[mid])
    return d.mocap_pos[mid].copy(), r.reshape(3, 3)


def caught_vertices(scene: ClothScene, name: str, volume: JawVolume = JawVolume()) -> tuple[np.ndarray, np.ndarray]:
    """(vertex ids, offsets in the TCP frame) of the flex vertices inside the jaw volume now."""
    p, r = gripper_pose(scene, name)
    x = scene.positions()
    local = (x - p) @ r
    inside = volume.contains(local)
    return np.where(inside)[0], local[inside]


class AttachmentGrasp:
    """Close, carry and release for the scene's grippers."""

    def __init__(self, scene: ClothScene, noise: GraspNoise = GraspNoise(), rng: np.random.Generator | None = None,
                 volume: JawVolume = JawVolume(), independent: bool = False):
        noise.validate()
        self.scene = scene
        self.noise = noise
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.volume = volume
        self.mode = scene.config.attach
        self.independent = independent
        e = scene.mesh.edges()
        self._nbr: list[set[int]] = [set() for _ in range(scene.n_vertices)]
        for a, b in e:
            self._nbr[int(a)].add(int(b))
            self._nbr[int(b)].add(int(a))
        self.held: dict[str, Attachment] = {n: Attachment(n) for n in scene.gripper_mocap}
        self.log: list[dict] = []

    # -- close / release -------------------------------------------------------------------------
    def close(self, name: str) -> Attachment:
        """Attach the vertices inside the jaw volume (unless the grasp misses).

        Draws exactly three uniforms from the episode's stream, whatever the outcome: u_miss, u_slip and
        the slip's carry fraction.
        """
        self.release(name)
        draw = draw_grasp(self.rng, self.noise)
        ids, off = caught_vertices(self.scene, name, self.volume)
        n_caught = int(len(ids))
        if self.independent and len(ids):
            ids, off = self._independent(ids, off)
        att = Attachment(name)
        att.missed = draw.missed
        if not att.missed and len(ids):
            if self.mode == "connect":
                slots = self.scene.eq_slots[name]
                if len(ids) > len(slots):
                    order = np.argsort(np.linalg.norm(off[:, :2], axis=1))[: len(slots)]
                    att.overflow = len(ids) - len(slots)
                    ids, off = ids[order], off[order]
                m = self.scene.model
                for k, (v, o) in enumerate(zip(ids, off)):
                    e = slots[k]
                    m.eq_obj2id[e] = self.scene.vert_body[v]
                    m.eq_data[e, 0:3] = o
                    m.eq_data[e, 3:6] = 0.0
                    self.scene.data.eq_active[e] = 1
                    att.slots.append(e)
            att.vertices, att.offsets, att.offsets0 = ids, off.copy(), off.copy()
            att.slip_at = draw.slip_at
        self.held[name] = att
        self.log.append({"event": "close", "gripper": name, "time": float(self.scene.data.time), "caught": n_caught,
                         "held": int(len(att.vertices)), "missed": att.missed, "slip_at": att.slip_at, "overflow": att.overflow})
        return att

    def _independent(self, ids: np.ndarray, off: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Greedy independent set of the caught vertices, nearest the TCP's approach axis first."""
        order = np.argsort(np.linalg.norm(off[:, :2], axis=1), kind="stable")
        keep: list[int] = []
        taken: set[int] = set()
        for i in order:
            v = int(ids[i])
            if v in taken or self._nbr[v] & set(int(ids[k]) for k in keep):
                continue
            keep.append(int(i))
            taken.add(v)
        k = np.array(sorted(keep), dtype=int)
        return ids[k], off[k]

    def release(self, name: str, reason: str = "release") -> None:
        att = self.held.get(name)
        if att is None or not att.held:
            self.held[name] = Attachment(name)
            return
        for e in att.slots:
            self.scene.data.eq_active[e] = 0
        if self.mode == "kinematic":
            # leave the vertices with the gripper's last velocity (already in qvel)
            pass
        self.log.append({"event": reason, "gripper": name, "time": float(self.scene.data.time), "held": int(len(att.vertices))})
        self.held[name] = Attachment(name)

    def set_closure(self, name: str, frac: float) -> None:
        """Jaws `frac` (0..1) of the way closed: shrink the held offsets along the closing axis (x of the TCP frame)."""
        att = self.held.get(name)
        if att is None or not att.held:
            return
        f = float(np.clip(frac, 0.0, 1.0))
        att.offsets = att.offsets0.copy()
        att.offsets[:, 0] *= 1.0 - f
        if self.mode == "connect":
            for e, o in zip(att.slots, att.offsets):
                self.scene.model.eq_data[e, 0:3] = o

    def maybe_slip(self, name: str, carry_fraction: float) -> bool:
        att = self.held[name]
        if att.held and att.slip_at is not None and carry_fraction >= att.slip_at:
            self.release(name, reason="slip")
            return True
        return False

    # -- per-step hook (kinematic mode) ----------------------------------------------------------
    def before_step(self, prev_pose: dict[str, tuple[np.ndarray, np.ndarray]] | None = None) -> None:
        """Kinematic mode: put held vertices at the gripper pose and give them its velocity."""
        if self.mode != "kinematic":
            return
        d, sc = self.scene.data, self.scene
        dt = sc.model.opt.timestep
        for name, att in self.held.items():
            if not att.held:
                continue
            p, r = gripper_pose(sc, name)
            target = p + att.offsets @ r.T
            if prev_pose is not None and name in prev_pose:
                p0, r0 = prev_pose[name]
                prev = p0 + att.offsets @ r0.T
                vel = (target - prev) / dt
            else:
                vel = np.zeros_like(target)
            # body position = rest (body_pos) + slide qpos
            d.qpos[sc.vert_qadr[att.vertices]] = target - sc.model.body_pos[sc.vert_body[att.vertices]]
            d.qvel[sc.vert_dofadr[att.vertices]] = vel

    def holding(self) -> dict[str, int]:
        return {n: int(len(a.vertices)) for n, a in self.held.items()}
