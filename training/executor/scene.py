"""The full-arm cloth scene: the training cloth with both rig-cloth arms (spec 6's "full arms"; decision 045).

What it is. Decision 028's flex scene (training/cloth/scene.py) built for `sweep.TRAINING_CLOTH` exactly as the
floating-gripper expert builds it (same table, cloth, contacts, attachment slots, solver and 5 ms step), with
`build_scene`'s `spec_edit` hook adding, before it compiles:

- **The arms of models/rig-cloth/rig.json** (decision 031's cloth gripper on both arms) at the rig's base poses, each
  arm as `tools.rig_model.arm_spec` builds it for the committed rig: Simulo's box colliders, one position servo per
  joint with the cloth profile's kp, damping ratio 1, armature 0.1, friction loss 0.1 and force range = stall x 0.6
  (decision 003; the gripper slide's kp is the grip flexure and its range the capped torque over the 12.5 mm pinion
  radius, decision 031). The rig's own contact excludes (every pair of one arm's bodies, each base and the world).
- **The fingers' z-flexures** (spec C2), as decision 031's C2 press models them
  (`hardware.gripper.sim_checks.press_model`): each finger's tip geoms on a sprung slide along the approach axis
  with the cited PETG blade stiffness, a 2 g tip mass and its travel stop; the rigid finger geoms they replace stop
  colliding. The arm's other geoms are unchanged. One change for the cloth's 5 ms step (decision 045): C2's press ran
  at 1 ms, where the 2 g tip on its spring has omega*dt = 0.83-0.86; at 5 ms it is 4.1-4.3, and a tip pressed on the table
  chatters between its stop and the table, the shared CG solve stalls at its iteration cap and the cloth is thrown
  about (the first exercise run, `20261207-001158-D-executor-exercise`: 5 of 48 steps past 20 m/s). The slide gets
  armature so that the tip's effective mass gives omega*dt = FLEX_OMEGA_DT, and twice-critical damping on that
  mass (a 16 Hz tip). Stiffness, travel and the static press are unchanged; the tip's response is slower.
- **The camera platform placeholder and the ZED Mini body** of the rig manifest (colliding boxes), so an arm that
  strays there makes a contact. The rig's work surface is not added: the cloth's own table is the surface (its top
  is the same z = 0 plane; its extent is the training cloth's, x +-0.5 m, y +-0.4 m, against the template's printed
  area x -0.471 ... 0.474 m, y -0.366 ... 0.880 m, whose real size is UNVERIFIED, decision 008). Keeping the cloth's
  table keeps spec 1's off-table test identical to the floating-gripper runs this executor is paired with.
- **Contacts.** The arms collide with the table, the platform, the ZED body and each other (contype ARM_CONTYPE,
  conaffinity 1 | ARM_CONTYPE), never with the cloth: the cloth's vertex spheres (contype 2, conaffinity 1), its
  flex triangles (conaffinity 2) and the collision patches (4) share no bit with them. The cloth meets the arms only
  through the attachment grasp (spec 6: "On close, vertices inside the real jaw volume ... attach to the jaw").
  Decision 045 records why, and `FullArmEpisode` counts the cloth vertices inside arm colliders as a diagnostic.
- **Attachment slots** re-targeted from the floating gripper's mocap body to each arm's `<side>_Fixed_Jaw` body, so
  a slot's anchor (eq_data[0:3]) is a point of the jaw frame F. The floating grippers' mocap bodies stay in the
  model (the cloth scene's indices need them) but are drawn transparent and never move from their park.

The arms run at the cloth's step and solver (5 ms, implicitfast, CG; the rig manifest's 2 ms Euler/Newton is what
Simulo's composer writes): changing the step would change the training cloth (decision 037).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

from hardware.gripper import sim_checks as SC
from tools import arm_model as am
from tools import rig_model as rmod
from training.cloth.scene import ClothScene, SceneConfig, build_scene
from training.garment.mesh import GarmentMesh
from training.kinematics.ik import load_planning_limits

RIG_CLOTH_JSON = rmod.MODELS_DIR / "rig-cloth" / "rig.json"
PARK_POSES_JSON = rmod.MODELS_DIR / "rig" / "park_poses.json"
SIDES = ("left", "right")
ARM_CONTYPE = 8  # a bit no cloth element uses (spheres 2, flex 2, patches 4, table 1)
ARM_CONAFFINITY = 1 | ARM_CONTYPE  # the table, the platform boxes (contype 1) and the other arm
# decision 031's C2 press (hardware.gripper.sim_checks.press_model): each finger's sprung tip and the geoms it carries
FLEXURES = (("Fixed_Jaw", "lower_z", ("lower_wedge_grip", "lower_wedge_outer")),
            ("Moving_Jaw", "upper_z", ("upper_tip", "upper_tip_block")))
# decision 031's FINGER_GEOMS (the geoms the executor's pre-run check lets go 3 mm into the table, motion.py) by finger:
# the lower finger's two on Fixed_Jaw, the upper finger's three on Moving_Jaw (upper_post is not on a flexure). The
# runtime contact count uses the same set as the plan check (sprung copies where a flexure carries the geom).
FINGER_OF = {"lower_wedge_grip": "lower", "lower_wedge_outer": "lower",
             "upper_tip": "upper", "upper_tip_block": "upper", "upper_post": "upper"}
PLATFORM_OBJECTS = ("platform_placeholder_post", "platform_placeholder_boom", "platform_placeholder_clamp")
FLOATING_GRIPPER_BODIES = ("gripper_", "jaw_")


def load_manifest() -> dict:
    return json.loads(RIG_CLOTH_JSON.read_text())


def park_q() -> dict[str, np.ndarray]:
    """Decision 008's park poses (six joints per arm), the rig's `park` keyframe."""
    d = json.loads(PARK_POSES_JSON.read_text())
    return {s: np.asarray(d["arms"][s]["q_rad"], float) for s in SIDES}


FLEX_OMEGA_DT = 0.5  # the sprung tip's natural frequency times the step (decision 045; C2's press: 0.83-0.86 at 1 ms)


def flexure_params(stage: str, timestep: float = 0.005) -> dict:
    """The sprung tip of one finger: decision 031's press model (stiffness from the cited PETG modulus, 2 g, travel),
    with armature so that sqrt(k / (mass + armature)) * timestep = FLEX_OMEGA_DT, and twice-critical damping on that
    effective mass (module docstring)."""
    from hardware.gripper import sim_checks as sc
    from hardware.gripper.cad import params as P

    k = P.k(stage) * 1000.0  # N/m
    m_eff = max(sc.TIP_MASS_KG, k * (timestep / FLEX_OMEGA_DT) ** 2)
    return {"stiffness_N_m": k, "damping_N_s_m": 4.0 * math.sqrt(k * m_eff), "mass_kg": sc.TIP_MASS_KG,
            "armature_kg": m_eff - sc.TIP_MASS_KG, "travel_m": P.BLADE[stage]["travel"] / 1000.0}


def _add_flexures(spec: mujoco.MjSpec, side: str) -> list[str]:
    """Decision 031's C2 flexures on one arm (press_model's construction); returns the new body names."""
    added = []
    for link, stage, geoms in FLEXURES:
        fp = flexure_params(stage, spec.option.timestep)
        parent = spec.body(f"{side}_{link}")
        b = parent.add_body(name=f"{side}_{stage}_tip", pos=[0, 0, 0])
        b.mass = fp["mass_kg"]
        b.inertia = [1e-7, 1e-7, 1e-7]
        j = b.add_joint(name=f"{side}_{stage}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1])
        j.stiffness = [fp["stiffness_N_m"], 0.0, 0.0]
        j.springref = 0.0
        j.damping = [fp["damping_N_s_m"], 0.0, 0.0]
        j.armature = fp["armature_kg"]
        j.range = [-fp["travel_m"], 0.0]
        j.limited = mujoco.mjtLimited.mjLIMITED_TRUE
        for gname in geoms:
            g0 = spec.geom(f"{side}_{gname}")
            g1 = b.add_geom(name=f"{side}_{gname}_sprung", type=g0.type, size=g0.size, pos=g0.pos, quat=g0.quat)
            g1.rgba = g0.rgba
            g1.mass = 0.0
            g0.contype, g0.conaffinity = 0, 0
        added.append(b.name)
    return added


def add_arms(spec: mujoco.MjSpec, manifest: dict | None = None, flexures: bool = True, cad_visuals: bool = False) -> None:
    """The spec_edit hook: arms, flexures, platform boxes, excludes, contacts, re-targeted slots (module docstring)."""
    man = load_manifest() if manifest is None else manifest
    spec.compiler.fusestatic = False  # each arm's Base stays its own body, as tools.rig_model.compose keeps it
    wb = spec.worldbody
    for obj in man["staticObjects"]:
        if obj["id"] in PLATFORM_OBJECTS:
            rmod._add_box(wb, obj)
        elif obj.get("body"):  # the ZED Mini body
            b = wb.add_body(name=obj["body"], pos=list(obj["position"]), quat=list(obj["quaternion"]))
            b.add_geom(name=obj["id"], type=mujoco.mjtGeom.mjGEOM_BOX, size=list(obj["size"]), rgba=list(obj["rgba"]),
                       mass=float(obj["mass"]))
    arm_bodies: dict[str, list[str]] = {}
    for robot in man["robots"]:
        frame = wb.add_frame(pos=list(robot["basePosition"]), quat=list(robot["baseQuaternion"]))
        spec.attach(rmod.arm_spec(robot), frame=frame, prefix="")
    for side in SIDES:
        arm_bodies[side] = [b.name for b in spec.bodies if (b.name or "").startswith(f"{side}_")]
        if flexures:
            arm_bodies[side] += _add_flexures(spec, side)
    if cad_visuals:
        rmod.with_cad_visuals(spec, man)
    for a, b in man["contacts"]["exclude"]:
        ex = spec.add_exclude()
        ex.bodyname1, ex.bodyname2 = a, b
    if flexures:  # the sprung tips against every other body of their arm (the rig excludes every own pair)
        for side in SIDES:
            tips = [n for n in arm_bodies[side] if n.endswith("_z_tip")]
            for t in tips:
                for other in arm_bodies[side]:
                    if other != t and not (other in tips and other < t):
                        ex = spec.add_exclude()
                        ex.bodyname1, ex.bodyname2 = t, other
    for side in SIDES:
        for g in spec.geoms:
            b = g.parent
            if b is None or not (b.name or "").startswith(f"{side}_"):
                continue
            if g.contype or g.conaffinity:  # colliders (the rigid finger geoms the flexures replaced stay off)
                g.contype, g.conaffinity = ARM_CONTYPE, ARM_CONAFFINITY
    for eq in spec.equalities:  # attachment slots: the jaw frame F of each arm instead of the floating mocap body
        for side in SIDES:
            if (eq.name or "").startswith(f"attach_{side}_"):
                eq.name1 = f"{side}_Fixed_Jaw"
    for b in spec.bodies:
        if (b.name or "").startswith(FLOATING_GRIPPER_BODIES):
            for g in b.geoms:
                g.rgba = [g.rgba[0], g.rgba[1], g.rgba[2], 0.0]
            for s in b.sites:
                s.rgba = [s.rgba[0], s.rgba[1], s.rgba[2], 0.0]


@dataclass
class ArmIndex:
    """One arm's addresses in the compiled full-arm scene (joints in tools.arm_model.JOINTS order, gripper last)."""

    side: str
    qadr: np.ndarray  # (7,)
    dofadr: np.ndarray  # (7,)
    act: np.ndarray  # (7,)
    jaw_body: int  # <side>_Fixed_Jaw: the jaw frame F
    moving_body: int
    bodies: list[int]
    geoms: list[int]  # the arm's colliders (contype ARM_CONTYPE)
    finger_geoms: list[int]  # decision 031's FINGER_GEOMS (the sprung copies when flexures are on), the plan check's set
    finger_kind: list[str]  # "lower" or "upper", per finger_geoms entry (FINGER_OF)
    flex_qadr: np.ndarray  # the two sprung tips' slide qpos addresses (empty without flexures)
    limits: np.ndarray  # (6, 2) planning limits (models/joint-limits.json)


@dataclass
class ArmClothScene:
    """The full-arm cloth scene: the cloth scene (training/cloth/scene.py) plus the arms' indices."""

    cloth: ClothScene
    arms: dict[str, ArmIndex]
    park: dict[str, np.ndarray]
    flexures: bool
    info: dict = field(default_factory=dict)

    @property
    def model(self) -> mujoco.MjModel:
        return self.cloth.model

    @property
    def data(self) -> mujoco.MjData:
        return self.cloth.data

    def positions(self) -> np.ndarray:
        return self.cloth.positions()

    def arm_q(self, side: str) -> np.ndarray:
        return self.data.qpos[self.arms[side].qadr].copy()

    def jaw_pose(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        """(origin, rotation) of the jaw frame F in the world now."""
        b = self.arms[side].jaw_body
        return self.data.xpos[b].copy(), self.data.xmat[b].reshape(3, 3).copy()

    def set_arm(self, side: str, q7: np.ndarray) -> None:
        """Put an arm at q7 (six joints and the gripper slide) with its servos commanding it, at rest."""
        a = self.arms[side]
        self.data.qpos[a.qadr] = q7
        self.data.qvel[a.dofadr] = 0.0
        self.data.ctrl[a.act] = q7
        if len(a.flex_qadr):
            self.data.qpos[a.flex_qadr] = 0.0

    def reset(self) -> None:
        """The cloth scene's reset (start state, slots off), then both arms at park with the jaw open, at rest."""
        self.cloth.reset()
        for s in SIDES:
            self.set_arm(s, np.r_[self.park[s], 0.0])
        mujoco.mj_forward(self.model, self.data)


def _index(m: mujoco.MjModel, side: str, flexures: bool) -> ArmIndex:
    jn = [f"{side}_{j}" for j in am.JOINTS]
    jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in jn]
    aid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in jn]
    if min(jid) < 0 or min(aid) < 0:
        raise KeyError(f"{side}: joints or actuators missing in the full-arm scene")
    bodies = [b for b in range(m.nbody) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith(f"{side}_")]
    geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies and m.geom_contype[g] == ARM_CONTYPE]
    if set(FINGER_OF) != set(SC.FINGER_GEOMS):
        raise KeyError("FINGER_OF must label exactly decision 031's FINGER_GEOMS")
    sprung = {n for _, _, names in FLEXURES for n in names}
    fingers, kinds = [], []
    for n in SC.FINGER_GEOMS:
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_{n}_sprung" if flexures and n in sprung else f"{side}_{n}")
        if g < 0:
            raise KeyError(f"finger geom {n} missing")
        fingers.append(g)
        kinds.append(FINGER_OF[n])
    fq = []
    if flexures:
        for _, stage, _ in FLEXURES:
            fq.append(int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{stage}")]))
    return ArmIndex(side, np.array([m.jnt_qposadr[j] for j in jid]), np.array([m.jnt_dofadr[j] for j in jid]),
                    np.array(aid), mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_Fixed_Jaw"),
                    mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_Moving_Jaw"), bodies, geoms, fingers, kinds,
                    np.array(fq, dtype=int), load_planning_limits())


def build_arm_scene(mesh: GarmentMesh, cfg: SceneConfig, flexures: bool = True, cad_visuals: bool = False) -> ArmClothScene:
    """Compile the full-arm scene for a placed garment and reset it (arms at park, jaws open)."""
    man = load_manifest()
    cloth = build_scene(mesh, cfg, spec_edit=lambda s: add_arms(s, man, flexures, cad_visuals))
    m = cloth.model
    arms = {s: _index(m, s, flexures) for s in SIDES}
    for s in SIDES:  # every attachment slot is anchored on the arm's jaw
        for e in cloth.eq_slots[s]:
            if int(m.eq_obj1id[e]) != arms[s].jaw_body:
                raise RuntimeError(f"attachment slot {e} is not on {s}_Fixed_Jaw")
    sc = ArmClothScene(cloth, arms, park_q(), flexures,
                       {"manifest": str(RIG_CLOTH_JSON.relative_to(rmod.REPO_ROOT)), "flexures": flexures,
                        "flexure_params": {st: flexure_params(st, float(m.opt.timestep)) for _, st, _ in FLEXURES}
                        if flexures else None,
                        "nv": int(m.nv), "nu": int(m.nu), "timestep": float(m.opt.timestep)})
    sc.reset()
    return sc
