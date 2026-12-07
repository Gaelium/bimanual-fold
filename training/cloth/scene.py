"""Native MuJoCo 3.7.0 scene for the training cloth: table, garment flex shell, floating grippers (decision 028).

Spec 6, Phase B, bake-off candidate 1 (MuJoCo flex) in floating-gripper mode:
"kinematic jaws following the executor's Cartesian paths, no arms".

World frame = decision 005's zone frame: origin at the nominal shirt centre on
the table top (z = 0), +y away from the arms (collar side at the nominal
pose), z up. The garment is decision 027's mesh, placed at a Tier-1 pose
(decision 020's zone) with `GarmentMesh.placed`.

What the scene contains
-----------------------
- **Table:** one static box whose top face is z = 0. Its size is a
  PLACEHOLDER (`SceneConfig.table_half`), larger than the youth XS Tier-1
  sweep, until the rig/task package (Phase A) fixes the work surface.
  Contact priority 1, so its friction (cloth on surface, decision 026) wins
  over the cloth's (MuJoCo otherwise takes the element-wise maximum).
- **Garment:** decision 027's `<flexcomp type="direct" dim="2" dof="full">`
  at the end of <worldbody>, with decision 026's material (training/cloth/priors.py).
  After compiling: the bending stencil-order fix and the seam treatment of
  training/cloth/bending.py.
- **Collisions**, two modes (`SceneConfig.collision`):
  - "vertex_spheres" (default): a sphere geom of radius `sphere_radius` on
    every flex vertex body. The spheres collide with the table (one
    geom-geom pair each) and with the flex's triangles; the flex itself does
    not collide with the table and has no flex self-collision. MuJoCo 3.7.0
    keeps at most 50 contacts per body-flex, flex-flex or flex-self pair
    (engine_collision_driver.c, `filterFlexContacts`; decision 027). Each
    vertex body is its own pair here, so the cap never binds, and MuJoCo
    skips a sphere's own incident triangles (`mj_collideGeomElem`: "skip if
    element has vertices on the same body as geom").
  - "flex_self": the flex collides with the table and with itself through
    MuJoCo's flex collision (`selfcollide`), as decision 027 ran it. Kept for
    the comparison; it hits the 50-contact caps.
- **Collision patches** (decision 028 addendum, `SceneConfig.patch_grid`):
  on top of the vertex spheres, the garment's triangles are also listed in
  K collision-only flexes ("patch0".."patchK-1"): each panel cut into a grid
  of cells of its own bounding box in the shirt frame (`patch_labels`). The
  patches reference the garment's own vertex bodies (shared along patch
  borders), carry no elasticity (elastic2d none, young 0; the Rayleigh
  damping MuJoCo's compiler insists on multiplies zero stiffness), collide
  only with each other and themselves (contype = conaffinity = 4), and so
  give element-element contacts the 50-per-pair cap per patch pair instead
  of per shirt (with sphere_selfcollide, one cap for the whole shirt; it
  binds through most of the hem fold). MuJoCo skips element pairs that share
  a vertex body (`mj_collideElems`), so neighbours across a border do not
  collide; it ignores the margin in a flex's self-collision but adds the two
  flexes' margins between patches. The elastic flex keeps its bending
  across the borders unless `patch_border_bending="zero"`, which removes
  exactly what splitting the elastic flex itself into these patches would.
- **Grippers:** one mocap body per gripper whose frame is the gripper's tool
  centre point (TCP) frame: the Fixed_Jaw frame F of the stock AM-ARM200 jaw
  (training/kinematics/grasp.py, decision 006) moved to the TCP. Visual
  geoms only (the stock jaws' collision boxes from the URDF, and the moving
  jaw as a second mocap body posed at the commanded gripper angle); they do
  not collide with anything. Grasping is by attachment (training/cloth/grasp.py).
- **Attachment slots:** `attach_slots` inactive `connect` equalities per
  gripper (body1 = the gripper, body2 = a placeholder vertex body),
  re-targeted at run time through `eq_obj2id`, `eq_data` and `eq_active`.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from typing import Callable

import mujoco
import numpy as np

from training.cloth import bending, priors
from training.garment import export
from training.garment.mesh import BACK, FRONT, GarmentMesh
from training.kinematics import grasp as kgrasp

GRIPPERS = ("left", "right")
FLEX_NAME = "shirt"
# Stock jaw opening used for a pinch from above: the gripper angle at which the moving jaw's tip is
# level with the fixed fingertip (decision 028; tools.arm_model.compile_arm boxes, scratch probe).
GRIPPER_OPEN_RAD = 0.5
GRIPPER_CLOSED_RAD = 1.11  # moving jaw meets the fin's grip face at mesh level (grasp.py docstring)


@dataclass(frozen=True)
class SceneConfig:
    """Every setting of the flex scene. Defaults are the sweep's `base` candidate.

    Decision 028's recommended configuration adds elliptic cones and a 0.3 mm contact
    margin: `training.cloth.sweep.candidate("elliptic_margin")`.
    """

    # integration (MuJoCo <option>)
    timestep: float = 0.005
    integrator: str = "implicitfast"
    solver: str = "CG"
    iterations: int = 100
    ls_iterations: int = 50
    tolerance: float = 1e-8
    cone: str = "pyramidal"
    memory_mb: int = 64  # MuJoCo arena (<size memory>); Newton's Hessian needs far more on this scene
    # material (decision 026 priors; young derived from the bending rigidity unless given)
    areal_density: float = priors.nominal("areal_density")
    bending_rigidity: float = priors.nominal("bending_rigidity")
    thickness: float = priors.MUJOCO_SHELL_THICKNESS_M  # MuJoCo shell thickness: a free knob in bend-only mode (priors.py)
    poisson: float = priors.nominal("poisson_ratio")
    young: float | None = None
    elastic_damping: float = 0.0
    vertex_damping: float = 0.0  # N s/m on each vertex slide joint (a linear air-drag stand-in; see decision 028)
    elastic2d: str = "bend"
    edge_equality: str = "true"
    edge_stiffness: float = 0.0
    edge_damping: float = 0.0
    edge_solref_timeconst: float = 0.0  # 0: 2 x timestep
    edge_solimp: tuple[float, float, float, float, float] = (0.95, 0.99, 0.001, 0.5, 2.0)
    stencil_fix: bool = True
    seams: str = "hinge"  # "keep" | "hinge" | "band" (training/cloth/bending.py)
    # contact
    collision: str = "vertex_spheres"
    sphere_radius: float = 0.0015
    flex_radius: float = 0.0005
    selfcollide: str = "auto"  # collision="flex_self": the flex's own self-collision mode
    sphere_selfcollide: str = "none"  # collision="vertex_spheres": add the flex's element-element self-collision on top
    contact_solref_timeconst: float = 0.0  # 0: 2 x timestep
    contact_solimp: tuple[float, float, float, float, float] = (0.95, 0.99, 0.0005, 0.5, 2.0)
    margin: float = 0.0
    gap: float = 0.0
    cloth_condim: int = 1  # cloth-cloth contacts frictionless (the table keeps its friction through its priority)
    friction_table: float = priors.nominal("friction_cloth_surface")
    friction_cloth: float = priors.nominal("friction_cloth_cloth")
    # table (PLACEHOLDER size, zone frame)
    table_half: tuple[float, float] = (0.5, 0.4)
    table_center: tuple[float, float] = (0.0, 0.0)
    table_thickness: float = 0.03
    # grippers
    attach: str = "connect"  # "connect" | "kinematic"
    attach_slots: int = 16
    attach_solref_timeconst: float = 0.0  # 0: 2 x timestep
    # collision patches (decision 028 addendum): collision-only flexes over the garment's own vertex bodies, so that
    # MuJoCo's 50-contacts-per-pair cap applies per patch pair. Additive: left out of to_dict() at their defaults, so
    # every earlier candidate keeps the hash its run recorded.
    patch_grid: tuple[int, int] = (0, 0)  # (columns, rows) per panel in the shirt frame; (0, 0): no patches
    patch_radius: float = 0.0  # the patches' contact radius; 0: flex_radius
    patch_margin: float = -1.0  # the patches' contact margin; < 0: margin
    patch_selfcollide: str = "auto"  # each patch's own element-element self-collision
    patch_border_bending: str = "keep"  # "keep" | "zero": zero the elastic flex's bending across patch borders

    def validate(self) -> None:
        if self.timestep <= 0 or self.iterations < 1:
            raise ValueError("timestep and iterations must be positive")
        if self.integrator not in ("Euler", "implicit", "implicitfast", "RK4"):
            raise ValueError(f"integrator {self.integrator!r}")
        if self.solver not in ("CG", "Newton", "PGS"):
            raise ValueError(f"solver {self.solver!r}")
        if self.cone not in ("pyramidal", "elliptic"):
            raise ValueError(f"cone {self.cone!r}")
        if self.collision not in ("vertex_spheres", "flex_self"):
            raise ValueError(f"collision {self.collision!r}")
        if self.seams not in ("keep", "hinge", "band"):
            raise ValueError(f"seams {self.seams!r}")
        if self.attach not in ("connect", "kinematic"):
            raise ValueError(f"attach {self.attach!r}")
        if self.elastic2d in ("stretch", "both") and self.edge_equality != "false":
            raise ValueError("MuJoCo refuses stretch elasticity together with edge equality constraints")
        if self.sphere_selfcollide not in ("none", "narrow", "bvh", "sap", "auto"):
            raise ValueError(f"sphere_selfcollide {self.sphere_selfcollide!r}")
        if self.cloth_condim not in (1, 3, 4, 6):
            raise ValueError("cloth_condim must be 1, 3, 4 or 6")
        gx, gy = self.patch_grid
        if gx < 0 or gy < 0 or (gx == 0) != (gy == 0):
            raise ValueError(f"patch_grid {self.patch_grid!r}: both zero (no patches) or both positive")
        if self.patches and self.collision != "vertex_spheres":
            raise ValueError("collision patches sit on top of the vertex spheres (collision='vertex_spheres')")
        if self.patches and self.sphere_selfcollide != "none":
            raise ValueError("collision patches replace the flex's own self-collision: set sphere_selfcollide='none'")
        if self.patch_selfcollide not in ("none", "narrow", "bvh", "sap", "auto"):
            raise ValueError(f"patch_selfcollide {self.patch_selfcollide!r}")
        if self.patch_border_bending not in ("keep", "zero"):
            raise ValueError(f"patch_border_bending {self.patch_border_bending!r}")

    @property
    def patches(self) -> bool:
        return self.patch_grid[0] > 0

    @property
    def patch_contact_radius(self) -> float:
        return self.patch_radius if self.patch_radius > 0 else self.flex_radius

    @property
    def patch_contact_margin(self) -> float:
        return self.patch_margin if self.patch_margin >= 0 else self.margin

    @property
    def young_pa(self) -> float:
        if self.young is not None:
            return float(self.young)
        return priors.young_from_bending(self.bending_rigidity, self.thickness, self.poisson)

    def solref(self, timeconst: float) -> list[float]:
        return [timeconst if timeconst > 0 else 2.0 * self.timestep, 1.0]

    def to_dict(self) -> dict:
        d = asdict(self)
        for k, v in ADDITIVE_DEFAULTS.items():  # later fields appear only when set, so earlier hashes hold
            if d[k] == v:
                del d[k]
        d["young_pa"] = self.young_pa
        return d

    def hash(self) -> str:
        return config_hash(self.to_dict())


# SceneConfig fields added after decision 028's runs, with their defaults: to_dict() leaves them out at these values
ADDITIVE_DEFAULTS = {"patch_grid": (0, 0), "patch_radius": 0.0, "patch_margin": -1.0, "patch_selfcollide": "auto",
                     "patch_border_bending": "keep"}
PATCH_PREFIX = "patch"
PATCH_CONTYPE = 4  # patches collide with each other and themselves only (spheres: 2, table: 1)
# MuJoCo refuses a flex that is "not rigid and has no equality constraints or passive forces" (user_model.cc). A
# collision patch has no elasticity (elastic2d none, young 0), so its Rayleigh damping multiplies a zero stiffness
# and a zero bending matrix: a nonzero value passes the check and adds no force (tests/test_cloth_patches.py).
PATCH_DAMPING = 1e-9


def config_hash(cfg: dict) -> str:
    """sha256 of the canonical JSON (experiments/README.md)."""
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# ---------------------------------------------------------------------------
# Stock jaw geometry (prior until Phase C's gripper)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def stock_jaw() -> dict:
    """Fixed and moving jaw collision boxes in the TCP frame, and the moving jaw's pose function data.

    From the compiled left AM-ARM200 (tools.arm_model.compile_arm, box collisions; the right arm is
    a renamed copy, decision 002). Frames: F = Fixed_Jaw body frame; TCP frame = F shifted by
    grasp.TCP_FIXED_JAW (same axes: +z approach, +x closing).
    """
    from tools.arm_model import compile_arm

    model = compile_arm("left", collision="box")
    data = mujoco.MjData(model)
    fj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_Fixed_Jaw")
    mj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_Moving_Jaw")
    gj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "left_gripper")
    tcp = np.asarray(kgrasp.TCP_FIXED_JAW)

    def boxes(body: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        out = []
        r = data.xmat[body].reshape(3, 3)
        for g in range(model.ngeom):
            if model.geom_bodyid[g] == body and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                pos = r.T @ (data.geom_xpos[g] - data.xpos[body])
                rot = r.T @ data.geom_xmat[g].reshape(3, 3)
                out.append((pos, rot, model.geom_size[g].copy()))
        return out

    data.qpos[:] = 0.0
    mujoco.mj_kinematics(model, data)
    rf = data.xmat[fj].reshape(3, 3)
    fixed = [(p - tcp, r, s) for p, r, s in boxes(fj)]
    moving_local = boxes(mj)  # in the Moving_Jaw frame
    # Moving_Jaw frame in F at q = 0, and the hinge (axis, anchor) in F
    m_pos0 = rf.T @ (data.xpos[mj] - data.xpos[fj])
    m_rot0 = rf.T @ data.xmat[mj].reshape(3, 3)
    axis = rf.T @ data.xaxis[gj]
    anchor = rf.T @ (data.xanchor[gj] - data.xpos[fj])
    return {"fixed": fixed, "moving_local": moving_local, "m_pos0_F": m_pos0, "m_rot0_F": m_rot0,
            "hinge_axis_F": axis, "hinge_anchor_F": anchor, "tcp_F": tcp}


def _axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


def moving_jaw_pose_tcp(angle: float) -> tuple[np.ndarray, np.ndarray]:
    """(position, rotation) of the Moving_Jaw frame in the TCP frame at gripper angle `angle` (rad)."""
    j = stock_jaw()
    r = _axis_angle(j["hinge_axis_F"], angle)
    pos_f = j["hinge_anchor_F"] + r @ (j["m_pos0_F"] - j["hinge_anchor_F"])
    rot_f = r @ j["m_rot0_F"]
    return pos_f - j["tcp_F"], rot_f


def _mat2quat(r: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(r, dtype=float).ravel())
    return q


# ---------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------


@dataclass
class ClothScene:
    """A compiled flex scene plus the indices the grasp, the fold script and the metrics need."""

    config: SceneConfig
    mesh: GarmentMesh  # placed in the world frame
    model: mujoco.MjModel
    data: mujoco.MjData
    flex_id: int
    vert_body: np.ndarray  # (N,) body id of each flex vertex
    vert_qadr: np.ndarray  # (N, 3) qpos addresses
    vert_dofadr: np.ndarray  # (N, 3) dof addresses
    gripper_mocap: dict[str, int]
    gripper_body: dict[str, int]
    jaw_mocap: dict[str, int]
    eq_slots: dict[str, list[int]]
    build_info: dict = field(default_factory=dict)
    xml: str = ""

    @property
    def n_vertices(self) -> int:
        return self.mesh.n_vertices

    def positions(self) -> np.ndarray:
        adr = int(self.model.flex_vertadr[self.flex_id])
        return self.data.flexvert_xpos[adr:adr + self.n_vertices].copy()

    def reset(self) -> None:
        """mj_resetData, the garment's initial state, grippers parked above the table, all slots off."""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        for name, slots in self.eq_slots.items():
            for e in slots:
                d.eq_active[e] = 0
        for i, name in enumerate(self.gripper_mocap):
            self.set_gripper(name, park_position(name), kgrasp.top_down(0.0), GRIPPER_OPEN_RAD)
        export.set_initial_state(m, d, self.mesh, name=FLEX_NAME)

    def set_gripper(self, name: str, pos: np.ndarray, rot: np.ndarray, angle: float = GRIPPER_OPEN_RAD) -> None:
        """Mocap pose of a gripper's TCP frame (world) and of its moving jaw at `angle`."""
        d = self.data
        mid = self.gripper_mocap[name]
        d.mocap_pos[mid] = pos
        d.mocap_quat[mid] = _mat2quat(rot)
        jp, jr = moving_jaw_pose_tcp(angle)
        jm = self.jaw_mocap[name]
        d.mocap_pos[jm] = np.asarray(pos) + np.asarray(rot) @ jp
        d.mocap_quat[jm] = _mat2quat(np.asarray(rot) @ jr)

    def warnings(self) -> dict[str, int]:
        d = self.data
        return {mujoco.mjtWarning(k).name: int(d.warning[k].number) for k in range(len(d.warning)) if d.warning[k].number}


def park_position(name: str) -> np.ndarray:
    """Where a gripper waits: 25 cm above the table, beside the shirt (left at -x, right at +x)."""
    return np.array([-0.45 if name == "left" else 0.45, -0.25, 0.25])


def _gripper_xml(name: str, rgba: str) -> str:
    j = stock_jaw()
    geoms = []
    for i, (p, r, s) in enumerate(j["fixed"]):
        q = _mat2quat(r)
        geoms.append(f'<geom name="{name}_fixed_{i}" type="box" pos="{p[0]:.5f} {p[1]:.5f} {p[2]:.5f}" '
                     f'quat="{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}" size="{s[0]:.5f} {s[1]:.5f} {s[2]:.5f}" '
                     f'contype="0" conaffinity="0" group="1" rgba="{rgba}" mass="0.001"/>')
    mov = []
    for i, (p, r, s) in enumerate(j["moving_local"]):
        q = _mat2quat(r)
        mov.append(f'<geom name="{name}_moving_{i}" type="box" pos="{p[0]:.5f} {p[1]:.5f} {p[2]:.5f}" '
                   f'quat="{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}" size="{s[0]:.5f} {s[1]:.5f} {s[2]:.5f}" '
                   f'contype="0" conaffinity="0" group="1" rgba="{rgba}" mass="0.001"/>')
    pp = park_position(name)
    return (f'    <body name="gripper_{name}" mocap="true" pos="{pp[0]} {pp[1]} {pp[2]}">\n      '
            + "\n      ".join(geoms)
            + f'\n      <site name="tcp_{name}" size="0.003" rgba="1 0 0 1" group="2"/>\n    </body>\n'
            + f'    <body name="jaw_{name}" mocap="true" pos="{pp[0]} {pp[1]} {pp[2]}">\n      '
            + "\n      ".join(mov) + "\n    </body>\n")


def flex_params_for(cfg: SceneConfig) -> export.FlexParams:
    """Decision 027's FlexParams carrying this scene's material and flex-contact values."""
    return export.FlexParams(
        radius=cfg.flex_radius,
        areal_density=cfg.areal_density,
        young=cfg.young_pa,
        poisson=cfg.poisson,
        thickness=cfg.thickness,
        damping=cfg.elastic_damping,
        elastic2d=cfg.elastic2d,
        edge_equality=cfg.edge_equality,
        edge_damping=cfg.edge_damping,
        selfcollide=cfg.selfcollide if cfg.collision == "flex_self" else cfg.sphere_selfcollide,
        internal=False,
        condim=cfg.cloth_condim,
        friction=(cfg.friction_cloth, 0.005, 0.0001),
        margin=cfg.margin,
        status=f"decision 028 scene; material {priors.SOURCE}",
    )


def scene_xml(mesh: GarmentMesh, cfg: SceneConfig) -> str:
    """The MJCF text before the MjSpec edits (vertex spheres, contact parameters, slots)."""
    cfg.validate()
    hx, hy = cfg.table_half
    cx, cy = cfg.table_center
    t = cfg.table_thickness
    tsolref = " ".join(f"{v:g}" for v in cfg.solref(cfg.contact_solref_timeconst))
    tsolimp = " ".join(f"{v:g}" for v in cfg.contact_solimp)
    head = (
        '<mujoco model="bimanual-fold flex scene (decision 028)">\n'
        '  <compiler angle="radian"/>\n'
        f'  <option timestep="{cfg.timestep:g}" integrator="{cfg.integrator}" solver="{cfg.solver}" '
        f'iterations="{cfg.iterations}" ls_iterations="{cfg.ls_iterations}" tolerance="{cfg.tolerance:g}" cone="{cfg.cone}"/>\n'
        f'  <size memory="{cfg.memory_mb}M"/>\n'
        '  <visual><global offwidth="1280" offheight="960"/><quality shadowsize="4096"/>\n'
        '    <headlight ambient="0.25 0.25 0.25" diffuse="0.3 0.3 0.3" specular="0 0 0"/></visual>\n'
        '  <asset><texture name="grid" type="2d" builtin="checker" rgb1="0.56 0.56 0.54" rgb2="0.50 0.50 0.48" width="512" height="512"/>\n'
        '    <material name="table" texture="grid" texrepeat="10 8" reflectance="0"/></asset>\n'
        '  <worldbody>\n'
        '    <light pos="0 -0.4 1.6" dir="0 0.25 -1" diffuse="0.55 0.55 0.55" specular="0.1 0.1 0.1" castshadow="true"/>\n'
        '    <light pos="0.6 0.6 1.2" dir="-0.4 -0.4 -1" diffuse="0.2 0.2 0.2" specular="0 0 0" castshadow="false"/>\n'
        f'    <geom name="table" type="box" pos="{cx:g} {cy:g} {-t / 2:g}" size="{hx:g} {hy:g} {t / 2:g}" material="table" '
        f'friction="{cfg.friction_table:g} 0.005 0.0001" priority="1" condim="3" solref="{tsolref}" solimp="{tsolimp}" '
        'contype="1" conaffinity="1"/>\n'
        + "".join(_gripper_xml(n, rgba) for n, rgba in zip(GRIPPERS, ("0.85 0.45 0.20 0.9", "0.25 0.55 0.30 0.9")))
        + "  </worldbody>\n</mujoco>\n"
    )
    return export.insert_at_end_of_worldbody(head, export.flex_mjcf(mesh, flex_params_for(cfg), name=FLEX_NAME, check_clearance=False))


def check_start_clearance(mesh: GarmentMesh, cfg: SceneConfig) -> None:
    """The flat stack must start without contact for this scene's collision radii (decision 027's layer gap)."""
    c = mesh.config
    r_table = cfg.sphere_radius if cfg.collision == "vertex_spheres" else cfg.flex_radius
    r_layer = cfg.sphere_radius + cfg.flex_radius if cfg.collision == "vertex_spheres" else 2 * cfg.flex_radius
    if not r_table + cfg.margin < c.back_height:
        raise ValueError(f"table contact distance {r_table + cfg.margin} must be below back_height {c.back_height}")
    if not r_layer + cfg.margin < c.layer_gap:
        raise ValueError(f"layer contact distance {r_layer + cfg.margin} must be below layer_gap {c.layer_gap}")
    if cfg.patches:  # patch-patch contacts: both radii plus both margins (MuJoCo adds the two flexes' margins)
        r_patch = 2.0 * (cfg.patch_contact_radius + cfg.patch_contact_margin)
        if not r_patch < c.layer_gap:
            raise ValueError(f"patch contact distance {r_patch} must be below layer_gap {c.layer_gap}")


def shirt_frame_rest(mesh: GarmentMesh) -> np.ndarray:
    """The rest positions in the shirt frame (the placement undone), so a partition does not turn with the start yaw."""
    p = mesh.meta.get("placement") or {"x": 0.0, "y": 0.0, "yaw": 0.0}
    c, s = math.cos(float(p["yaw"])), math.sin(float(p["yaw"]))
    d = mesh.rest[:, :2] - np.array([float(p["x"]), float(p["y"])])
    return np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]])


def patch_labels(mesh: GarmentMesh, grid: tuple[int, int]) -> np.ndarray:
    """(F,) patch id of each triangle: each panel cut into grid = (columns, rows) equal cells of its own bounding box in
    the shirt frame, a triangle in the cell of its centroid; empty cells dropped, ids 0..K-1 front panel first."""
    gx, gy = int(grid[0]), int(grid[1])
    if gx < 1 or gy < 1:
        raise ValueError(f"patch grid {grid!r} must be positive")
    xy = shirt_frame_rest(mesh)
    cen = xy[mesh.triangles].mean(axis=1)
    raw = np.zeros(len(mesh.triangles), dtype=np.int64)
    for k, panel in enumerate((FRONT, BACK)):
        sel = mesh.triangle_panel == panel
        if not sel.any():
            continue
        lo, hi = cen[sel].min(axis=0), cen[sel].max(axis=0)
        span = np.where(hi - lo > 0, hi - lo, 1.0)
        col = np.clip(((cen[sel, 0] - lo[0]) / span[0] * gx).astype(np.int64), 0, gx - 1)
        row = np.clip(((cen[sel, 1] - lo[1]) / span[1] * gy).astype(np.int64), 0, gy - 1)
        raw[sel] = k * gx * gy + row * gx + col
    _, labels = np.unique(raw, return_inverse=True)
    return labels.astype(np.int64)


def _add_patches(spec: mujoco.MjSpec, mesh: GarmentMesh, cfg: SceneConfig, labels: np.ndarray, csolref: list[float]) -> int:
    """One collision-only flex per patch label over the garment's vertex bodies (shared at the patch borders)."""
    selfc = {"none": mujoco.mjtFlexSelf.mjFLEXSELF_NONE, "narrow": mujoco.mjtFlexSelf.mjFLEXSELF_NARROW,
             "bvh": mujoco.mjtFlexSelf.mjFLEXSELF_BVH, "sap": mujoco.mjtFlexSelf.mjFLEXSELF_SAP,
             "auto": mujoco.mjtFlexSelf.mjFLEXSELF_AUTO}[cfg.patch_selfcollide]
    n = int(labels.max()) + 1
    for k in range(n):
        t = mesh.triangles[labels == k]
        verts = np.unique(t)
        local = np.full(mesh.n_vertices, -1, dtype=np.int64)
        local[verts] = np.arange(len(verts))
        f = spec.add_flex()
        f.name = f"{PATCH_PREFIX}{k}"
        f.dim = 2
        f.vertbody = [f"{FLEX_NAME}_{int(v)}" for v in verts]
        f.elem = [int(i) for i in local[t].ravel()]
        f.radius = cfg.patch_contact_radius
        f.margin = cfg.patch_contact_margin
        f.gap = cfg.gap
        f.contype = PATCH_CONTYPE
        f.conaffinity = PATCH_CONTYPE
        f.selfcollide = selfc
        f.condim = cfg.cloth_condim
        f.friction = [cfg.friction_cloth, 0.005, 0.0001]
        f.solref = csolref
        f.solimp = list(cfg.contact_solimp)
        f.elastic2d = 0  # none
        f.young = 0.0
        f.damping = PATCH_DAMPING
        f.group = 3
        f.rgba = [0.2, 0.4, 0.9, 0.0]
    return n


def build_scene(mesh: GarmentMesh, cfg: SceneConfig = SceneConfig(), spec_out: list | None = None,
                spec_edit: Callable[[mujoco.MjSpec], None] | None = None) -> ClothScene:
    """Compile the scene for a placed garment mesh and apply the bending repairs; the data is reset. `spec_out`, if
    given, receives the compiled MjSpec (for exporting the model, e.g. `spec.to_xml()`); the bending repairs act on the
    compiled model's `flex_bending`, which the spec does not hold. `spec_edit`, if given, edits the spec after the
    cloth, its contacts, the attachment slots and the patches are set and before it compiles (the full-arm executor
    adds the arms there, training/executor/scene.py); without it the scene is exactly the floating-gripper one."""
    check_start_clearance(mesh, cfg)
    xml = scene_xml(mesh, cfg)
    spec = mujoco.MjSpec.from_string(xml)
    csolref = cfg.solref(cfg.contact_solref_timeconst)
    flex = next(f for f in spec.flexes if f.name == FLEX_NAME)
    flex.solref = csolref
    flex.solimp = list(cfg.contact_solimp)
    flex.gap = cfg.gap
    if cfg.vertex_damping > 0:
        for b in spec.bodies:
            if b.name.startswith(FLEX_NAME + "_"):
                for j in b.joints:
                    j.damping = [cfg.vertex_damping, 0.0, 0.0]
    if cfg.collision == "vertex_spheres":
        # the flex's triangles collide with the vertex spheres (and with themselves if sphere_selfcollide is set),
        # never with the table
        flex.contype = 2 if cfg.sphere_selfcollide != "none" else 0
        flex.conaffinity = 2
        for b in spec.bodies:
            if b.name.startswith(FLEX_NAME + "_"):
                g = b.add_geom()
                g.type = mujoco.mjtGeom.mjGEOM_SPHERE
                g.size = [cfg.sphere_radius, 0.0, 0.0]
                g.contype = 2
                g.conaffinity = 1
                g.condim = cfg.cloth_condim
                g.friction = [cfg.friction_cloth, 0.005, 0.0001]
                g.solref = csolref
                g.solimp = list(cfg.contact_solimp)
                g.margin = cfg.margin
                g.gap = cfg.gap
                g.mass = 0.0
                g.density = 0.0
                g.group = 3
                g.rgba = [0.9, 0.2, 0.2, 1.0]
    else:
        flex.contype = 1
        flex.conaffinity = 1
    # the flexcomp's edge equality (mjEQ_FLEX): stiffness of the inextensible edges
    for eq in spec.equalities:
        if eq.type in (mujoco.mjtEq.mjEQ_FLEX, mujoco.mjtEq.mjEQ_FLEXVERT) and eq.name1 == FLEX_NAME:
            eq.solref = cfg.solref(cfg.edge_solref_timeconst)
            eq.solimp = list(cfg.edge_solimp)
    # attachment slots: inactive connect equalities, re-targeted at run time
    first_vertex = FLEX_NAME + "_0"
    asolref = cfg.solref(cfg.attach_solref_timeconst)
    for name in GRIPPERS:
        for k in range(cfg.attach_slots):
            eq = spec.add_equality()
            eq.name = f"attach_{name}_{k}"
            eq.type = mujoco.mjtEq.mjEQ_CONNECT
            eq.objtype = mujoco.mjtObj.mjOBJ_BODY
            eq.name1 = f"gripper_{name}"
            eq.name2 = first_vertex
            eq.active = False
            eq.solref = asolref
    labels = patch_labels(mesh, cfg.patch_grid) if cfg.patches else None
    n_patches = _add_patches(spec, mesh, cfg, labels, csolref) if labels is not None else 0
    if spec_edit is not None:
        spec_edit(spec)
    model = spec.compile()
    if spec_out is not None:
        spec_out.append(spec)
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_AUTORESET
    fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, FLEX_NAME)
    info: dict = {"rest_force_compiled_n": None}
    if model.flex_bending.size and np.abs(model.flex_bending).max() > 0:
        info["rest_force_compiled_n"] = bending.max_rest_force(model, fid)
        info["stencil_swapped"] = bending.fix_stencil_order(model, fid) if cfg.stencil_fix else 0
        if cfg.seams == "hinge":
            info["seam_edges_zeroed"] = bending.zero_bending(model, bending.seam_edges(model, mesh.triangle_panel, fid))
        elif cfg.seams == "band":
            seam_v = np.where((mesh.vertex_panel != FRONT) & (mesh.vertex_panel != BACK))[0]
            info["seam_edges_zeroed"] = bending.zero_bending(model, bending.seam_band_edges(model, seam_v, fid))
        if labels is not None and cfg.patch_border_bending == "zero":
            # what splitting the elastic flex itself into these patches would lose: every stencil across a border
            info["patch_border_edges_zeroed"] = bending.zero_bending(model, bending.seam_edges(model, labels, fid))
        info["rest_force_n"] = bending.max_rest_force(model, fid)
    if n_patches:
        info["patches"] = n_patches
    adr, num = int(model.flex_vertadr[fid]), int(model.flex_vertnum[fid])
    bodies = np.asarray(model.flex_vertbodyid[adr:adr + num])
    qadr = export.flex_qpos_addresses(model, FLEX_NAME)
    dofadr = model.body_dofadr[bodies][:, None] + np.arange(3)
    gm = {n: int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"gripper_{n}")]) for n in GRIPPERS}
    gb = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"gripper_{n}") for n in GRIPPERS}
    jm = {n: int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"jaw_{n}")]) for n in GRIPPERS}
    slots = {n: [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, f"attach_{n}_{k}") for k in range(cfg.attach_slots)]
             for n in GRIPPERS}
    info.update({"nbody": model.nbody, "ngeom": model.ngeom, "nv": model.nv, "neq": model.neq,
                 "vertex_mass_kg": float(model.body_mass[bodies[0]]), "young_pa": cfg.young_pa})
    scene = ClothScene(cfg, mesh, model, mujoco.MjData(model), fid, bodies, qadr, dofadr, gm, gb, jm, slots, info, xml)
    scene.reset()
    return scene


def with_overrides(cfg: SceneConfig, **kw) -> SceneConfig:
    """A copy of cfg with fields replaced (tuples given as lists are converted)."""
    kw = {k: tuple(v) if isinstance(v, list) else v for k, v in kw.items()}
    out = replace(cfg, **kw)
    out.validate()
    return out
