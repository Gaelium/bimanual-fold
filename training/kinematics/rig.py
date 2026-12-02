"""Native MuJoCo composition of one or two AM-ARM200 arms on a table, for analysis.

This is NOT the rig's source of truth: Simulo's composer (spec 5.2) builds the
rig model later. Here each arm URDF (models/am-arm200-{left,right}) is
compiled the way tools/arm_model.py does ("box": Simulo's mesh -> bounding-box
substitution; "hull": convex-hull meshes) and attached to a fresh MjSpec with
MjSpec.attach at its base pose. The parent spec keeps MuJoCo's MJCF default
fusestatic = false, so each arm's Base stays its own (static) body and every
geom belongs to a body whose name starts with the arm's name prefix.

Table: a box geom named "table" whose top face is the plane z = 0, the plane
the arm bases stand on (the joint-limit sweep's support plane).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import mujoco
import numpy as np

from tools import arm_model as am

TABLE_GEOM = "table"
TABLE_HALF_EXTENTS = (1.5, 1.5, 0.25)  # m; top face at z = 0 (thick, so mj_collision cross-checks never see a pass-through)


@dataclass(frozen=True)
class ArmPlacement:
    """One arm: which URDF, its base pose on the table, and an optional extra name prefix.

    base_yaw rotates the arm about world z (rad). The arm's names become
    prefix + "<side>_" + <URDF name without side>, e.g. "left_shoulder_pan".
    """

    side: str
    base_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    base_yaw: float = 0.0
    prefix: str = ""

    @property
    def name_prefix(self) -> str:
        return f"{self.prefix}{self.side}_"


def _arm_spec(side: str, collision: str) -> mujoco.MjSpec:
    xml = am.urdf_path(side).read_text()
    assets = am.read_assets(side)
    if collision == "box":
        bounds = {name: am.stl_bounds(data) for name, data in assets.items()}
        return mujoco.MjSpec.from_string(am.simulo_box_urdf(xml, bounds))
    if collision == "hull":
        return am.hull_spec(xml, assets)
    raise ValueError(f"collision must be 'box' or 'hull', got {collision!r}")


@dataclass
class Rig:
    model: mujoco.MjModel
    arms: tuple[ArmPlacement, ...]
    collision: str

    def arm(self, name_prefix: str) -> ArmPlacement:
        for a in self.arms:
            if a.name_prefix == name_prefix:
                return a
        raise KeyError(f"no arm with name prefix {name_prefix!r}; have {[a.name_prefix for a in self.arms]}")

    def body_ids(self, name_prefix: str) -> list[int]:
        """Bodies of one arm (by body-name prefix), in model order."""
        self.arm(name_prefix)
        return [
            b
            for b in range(self.model.nbody)
            if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith(name_prefix)
        ]

    def geom_ids(self, name_prefix: str, exclude_bodies: Sequence[str] = ()) -> list[int]:
        """Geoms attached to one arm's bodies, optionally without some bodies (unprefixed link names)."""
        excl = {mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name_prefix + b) for b in exclude_bodies}
        bodies = set(self.body_ids(name_prefix)) - excl
        return [g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] in bodies]

    @property
    def table_geom(self) -> int:
        g = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, TABLE_GEOM)
        if g < 0:
            raise KeyError("rig has no table geom")
        return g


def compose_rig(arms: Sequence[ArmPlacement], collision: str = "box", table: bool = True) -> Rig:
    """Compile the arms (and a table) into one native MjModel."""
    if not arms:
        raise ValueError("need at least one arm")
    prefixes = [a.name_prefix for a in arms]
    if len(set(prefixes)) != len(prefixes) or any(
        p != q and (p.startswith(q) or q.startswith(p)) for p in prefixes for q in prefixes
    ):
        raise ValueError(f"arm name prefixes must be distinct and not prefixes of each other: {prefixes}")
    parent = mujoco.MjSpec()
    parent.modelname = "bimanual_fold_analysis_rig"
    if table:
        hx, hy, hz = TABLE_HALF_EXTENTS
        parent.worldbody.add_geom(
            name=TABLE_GEOM, type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, hy, hz], pos=[0.0, 0.0, -hz]
        )
    for a in arms:
        if a.side not in am.SIDES:
            raise ValueError(f"side must be one of {am.SIDES}")
        half = a.base_yaw / 2
        frame = parent.worldbody.add_frame(
            pos=list(a.base_pos), quat=[math.cos(half), 0.0, 0.0, math.sin(half)]
        )
        parent.attach(_arm_spec(a.side, collision), frame=frame, prefix=a.prefix)
    return Rig(parent.compile(), tuple(arms), collision)


def yaw_matrix(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
