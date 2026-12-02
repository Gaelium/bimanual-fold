"""Load and compile the rig's AM-ARM200 arm models with native MuJoCo.

The arm URDFs in models/am-arm200-{left,right}/ reference STL meshes by
`package://.../<basename>.STL`. Two native compile modes exist:

- "box" (default) mirrors what Simulo's worker compiles for a URDF: every
  <visual>/<collision> that holds a mesh becomes an axis-aligned box at the
  mesh's bounding-box centre, and `<compiler balanceinertia="true"/>` is
  injected. This reproduces steps 1-2 of `preprocessURDF` and
  `computeSTLBounds` in robot-sim
  (packages/mujoco-web-loader/src/physics/episodePipeline.ts:60-108, 205-293 at
  00447662). It is a re-implementation for native checks, not a copy, and it
  leaves out the floating base and ground that Simulo adds per scene.
- "hull" keeps the meshes as MuJoCo collision meshes (MuJoCo collides meshes by
  their convex hull). MuJoCo's STL decoder refuses files with more than 200,000
  faces and left_wrist_yaw.STL has 252,292, so each mesh is passed to MuJoCo as
  its convex-hull vertices (scipy) instead of the file.

Both compile with a fixed base (MuJoCo fuses the root link into the world body)
and fuse the fixed camera link into the Fixed_Jaw body.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"
SIDES = ("left", "right")
JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_yaw_joint",
    "wrist_roll",
    "gripper",
)
LINKS = (
    "Base",
    "Rotation_Pitch",
    "Upper_Arm",
    "Lower_Arm",
    "Wrist_Pitch_Roll",
    "wrist_yaw",
    "Fixed_Jaw",
    "Moving_Jaw",
    "camera",
)

_STL_DTYPE = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])


def arm_dir(side: str) -> Path:
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}, got {side!r}")
    return MODELS_DIR / f"am-arm200-{side}"


def urdf_path(side: str) -> Path:
    return arm_dir(side) / f"am-arm200-{side}.urdf"


def asset_dir(side: str) -> Path:
    return arm_dir(side) / "assets"


def profile_path(side: str) -> Path:
    return MODELS_DIR / "profiles" / f"am-arm200-{side}.profile.json"


def read_assets(side: str) -> dict[str, bytes]:
    """Mesh bytes keyed by basename, the way the worker's VFS and asset map see them."""
    return {p.name: p.read_bytes() for p in sorted(asset_dir(side).glob("*.STL"))}


# ---------------------------------------------------------------------------
# STL helpers
# ---------------------------------------------------------------------------


def stl_triangles(data: bytes) -> np.ndarray:
    """Binary STL triangles as float64 array (n, 3, 3) in the file's units (metres here)."""
    if len(data) < 84:
        raise ValueError("STL too short")
    n = int(np.frombuffer(data, dtype="<u4", count=1, offset=80)[0])
    if len(data) != 84 + 50 * n or n == 0:
        raise ValueError("not a binary STL (size does not match the triangle count)")
    rec = np.frombuffer(data, dtype=_STL_DTYPE, count=n, offset=84)
    return rec["v"].astype(np.float64)


def stl_bounds(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    """(extents, centre) of the STL's axis-aligned bounding box, as computeSTLBounds does.

    Extents are floored at 1 mm like the TS version.
    """
    v = stl_triangles(data).reshape(-1, 3)
    lo, hi = v.min(0), v.max(0)
    return np.maximum(hi - lo, 0.001), (lo + hi) / 2


@dataclass(frozen=True)
class MassProperties:
    volume_m3: float
    com: np.ndarray  # (3,), mesh frame
    inertia_per_kg: np.ndarray  # (3, 3) about the CoM, mesh frame, for unit mass


def shell_ids(tris: np.ndarray) -> np.ndarray:
    """Connected-component (shell) id per triangle, after welding coincident vertices."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    v = tris.reshape(-1, 3)
    _, inv = np.unique(np.round(v / 1e-7).astype(np.int64), axis=0, return_inverse=True)
    inv = inv.reshape(-1, 3)
    nv = int(inv.max()) + 1
    rows = np.r_[inv[:, 0], inv[:, 1]]
    cols = np.r_[inv[:, 1], inv[:, 2]]
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(nv, nv))
    _, lab = connected_components(g, directed=False)
    return lab[inv[:, 0]]


def combine_inertials(parts: list[tuple[float, np.ndarray, np.ndarray]]) -> tuple[float, np.ndarray, np.ndarray]:
    """(mass, CoM, inertia about the CoM) of rigid parts given as (mass, CoM, inertia about own CoM), one frame."""
    m = float(sum(p[0] for p in parts))
    com = sum(p[0] * np.asarray(p[1], float) for p in parts) / m
    inertia = np.zeros((3, 3))
    for mi, ci, ii in parts:
        d = np.asarray(ci, float) - com
        inertia += np.asarray(ii, float) + mi * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return m, com, inertia


def mesh_mass_properties(tris: np.ndarray) -> MassProperties:
    """Volume, centroid and unit-mass inertia of a closed triangle mesh of uniform density.

    Signed-tetrahedron integration from the origin (each triangle with the
    origin forms a tetrahedron; outward-facing triangles add positive volume).
    """
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    det = np.einsum("ij,ij->i", a, np.cross(b, c))  # 6 x signed tet volume
    vol = det.sum() / 6.0
    if vol <= 0:
        raise ValueError("mesh volume is not positive (open or inward-facing mesh)")
    com = (det[:, None] * (a + b + c)).sum(0) / (24.0 * vol)
    # Second moments C = integral x x^T dV over each tet (origin, a, b, c):
    # det/120 * (sum_i v_i v_i^T + (sum_i v_i)(sum_i v_i)^T)
    s = a + b + c
    outer_sum = np.einsum("ni,nj->nij", a, a) + np.einsum("ni,nj->nij", b, b) + np.einsum("ni,nj->nij", c, c)
    cov = (det[:, None, None] * (outer_sum + np.einsum("ni,nj->nij", s, s))).sum(0) / 120.0
    cov_com = cov / vol - np.outer(com, com)  # per unit mass, about the centroid
    inertia = np.trace(cov_com) * np.eye(3) - cov_com
    return MassProperties(volume_m3=float(vol), com=com, inertia_per_kg=inertia)


# ---------------------------------------------------------------------------
# URDF -> MuJoCo
# ---------------------------------------------------------------------------

_BLOCK_RE = re.compile(r"<(visual|collision)(\s[^>]*)?>[\s\S]*?</\1>")
_MESH_RE = re.compile(r"<mesh\s[^>]*(?:/>|>[\s\S]*?</mesh>)")
_ATTR = r"{}=[\"']([^\"']*)[\"']"


def simulo_box_urdf(xml: str, bounds: dict[str, tuple[np.ndarray, np.ndarray]]) -> str:
    """URDF with mesh geometry replaced by bounding boxes, as Simulo's worker does."""
    if "<mujoco>" not in xml:
        m = re.search(r"<robot[^>]*>", xml)
        if m:
            block = '\n  <mujoco>\n    <compiler balanceinertia="true"/>\n  </mujoco>'
            xml = xml[: m.end()] + block + xml[m.end() :]

    def sub(match: re.Match[str]) -> str:
        blk, tag = match.group(0), match.group(1)
        mesh = _MESH_RE.search(blk)
        if not mesh:
            return blk
        fn = re.search(_ATTR.format("filename"), mesh.group(0))
        size, centre = np.full(3, 0.05), np.zeros(3)
        if fn:
            base = fn.group(1).split("/")[-1]
            if base in bounds:
                size, centre = (np.array(x, dtype=float) for x in bounds[base])
        sc = re.search(_ATTR.format("scale"), mesh.group(0))
        if sc:
            s = np.array([float(t) for t in sc.group(1).split()])
            if s.size >= 3 and np.all(np.isfinite(s)):
                size, centre = size * s[:3], centre * s[:3]
        origin = re.search(r"<origin\s+([\s\S]*?)/>", blk)
        o, rpy = np.zeros(3), "0 0 0"
        if origin:
            xyz = re.search(_ATTR.format("xyz"), origin.group(1))
            r = re.search(_ATTR.format("rpy"), origin.group(1))
            if xyz:
                p = np.array([float(t) for t in xyz.group(1).split()])
                if p.size >= 3 and np.all(np.isfinite(p)):
                    o = p[:3]
            if r:
                rpy = r.group(1)
        n = o + centre
        return (
            f'<{tag}>\n      <origin xyz="{n[0]:.6f} {n[1]:.6f} {n[2]:.6f}" rpy="{rpy}"/>\n'
            f'      <geometry>\n        <box size="{size[0]:.6f} {size[1]:.6f} {size[2]:.6f}"/>\n'
            f"      </geometry>\n    </{tag}>"
        )

    return _BLOCK_RE.sub(sub, xml)


def compile_arm(side: str, collision: str = "box") -> mujoco.MjModel:
    """Compile models/am-arm200-<side> natively (fixed base)."""
    xml = urdf_path(side).read_text()
    assets = read_assets(side)
    if collision == "box":
        bounds = {name: stl_bounds(data) for name, data in assets.items()}
        return mujoco.MjModel.from_xml_string(simulo_box_urdf(xml, bounds))
    if collision == "hull":
        return hull_spec(xml, assets).compile()
    raise ValueError(f"collision must be 'box' or 'hull', got {collision!r}")


def hull_spec(xml: str, assets: dict[str, bytes]) -> mujoco.MjSpec:
    """MjSpec of the URDF with each mesh given as its convex-hull vertices."""
    from scipy.spatial import ConvexHull

    spec = mujoco.MjSpec.from_string(xml)
    for mesh in spec.meshes:
        v = stl_triangles(assets[mesh.file.split("/")[-1]]).reshape(-1, 3)
        hull = v[ConvexHull(v).vertices]
        mesh.file = ""
        mesh.uservert = hull.flatten().tolist()
    return spec


def parse_urdf(path: Path) -> ET.Element:
    return ET.parse(path).getroot()


def name_of(obj: int, model: mujoco.MjModel, i: int) -> str:
    return mujoco.mj_id2name(model, obj, i) or ""
