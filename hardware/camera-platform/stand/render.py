"""Offscreen renders of the stand with native MuJoCo (MUJOCO_GL=cgl on macOS): stills and a turntable clip.

The CAD solids are tessellated and added as visual-only mesh geoms, either to an empty scene with a floor or to
the rig model (models/rig/rig.xml, read only) with the placeholder platform geoms removed in memory and the arms
at their park poses (models/rig/park_poses.json). Image buffers are sized by the requested resolution only
(<= MAX_SIDE_PX per side). The same approach as the gripper's renderer (decision 031).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

os.environ.setdefault("MUJOCO_GL", "cgl")

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from . import params as P  # noqa: E402

MAX_SIDE_PX = 1920
BACKGROUND = (0.97, 0.97, 0.98)


@dataclass
class MeshItem:
    name: str
    verts: np.ndarray  # (n, 3) m
    faces: np.ndarray  # (m, 3) int
    rgba: tuple[float, float, float, float]
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class View:
    azimuth: float
    elevation: float
    distance: float
    lookat: tuple[float, float, float]


def mesh_of(solid, name: str, rgba, tol_mm: float = 0.2, offset=(0.0, 0.0, 0.0)) -> MeshItem:
    v, f = solid.tessellate(tol_mm, 0.3)
    verts = np.array([[p.X, p.Y, p.Z] for p in v], float) / 1000.0
    return MeshItem(name, verts, np.asarray(f, int), rgba, offset)


def _setup(spec: mujoco.MjSpec) -> None:
    spec.visual.global_.offwidth = MAX_SIDE_PX
    spec.visual.global_.offheight = MAX_SIDE_PX
    spec.visual.quality.shadowsize = 4096
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.45, 0.45, 0.45]
    spec.visual.headlight.specular = [0.1, 0.1, 0.1]
    spec.visual.map.znear = 0.001
    spec.visual.map.zfar = 50.0


def _add_items(spec: mujoco.MjSpec, items: Sequence[MeshItem]) -> None:
    wb = spec.worldbody
    for k, it in enumerate(items):
        if len(it.faces) == 0:
            continue
        mname = f"stand_m{k}_{it.name}"
        spec.add_mesh(name=mname, uservert=it.verts.flatten().tolist(), userface=it.faces.flatten().tolist(),
                      inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        wb.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mname, rgba=list(it.rgba), pos=list(it.offset),
                    contype=0, conaffinity=0, group=1)


def scene(items: Sequence[MeshItem], floor: bool = True) -> mujoco.MjModel:
    spec = mujoco.MjSpec()
    spec.modelname = "camera_stand_render"
    _setup(spec)
    wb = spec.worldbody
    wb.add_light(pos=[0.6, -0.8, 2.2], dir=[-0.3, 0.4, -1.0], diffuse=[0.5, 0.5, 0.5], castshadow=True)
    wb.add_light(pos=[-0.8, 0.4, 1.6], dir=[0.5, -0.2, -0.8], diffuse=[0.25, 0.25, 0.27], castshadow=False)
    if floor:
        spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                         rgb1=[0.93, 0.93, 0.94], rgb2=[0.88, 0.88, 0.9], width=512, height=512)
        mat = spec.add_material(name="grid")
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
        mat.texrepeat = [12, 12]
        wb.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0.6, 0.9, 0.01], pos=[0, 0.25, 0], material="grid",
                    contype=0, conaffinity=0)
    _add_items(spec, items)
    return spec.compile()


def rig_scene(items: Sequence[MeshItem]) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """The rig model with the stand in place of the placeholder, arms parked."""
    import json

    spec = mujoco.MjSpec.from_file(str(P.REPO / "models" / "rig" / "rig.xml"))
    _setup(spec)
    for g in list(spec.geoms):
        if g.name.startswith("platform_placeholder"):
            spec.delete(g)
    _add_items(spec, items)
    m = spec.compile()
    d = mujoco.MjData(m)
    park = json.loads((P.REPO / "models" / "rig" / "park_poses.json").read_text())
    joints = park["joints"]
    for side, a in park["arms"].items():
        for j, q in zip(joints, a["q_rad"]):
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{j}")
            if jid >= 0:
                d.qpos[m.jnt_qposadr[jid]] = q
    mujoco.mj_forward(m, d)
    return m, d


def render(model: mujoco.MjModel, view: View, size=(1280, 960), data: mujoco.MjData | None = None) -> np.ndarray:
    w, h = int(min(size[0], MAX_SIDE_PX)), int(min(size[1], MAX_SIDE_PX))
    if data is None:
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation, cam.distance = view.azimuth, view.elevation, view.distance
    cam.lookat[:] = view.lookat
    opt = mujoco.MjvOption()
    with mujoco.Renderer(model, h, w) as r:
        r.update_scene(data, camera=cam, scene_option=opt)
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 0
        img = r.render().copy()
    bg = np.all(img < 3, axis=2)
    img[bg] = (np.array(BACKGROUND) * 255).astype(np.uint8)
    return img


def save_png(img: np.ndarray, path: Path, caption: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = img[:, :, ::-1].copy()
    if caption:
        cv2.putText(out, caption, (16, out.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), out)


def turntable(model: mujoco.MjModel, base: View, path: Path, frames: int = 120, fps: float = 30.0,
              size=(960, 720), caption: str | None = None, data: mujoco.MjData | None = None) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), fps, size)
    if not vw.isOpened():
        raise RuntimeError(f"cannot open an avc1 writer for {path}")
    try:
        for i in range(frames):
            v = View(base.azimuth + 360.0 * i / frames, base.elevation, base.distance, base.lookat)
            out = render(model, v, size, data)[:, :, ::-1].copy()
            if caption:
                cv2.putText(out, caption, (14, size[1] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 60, 60), 1, cv2.LINE_AA)
            vw.write(out)
    finally:
        vw.release()
    return frames
