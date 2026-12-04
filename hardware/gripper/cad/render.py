"""Offscreen renders of triangle meshes with native MuJoCo (stills, exploded views, turntables).

Every image of the gripper comes from here: the CAD parts are exported to STL,
read back as triangles, and placed as visual-only mesh geoms in a small MuJoCo
scene with a light grey floor grid, a headlight and two directional lights.
MuJoCo's own offscreen renderer draws them (MUJOCO_GL=cgl on macOS), so no
extra dependency is needed. Image buffers are sized by the requested
resolution only.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

os.environ.setdefault("MUJOCO_GL", "cgl")

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

MAX_SIDE_PX = 2048  # renders never allocate more than this per side
BACKGROUND = (0.97, 0.97, 0.98)


@dataclass
class MeshItem:
    """One mesh in a render: triangles (n, 3, 3) in metres, a colour, and a pose."""

    name: str
    tris: np.ndarray
    rgba: tuple[float, float, float, float]
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)


@dataclass
class View:
    azimuth: float
    elevation: float
    distance: float
    lookat: tuple[float, float, float]


def _mesh_arrays(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v = np.asarray(tris, dtype=float).reshape(-1, 3)
    key = np.round(v / 1e-7).astype(np.int64)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    verts = np.zeros((len(uniq), 3))
    verts[inv] = v
    faces = inv.reshape(-1, 3)
    keep = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    return verts, faces[keep]


def build_scene(items: Sequence[MeshItem], floor_z: float | None = None, floor_half: float = 0.25,
                extra_geoms: Sequence[dict] = ()) -> mujoco.MjModel:
    spec = mujoco.MjSpec()
    spec.modelname = "gripper_render"
    spec.visual.global_.offwidth = MAX_SIDE_PX
    spec.visual.global_.offheight = MAX_SIDE_PX
    spec.visual.quality.shadowsize = 4096
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.45, 0.45, 0.45]
    spec.visual.headlight.specular = [0.1, 0.1, 0.1]
    spec.visual.map.znear = 0.001
    spec.visual.map.zfar = 50.0
    wb = spec.worldbody
    wb.add_light(pos=[0.3, -0.3, 0.8], dir=[-0.3, 0.3, -0.8], diffuse=[0.5, 0.5, 0.5], castshadow=True)
    wb.add_light(pos=[-0.4, 0.2, 0.6], dir=[0.4, -0.2, -0.6], diffuse=[0.25, 0.25, 0.27], castshadow=False)
    if floor_z is not None:
        tex = spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                               rgb1=[0.93, 0.93, 0.94], rgb2=[0.88, 0.88, 0.9], width=512, height=512)
        mat = spec.add_material(name="grid")
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
        mat.texrepeat = [floor_half * 20, floor_half * 20]
        mat.reflectance = 0.0
        del tex
        wb.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[floor_half, floor_half, 0.01], pos=[0, 0, floor_z],
                    material="grid", contype=0, conaffinity=0)
    for k, it in enumerate(items):
        verts, faces = _mesh_arrays(it.tris)
        if len(faces) == 0:
            continue
        mname = f"m{k}_{it.name}"
        spec.add_mesh(name=mname, uservert=verts.flatten().tolist(), userface=faces.flatten().tolist(), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        body = wb.add_body(name=f"b{k}_{it.name}", pos=list(it.pos), quat=list(it.quat))
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mname, rgba=list(it.rgba), contype=0, conaffinity=0)
    for g in extra_geoms:
        wb.add_geom(contype=0, conaffinity=0, **g)
    return spec.compile()


def render(model: mujoco.MjModel, view: View, size: tuple[int, int] = (1280, 960), ortho: bool = False) -> np.ndarray:
    w, h = int(min(size[0], MAX_SIDE_PX)), int(min(size[1], MAX_SIDE_PX))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation, cam.distance = view.azimuth, view.elevation, view.distance
    cam.lookat[:] = view.lookat
    opt = mujoco.MjvOption()
    with mujoco.Renderer(model, h, w) as r:
        r.update_scene(data, camera=cam, scene_option=opt)
        if ortho:
            r.scene.camera[0].orthographic = 1
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 0
        img = r.render().copy()
    # MuJoCo clears to black where nothing is drawn when the skybox is off: paint the background.
    bg = np.all(img < 3, axis=2)
    img[bg] = (np.array(BACKGROUND) * 255).astype(np.uint8)
    return img


def save_png(img: np.ndarray, path: Path, caption: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = img[:, :, ::-1].copy()
    if caption:
        cv2.putText(out, caption, (16, out.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), out)


def label(img: np.ndarray, text: str, xy: tuple[int, int], scale: float = 0.6) -> np.ndarray:
    out = img[:, :, ::-1].copy()
    cv2.putText(out, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (40, 40, 40), 1, cv2.LINE_AA)
    return out[:, :, ::-1].copy()


def mp4_writer(path: Path, size: tuple[int, int], fps: float) -> cv2.VideoWriter:
    """H.264 (avc1) MP4 writer, the codec training/cloth/render.py uses for curated clips."""
    path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), fps, size)
    if not vw.isOpened():
        raise RuntimeError(f"cannot open an avc1 writer for {path}")
    return vw


def turntable(model: mujoco.MjModel, base: View, path: Path, frames: int = 120, fps: float = 30.0,
              size: tuple[int, int] = (960, 720), caption: str | None = None) -> int:
    """One full turn about the vertical axis through `base.lookat`, written as an MP4. Returns frames written."""
    vw = mp4_writer(path, size, fps)
    try:
        for i in range(frames):
            v = View(base.azimuth + 360.0 * i / frames, base.elevation, base.distance, base.lookat)
            img = render(model, v, size)
            out = img[:, :, ::-1].copy()
            if caption:
                cv2.putText(out, caption, (14, size[1] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 60, 60), 1, cv2.LINE_AA)
            vw.write(out)
    finally:
        vw.release()
    return frames


def quat_from_axis_angle(axis: Sequence[float], angle: float) -> tuple[float, float, float, float]:
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    s = math.sin(angle / 2)
    return (math.cos(angle / 2), a[0] * s, a[1] * s, a[2] * s)
