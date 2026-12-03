"""Native MuJoCo renders of the camera study (decision 008): the chosen ZED Mini view and a second view.

Scene: the table, the nominal shirt (the sewn two-layer garment mesh of
decision 027, training.garment.mesh, at its rest shape: back layer 2 mm and
front layer 7 mm above the table, at placement.json's nominal pose; a static
mesh, not a flex), both arms on their CAD meshes at the park poses of
models/rig/park_poses.json, and the platform keep-out boxes of
models/rig/camera.json (translucent). Cameras:
- zed_left / zed_right: the chosen pose and resolution, with the prior
  intrinsics (MJCF resolution, sensor size and focal length in pixels);
- persp: a perspective overview from the hem side, with thin lines from
  the left optical centre to the region's bounding-box corners (the view).

Outputs (--out DIR): camera-left-rgb.png and camera-right-rgb.png (full
resolution), camera-left-depth.png (colour-mapped metres, 0.5-1.0 m),
camera-left-depth.npy (float32 metres along the optical axis, MuJoCo's depth
buffer; on macOS ARB_clip_control is unavailable, so its precision is
checked, not assumed: depth_check() compares the table pixels with the
camera height), camera-left-segmentation.npz (object ids and types) and
camera-persp.png. segmentation_check() counts region cells whose pixel in
the segmentation render shows an arm or the platform, a cross-check of the
ray-cast occlusion. This is the ground-truth depth of the scene, not the
stereo pipeline's (sgbm_sim.py renders the pair and matches it).

Usage:
    MUJOCO_GL=cgl python -m training.studies.camera.render --out DIR
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "cgl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from tools.arm_model import REPO_ROOT  # noqa: E402
from training.studies.camera import coverage as cv  # noqa: E402
from training.studies.camera import zed  # noqa: E402
from training.studies.camera.pose import StereoPose  # noqa: E402
from training.studies.camera.sgbm_sim import _cam_quat  # noqa: E402
from training.studies.placement import render as pr  # noqa: E402

PLACEMENT_PATH = REPO_ROOT / "models" / "rig" / "placement.json"
CAMERA_PATH = REPO_ROOT / "models" / "rig" / "camera.json"
PARK_PATH = REPO_ROOT / "models" / "rig" / "park_poses.json"
PLATFORM_RGBA = (0.55, 0.55, 0.6, 0.45)
CAMERA_RGBA = (0.15, 0.15, 0.15, 1.0)
VIEW_RGBA = (0.95, 0.75, 0.1, 1.0)
PERSP_SIZE = (1600, 1200)


def pose_of(cam: dict) -> StereoPose:
    p = cam["pose"]
    return StereoPose(np.array(p["centre_m"]), np.array(p["R_world_from_camera"]), p["baseline_m"])


def shirt_mesh(placement: dict) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (zone frame) and triangles of the sewn garment mesh at placement.json's nominal pose (decision 027)."""
    from training.garment import flat_shirt as fs
    from training.garment import mesh as gm
    from training.garment.tier1 import shirt_to_zone

    sh = placement["shirt"]
    m = gm.build_mesh(fs.ShirtParams(**sh["params_m"]))
    n = sh["nominal_pose"]
    xy = shirt_to_zone(m.rest[:, :2], n["x"], n["y"], math.radians(n["yaw_deg"]))
    return np.column_stack([xy, m.rest[:, 2]]), np.asarray(m.triangles)


def region_bbox(placement: dict) -> np.ndarray:
    """(xmin, xmax, ymin, ymax) of the camera study's REGION (coverage.py)."""
    pts = cv.raster_points(cv.region_raster(placement, cv.REGION_MARGIN_M))
    return np.array([pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max()])


def _line(parent, a, b, radius, rgba):
    parent.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[*a, *b], size=[radius, 0, 0], rgba=rgba,
                    contype=0, conaffinity=0, group=2)


def build_scene(placement: dict, cam: dict, parks: dict[str, list[float]], *, view_lines: bool = True) -> mujoco.MjModel:
    mode = zed.MODES[cam["capture"]["resolution"]]
    pose = pose_of(cam)
    spec = mujoco.MjSpec()
    spec.modelname = "camera_study_render"
    spec.compiler.discardvisual = False
    spec.visual.global_.offwidth = max(mode.width, PERSP_SIZE[0])
    spec.visual.global_.offheight = max(mode.height, PERSP_SIZE[1])
    spec.visual.headlight.ambient = [0.3, 0.3, 0.3]
    spec.visual.headlight.diffuse = [0.25, 0.25, 0.25]
    spec.visual.headlight.specular = [0.0, 0.0, 0.0]
    spec.visual.map.znear = 0.01
    spec.visual.map.zfar = 50.0
    wb = spec.worldbody
    wb.add_light(pos=[0.3, -0.4, 3.0], dir=[-0.1, 0.15, -1.0], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                 diffuse=[0.45, 0.45, 0.45], specular=[0.05, 0.05, 0.05], castshadow=False)
    wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[1.2, 1.2, 0.01], pos=[0.0, 0.0, -0.01],
                rgba=[0.55, 0.42, 0.30, 1.0], contype=0, conaffinity=0)
    v, f = shirt_mesh(placement)
    sm = spec.add_mesh(name="shirt", uservert=v.flatten().tolist(), userface=f.flatten().tolist())
    sm.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL  # an open two-layer surface, not a solid
    wb.add_geom(name="shirt", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="shirt", rgba=pr.SHIRT_RGBA, contype=0, conaffinity=0)
    for b in cam["platform_keepout"]["boxes"]:
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.array(b["R_world_from_box"], float).ravel())
        rgba = CAMERA_RGBA if b["name"] == "camera_and_clamp" else PLATFORM_RGBA
        if b["name"] == "footprint_column":
            # Draw the column as its table footprint only (a flat plate), so it does not hide the scene.
            wb.add_geom(name=f"platform_{b['name']}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[b["half_size_m"][0], b["half_size_m"][1], 0.001],
                        pos=[b["centre_m"][0], b["centre_m"][1], 0.001], rgba=list(PLATFORM_RGBA), contype=0, conaffinity=0)
            continue
        wb.add_geom(name=f"platform_{b['name']}", type=mujoco.mjtGeom.mjGEOM_BOX, size=b["half_size_m"], pos=b["centre_m"],
                    quat=list(q), rgba=list(rgba), contype=0, conaffinity=0)
    for side, a in placement["arms"].items():
        yaw = math.radians(a["base_yaw_deg"])
        frame = wb.add_frame(pos=[a["base_xy"][0], a["base_xy"][1], 0.0], quat=[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
        spec.attach(pr._arm_visual_spec(side), frame=frame)
    px = mode.pixel_um * 1e-6
    for name, c in (("zed_left", pose.left), ("zed_right", pose.right)):
        cm = wb.add_camera(name=name, pos=list(c), quat=list(_cam_quat(pose.R)))
        cm.resolution = [mode.width, mode.height]
        cm.sensor_size = [mode.width * px, mode.height * px]
        cm.focal_pixel = [mode.focal_px, mode.focal_px]
        cm.principal_pixel = [0.0, 0.0]
    if view_lines:
        bb = region_bbox(placement)
        for x in bb[:2]:
            for y in bb[2:]:
                _line(wb, pose.left, [x, y, 0.001], 0.0015, VIEW_RGBA)
    wb.add_camera(name="persp", pos=[0.95, -1.45, 1.35], xyaxes=[0.84, 0.55, 0, -0.30, 0.46, 0.84], fovy=48)
    return spec.compile()


def _posed(m: mujoco.MjModel, parks: dict[str, list[float]]) -> mujoco.MjData:
    d = mujoco.MjData(m)
    pr.set_arm_q(m, d, {s: np.asarray(q, float) for s, q in parks.items()})
    mujoco.mj_kinematics(m, d)
    mujoco.mj_camlight(m, d)
    return d


def render_all(placement: dict, cam: dict, parks: dict[str, list[float]], out: Path) -> dict:
    import cv2

    mode = zed.MODES[cam["capture"]["resolution"]]
    out.mkdir(parents=True, exist_ok=True)
    m = build_scene(placement, cam, parks, view_lines=False)
    d = _posed(m, parks)
    files = {}
    with mujoco.Renderer(m, mode.height, mode.width) as r:
        for name in ("zed_left", "zed_right"):
            r.update_scene(d, camera=name)
            img = r.render()
            p = out / f"camera-{name.split('_')[1]}-rgb.png"
            cv2.imwrite(str(p), img[:, :, ::-1])
            files[p.name] = str(p)
        r.enable_depth_rendering()
        r.update_scene(d, camera="zed_left")
        depth = r.render().astype(np.float32)
        r.disable_depth_rendering()
        np.save(out / "camera-left-depth.npy", depth)
        files["camera-left-depth.npy"] = str(out / "camera-left-depth.npy")
        lo, hi = 0.5, 1.0
        vis = (np.clip((depth - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
        col = cv2.applyColorMap(255 - vis, cv2.COLORMAP_VIRIDIS)
        cv2.imwrite(str(out / "camera-left-depth.png"), col)
        files["camera-left-depth.png"] = str(out / "camera-left-depth.png")
        r.enable_segmentation_rendering()
        r.update_scene(d, camera="zed_left")
        seg = r.render()
        r.disable_segmentation_rendering()
        np.savez_compressed(out / "camera-left-segmentation.npz", objid=seg[..., 0], objtype=seg[..., 1])
        files["camera-left-segmentation.npz"] = str(out / "camera-left-segmentation.npz")
    m2 = build_scene(placement, cam, parks, view_lines=True)
    d2 = _posed(m2, parks)
    with mujoco.Renderer(m2, PERSP_SIZE[1], PERSP_SIZE[0]) as r:
        r.update_scene(d2, camera="persp")
        cv2.imwrite(str(out / "camera-persp.png"), r.render()[:, :, ::-1])
        files["camera-persp.png"] = str(out / "camera-persp.png")
    return {"files": files, "depth_m_range": [float(depth.min()), float(depth.max())],
            "depth_check": depth_check(m, depth, seg, cam), "segmentation": segmentation_check(m, seg, placement, cam)}


def depth_check(m: mujoco.MjModel, depth: np.ndarray, seg: np.ndarray, cam: dict) -> dict:
    """Rendered depth of the table pixels against the true depth along the optical axis of their table point."""
    mode = zed.MODES[cam["capture"]["resolution"]]
    pose = pose_of(cam)
    K = zed.intrinsics(mode)
    table = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table")
    on_table = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (seg[..., 0] == table)
    v, u = np.nonzero(on_table)
    rays = np.column_stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(len(u))])  # camera frame, z = 1
    o = pose.left
    zw = rays @ pose.R.T  # world direction per unit optical-axis depth
    z_true = -o[2] / zw[:, 2]  # depth along the axis where the ray meets z = 0
    err = depth[v, u] - z_true
    return {"table_pixels": int(len(u)), "max_abs_error_mm": round(float(np.abs(err).max()) * 1000, 3),
            "rms_error_mm": round(float(np.sqrt(np.mean(err**2))) * 1000, 3),
            "note": "rendered depth buffer of the table pixels vs the depth along the optical axis of the ray's table point"}


def segmentation_check(m: mujoco.MjModel, seg: np.ndarray, placement: dict, cam: dict) -> dict:
    """Region cells whose left-image pixel shows an arm or the platform in the segmentation render."""
    mode = zed.MODES[cam["capture"]["resolution"]]
    pose = pose_of(cam)
    region = cv.raster_points(cv.region_raster(placement, cv.REGION_MARGIN_M))
    zone = cv.raster_points(cv.region_raster(placement, 0.0))
    K = zed.intrinsics(mode)
    out = {}
    for name, pts in (("region", region), ("zone", zone)):
        u, v, z = pose.project(pts, K, "left")
        ui, vi = np.rint(u).astype(int), np.rint(v).astype(int)
        inside = (z > 0) & (ui >= 0) & (ui < mode.width) & (vi >= 0) & (vi < mode.height)
        objid = np.full(len(pts), -1)
        objtype = np.full(len(pts), -1)
        objid[inside] = seg[vi[inside], ui[inside], 0]
        objtype[inside] = seg[vi[inside], ui[inside], 1]
        geom = objtype == int(mujoco.mjtObj.mjOBJ_GEOM)
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or "" if geom[k] else "" for k, g in enumerate(objid)]
        bodies = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[int(g)])) or "" if geom[k] else ""
                  for k, g in enumerate(objid)]
        blocked = [n.startswith("platform_") or ("left_" in b or "right_" in b) for n, b in zip(names, bodies)]
        out[name] = {"cells": int(len(pts)), "outside_image": int((~inside).sum()), "showing_arm_or_platform": int(sum(blocked)),
                     "showing_table_or_shirt": int(sum(1 for n in names if n in ("table", "shirt")))}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--placement", default=str(PLACEMENT_PATH))
    ap.add_argument("--camera", default=str(CAMERA_PATH))
    ap.add_argument("--parks", default=str(PARK_PATH))
    args = ap.parse_args(argv)
    pl = json.loads(Path(args.placement).read_text())
    cam = json.loads(Path(args.camera).read_text())
    parks = {s: a["q_rad"] for s, a in json.loads(Path(args.parks).read_text())["arms"].items()}
    res = render_all(pl, cam, parks, Path(args.out))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
