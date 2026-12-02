"""Native MuJoCo renders of the placement (decision 007): both arms on the table with the shirt and zone.

The arms use their full CAD meshes for visuals (given to MuJoCo as vertex and
face arrays, which avoids the STL decoder's 200,000-face limit) and no
collision. The nominal shirt is a 2 mm prism over its flat outline, the
Tier-1 zone hull and the centre square (the zone's position range) are thin
strips, the extreme shirt outlines (the zone's 16 corners: x0.9 and x1.1 at
each corner position and yaw) are thinner strips, and the camera keep-out
placeholder is a flat translucent box. Rendering uses
mujoco.Renderer offscreen (MUJOCO_GL=cgl on macOS).

Usage:
    MUJOCO_GL=cgl python -m training.studies.placement.render --out DIR                  # both arms parked
    MUJOCO_GL=cgl python -m training.studies.placement.render --out DIR --reach RUN_DIR  # nominal-start picks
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

from tools import arm_model as am  # noqa: E402
from tools.arm_model import REPO_ROOT  # noqa: E402

PLACEMENT_PATH = REPO_ROOT / "models" / "rig" / "placement.json"
ARM_RGBA = {"left": (0.85, 0.45, 0.15, 1.0), "right": (0.20, 0.45, 0.80, 1.0)}
SHIRT_RGBA = (0.93, 0.93, 0.95, 1.0)
ZONE_RGBA = (0.12, 0.37, 0.75, 1.0)
CAM_RGBA = (0.6, 0.4, 0.0, 0.35)
EXTREME_RGBA = {0.9: (0.10, 0.55, 0.25, 1.0), 1.1: (0.75, 0.10, 0.45, 1.0)}  # smallest and largest size


def extreme_outlines(placement: dict) -> list[dict]:
    """The shirt outline at the zone's 16 corners (zone frame): both size extremes x position corners x yaw extremes."""
    from training.garment import flat_shirt as fs
    from training.garment.tier1 import shirt_to_zone

    sh, z = placement["shirt"], placement["zone"]
    params = fs.ShirtParams(**sh["params_m"])
    yaw0 = math.radians(sh["nominal_pose"]["yaw_deg"])
    pr, yr = z["position_range_m"], z["yaw_range_deg"]
    out = []
    for sc in sh["size_scale_range"]:
        o = fs.outline(params.scaled(sc))
        for dx in (-pr, pr):
            for dy in (-pr, pr):
                for a in (-yr, yr):
                    out.append({"scale": sc, "dx": dx, "dy": dy, "dyaw_deg": a,
                                "outline": shirt_to_zone(o, dx, dy, yaw0 + math.radians(a))})
    return out


def ear_clip(poly: np.ndarray) -> list[tuple[int, int, int]]:
    """Triangulate a simple CCW polygon (ear clipping, O(n^2))."""
    idx = list(range(len(poly)))
    tris = []

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def inside(p, a, b, c):
        return cross(a, b, p) >= -1e-15 and cross(b, c, p) >= -1e-15 and cross(c, a, p) >= -1e-15

    guard = 0
    while len(idx) > 3 and guard < 10000:
        guard += 1
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = poly[i0], poly[i1], poly[i2]
            if cross(a, b, c) <= 1e-15:
                continue
            if any(inside(poly[j], a, b, c) for j in idx if j not in (i0, i1, i2)):
                continue
            tris.append((i0, i1, i2))
            idx.pop(k)
            break
        else:
            raise ValueError("ear clipping failed (polygon not simple or not CCW)")
    tris.append(tuple(idx))
    return tris


def prism(poly: np.ndarray, z0: float, z1: float) -> tuple[np.ndarray, np.ndarray]:
    """Vertices and faces of a vertical prism over a CCW polygon."""
    n = len(poly)
    v = np.vstack([np.column_stack([poly, np.full(n, z0)]), np.column_stack([poly, np.full(n, z1)])])
    f = []
    for a, b, c in ear_clip(poly):
        f.append((n + a, n + b, n + c))
        f.append((a, c, b))
    for i in range(n):
        j = (i + 1) % n
        f += [(i, j, n + j), (i, n + j, n + i)]
    return v, np.array(f)


def _arm_visual_spec(side: str) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_string(am.urdf_path(side).read_text())
    spec.compiler.discardvisual = False  # the URDF default would drop these collision-free geoms
    assets = am.read_assets(side)
    for mesh in spec.meshes:
        tris = am.stl_triangles(assets[mesh.file.split("/")[-1]])
        v, inv = np.unique(np.round(tris.reshape(-1, 3), 7), axis=0, return_inverse=True)
        mesh.file = ""
        mesh.uservert = v.flatten().tolist()
        mesh.userface = inv.reshape(-1).astype(int).tolist()
        mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    for g in spec.geoms:
        g.contype = 0
        g.conaffinity = 0
        g.rgba = ARM_RGBA[side]
    return spec


def _strip(parent, a, b, width, z, rgba, name=None):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = float(np.linalg.norm(d))
    if L < 1e-6:
        return
    yaw = math.atan2(d[1], d[0])
    m = (a + b) / 2
    parent.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[L / 2, width / 2, 0.0005], pos=[m[0], m[1], z],
                    quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)], rgba=rgba, contype=0, conaffinity=0)


def build_scene(placement: dict, width: int, height: int) -> mujoco.MjModel:
    spec = mujoco.MjSpec()
    spec.modelname = "placement_render"
    spec.compiler.discardvisual = False
    spec.visual.global_.offwidth = width
    spec.visual.global_.offheight = height
    spec.visual.headlight.ambient = [0.3, 0.3, 0.3]
    spec.visual.headlight.diffuse = [0.25, 0.25, 0.25]
    spec.visual.headlight.specular = [0.0, 0.0, 0.0]
    wb = spec.worldbody
    wb.add_light(pos=[0.3, -0.4, 3.0], dir=[-0.1, 0.15, -1.0], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[0.45, 0.45, 0.45], specular=[0.05, 0.05, 0.05], castshadow=False)
    wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[1.0, 1.0, 0.01], pos=[0.0, 0.0, -0.01], rgba=[0.55, 0.42, 0.30, 1.0],
                contype=0, conaffinity=0)
    sh = placement["shirt"]
    poly = np.array(sh["nominal_outline"])
    v, f = prism(poly, 0.0, 0.002)
    spec.add_mesh(name="shirt", uservert=v.flatten().tolist(), userface=f.flatten().tolist())
    wb.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="shirt", rgba=SHIRT_RGBA, contype=0, conaffinity=0)
    zone = np.array(placement["zone"]["footprint_hull"])
    for i in range(len(zone)):
        _strip(wb, zone[i], zone[(i + 1) % len(zone)], 0.004, 0.0006, ZONE_RGBA)
    for e in extreme_outlines(placement):
        o = e["outline"]
        for i in range(len(o)):
            _strip(wb, o[i], o[(i + 1) % len(o)], 0.0015, 0.0024, EXTREME_RGBA.get(round(e["scale"], 3), ZONE_RGBA))
    pr = placement["zone"]["position_range_m"]
    sq = np.array([[-pr, -pr], [pr, -pr], [pr, pr], [-pr, pr]])
    for i in range(4):
        _strip(wb, sq[i], sq[(i + 1) % 4], 0.003, 0.0026, ZONE_RGBA)
    tr = np.array(sh["target_rect_polygon"])
    for i in range(4):
        _strip(wb, tr[i], tr[(i + 1) % 4], 0.002, 0.0026, (0.4, 0.4, 0.45, 1.0))
    cam = np.array(placement["camera_keepout_placeholder"]["polygon"])
    c, half = cam.mean(axis=0), (cam.max(axis=0) - cam.min(axis=0)) / 2
    wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[half[0], half[1], 0.001], pos=[c[0], c[1], 0.001], rgba=CAM_RGBA,
                contype=0, conaffinity=0)
    for side, a in placement["arms"].items():
        yaw = math.radians(a["base_yaw_deg"])
        frame = wb.add_frame(pos=[a["base_xy"][0], a["base_xy"][1], 0.0], quat=[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
        spec.attach(_arm_visual_spec(side), frame=frame)
    extent = float(np.abs(np.vstack([zone, cam] + [np.array(a["base_xy"])[None] for a in placement["arms"].values()])).max()) + 0.25
    wb.add_camera(name="top", pos=[0.0, 0.0, 3.0], xyaxes=[1, 0, 0, 0, 1, 0], proj=mujoco.mjtProjection.mjPROJ_ORTHOGRAPHIC, fovy=2 * extent)
    # "topzoom": orthographic, framing the zone hull and both bases with a 12 cm margin (no camera placeholder).
    near = np.vstack([zone] + [np.array(a["base_xy"])[None] for a in placement["arms"].values()])
    lo, hi = near.min(axis=0) - 0.12, near.max(axis=0) + 0.12
    half = max((hi[1] - lo[1]) / 2, (hi[0] - lo[0]) / 2 * height / width)
    wb.add_camera(name="topzoom", pos=[(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 3.0], xyaxes=[1, 0, 0, 0, 1, 0],
                  proj=mujoco.mjtProjection.mjPROJ_ORTHOGRAPHIC, fovy=2 * half)
    wb.add_camera(name="persp", pos=[0.0, -1.55, 1.15], xyaxes=[1, 0, 0, 0, 0.6, 0.8], fovy=50)
    return spec.compile()


def joint_qposadr(m: mujoco.MjModel, side: str, joint: str) -> int:
    """qpos address of one arm joint in the render scene. MjSpec.attach names it '/<side>_<joint>'.

    Raises KeyError for a joint the scene does not have. (Before this check, a missing name gave id -1, and
    qpos[jnt_qposadr[-1]] silently set the scene's last joint: the renders of run 20261201-233049-A-arm-placement
    showed the arms at q = 0, not parked and not at their picks.)
    """
    for name in (f"/{side}_{joint}", f"{side}_{joint}"):
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        if j >= 0:
            return int(m.jnt_qposadr[j])
    raise KeyError(f"joint {side}_{joint} is not in the render scene")


def set_arm_q(m: mujoco.MjModel, d: mujoco.MjData, qs: dict[str, np.ndarray]) -> None:
    """Joint values per arm, in am.JOINTS order (6 or 7 values)."""
    for side, q in qs.items():
        for k, n in enumerate(am.JOINTS[: len(q)]):
            d.qpos[joint_qposadr(m, side, n)] = q[k]


def render(placement: dict, qs: dict[str, np.ndarray], camera: str, width: int = 1600, height: int = 1200) -> np.ndarray:
    m = build_scene(placement, width, height)
    d = mujoco.MjData(m)
    set_arm_q(m, d, qs)
    mujoco.mj_kinematics(m, d)
    mujoco.mj_camlight(m, d)  # camera and light poses (mj_kinematics alone leaves them at zero)
    with mujoco.Renderer(m, height, width) as r:
        r.update_scene(d, camera=camera)
        return r.render()


# Preferred picks to show per arm (the first one the verification reached on the nominal start).
SHOW = {
    "left": ("hem_up:bottom_left_corner", "kp:hem_left", "kp:armpit_left", "kp:shoulder_left", "kp:sleeve_tip_left"),
    "right": ("hem_up:bottom_right_corner", "kp:hem_right", "kp:armpit_right", "kp:shoulder_right", "kp:sleeve_tip_right"),
}


def nominal_picks(run_dir: Path, policy: str) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Joint vectors of a verified pick per arm on the nominal start (dx = dy = 0, dyaw = 0, size x1.0)."""
    from training.studies.placement import geometry as geo

    raw = json.loads((run_dir / "verify_raw.json").read_text())["chosen"][policy]
    samples = geo.zone_samples()
    k = next(i for i, s in enumerate(samples) if s.dx == 0 and s.dy == 0 and s.dyaw == 0 and s.scale == 1.0)
    names = geo.target_names()
    res = next(r for r in raw if r["sample"] == k)
    qs, picked = {}, {}
    for side in ("left", "right"):
        arm = res["arms"][f"{side}_"]
        for t in SHOW[side]:
            x = arm[names.index(t)]
            if x["ok"]:
                qs[side], picked[side] = np.array(x["q"]), f"{t} ({x['family']})"
                break
        else:
            pl = json.loads(PLACEMENT_PATH.read_text())
            qs[side], picked[side] = np.array(pl["arms"][side]["park_q_rad"]), "park (no listed pick reached)"
    return qs, picked


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--placement", default=str(PLACEMENT_PATH))
    ap.add_argument("--out", required=True)
    ap.add_argument("--q-json", help="JSON {side: [6 or 7 joint values]} instead of the park pose")
    ap.add_argument("--name", default="park")
    ap.add_argument("--reach", help="runs/<run_id> dir: pose each arm at a verified pick of the nominal Tier-1 start")
    ap.add_argument("--policy", default="top_down")
    args = ap.parse_args(argv)
    import cv2

    pl = json.loads(Path(args.placement).read_text())
    qs = {s: np.array(a["park_q_rad"]) for s, a in pl["arms"].items()}
    if args.q_json:
        qs = {s: np.array(v) for s, v in json.loads(args.q_json).items()}
    if args.reach:
        qs, picked = nominal_picks(Path(args.reach), args.policy)
        args.name = f"reach-{args.policy}"
        print("picks:", picked)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for cam in ("top", "topzoom", "persp"):
        img = render(pl, qs, cam)
        path = out / f"placement-{args.name}-{cam}.png"
        cv2.imwrite(str(path), img[:, :, ::-1])
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
