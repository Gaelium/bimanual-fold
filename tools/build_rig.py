"""Build models/rig/rig.json (the rig manifest) and models/rig/rig.xml (the native MJCF) (decision 021).

Inputs, all in this repo:
- models/rig/placement.json: the arm base poses (decision 007, final placement on decision 020's zone);
- models/rig/park_poses.json: both arms' park poses (decision 008);
- models/rig/camera.json: the ZED Mini pose, prior intrinsics, body size and mass, and the camera platform's
  reserved boxes (decision 008);
- models/am-arm200-{left,right}/ and models/profiles/: the arm URDFs, meshes and servo profiles (decisions 002, 003);
- the placement template's printed area (training.studies.placement.drawing), which sizes the work surface.

The manifest is built first; rig.xml is then tools.rig_model.compose(manifest) written with MjSpec.to_xml, so
the native model is exactly what the manifest describes (tests/test_rig_model.py rebuilds it from rig.json).

Usage:
    python -m tools.build_rig           # write models/rig/rig.json and models/rig/rig.xml
    python -m tools.build_rig --check   # exit 1 if either committed file differs from a fresh build
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

from tools import rig_model as rmod
from tools.arm_model import REPO_ROOT
from tools.rig_model import ARM_JOINTS7, ARM_RGBA, MANIFEST_FORMAT, RIG_JSON, RIG_XML, SIDES

PLACEMENT = "models/rig/placement.json"
PARK_POSES = "models/rig/park_poses.json"
CAMERA = "models/rig/camera.json"
LOCK = "robot_sim.lock.json"
# The robot-sim commit whose N-robot composer this manifest targets (feat/bimanual-fold after PR #53).
COMPOSER = {
    "repo": "Gaelium/robot-sim",
    "branch": "feat/bimanual-fold",
    "commit": "96c3535b7760b6a3985ebdc0df6942aaccb39db2",
    "composer": "packages/mujoco-web-loader/src/physics/multiRobot.ts",
    "robot_fields_from": (
        "robots[]: basePosition, baseQuaternion and fixedBase as in the exported training package's robots.json "
        "(format robot-sim-robots/1: src/export/training/generateTrainingPackage.ts robotsManifest, read by "
        "training/runner/package_io.py); urdf and meshDir as file paths as in the robot-sim-rigid-multi/1 recording "
        "file (training/cloth-headless/src/rigidMulti.ts readRecordingFile), which names the pose position / "
        "quaternion and the profile path profile. Not src/types/project.ts RobotInstance's fields: see "
        "simulo.robot_instance_mapping"
    ),
    "static_object_fields_from": "src/types/environment.ts ScenePrimitive (id, name, shape, size as half-extents, position, quaternion, rgba, mass)",
    "package_manifest": "robots.json, format robot-sim-robots/1 (src/export/training/generateTrainingPackage.ts)",
}
# How each robots[] field reaches robot-sim's in-app RobotInstance (src/types/project.ts at COMPOSER's commit), which
# a rig loader has to do: RobotInstance cannot read rig.json as it is.
ROBOT_INSTANCE_MAPPING = {
    "id, name": "RobotInstance.id, .name (same meaning)",
    "urdf": "a repo-relative path to the URDF file; RobotInstance.urdf holds the raw URDF XML, so a loader reads the file",
    "meshDir": "a repo-relative folder of STL files; RobotInstance.assets is a map of mesh file name to bytes, so a loader reads the folder",
    "basePosition": "RobotInstance.position (world frame, m)",
    "baseQuaternion": "RobotInstance.quaternion (MuJoCo order [w, x, y, z])",
    "fixedBase": "RobotInstance.fixedBase",
    "servoProfile": ("a repo-relative path to a profile file (robot-sim's profile.json format: actuatorConfig plus the servo "
                     "profile); RobotInstance takes the parsed objects as .actuatorConfig and .servoProfile"),
    "namePrefix": ("the prefix this arm's URDF names already carry (left_ / right_); the reader adds nothing. Not robots.json's "
                   "namePrefix, which is '<robot id>/' on the names Simulo's loader injects (multiRobot.ts)"),
    "joints, baseYawDeg, gripper, collision, rgba": "for readers of this repo only; RobotInstance has no such fields",
}
WORK_SURFACE_HALF_THICKNESS_M = 0.015  # 30 mm slab, as training/cloth/scene.py's table; its real thickness is UNVERIFIED
PLATE_HALF_THICKNESS_M = 0.0005
TABLE_RGBA = (0.55, 0.42, 0.30, 1.0)
PLATFORM_RGBA = (0.55, 0.55, 0.60, 1.0)
FOOTPRINT_RGBA = (0.55, 0.55, 0.60, 0.5)
CLAMP_RGBA = (0.55, 0.55, 0.60, 0.6)
ZED_RGBA = (0.15, 0.15, 0.15, 1.0)
PHYSICS = {
    "timestep": 0.002,
    "gravity": [0.0, 0.0, -9.81],
    "cone": "elliptic",
    "integrator": "Euler",
    "solver": "Newton",
    "iterations": 100,
    "note": (
        "timestep, gravity, integrator, solver and iterations are what robot-sim's composed scene compiles today "
        "(multiRobot.ts writes <option timestep gravity> only, so the rest are MuJoCo's defaults); the elliptic "
        "friction cone is decision 021's choice (decision 011's yaw invariance; decision 028's cloth scene)"
    ),
}


def _rel_source(rel: str) -> dict:
    p = REPO_ROOT / rel
    d = json.loads(p.read_text())
    return {"path": rel, "run_id": d.get("run_id"), "sha256": rmod.file_sha256(p)}


def _r(x: float, nd: int = 6) -> float:
    v = round(float(x), nd)
    return 0.0 if v == 0 else v


def _quat_of(R: np.ndarray) -> list[float]:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    return [_r(v, 9) for v in q]


def work_surface_bounds() -> tuple[float, float, float, float]:
    """(xmin, xmax, ymin, ymax) in m: the placement template's printed area, rounded outward to the millimetre."""
    from training.studies.placement import drawing

    x0, x1, y0, y1 = drawing.load_layout().content_bounds()  # mm
    return math.floor(x0) / 1000, math.ceil(x1) / 1000, math.floor(y0) / 1000, math.ceil(y1) / 1000


def static_objects(cam: dict) -> list[dict]:
    from training.studies.camera import zed

    xmin, xmax, ymin, ymax = work_surface_bounds()
    h = WORK_SURFACE_HALF_THICKNESS_M
    objs: list[dict] = [{
        "id": "work_surface",
        "name": "Work surface: the placement template's printed area",
        "role": "work_surface",
        "shape": "box",
        "size": [_r((xmax - xmin) / 2), _r((ymax - ymin) / 2), h],
        "position": [_r((xmax + xmin) / 2), _r((ymax + ymin) / 2), -h],
        "quaternion": [1.0, 0.0, 0.0, 0.0],
        "rgba": list(TABLE_RGBA),
        "mass": 0.0,
        "collides": True,
        "top_z_m": 0.0,
        "bounds_xy_m": [xmin, xmax, ymin, ymax],
        "status": ("The table top is z = 0 (the plane the arm bases stand on). Its extent is the 1:1 template's printed "
                   "area (hardware/template: bases, Tier-1 zone, shirt and camera footprint plus 30 mm); the real "
                   "table's size and thickness are UNVERIFIED (decision 008), so the box is the smallest surface the "
                   "template needs."),
    }]
    k = cam["platform_keepout"]
    boxes = {b["name"]: b for b in k["boxes"]}
    ph = "PLACEHOLDER (decision 008's reserved volume; Phase C designs the real stand inside it, spec 7)"
    fp = np.array(k["table_footprint"], float)
    lo, hi = fp.min(axis=0), fp.max(axis=0)
    objs.append({
        "id": "platform_placeholder_footprint", "name": "Camera platform footprint (placeholder)", "role": "platform_placeholder",
        "shape": "box", "size": [_r((hi[0] - lo[0]) / 2), _r((hi[1] - lo[1]) / 2), PLATE_HALF_THICKNESS_M],
        "position": [_r((hi[0] + lo[0]) / 2), _r((hi[1] + lo[1]) / 2), PLATE_HALF_THICKNESS_M],
        "quaternion": [1.0, 0.0, 0.0, 0.0], "rgba": list(FOOTPRINT_RGBA), "mass": 0.0, "collides": False,
        "status": f"{ph}: a 1 mm marker plate on the table over the stand's footprint (visual only).",
    })
    for name in ("post", "boom"):
        b = boxes[name]
        objs.append({
            "id": f"platform_placeholder_{name}", "name": f"Camera platform {name} (placeholder)", "role": "platform_placeholder",
            "shape": "box", "size": [_r(v) for v in b["half_size_m"]], "position": [_r(v) for v in b["centre_m"]],
            "quaternion": _quat_of(np.array(b["R_world_from_box"])), "rgba": list(PLATFORM_RGBA), "mass": 0.0, "collides": True,
            "status": f"{ph}: the reserved {name} box at full size.",
        })
    # The clamp: the part of camera_and_clamp behind the camera body (camera axes, so nothing sits in front of the lenses).
    pose = cam["pose"]
    R = np.array(pose["R_world_from_camera"], float)
    centre = np.array(pose["centre_m"], float)
    width, depth, height = zed.BODY_M  # along the baseline (camera x), the optical axis (camera z), camera y
    cc = boxes["camera_and_clamp"]
    # The clamp is built from the box's half-sizes taken in camera axes, which is right only while the box's axes
    # are the camera's (both diag(1, -1, -1) for decision 008's camera looking straight down).
    if not np.allclose(np.array(cc["R_world_from_box"], float), R, atol=1e-9):
        raise ValueError("camera.json: camera_and_clamp's R_world_from_box differs from the camera's R_world_from_camera; "
                         "build_rig makes the clamp in camera axes and needs them equal")
    rel = R.T @ (np.array(cc["centre_m"], float) - centre)
    half = np.array(cc["half_size_m"], float)
    z_back = rel[2] - half[2]  # camera z of the box's far end (behind the lenses: negative)
    z0, z1 = z_back, -depth
    clamp_c = centre + R @ np.array([rel[0], rel[1], (z0 + z1) / 2])
    objs.append({
        "id": "platform_placeholder_clamp", "name": "Camera clamp (placeholder)", "role": "platform_placeholder",
        "shape": "box", "size": [_r(half[0]), _r(half[1]), _r((z1 - z0) / 2)], "position": [_r(v) for v in clamp_c],
        "quaternion": _quat_of(R), "rgba": list(CLAMP_RGBA), "mass": 0.0, "collides": True,
        "status": f"{ph}: camera.json's camera_and_clamp box behind the camera body (the clamp's share of it).",
    })
    body_c = centre + R @ np.array([0.0, 0.0, -depth / 2])
    objs.append({
        "id": "zed_mini_body", "body": "zed_mini", "name": "ZED Mini body", "role": "camera",
        "shape": "box", "size": [_r(width / 2), _r(height / 2), _r(depth / 2)], "position": [_r(v) for v in body_c],
        "quaternion": _quat_of(R), "rgba": list(ZED_RGBA), "mass": float(cam["body"]["mass_kg"]), "collides": True,
        "status": ("Datasheet size 124.5 x 30.5 x 26.5 mm and mass 62.9 g (camera.json citations). Placed with its front "
                   "face in the plane of the optical centres; where the optical centres sit inside the body is "
                   "UNVERIFIED (the datasheet drawing shows 1.72 mm of lens protrusion)."),
    })
    return objs


def cameras(cam: dict) -> list[dict]:
    pose = cam["pose"]
    R = np.array(pose["R_world_from_camera"], float)
    mode = cam["capture"]["resolution"]
    ip = cam["intrinsics_prior"]
    px = ip["per_mode"][mode]["pixel_um"] * 1e-6
    out = []
    for name, key in (("zed_left", "left_optical_centre_m"), ("zed_right", "right_optical_centre_m")):
        intr = {"width": int(cam["capture"]["width"]), "height": int(cam["capture"]["height"]), "fx": ip["fx"], "fy": ip["fy"],
                "cx": ip["cx"], "cy": ip["cy"], "pixel_m": px,
                "status": "PRIOR (camera.json intrinsics_prior): typical rectified values; the unit's factory calibration replaces them (spec 9, E1/E3)"}
        out.append({
            "name": name,
            "parent": "world",
            "position": [_r(v) for v in pose[key]],
            "quaternion": [_r(v, 9) for v in rmod.cv_to_mujoco_camera_quat(R)],
            "R_world_from_camera_opencv": [[_r(v) for v in row] for row in R],
            "resolution": mode,
            "fps": cam["capture"]["fps"],
            "intrinsics": intr,
            "fovy_deg": _r(math.degrees(2 * math.atan(intr["height"] / 2 / intr["fy"])), 4),
            "conventions": ("quaternion: MuJoCo camera frame (looks along -z, y up); R_world_from_camera_opencv: OpenCV "
                            "axes (x right, y down, z forward); fx, fy, cx, cy in pixels, OpenCV convention (cx counts from "
                            "the centre of pixel 0)"),
        })
    return out


def build_manifest() -> dict:
    placement = json.loads((REPO_ROOT / PLACEMENT).read_text())
    parks = json.loads((REPO_ROOT / PARK_POSES).read_text())
    cam = json.loads((REPO_ROOT / CAMERA).read_text())
    lock = json.loads((REPO_ROOT / LOCK).read_text())
    robots = []
    for side in SIDES:
        a = placement["arms"][side]
        yaw = math.radians(a["base_yaw_deg"])
        robots.append({
            "id": side,
            "name": f"AM-ARM200 {side}",
            "urdf": f"models/am-arm200-{side}/am-arm200-{side}.urdf",
            "meshDir": f"models/am-arm200-{side}/assets",
            "servoProfile": f"models/profiles/am-arm200-{side}.profile.json",
            "basePosition": [a["base_xy"][0], a["base_xy"][1], 0.0],
            "baseQuaternion": [_r(v, 12) for v in rmod.yaw_quat(yaw)],
            "baseYawDeg": a["base_yaw_deg"],
            "fixedBase": True,
            "namePrefix": f"{side}_",
            "joints": [f"{side}_{j}" for j in ARM_JOINTS7],
            "gripper": "stock AM-ARM200 jaws (the URDF's Fixed_Jaw and Moving_Jaw) until Phase C (spec 7)",
            "collision": "Simulo's URDF recipe: every mesh becomes its axis-aligned bounding box (tools.arm_model.simulo_box_urdf)",
            "rgba": list(ARM_RGBA[side]),
        })
    names = [n for r in robots for n in r["joints"]]
    q = [float(v) for s in SIDES for v in (*parks["arms"][s]["q_rad"], parks["arms"][s]["gripper_rad"])]
    manifest = {
        "format": MANIFEST_FORMAT,
        "status": ("Accepted (decision 021). Stock gripper jaws and a placeholder camera platform until Phase C; "
                   "camera intrinsics are priors until the hardware phase."),
        "decision": "docs/decisions/021-rig-and-task-package.md",
        "generated_by": "python -m tools.build_rig",
        "modelName": "bimanual_fold_rig",
        "native_model": "models/rig/rig.xml",
        "schema": "models/rig/README.md",
        "frame": ("placement.json's zone frame = the scene's world frame: origin at the nominal shirt centre on the table, "
                  "+x from the left base toward the right base, +y toward the collar, z up; the table top is z = 0"),
        "conventions": {
            "length": "m", "angle": "rad unless a key ends in Deg or _deg", "quaternion": "MuJoCo order [w, x, y, z]",
            "size": "box half-extents (robot-sim ScenePrimitive.size)", "ranges": "none",
        },
        "sources": {
            "placement": _rel_source(PLACEMENT),
            "park_poses": _rel_source(PARK_POSES),
            "camera": _rel_source(CAMERA),
            "arm_models": {"robot_sim_commit": lock["commit"], "path": "public/models/am-arm200/",
                           "built_by": "python -m tools.build_arm_models (decisions 002, 003)"},
            "composer": COMPOSER,
        },
        "physics": PHYSICS,
        "visual": {"offwidth": int(cam["capture"]["width"]), "offheight": int(cam["capture"]["height"]), "znear": 0.01, "zfar": 50.0},
        "robots": robots,
        "staticObjects": static_objects(cam),
        "cameras": cameras(cam),
        "keyframes": [{"name": "park", "source": PARK_POSES, "joints": names, "qpos": q, "ctrl": q,
                       "note": "both arms at park_poses.json's q_rad with the gripper at its gripper_rad; ctrl = qpos (position servos)"}],
        "contacts": {
            "self_collision": False,
            "exclude": [],
            "rules": [
                "Every pair of one arm's own bodies is excluded, parent-child pairs included: the URDF's bounding boxes "
                "overlap (the wrist's at every pose, decision 008: Moving_Jaw-wrist_yaw 19.5 mm deep at the left park; "
                "the static base's with the shoulder by 42-98 mm at the park poses, a pair MuJoCo's parent-child filter "
                "does not cover because the base is welded to the world), so self-contacts would be collider "
                "artefacts. Self-collision is the planner's job (CAD-mesh check, decision 006).",
                "Each fixed base is excluded from the world body: natively the bases are static (no contact can occur); "
                "in robot-sim's composed scene, where a fixed base is a free joint held by a weld, it removes the "
                "base-table contacts that decision 011 found to depend on round-off.",
                "The arms collide with each other, the work surface, the camera platform placeholder and the ZED Mini body.",
            ],
        },
        "simulo": {
            "base": ("robot-sim composes a fixed base as a free joint plus an active weld anchored at the base (decision "
                     "011); rig.xml uses a static base. Both hold the base at the same pose."),
            "supported_by_the_composer_at_commit": [
                ("robots with URDF, meshes, servo profile, base pose and fixed base (PRs #46, #48, #49), as RobotInstance "
                 "fields (robot_instance_mapping)"),
                "static box primitives (environment primitives, src/types/environment.ts ScenePrimitive)",
                "homes by robot (decision 012), which can carry the park keyframe",
            ],
            "not_yet_supported": [
                ("reading robots[] into RobotInstance: the file paths, the base pose's names and the profile path need the "
                 "mapping in robot_instance_mapping"),
                "cone = elliptic (the composed scene's <option> carries timestep and gravity only)",
                "contact excludes (robot-sim src sets no exclude, contype or conaffinity)",
                "cameras with intrinsics (Simulo renders MJCF cameras by fovy; the ZED Mini camera model is a robot-sim item, spec 3)",
            ],
            "robot_instance_mapping": ROBOT_INSTANCE_MAPPING,
            "note": "The robot-sim branch's rig loader (spec 5.3) adds what is not yet supported; until then a Simulo scene built from this manifest differs from rig.xml in those settings.",
        },
    }
    # Exclusions need the compiled body tree: compose without them, list the pairs, then add them.
    model = rmod.compose(manifest, excludes=False).compile()
    pairs: list[list[str]] = []
    for r in robots:
        pairs.append(["world", f"{r['namePrefix']}Base"])
        pairs += [list(p) for p in rmod.arm_body_pairs(model, r["namePrefix"])]
    manifest["contacts"]["exclude"] = pairs
    return manifest


def manifest_text(manifest: dict) -> str:
    return json.dumps(manifest, indent=1, ensure_ascii=False) + "\n"


def rig_xml_text(manifest: dict) -> str:
    spec = rmod.compose(manifest)
    spec.compile()
    return rmod.to_xml(spec, manifest)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="compare with the committed files instead of writing")
    args = ap.parse_args(argv)
    manifest = build_manifest()
    files = {RIG_JSON: manifest_text(manifest), RIG_XML: rig_xml_text(manifest)}
    if args.check:
        bad = [str(p.relative_to(REPO_ROOT)) for p, text in files.items() if not p.exists() or p.read_text() != text]
        if bad:
            print(f"stale or missing: {bad} (run python -m tools.build_rig)", file=sys.stderr)
            return 1
        print("models/rig/rig.json and models/rig/rig.xml are up to date")
        return 0
    for p, text in files.items():
        Path(p).write_text(text)
        print(f"wrote {p.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
