"""Shared helpers for the camera-study figures (decision 008): run lookup and geometry from models/rig/camera.json."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from figures._placement_common import RAW_ROOT, REPO_ROOT, placement  # noqa: F401  (re-exported)

OUT_DIR = REPO_ROOT / "docs" / "studies" / "camera"
YELLOW = "#f2a600"  # categorical slot 4 of the dataviz palette (after blue, orange, aqua)
LIGHT = "#e8eef7"


def camera() -> dict:
    return json.loads((REPO_ROOT / "models" / "rig" / "camera.json").read_text())


def parks() -> dict:
    return json.loads((REPO_ROOT / "models" / "rig" / "park_poses.json").read_text())


def run_dir(run_id: str | None = None, path: str | None = None) -> Path:
    """runs/<run_id>/ of the camera study (default: the run camera.json names), in the checkout or ../bimanual-fold-raw/runs/."""
    if path:
        return Path(path)
    rid = run_id or camera()["run_id"]
    tried = [REPO_ROOT / "runs" / rid, RAW_ROOT / "runs" / rid]
    for d in tried:
        if d.exists():
            return d
    raise SystemExit(f"run {rid} not found in {' or '.join(str(d) for d in tried)}: re-run python -m training.studies.camera.study")


def load(run: Path) -> tuple[dict, dict]:
    res = json.loads((run / "result.json").read_text())
    arr = dict(np.load(run / "coverage.npz"))
    return res, arr


def base_hulls(pl: dict) -> list[np.ndarray]:
    hull = np.array(pl["base_footprint"]["plan_hull"])
    out = []
    for a in pl["arms"].values():
        th = math.radians(a["base_yaw_deg"])
        c, s = math.cos(th), math.sin(th)
        out.append(hull @ np.array([[c, -s], [s, c]]).T + np.array(a["base_xy"]))
    return out


def arm_plan_hulls(pl: dict, qs: dict[str, list[float]]) -> list[np.ndarray]:
    """Plan view (convex hull of each moving box collider) of both arms at joint values qs."""
    from scipy.spatial import ConvexHull

    from training.kinematics.collision import CollisionChecker
    from training.kinematics.rig import ArmPlacement, compose_rig
    from training.studies.camera.platform import box_corners

    rig = compose_rig([ArmPlacement(s, (a["base_xy"][0], a["base_xy"][1], 0.0), math.radians(a["base_yaw_deg"]))
                       for s, a in pl["arms"].items()], "box")
    cc = CollisionChecker(rig)
    cc.set_config({f"{s}_": np.asarray(q, float) for s, q in qs.items()})
    out = []
    for p in cc.prefixes:
        for g in cc.table_check_geoms[p]:
            c = box_corners(rig.model, cc.data, [g])[:, :2]
            out.append(c[ConvexHull(c).vertices])
    return out


def image_footprint(cam: dict, which: str = "left", roi: bool = False, n: int = 40) -> np.ndarray:
    """The image border (or SGBM's valid region) of one camera projected onto the table plane z = 0."""
    from training.studies.camera import zed
    from training.studies.camera.pose import StereoPose

    p = cam["pose"]
    pose = StereoPose(np.array(p["centre_m"]), np.array(p["R_world_from_camera"]), p["baseline_m"])
    mode = zed.MODES[cam["capture"]["resolution"]]
    K = zed.intrinsics(mode)
    if roi:
        x, y, w, h = cam["stereo"]["sgbm"]["valid_roi_xywh"]
        u0, u1, v0, v1 = x, x + w - 1, y, y + h - 1
    else:
        u0, u1, v0, v1 = 0, mode.width - 1, 0, mode.height - 1
    edge = ([(u, v0) for u in np.linspace(u0, u1, n)] + [(u1, v) for v in np.linspace(v0, v1, n)]
            + [(u, v1) for u in np.linspace(u1, u0, n)] + [(u0, v) for v in np.linspace(v1, v0, n)])
    o = pose.optical_centre(which)
    out = []
    for u, v in edge:
        ray = pose.R @ np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
        t = -o[2] / ray[2]
        out.append((o + t * ray)[:2])
    return np.array(out)
