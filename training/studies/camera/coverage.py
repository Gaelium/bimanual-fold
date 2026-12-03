"""Coverage of the placement zone by a fixed stereo camera, with ray-cast occlusion (decision 008).

Regions (rasters on the placement study's 5 mm table grid, geometry.Grid;
5 mm <= spec 8's 6 mm cells):
- ZONE: every table point the flat shirt can cover over the Tier-1 zone of
  placement.json (sizes x0.9-1.1, +-2 cm, +-7.5 deg): geometry.shirt_keepout
  with no clearance. This is Gate A's "placement zone".
- REGION: ZONE grown by REGION_MARGIN_M (20 mm): room for cloth a fold or a
  slipped grasp moves past the flat outline (a choice made in Connor's
  place; the same 20 mm as the base keep-out, and the bases clear the swept
  shirt by >= 22.8 mm, so REGION never reaches a base). It contains every
  pick and place point of the three folds (checked).

A cell is
- MASK-covered: its centre projects inside the left image (minus a border of
  half the matcher block) and the segment from the left optical centre to it
  hits no occluder;
- DEPTH-covered: also inside OpenCV SGBM's valid disparity region of the
  left image (zed.valid_disparity_roi), inside the right image, its
  disparity inside the matcher's search range, and the segment from the
  right optical centre is clear too.
Occluders: both arms (their CAD meshes, or their box colliders, which
contain the meshes) and the camera platform's boxes, at given joint values,
in a native MuJoCo model; segments are cast with mj_multiRay. The table is
not an occluder (the segments end on it).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from tools import arm_model as am
from training.garment import flat_shirt as fs
from training.garment.tier1 import Tier1Config
from training.studies.camera import zed
from training.studies.camera.pose import StereoPose
from training.studies.placement import geometry as geo

REGION_MARGIN_M = 0.02
GRID = geo.Grid()  # 5 mm cells, -1.4..1.4 m
MATCH_BLOCK = 5  # SGBM block size (px) assumed for the border and the valid region (a prior; E1 tunes it)
MATCH_Z_ABOVE_TABLE_M = 0.10  # the matcher's disparity range covers the table up to this height (crumpled shirt, Tier 2)
RAY_EPS = 1e-6


def zone_config(placement: dict) -> Tier1Config:
    z, sh = placement["zone"], placement["shirt"]
    return Tier1Config(nominal_yaw=math.radians(sh["nominal_pose"]["yaw_deg"]), pos_range=z["position_range_m"],
                       yaw_range=math.radians(z["yaw_range_deg"]))


def region_raster(placement: dict, margin: float, grid: geo.Grid = GRID) -> np.ndarray:
    params = fs.ShirtParams(**placement["shirt"]["params_m"])
    return geo.shirt_keepout(params, zone_config(placement), margin, grid)


def raster_points(mask: np.ndarray, grid: geo.Grid = GRID, z: float = 0.0) -> np.ndarray:
    gx, gy = grid.centres()
    return np.column_stack([gx[mask], gy[mask], np.full(int(mask.sum()), z)])


def fold_points(placement: dict) -> np.ndarray:
    """Every pick and place point of the three folds (and the fold keypoints) over the 375 zone samples, (N, 2)."""
    params = fs.ShirtParams(**placement["shirt"]["params_m"])
    z = placement["zone"]
    samples = geo.zone_samples(z["position_range_m"], z["yaw_range_deg"])
    return geo.targets_zone(params, samples, zone_config(placement)).reshape(-1, 2)


def raster_contains(mask: np.ndarray, xy: np.ndarray, grid: geo.Grid = GRID) -> np.ndarray:
    i, j = grid.index(np.asarray(xy, float))
    ok = (i >= 0) & (i < grid.n) & (j >= 0) & (j < grid.n)
    out = np.zeros(len(i), bool)
    out[ok] = mask[i[ok], j[ok]]
    return out


# ---------------------------------------------------------------------------
# Occluder scene
# ---------------------------------------------------------------------------


def _arm_box_spec(side: str) -> mujoco.MjSpec:
    xml = am.urdf_path(side).read_text()
    bounds = {n: am.stl_bounds(d) for n, d in am.read_assets(side).items()}
    spec = mujoco.MjSpec.from_string(am.simulo_box_urdf(xml, bounds))
    for g in spec.geoms:
        g.contype = 0
        g.conaffinity = 0
        g.group = 0
        g.rgba = [0.5, 0.5, 0.5, 1.0]
    return spec


def _arm_mesh_spec(side: str) -> mujoco.MjSpec:
    from training.studies.placement.render import _arm_visual_spec

    spec = _arm_visual_spec(side)
    for g in spec.geoms:
        g.group = 0
    return spec


class Occluder:
    """Both arms at their base poses (meshes or boxes) plus platform boxes, for segment casting."""

    def __init__(self, placement: dict, arms: str = "mesh", boxes=()):
        if arms not in ("mesh", "box"):
            raise ValueError("arms must be 'mesh' or 'box'")
        spec = mujoco.MjSpec()
        spec.modelname = f"camera_occluder_{arms}"
        wb = spec.worldbody
        for side, a in placement["arms"].items():
            yaw = math.radians(a["base_yaw_deg"])
            frame = wb.add_frame(pos=[a["base_xy"][0], a["base_xy"][1], 0.0], quat=[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
            spec.attach(_arm_mesh_spec(side) if arms == "mesh" else _arm_box_spec(side), frame=frame)
        for b in boxes:
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, np.array(b.R, float).ravel())
            wb.add_geom(name=f"platform_{b.name}", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(b.half), pos=list(b.centre),
                        quat=list(quat), group=1, contype=0, conaffinity=0, rgba=[0.6, 0.4, 0.0, 1.0])
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.kind = arms
        self.platform_geoms = {mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) for g in range(self.model.ngeom)
                               if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("platform_")}
        mujoco.mj_kinematics(self.model, self.data)

    def set_arms(self, qs: dict[str, np.ndarray]) -> None:
        from training.studies.placement.render import set_arm_q

        set_arm_q(self.model, self.data, {s: np.asarray(q, float) for s, q in qs.items()})
        mujoco.mj_kinematics(self.model, self.data)

    def blocked(self, origin: np.ndarray, pts: np.ndarray, groups=(1, 1, 0, 0, 0, 0)) -> tuple[np.ndarray, np.ndarray]:
        """True where the segment origin -> point hits a geom (groups 0 arms, 1 platform) before the point; and the geom id."""
        vec = np.ascontiguousarray(np.asarray(pts, float) - np.asarray(origin, float)).ravel()
        n = len(pts)
        geomid = np.full(n, -1, np.int32)
        dist = np.full(n, -1.0)
        gg = np.array(groups, np.uint8)
        mujoco.mj_multiRay(self.model, self.data, np.asarray(origin, float), vec, gg, 1, -1, geomid, dist, None, n, 1e6)
        hit = (dist >= 0) & (dist < 1.0 - RAY_EPS)
        return hit, np.where(hit, geomid, -1)

    def geom_owner(self, g: int) -> str:
        if g < 0:
            return ""
        name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if name.startswith("platform_"):
            return "platform"
        body = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[g]) or ""
        return "left" if "left_" in body else "right" if "right_" in body else body


# ---------------------------------------------------------------------------
# Coverage of one camera pose
# ---------------------------------------------------------------------------


@dataclass
class MatcherSetup:
    min_disparity: int
    num_disparities: int
    block: int
    roi: tuple[int, int, int, int]  # valid disparity region of the left image (x, y, w, h)


def matcher_setup(pose: StereoPose, mode: zed.Mode, pts: np.ndarray, focal_px: float, block: int = MATCH_BLOCK,
                  z_above: float = MATCH_Z_ABOVE_TABLE_M, z_pad: float = 0.0) -> MatcherSetup:
    """SGBM disparity range covering every point, from the table up to z_above, that the left image shows, with the
    depth range widened by z_pad at both ends (a camera mounted off its nominal pose sees other depths)."""
    K = zed.intrinsics(mode, focal_px)
    zs = []
    for dz in (0.0, z_above):
        u, v, z = pose.project(np.asarray(pts, float) + [0.0, 0.0, dz], K, "left")
        seen = (z > 0) & (u >= 0) & (u <= mode.width - 1) & (v >= 0) & (v <= mode.height - 1)
        zs.append(z[seen])
    zs = np.concatenate(zs)
    if len(zs) == 0:
        raise ValueError("the left image shows none of the points")
    mind, num = zed.sgbm_disparity_range(float(zs.min()) - z_pad, float(zs.max()) + z_pad, focal_px, pose.baseline)
    return MatcherSetup(mind, num, block, zed.valid_disparity_roi(mode, mind, num, block))


def coverage(pose: StereoPose, mode: zed.Mode, pts: np.ndarray, occ: "Occluder | None", *, focal_px: float | None = None,
             matcher: MatcherSetup | None = None, sigma_d: dict[str, float] = zed.SIGMA_D_PRIORS) -> dict[str, np.ndarray]:
    """Per-point flags and figures for one pose: mask, depth, occlusion, depth along the axis, height error, pixels per mm."""
    f = mode.focal_px if focal_px is None else float(focal_px)
    K = zed.intrinsics(mode, f)
    m = matcher or matcher_setup(pose, mode, pts, f)
    b = m.block // 2
    uL, vL, zL = pose.project(pts, K, "left")
    uR, vR, zR = pose.project(pts, K, "right")
    in_left = (zL > 0) & (uL >= b) & (uL <= mode.width - 1 - b) & (vL >= b) & (vL <= mode.height - 1 - b)
    in_right = (zR > 0) & (uR >= 0) & (uR <= mode.width - 1) & (vR >= 0) & (vR <= mode.height - 1)
    x, y, w, h = m.roi
    in_roi = (uL >= x) & (uL <= x + w - 1) & (vL >= y) & (vL <= y + h - 1)
    with np.errstate(invalid="ignore"):
        disp = uL - uR
    in_range = (disp >= m.min_disparity) & (disp <= m.min_disparity + m.num_disparities - 1)
    if occ is not None:
        occ_l, gid_l = occ.blocked(pose.left, pts)
        occ_r, gid_r = occ.blocked(pose.right, pts)
    else:
        occ_l = occ_r = np.zeros(len(pts), bool)
        gid_l = gid_r = np.full(len(pts), -1)
    mask_ok = in_left & ~occ_l
    depth_ok = mask_ok & in_right & in_roi & in_range & ~occ_r
    # Height error: sigma_z along the optical axis times the vertical part of the viewing ray (exactly 1 for a nadir camera).
    pc = pose.to_camera(pts, "left")
    with np.errstate(divide="ignore", invalid="ignore"):
        ray = pc / pc[:, 2:3]
    vert = np.abs((ray @ pose.R.T)[:, 2])
    out = {
        "in_left": in_left, "in_right": in_right, "in_roi": in_roi, "in_range": in_range,
        "occluded_left": occ_l, "occluded_right": occ_r, "occluder_left": gid_l, "occluder_right": gid_r,
        "mask_ok": mask_ok, "depth_ok": depth_ok, "z": zL, "disparity": disp,
    }
    for name, sd in sigma_d.items():
        out[f"sigma_height_{name}"] = zed.sigma_depth(zL, f, sd, pose.baseline) * vert
    # Pixels per mm on the table: the smaller of the two table axes (coarsest direction).
    d = 0.001
    ux, vx, _ = pose.project(np.asarray(pts, float) + [d, 0, 0], K, "left")
    uy, vy, _ = pose.project(np.asarray(pts, float) + [0, d, 0], K, "left")
    out["px_per_mm"] = np.minimum(np.hypot(ux - uL, vx - vL), np.hypot(uy - uL, vy - vL))
    # Distance (px) to the nearest edge of the valid disparity region (negative = outside): the image-edge margin.
    out["roi_margin_px"] = np.minimum.reduce([uL - x, x + w - 1 - uL, vL - y, y + h - 1 - vL])
    return out


def summarize(cov: dict[str, np.ndarray]) -> dict:
    n = len(cov["mask_ok"])
    s = {
        "cells": int(n),
        "mask_fraction": round(float(cov["mask_ok"].mean()), 6),
        "depth_fraction": round(float(cov["depth_ok"].mean()), 6),
        "mask_missing_cells": int((~cov["mask_ok"]).sum()),
        "depth_missing_cells": int((~cov["depth_ok"]).sum()),
        "occluded_cells_left": int(cov["occluded_left"].sum()),
        "occluded_cells_right": int(cov["occluded_right"].sum()),
        "outside_left_image_cells": int((~cov["in_left"]).sum()),
        "outside_valid_disparity_cells": int((~cov["in_roi"]).sum()),
        "z_range_m": [round(float(cov["z"].min()), 4), round(float(cov["z"].max()), 4)],
        "min_px_per_6mm_cell": round(float(cov["px_per_mm"].min()) * 6.0, 2),
        "max_mm_per_px": round(1.0 / float(cov["px_per_mm"].min()), 3),
        "min_roi_margin_px": round(float(cov["roi_margin_px"].min()), 1),
    }
    for k in cov:
        if k.startswith("sigma_height_"):
            s[f"{k}_max_mm"] = round(float(cov[k].max()) * 1000, 3)
            s[f"{k}_rms_mm"] = round(float(np.sqrt(np.mean(cov[k] ** 2))) * 1000, 3)
    return s
