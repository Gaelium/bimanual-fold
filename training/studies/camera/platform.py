"""Arm reach envelopes and the camera platform's keep-out volume (decision 008).

Envelope. For one arm on the analysis rig (training.kinematics.rig, "box"
colliders: each link's STL bounding box, so every CAD point is inside its
box), joint_levers() bounds the distance from a joint's anchor to any point
of any geom that joint moves, for EVERY configuration (decision 006's sweep
bound; it is a chain of distances between points fixed in one body). With
the shoulder-lift anchor a (base frame) and its lever L, every geom below
the lift stays within the sphere |p - a| <= L; the geoms above it (base and
shoulder link) turn only about the pan axis. Hence, at any joint angles:
    max height   <= max(a_z + L, top of the pan-only geoms)
    max radius from the pan axis <= max(|a_xy| + L, radius of the pan-only geoms).
These are guaranteed bounds, not samples. `sampled_extent` reports the
largest values seen on random configurations inside the planning limits
(local maxima polished with Powell), which shows how tight the bounds are.

Keep-out. The platform may occupy (a) a column over a footprint polygon on
the table, outside both arms' envelope radius plus a margin, and (b) any
space above the envelope height plus the margin, where no arm can ever be.
The camera, its clamp and the boom live in (b); the post stands in (a).
keepout_boxes() lists the boxes this study reserves; Phase C designs the
stand inside them (spec 7, camera platform).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from training.kinematics.collision import CollisionChecker
from training.kinematics.ik import ARM_JOINTS
from training.kinematics.rig import ArmPlacement, compose_rig
from training.studies.camera import zed

_SIGNS = np.array([[a, b, e] for a in (-1, 1) for b in (-1, 1) for e in (-1, 1)], float)


def box_corners(model: mujoco.MjModel, data: mujoco.MjData, geoms) -> np.ndarray:
    """World corners (8 per geom) of box geoms."""
    out = []
    for g in geoms:
        c = data.geom_xpos[g]
        r = data.geom_xmat[g].reshape(3, 3)
        out.append(c + (_SIGNS * model.geom_size[g]) @ r.T)
    return np.vstack(out)


@dataclass(frozen=True)
class Envelope:
    height_bound_m: float  # guaranteed, any joint angles
    radius_bound_m: float  # guaranteed, from the pan axis
    sampled_height_m: float  # largest seen inside the planning limits
    sampled_radius_m: float
    lift_anchor_m: tuple[float, float, float]
    lift_lever_m: float

    def to_dict(self) -> dict:
        return {
            "height_bound_m": round(self.height_bound_m, 4),
            "radius_bound_m": round(self.radius_bound_m, 4),
            "sampled_height_m": round(self.sampled_height_m, 4),
            "sampled_radius_m": round(self.sampled_radius_m, 4),
            "lift_anchor_base_frame_m": [round(v, 4) for v in self.lift_anchor_m],
            "lift_lever_m": round(self.lift_lever_m, 4),
            "method": "bounds: shoulder-lift anchor + its lever (decision 006 joint_levers, box colliders that contain the CAD "
                      "meshes), valid at any joint angles; sampled: random configurations in the planning limits, polished "
                      "with Powell (a lower bound on the true maximum)",
        }


def arm_envelope(n_samples: int = 4000, n_polish: int = 12, seed: int = 0) -> Envelope:
    """Envelope of one arm (left; the right arm is a renamed copy, decision 002) in its base frame."""
    rig = compose_rig([ArmPlacement("left")], "box", table=False)
    cc = CollisionChecker(rig)
    m, d = rig.model, cc.data
    prefix = "left_"
    jids = cc._jids[prefix]
    levers = cc.levers[prefix]
    cc.set_config({prefix: np.zeros(7)})
    lift = jids[ARM_JOINTS.index("shoulder_lift")]
    a = d.xanchor[lift].copy()
    lever = float(levers[ARM_JOINTS.index("shoulder_lift")])
    lift_body = int(m.jnt_bodyid[lift])
    # Geoms above the lift joint: their bodies are not in the lift body's subtree.
    def below_lift(g: int) -> bool:
        b = int(m.geom_bodyid[g])
        while b > 0:
            if b == lift_body:
                return True
            b = int(m.body_parentid[b])
        return False

    geoms = cc.arm_geoms[prefix]
    upper = [g for g in geoms if not below_lift(g)]
    pan_top, pan_r = 0.0, 0.0
    for ang in np.linspace(-math.pi, math.pi, 73):  # pan-only geoms: any pan angle (their shape turns about z)
        q = np.zeros(7)
        q[0] = ang
        cc.set_config({prefix: q})
        c = box_corners(m, d, upper)
        pan_top, pan_r = max(pan_top, float(c[:, 2].max())), max(pan_r, float(np.hypot(c[:, 0], c[:, 1]).max()))
    h_bound = max(float(a[2]) + lever, pan_top)
    r_bound = max(float(np.hypot(a[0], a[1])) + lever, pan_r)

    import json

    from tools.arm_model import MODELS_DIR

    lim = json.loads((MODELS_DIR / "joint-limits.json").read_text())["joints"]
    names = (*ARM_JOINTS, "gripper")
    lo = np.array([lim[j]["lower"] for j in names])
    hi = np.array([lim[j]["upper"] for j in names])

    def extent(q: np.ndarray) -> tuple[float, float]:
        cc.set_config({prefix: np.clip(q, lo, hi)})
        c = box_corners(m, d, geoms)
        return float(c[:, 2].max()), float(np.hypot(c[:, 0], c[:, 1]).max())

    rng = np.random.default_rng(seed)
    qs = rng.uniform(lo, hi, size=(n_samples, 7))
    ext = np.array([extent(q) for q in qs])
    from scipy.optimize import minimize

    best = [float(ext[:, 0].max()), float(ext[:, 1].max())]
    for k in (0, 1):
        for i in np.argsort(-ext[:, k])[:n_polish]:
            res = minimize(lambda q: -extent(q)[k], qs[i], method="Powell", bounds=list(zip(lo, hi)),
                           options={"maxiter": 2000, "xtol": 1e-4, "ftol": 1e-7})
            best[k] = max(best[k], -float(res.fun))
    if best[0] > h_bound + 1e-9 or best[1] > r_bound + 1e-9:
        raise AssertionError("a sampled extent exceeds the guaranteed bound")
    return Envelope(h_bound, r_bound, best[0], best[1], tuple(float(v) for v in a), lever)


# ---------------------------------------------------------------------------
# Keep-out volume
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Box:
    name: str
    centre: tuple[float, float, float]
    half: tuple[float, float, float]
    R: tuple[tuple[float, float, float], ...] = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))  # world_from_box

    def to_dict(self) -> dict:
        return {"name": self.name, "centre_m": [round(v, 4) for v in self.centre], "half_size_m": [round(v, 4) for v in self.half],
                "R_world_from_box": [[round(v, 6) for v in r] for r in self.R]}

    @property
    def zmin(self) -> float:
        R = np.array(self.R)
        return float(self.centre[2] - np.abs(R[2]) @ np.array(self.half))


# Reserved sizes (choices made in Connor's place, decision 008; Phase C designs inside them).
CAMERA_CLAMP_M = 0.06  # room above the camera body for a clamp and its fasteners
CAMERA_SIDE_PAD_M = 0.015  # room beside the camera body (each side) for the clamp's walls
LENS_PROTRUSION_M = 0.005  # the keep-out starts this far in front of the optical centres (lens barrels; drawing: 1.72 mm)
BOOM_SECTION_M = 0.06  # boom and post cross-section reserved (a 2020 or 2040 extrusion plus brackets fits)


def keepout_boxes(cam_centre: np.ndarray, R_cam: np.ndarray, post_xy: tuple[float, float], top_z: float,
                  footprint: np.ndarray) -> list[Box]:
    """Camera + clamp box, the boom from above the camera to the post, the post, and the column over the footprint.

    The camera box follows the camera axes (OpenCV: x along the baseline, z along the optical axis): from
    LENS_PROTRUSION_M in front of the optical centres back through the body depth and the clamp.
    """
    bw, bd, bh = zed.BODY_M
    back = bd + CAMERA_CLAMP_M  # behind the lens plane
    z0, z1 = -LENS_PROTRUSION_M - back, LENS_PROTRUSION_M  # in camera z (forward = +); the lens is at z ~ 0
    # A box in camera axes: x half = body width / 2 + pad, y half = body height / 2 + pad, z from -back to +protrusion.
    cz = (z0 + z1) / 2
    cam_c = np.asarray(cam_centre, float) + R_cam[:, 2] * cz
    cam = Box("camera_and_clamp", tuple(float(v) for v in cam_c),
              (bw / 2 + CAMERA_SIDE_PAD_M, bh / 2 + CAMERA_SIDE_PAD_M, (z1 - z0) / 2), tuple(tuple(float(v) for v in r) for r in R_cam))
    # Boom: horizontal, at the top of the camera box, from the camera's xy to the post's xy.
    cam_top = float(cam_c[2] + np.abs(R_cam[2]) @ np.array(cam.half))
    bz = cam_top + BOOM_SECTION_M / 2
    p0, p1 = np.asarray(cam_c[:2]), np.asarray(post_xy, float)
    d = p1 - p0
    L = float(np.linalg.norm(d))
    yaw = math.atan2(d[1], d[0]) if L > 1e-9 else 0.0
    c, s = math.cos(yaw), math.sin(yaw)
    boom = Box("boom", (float((p0[0] + p1[0]) / 2), float((p0[1] + p1[1]) / 2), bz),
               (L / 2 + BOOM_SECTION_M / 2, BOOM_SECTION_M / 2, BOOM_SECTION_M / 2), ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)))
    top = max(top_z, bz + BOOM_SECTION_M / 2)
    post = Box("post", (float(p1[0]), float(p1[1]), top / 2), (BOOM_SECTION_M / 2, BOOM_SECTION_M / 2, top / 2))
    fp = np.asarray(footprint, float)
    lo, hi = fp.min(axis=0), fp.max(axis=0)
    column = Box("footprint_column", (float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2), top / 2),
                 (float((hi[0] - lo[0]) / 2), float((hi[1] - lo[1]) / 2), top / 2))
    return [cam, boom, post, column]


def footprint_rect(x_half: float, y0: float, depth: float) -> np.ndarray:
    """Axis-aligned table footprint [-x_half, x_half] x [y0, y0 + depth], CCW."""
    return np.array([[-x_half, y0], [x_half, y0], [x_half, y0 + depth], [-x_half, y0 + depth]])


def min_footprint_y(bases_xy: list[tuple[float, float]], x_half: float, clearance_r: float) -> float:
    """Smallest y0 such that the rectangle [-x_half, x_half] x [y0, ...] keeps every point >= clearance_r from each base.

    For a base at (bx, by) the nearest rectangle point to it on the near edge y = y0 has x = clip(bx, -x_half, x_half).
    """
    y0 = -math.inf
    for bx, by in bases_xy:
        dx = abs(bx) - x_half if abs(bx) > x_half else 0.0
        if dx >= clearance_r:
            continue
        y0 = max(y0, by + math.sqrt(clearance_r * clearance_r - dx * dx))
    return y0


def box_box_distance(a: Box, b: Box) -> float:
    from training.kinematics.collision import box_box_distance as bbd

    return bbd(np.array(a.centre), np.array(a.R), np.array(a.half), np.array(b.centre), np.array(b.R), np.array(b.half))
