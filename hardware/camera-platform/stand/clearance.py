"""Clearance of the stand from both arms, and its fit in decision 008's reserved volume (decision 032).

1. Guaranteed envelope (decision 008, camera.json platform_keepout.arm_envelope): at ANY joint angles every point
   of an arm (stock jaws) is within radius_bound of its pan axis or below height_bound. A stand box is clear of an
   arm when it lies wholly above height_bound + margin, or wholly outside radius_bound + margin from the pan axis.
   No sampling: a bound valid for every configuration.
2. The fold motions (training.studies.camera.motions, decision 006's exact box-box distance and sweep bound): every
   verified from_above pick-and-place of the placement study at every Tier-1 zone sample, park -> ... -> park, with
   the stand's boxes as the platform boxes; required clearance PLATFORM_CLEARANCE_M (30 mm).
3. Placeholder fit: every point of a grid (<= 5 mm) through each stand box lies in the union of decision 008's
   keep-out boxes (models/rig/camera.json platform_keepout.boxes); the boxes that do not are reported with the
   largest distance outside.
"""

from __future__ import annotations

import json
import math

import numpy as np

from . import geometry as G
from . import params as P


def _arms() -> dict:
    pl = json.loads((P.REPO / "models" / "rig" / "placement.json").read_text())
    return {s: np.asarray(a["base_xy"], float) for s, a in pl["arms"].items()}


def _xy_distance_to_box(pt: np.ndarray, b: G.Box) -> float:
    """Smallest horizontal distance from a vertical line through pt to the box (its xy projection, convex)."""
    c = b.corners()[:, :2]
    hull = G._hull(c)
    # inside?
    inside = True
    for i in range(len(hull)):
        a, bb = hull[i], hull[(i + 1) % len(hull)]
        if (bb[0] - a[0]) * (pt[1] - a[1]) - (bb[1] - a[1]) * (pt[0] - a[0]) < 0:
            inside = False
            break
    if inside:
        return 0.0
    best = math.inf
    for i in range(len(hull)):
        a, bb = hull[i], hull[(i + 1) % len(hull)]
        ab = bb - a
        t = float(np.clip((pt - a) @ ab / (ab @ ab), 0, 1))
        best = min(best, float(np.linalg.norm(a + t * ab - pt)))
    return best


def envelope_check(boxes: list[G.Box] | None = None) -> dict:
    env = P.camera()["platform_keepout"]["arm_envelope"]
    h, r, margin = env["height_bound_m"], env["radius_bound_m"], P.CLEARANCE_MARGIN
    boxes = boxes if boxes is not None else G.all_boxes()
    arms = _arms()
    rows, worst = [], math.inf
    for b in boxes:
        zmin = float(b.corners()[:, 2].min())
        above = zmin - (h + margin)
        per_arm = {}
        for s, xy in arms.items():
            radial = _xy_distance_to_box(xy, b) - (r + margin)
            per_arm[s] = round(max(above, radial), 4)  # > 0: clear by that much beyond the margin
        m = min(per_arm.values())
        worst = min(worst, m)
        rows.append({"box": b.name, "zmin_m": round(zmin, 4), "slack_beyond_margin_m": per_arm})
    return {"height_bound_m": h, "radius_bound_m": r, "margin_m": margin, "boxes": len(rows), "all_clear": worst > 0,
            "worst_slack_beyond_margin_m": round(worst, 4), "rows": rows,
            "jaws": "stock AM-ARM200 jaws (the URDF's box colliders), as decision 008's envelope"}


def placeholder_fit(boxes: list[G.Box] | None = None) -> dict:
    keep = G.placeholder_boxes()
    boxes = boxes if boxes is not None else G.all_boxes()
    rows, outside = [], []
    for b in boxes:
        pts = b.grid(P.PLACEHOLDER_SAMPLE)
        ok = np.zeros(len(pts), bool)
        for k in keep:
            ok |= k.contains(pts, tol=1e-6)
        frac = float(1 - ok.mean())
        if frac > 0:
            # distance outside the union, upper-bounded by the distance to the nearest keep-out box
            d = np.full(len(pts), math.inf)
            for k in keep:
                local = (pts - np.asarray(k.centre)) @ np.asarray(k.R)
                d = np.minimum(d, np.linalg.norm(np.maximum(np.abs(local) - np.asarray(k.half), 0), axis=1))
            outside.append({"box": b.name, "points_outside_fraction": round(frac, 4), "max_distance_outside_m": round(float(d.max()), 4)})
        rows.append({"box": b.name, "inside": frac == 0})
    return {"keepout_boxes": [k.name for k in keep], "grid_m": P.PLACEHOLDER_SAMPLE, "stand_boxes": len(rows),
            "inside": sum(r["inside"] for r in rows), "outside": outside}


def motion_boxes() -> list:
    """The stand's boxes as training.studies.camera.platform.Box (what motions.run takes)."""
    from training.studies.camera.platform import Box

    return [Box(b.name, b.centre, b.half, b.R) for b in G.all_boxes()]
