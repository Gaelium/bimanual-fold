"""Dimensions of the printed camera-end parts and boom saddles (design, decision 032), without CAD imports.

parts.py builds the solids from these numbers; geometry.printed_blocks() and the checks use the boxes.
Zone frame, metres.
"""

from __future__ import annotations

import math

import numpy as np

from . import geometry as G
from . import params as P


CHEEK_T = 0.014  # adapter cheek thickness (x)


def adapter() -> dict:
    """The adapter: a vee plate under the boom's front end carrying the three vees and magnets, and two cheeks
    (a web down to the plate, a grip along the boom) that clamp the boom's sides."""
    st = G.stack()
    x0 = P.X_BOOM
    bw = P.SQ / 2  # boom half width (x)
    face = st["adapter_face"]
    top = face + P.VEE_PLATE_T
    out = {"plate": ((x0 - 0.0715, -0.026, face), (x0 + 0.0715, 0.026, top))}
    for s, nm in ((-1, "left"), (1, "right")):
        xa, xb = sorted((x0 + s * bw, x0 + s * (bw + CHEEK_T)))
        out[f"cheek_{nm}_web"] = ((xa, -0.026, top), (xb, 0.026, 1.0355))
        out[f"cheek_{nm}_grip"] = ((xa, -0.026, 1.0355), (xb, 0.044, P.BOOM_Z[1]))
    # M3 into the boom's two side slots (2040 on edge: slots at 1/4 and 3/4 of its 40 mm height)
    out["screws"] = [(s, y, z) for s in (-1, 1) for y in (0.002, 0.032) for z in (P.BOOM_Z[0] + 0.010, P.BOOM_Z[0] + 0.030)]
    out["screw_grip"] = 0.006  # counterbored from outside down to a 6 mm wall at each screw (design)
    out["plate_screws"] = [(x0 + s * (bw + CHEEK_T / 2), y) for s in (-1, 1) for y in (-0.014, 0.014)]  # plate -> cheek webs
    out["tie_slot"] = (x0 - bw - CHEEK_T / 2, 0.038)  # through the left cheek's grip: the cable's service loop and the tether
    return out


def cradle() -> dict:
    st = G.stack()
    cp = G.camera_pose()
    x0, h = cp["centre"][0], cp["height"] / 2
    p0, p1 = st["cradle_plate"]
    z_hole = cp["back_z"] - 0.0069  # datasheet top view: holes 6.9 mm in from the back face (measured on page 4)
    return {
        "plate": ((x0 - 0.0715, -0.026, p0), (x0 + 0.0715, h + P.CRADLE_WALL_T, p1)),
        "wall": ((x0 - 0.064, h, z_hole - 0.010), (x0 + 0.064, h + P.CRADLE_WALL_T, p0)),
        "m2_holes": [(x0 - 0.028, z_hole), (x0 + 0.028, z_hole)],  # datasheet: 56 mm apart, centred
        "tie_slots": [(x0 - 0.064, 0.0), (x0 + 0.064, 0.0), (x0, -0.020)],  # two ends (USB strain relief) + tether
    }


def saddles() -> list[dict]:
    """L brackets holding the boom on the two top cross rails, one each side of the boom."""
    out = []
    bw = P.SQ / 2
    for y, t in ((P.Y_FRONT, "front"), (P.Y_BACK, "back")):
        for s in (-1, 1):
            xin = P.X_BOOM + s * bw
            out.append({"name": f"saddle_{t}_{'left' if s < 0 else 'right'}", "side": s, "y": y,
                        "flange_h": ((min(xin, xin + s * 0.022), y - 0.015, P.Z_TOP[1]), (max(xin, xin + s * 0.022), y + 0.015, P.Z_TOP[1] + 0.006)),
                        "flange_v": ((min(xin, xin + s * 0.006), y - 0.015, P.Z_TOP[1]), (max(xin, xin + s * 0.006), y + 0.015, P.BOOM_Z[1] - 0.004)),
                        "hole_h": (xin + s * 0.015, y), "holes_v": [(y, P.BOOM_Z[0] + 0.010), (y, P.BOOM_Z[0] + 0.030)]})
    return out


def coupling() -> dict:
    """Ball centres (cradle balls and vee pairs) and groove axes, from mount.py's layout."""
    from . import mount as M

    return M.layout()


def blocks() -> list[G.Box]:
    a, c = adapter(), cradle()
    out = [G.aabb(f"adapter_{k}", *a[k]) for k in ("plate", "cheek_left_web", "cheek_left_grip", "cheek_right_web", "cheek_right_grip")]
    out += [G.aabb("cradle_plate", *c["plate"]), G.aabb("cradle_wall", *c["wall"])]
    for s in saddles():
        lo = np.minimum(s["flange_h"][0], s["flange_v"][0])
        hi = np.maximum(s["flange_h"][1], s["flange_v"][1])
        out.append(G.aabb(s["name"], lo, hi))
    return out


def fastener_counts() -> dict[str, int]:
    """Screws by use (design): every gusset hole, saddle hole and adapter hole takes one M3 screw, one M3 nut and one
    printed sliding key."""
    gus = sum(len(g.holes_uv) for g in G.gussets())
    sad = sum(1 + len(s["holes_v"]) for s in saddles())
    ada = len(adapter()["screws"])
    plate = len(adapter()["plate_screws"])
    return {"M3x10": gus, "M3x12": sad + ada, "M3x16": plate, "M2x10": 2, "slot_keys": gus + sad + ada,
            "M3 nuts": gus + sad + ada + plate}


def ball_mass_kg() -> float:
    r = P.BALL_D / 2 * 100  # cm
    return 4 / 3 * math.pi * r**3 * P.STEEL_DENSITY_G_CM3 / 1000
