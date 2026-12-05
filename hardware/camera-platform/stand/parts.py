"""build123d solids of the stand (mm, zone frame x 1000), in place, plus each printed part's print pose.

Printed parts (PETG, decision 032): 16 gusset plates, the sliding slot keys, four boom saddles, the adapter's vee
plate and two cheeks, and the camera cradle. Bought parts are drawn for the assembly and the renders only: the
2020 / 2040 extrusions (simplified section: the outline and the slot grooves), the steel balls, the magnets and the
ZED Mini (a box with two lens barrels, datasheet size).

Every printed part records `bridges`: the boxes (print frame) of the holes and pockets whose roofs print as short
bridges; checks.printability() requires every downward face steeper than params.OVERHANG_MAX_DEG to lie in one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from build123d import Box, Cylinder, Face, Location, Part, Plane, Pos, Rot, Sphere, Vector, Wire, extrude

from . import geometry as G
from . import params as P
from . import parts_dims as D

MM = 1000.0


def mm(p) -> tuple[float, float, float]:
    return tuple(float(v) * MM for v in p)


def box(lo, hi) -> Part:
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    c, s = (lo + hi) / 2, hi - lo
    return Pos(*c) * Box(*s)


def box_m(lo, hi) -> Part:
    return box(np.asarray(lo) * MM, np.asarray(hi) * MM)


def cyl(p0, p1, r: float) -> Part:
    """A cylinder of radius r between two points (mm)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    L = float(np.linalg.norm(d))
    z = d / L
    x = np.cross(z, [1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.cross(z, [0.0, 1.0, 0.0])
    pl = Plane(origin=Vector(*((p0 + p1) / 2)), x_dir=Vector(*x), z_dir=Vector(*z))
    return pl.location * Cylinder(r, L)


def hex_prism(c, axis, af: float, depth: float) -> Part:
    """Hexagonal prism (across flats af) from c along axis for depth (mm)."""
    c, z = np.asarray(c, float), np.asarray(axis, float) / np.linalg.norm(axis)
    x = np.cross(z, [1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.cross(z, [0.0, 1.0, 0.0])
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    r = af / 2 / math.cos(math.pi / 6)
    pts = [c + r * (math.cos(math.pi / 3 * k) * x + math.sin(math.pi / 3 * k) * y) for k in range(6)]
    face = Face(Wire.make_polygon([Vector(*p) for p in pts], close=True))
    return extrude(face, amount=depth, dir=Vector(*z))


def placed(local: Part, origin_mm, axes: np.ndarray) -> Part:
    """Move a part built in a local frame (x along axes[0], y along axes[1]) to origin."""
    pl = Plane(origin=Vector(*origin_mm), x_dir=Vector(*axes[0]), z_dir=Vector(*axes[2]))
    return pl.location * local


# ---------------------------------------------------------------------------
# Bought parts (drawn)
# ---------------------------------------------------------------------------


def extrusion_local(length: float, profile: str) -> Part:
    """Simplified 20-series section along +x from 0 to length (mm): outline minus 6 mm x 3 mm slot grooves."""
    w, d = 20.0, (20.0 if profile == "2020" else 40.0)
    body = Pos(length / 2, 0, 0) * Box(length, w, d)
    cuts = []
    for zc in ([0.0] if profile == "2020" else [-10.0, 10.0]):  # slots on the +-y faces
        for s in (-1, 1):
            cuts.append(Pos(length / 2, s * (w / 2 - 1.5), zc) * Box(length + 2, 3.0, 6.0))
    for s in (-1, 1):  # slots on the +-z faces
        cuts.append(Pos(length / 2, 0, s * (d / 2 - 1.5)) * Box(length + 2, 6.0, 3.0))
    for c in cuts:
        body = body - c
    return body


def member_solid(m: G.Member) -> Part:
    ax = m.axes()
    s = extrusion_local(m.length * MM, m.profile)
    return placed(s, mm(m.p0), ax)


@lru_cache(maxsize=None)
def diagonal_solid(w: str) -> Part:
    """A wall's diagonal, cut where it meets the posts and rails (the saw cuts)."""
    m = G.member(f"diag_{w}")
    s = member_solid(m)
    for b in G.host_boxes():
        if b.name == "boom":
            continue
        s = s - _obb(b)
    return s


def _obb(b: G.Box) -> Part:
    R = np.asarray(b.R)
    local = Box(*(np.asarray(b.half) * 2 * MM))
    pl = Plane(origin=Vector(*mm(b.centre)), x_dir=Vector(*R[:, 0]), z_dir=Vector(*R[:, 2]))
    return pl.location * local


def camera_body() -> Part:
    cp = G.camera_pose()
    c = cp["centre"]
    lo = (c[0] - cp["width"] / 2, -cp["height"] / 2, c[2] + 0.0159)
    hi = (c[0] + cp["width"] / 2, cp["height"] / 2, c[2] + cp["depth"])
    body = box_m(lo, hi)
    for x in (P.camera()["pose"]["left_optical_centre_m"][0], P.camera()["pose"]["right_optical_centre_m"][0]):
        body = body + cyl(mm((x, 0, c[2])), mm((x, 0, c[2] + 0.0160)), 9.5)
    return body


def balls() -> list[Part]:
    lay = D.coupling()
    r = P.BALL_D / 2 * MM
    return [Pos(*mm(p)) * Sphere(r) for p in np.vstack([lay["balls"], lay["pairs"]])]


def magnets() -> list[Part]:
    lay = D.coupling()
    out = []
    for k in range(3):
        c = (lay["pairs"][2 * k] + lay["pairs"][2 * k + 1]) / 2
        z0 = c[2] + P.BALL_D / 2
        out.append(cyl(mm((c[0], c[1], z0)), mm((c[0], c[1], z0 + P.MAGNET_T)), P.MAGNET_D / 2 * MM))
    return out


# ---------------------------------------------------------------------------
# Printed parts
# ---------------------------------------------------------------------------


@dataclass
class Printed:
    name: str
    solid: Part  # in place (zone frame, mm)
    print_up: tuple[float, float, float]  # the in-place direction that points up on the printer bed
    qty: int = 1
    bridges: list = field(default_factory=list)  # in-place boxes (lo, hi) in mm of the holes / pockets that bridge
    note: str = ""


def gusset_part(g: G.Gusset) -> Printed:
    f = G.WALLS[g.wall]
    n = np.asarray(f["n"], float)
    pts = g.to_world(g.outline_uv, 0.0) * MM
    face = Face(Wire.make_polygon([Vector(*p) for p in pts], close=True))
    plate = extrude(face, amount=P.GUSSET_T * MM, dir=Vector(*n))
    for u, v, _ in g.holes_uv:
        a = g.to_world(np.array([[u, v]]), -0.001)[0] * MM
        b = g.to_world(np.array([[u, v]]), P.GUSSET_T + 0.001)[0] * MM
        plate = plate - cyl(a, b, P.M3_CLEAR_MM / 2)
    return Printed(g.name, plate, tuple(n), 1, [], "flat on its inner face (the face on the extrusions); screw heads outside")


def key_local() -> Part:
    """Sliding slot key (print frame: flange on the bed, z up): an M3 nut drops into the hex pocket from below."""
    L = P.KEY_LEN_MM
    k = Pos(0, 0, P.KEY_FLANGE_H_MM / 2) * Box(P.KEY_FLANGE_W_MM, L, P.KEY_FLANGE_H_MM)
    k = k + Pos(0, 0, P.KEY_FLANGE_H_MM + P.KEY_NECK_H_MM / 2) * Box(P.KEY_NECK_W_MM, L, P.KEY_NECK_H_MM)
    top = P.KEY_FLANGE_H_MM + P.KEY_NECK_H_MM
    k = k - cyl((0, 0, -1), (0, 0, top + 1), P.M3_CLEAR_MM / 2)
    k = k - hex_prism((0, 0, -0.01), (0, 0, 1), P.KEY_NUT_POCKET_AF_MM, P.KEY_NUT_POCKET_DEPTH_MM)
    return k


def key_part() -> Printed:
    n = D.fastener_counts()["slot_keys"]
    af = P.KEY_NUT_POCKET_AF_MM
    br = [((-af / 2 - 0.6, -af / 2 - 0.6, -0.1), (af / 2 + 0.6, af / 2 + 0.6, P.KEY_NUT_POCKET_DEPTH_MM + 0.3))]
    return Printed("slot_key", key_local(), (0, 0, 1), n, br,
                   f"flange down; the nut pocket (for the KIT-051 nut) opens onto the bed and its roof bridges {af:.1f} mm; "
                   "print a test key first")


def cheek_nut_seats(side: str) -> list[tuple[float, float, float]]:
    """Where a nut sits in each of the cheek's nut slots (m): centred on the plate screw's axis, on the slot's floor
    (the screw from below pulls it there)."""
    a = D.adapter()
    s = -1 if side == "left" else 1
    zb = a[f"cheek_{side}_web"][0][2]
    z_floor = zb + (P.CHEEK_NUT_SLOT_Z_MM - P.CHEEK_NUT_SLOT_H_MM / 2) / MM
    return [(x, y, z_floor) for x, y in a["plate_screws"] if (x - P.X_BOOM) * s >= 0]


def saddle_part(s: dict) -> Printed:
    sol = box_m(*s["flange_h"]) + box_m(*s["flange_v"])
    hx, hy = s["hole_h"]
    sol = sol - cyl(mm((hx, hy, P.Z_TOP[1] - 0.001)), mm((hx, hy, P.Z_TOP[1] + 0.007)), P.M3_CLEAR_MM / 2)
    xs = (s["flange_v"][0][0], s["flange_v"][1][0])
    bridges = []
    for y, z in s["holes_v"]:
        sol = sol - cyl(mm((xs[0] - 0.001, y, z)), mm((xs[1] + 0.001, y, z)), P.M3_CLEAR_MM / 2)
        bridges.append((mm((xs[0] - 0.001, y - 0.0025, z - 0.0025)), mm((xs[1] + 0.001, y + 0.0025, z + 0.0025))))
    return Printed(s["name"], sol, (0, 0, 1), 1, bridges, "horizontal flange on the bed; the two boom holes bridge")


def adapter_plate() -> Printed:
    a = D.adapter()
    lay = D.coupling()
    st = G.stack()
    r = P.BALL_D / 2
    lo, hi = a["plate"]
    sol = box_m(lo, hi)
    bridges = []
    for k in range(3):
        p0, p1 = lay["pairs"][2 * k], lay["pairs"][2 * k + 1]
        for p in (p0, p1):
            sol = sol - Pos(*mm(p)) * Sphere(r * MM + 0.05)
        c = (p0 + p1) / 2
        b = lay["balls"][k]
        sol = sol - cyl(mm((b[0], b[1], st["adapter_face"] - 0.001)), mm((b[0], b[1], st["adapter_face"] + P.RELIEF_DEPTH)), P.RELIEF_D / 2 * MM)
        z0 = c[2] + r
        sol = sol - cyl(mm((c[0], c[1], z0)), mm((c[0], c[1], hi[2] + 0.001)), P.MAGNET_D / 2 * MM + 0.15)
        # print frame is upside down (vee face up): the magnet pocket opens onto the bed, its roof bridges 10.3 mm
        bridges.append((mm((c[0] - 0.0058, c[1] - 0.0058, z0 - 0.0045)), mm((c[0] + 0.0058, c[1] + 0.0058, hi[2] + 0.001))))
    for x, y in a["plate_screws"]:
        sol = sol - cyl(mm((x, y, lo[2] - 0.001)), mm((x, y, hi[2] + 0.001)), P.M3_CLEAR_MM / 2)
        sol = sol - cyl(mm((x, y, lo[2] - 0.001)), mm((x, y, lo[2] + 0.0035)), P.M3_HEAD_MM / 2 + 0.25)  # head pocket in the vee face
    return Printed("adapter_plate", sol, (0, 0, -1), 1, bridges,
                   "vee face up (the ball sockets print as bowls); magnets and pair balls glued")


def cheek_part(side: str) -> Printed:
    a = D.adapter()
    web, grip = a[f"cheek_{side}_web"], a[f"cheek_{side}_grip"]
    sol = box_m(*web) + box_m(*grip)
    s = -1 if side == "left" else 1
    x_in = grip[1][0] if s < 0 else grip[0][0]  # the face on the boom
    x_out = grip[0][0] if s < 0 else grip[1][0]
    bridges = []
    for ss, y, z in a["screws"]:
        if ss != s:
            continue
        sol = sol - cyl(mm((x_in - 0.001 * s, y, z)), mm((x_out + 0.001 * s, y, z)), P.M3_CLEAR_MM / 2)
        x_cb = x_in - s * a["screw_grip"]
        sol = sol - cyl(mm((x_cb, y, z)), mm((x_out + 0.001 * s, y, z)), 3.25)
    zb = web[0][2]
    for x, y in a["plate_screws"]:
        if (x - P.X_BOOM) * s < 0:
            continue
        sol = sol - cyl(mm((x, y, zb - 0.001)), mm((x, y, zb + 0.016)), P.M3_CLEAR_MM / 2)
        # printed on the outer face, this hole runs horizontal: its 3.4 mm roof bridges
        bridges.append((mm((x - 0.0022, y - 0.0022, zb - 0.002)), mm((x + 0.0022, y + 0.0022, zb + 0.017))))
        # nut slot from the outer face (sized for the KIT-051 nut: params, review round 3): flats to the slot walls,
        # its end past the screw axis by the nut's corner plus 0.1 mm
        zc = zb + P.CHEEK_NUT_SLOT_Z_MM / MM
        hw, hh, past = P.CHEEK_NUT_SLOT_W_MM / 2 / MM, P.CHEEK_NUT_SLOT_H_MM / 2 / MM, P.CHEEK_NUT_SLOT_PAST_AXIS_MM / MM
        xa, xb = sorted((x, x_out + 0.001 * s))
        sol = sol - box_m((xa - past if s > 0 else xa, y - hw, zc - hh), (xb + past if s < 0 else xb, y + hw, zc + hh))
        bridges.append((mm((min(xa, xb) - 0.004, y - 0.0035, zc - 0.002)), mm((max(xa, xb) + 0.004, y + 0.0035, zc + 0.002))))
    if side == "left":
        tx, ty = a["tie_slot"]
        sol = sol - box_m((grip[0][0] - 0.001, ty - 0.0025, P.BOOM_Z[1] - 0.012), (grip[1][0] + 0.001, ty + 0.0025, P.BOOM_Z[1] - 0.010))
    return Printed(f"adapter_cheek_{side}", sol, (-s, 0, 0), 1, bridges,
                   "on its outer face; the counterbored boom holes print vertical, the plate-screw holes and nut slots bridge")


def cradle_part() -> Printed:
    c = D.cradle()
    lay = D.coupling()
    r = P.BALL_D / 2
    sol = box_m(*c["plate"]) + box_m(*c["wall"])
    bridges = []
    wy0, wy1 = c["wall"][0][1], c["wall"][1][1]
    for x, z in c["m2_holes"]:
        sol = sol - cyl(mm((x, wy0 - 0.001, z)), mm((x, wy1 + 0.001, z)), P.M2_CLEAR_MM / 2)
    for b in lay["balls"]:
        sol = sol - Pos(*mm(b)) * Sphere(r * MM + 0.05)
        bridges.append((mm((b[0] - r - 0.0004, b[1] - r - 0.0004, b[2] - r - 0.0004)), mm((b[0] + r + 0.0004, b[1] + r + 0.0004, b[2]))))
    p0, p1 = c["plate"][0][2], c["plate"][1][2]
    for x, y in c["tie_slots"]:
        sol = sol - box_m((x - 0.0012, y - 0.0028, p0 - 0.001), (x + 0.0012, y + 0.0028, p1 + 0.001))
        bridges.append((mm((x - 0.002, y - 0.0035, p0 - 0.002)), mm((x + 0.002, y + 0.0035, p1 + 0.002))))
    return Printed("cradle", sol, (0, -1, 0), 1, bridges,
                   "on the wall's outer face (+y down): the M2 holes print vertical; ball sockets and tie slots bridge")


@lru_cache(maxsize=None)
def printed_parts() -> tuple[Printed, ...]:
    out = [gusset_part(g) for g in G.gussets()]
    out.append(key_part())
    out += [saddle_part(s) for s in D.saddles()]
    out += [adapter_plate(), cheek_part("left"), cheek_part("right"), cradle_part()]
    return tuple(out)


def bought_solids() -> dict[str, Part]:
    out = {}
    for m in G.members():
        out[m.name] = diagonal_solid(m.wall) if m.kind == "diagonal" else member_solid(m)
    out["zed_mini"] = camera_body()
    for k, b in enumerate(balls()):
        out[f"ball_{k}"] = b
    for k, mg in enumerate(magnets()):
        out[f"magnet_{k}"] = mg
    return out


def print_transform(p: Printed) -> np.ndarray:
    """4x4 (mm): in place -> print frame (print_up along +z, the part's lowest point on z = 0, centred in x, y)."""
    up = np.asarray(p.print_up, float)
    up = up / np.linalg.norm(up)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(up, z)
    c = float(up @ z)
    if np.linalg.norm(v) < 1e-12:
        R = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + K + K @ K * (1 / (1 + c))
    bb = p.solid.bounding_box()
    corners = np.array([[x, y, zz] for x in (bb.min.X, bb.max.X) for y in (bb.min.Y, bb.max.Y) for zz in (bb.min.Z, bb.max.Z)])
    rc = corners @ R.T
    t = -np.array([(rc[:, 0].min() + rc[:, 0].max()) / 2, (rc[:, 1].min() + rc[:, 1].max()) / 2, rc[:, 2].min()])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def to_print(p: Printed) -> Part:
    T = print_transform(p)
    pl = Plane(origin=Vector(*T[:3, 3]), x_dir=Vector(*T[:3, 0]), z_dir=Vector(*T[:3, 2]))
    return pl.location * p.solid
