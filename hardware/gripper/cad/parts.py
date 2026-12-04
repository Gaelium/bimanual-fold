"""Part builders of the cloth gripper (build123d, mm, frame F; moving parts at gap g = 0).

Concept (decision 031): the stock STS3215 turns a printed pinion on its horn;
the pinion drives a rack on a carriage that slides on a deck bolted to the
stock body, so the upper finger translates (R1 parallel jaw, R8 same servo).
The lower finger is fixed: a 1 mm, 12 degree wedge (C1) on a parallel-blade
flexure that gives 4.5 mm along the approach axis (C2). The upper finger
rides on two flexure stages: blades along z give the grip compliance that
sets 5-15 N (C4), blades along x give 3.5 mm along the approach axis (C2).

Every part is a profile in the x-z plane extruded along y where it prints
with y vertical, so flexure blades and gear teeth lie in the printer's XY
plane. `PARTS` lists each part with its material, print orientation and
whether it moves with the gripper joint.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Sequence

from build123d import Box, Cylinder, Face, Location, Part, Pos, Rot, Solid, Vector, Wire, extrude

from . import params as P
from . import upstream

# ---------------------------------------------------------------------------
# Primitive helpers
# ---------------------------------------------------------------------------


def box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> Part:
    return Pos((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) * Box(x1 - x0, y1 - y0, z1 - z0)


def prism_xz(pts: Sequence[tuple[float, float]], y0: float, y1: float) -> Part:
    """A polygon in the x-z plane (points (x, z)) extruded from y0 to y1."""
    face = Face(Wire.make_polygon([Vector(x, y0, z) for x, z in pts], close=True))
    return extrude(face, amount=y1 - y0, dir=(0, 1, 0))


def prism_yz(pts: Sequence[tuple[float, float]], x0: float, x1: float) -> Part:
    """A polygon in the y-z plane (points (y, z)) extruded from x0 to x1."""
    face = Face(Wire.make_polygon([Vector(x0, y, z) for y, z in pts], close=True))
    return extrude(face, amount=x1 - x0, dir=(1, 0, 0))


def cyl_y(x: float, z: float, r: float, y0: float, y1: float) -> Part:
    return Pos(x, (y0 + y1) / 2, z) * Rot(90, 0, 0) * Cylinder(r, abs(y1 - y0))


def cyl_z(x: float, y: float, r: float, z0: float, z1: float) -> Part:
    return Pos(x, y, (z0 + z1) / 2) * Cylinder(r, z1 - z0)


def cyl_x(y: float, z: float, r: float, x0: float, x1: float) -> Part:
    return Pos((x0 + x1) / 2, y, z) * Rot(0, 90, 0) * Cylinder(r, x1 - x0)


def hex_z(x: float, y: float, across_flats: float, z0: float, z1: float) -> Part:
    r = across_flats / 2 / math.cos(math.pi / 6)
    pts = [(x + r * math.cos(math.pi / 3 * k), y + r * math.sin(math.pi / 3 * k)) for k in range(6)]
    face = Face(Wire.make_polygon([Vector(px, py, z0) for px, py in pts], close=True))
    return extrude(face, amount=z1 - z0, dir=(0, 0, 1))


M3_CLEAR = 3.4
M3_HEAD_D = 6.0  # pan-head counterbore (Phillips pan head M3: head about 5.5 mm; UNVERIFIED for the Pololu part)
M3_HEAD_H = 2.4
M3_NUT_AF = 5.7  # hex nut trap across flats, with clearance (ISO 4032 M3 nut is 5.5 mm; UNVERIFIED for Pololu)
M3_NUT_H = 2.5

# ---------------------------------------------------------------------------
# Gear geometry
# ---------------------------------------------------------------------------


def _inv(a: float) -> float:
    return math.tan(a) - a


def pinion_outline(n_flank: int = 12) -> list[tuple[float, float]]:
    """Involute pinion outline (x, z) about the servo axis, a tooth pointing +z at g = 0."""
    m, n = P.GEAR_MODULE, P.PINION_TEETH
    a = math.radians(P.PRESSURE_ANGLE_DEG)
    rp, ra, rf = P.R_PITCH, P.R_TIP, P.R_ROOT
    rb = rp * math.cos(a)
    half = math.pi / (2 * n) - (P.BACKLASH / 2) / rp  # half tooth-thickness angle at the pitch circle
    r0 = max(rf, rb)

    def psi(r: float) -> float:
        return half + _inv(a) - _inv(math.acos(min(1.0, rb / r)))

    radii = [r0 + (ra - r0) * i / n_flank for i in range(n_flank + 1)]
    pts: list[tuple[float, float]] = []
    for k in range(n):
        c = math.pi / 2 + 2 * math.pi * k / n
        flank_r = [(r, c - psi(r)) for r in radii]
        if rf < rb:
            flank_r = [(rf, c - psi(rb))] + flank_r
        flank_l = [(r, 2 * c - th) for r, th in reversed(flank_r)]
        tip = [(ra, c - psi(ra) + (2 * psi(ra)) * i / 4) for i in range(1, 4)]
        nxt = c + 2 * math.pi / n
        root = [(rf, c + psi(r0) + (nxt - c - 2 * psi(r0)) * i / 4) for i in range(1, 4)]
        for r, th in flank_r + tip + flank_l + root:
            pts.append((P.SERVO_AXIS_X + r * math.cos(th), P.SERVO_AXIS_Z + r * math.sin(th)))
    return pts


def rack_z() -> tuple[float, float, float]:
    """(tip z, pitch-line z, root z) of the rack teeth, which point -z toward the pinion."""
    zp = P.SERVO_AXIS_Z + P.R_PITCH
    return zp - P.GEAR_MODULE, zp, zp + 1.25 * P.GEAR_MODULE


def rack_outline(x0: float, x1: float, z_top: float) -> list[tuple[float, float]]:
    """Rack band outline (x, z) at g = 0: a tooth space centred on the servo axis."""
    m = P.GEAR_MODULE
    p = math.pi * m
    a = math.radians(P.PRESSURE_ANGLE_DEG)
    zt, zp, zr = rack_z()
    s = p / 2  # tooth thickness at the pitch line (the backlash is on the pinion)
    j0 = math.ceil((x0 - P.SERVO_AXIS_X) / p - 0.5)
    j1 = math.floor((x1 - P.SERVO_AXIS_X) / p - 0.5)
    pts = [(x0, z_top), (x0, zr)]
    for j in range(j0, j1 + 1):
        xc = P.SERVO_AXIS_X + (j + 0.5) * p
        hr = s / 2 + 1.25 * m * math.tan(a)
        ht = s / 2 - m * math.tan(a)
        if xc - hr < x0 or xc + hr > x1:
            continue
        pts += [(xc - hr, zr), (xc - ht, zt), (xc + ht, zt), (xc + hr, zr)]
    pts += [(x1, zr), (x1, z_top)]
    return pts


# ---------------------------------------------------------------------------
# Parts
# ---------------------------------------------------------------------------

DECK_EDGE_CHAMFER = 2.2  # 45 deg on the deck's lower long edges: the bearing face of the bars' lips
GROOVE_CLEAR = 0.25
LIP_BOTTOM_Z = 31.5  # 0.4 mm above the pinion boss (SERVO_AXIS_Z + BOSS_R)
LOWER_SCREWS_YZ = ((6.0, 50.5), (6.0, 58.5))  # lower finger plate to the deck tower (along x)
UPPER_SCREWS_XY = ((1.0, 0.0), (11.0, 0.0))  # upper finger to the carriage bridge (along z)
UPPER_BLOCK_T = 4.0  # the upper finger's block on the bridge
UPPER_POST_X = (21.0, 25.0)
BRIDGE_WINDOWS = ((-2.0, 22.0, 13.0, 21.0), (-2.0, 22.0, -21.0, -13.0))
RACK_WINDOWS_X = ((-37.0, -28.0), (-25.0, -16.0), (-13.0, -6.0), (27.0, 32.5))
RACK_WINDOW_Z = (37.7, 43.5)
DECK_WINDOWS = ((-8.0, 26.0, -20.5, 20.5), (-44.0, -36.5, -18.0, 18.0))  # lightening: over the servo, behind the base


def deck() -> Part:
    x0, x1 = P.DECK_X
    z0, z1 = P.DECK_Z
    hy = P.DECK_HALF_Y - 0.3
    c = DECK_EDGE_CHAMFER
    section = [(-hy + c, z0), (hy - c, z0), (hy, z0 + c), (hy, z1), (-hy, z1), (-hy, z0 + c)]
    part = prism_yz(section, x0, x1)
    part = part + box(*P.TOWER_X, -P.FINGER_HALF_Y, P.FINGER_HALF_Y, z1 - 0.01, P.TOWER_TOP_Z)
    for wx0, wx1, wy0, wy1 in DECK_WINDOWS:
        part = part - box(wx0, wx1, wy0, wy1, z0 - 1, z1 + 1)
    for x, y in upstream.DECK_SCREWS_XY:
        part = part - cyl_z(x, y, M3_CLEAR / 2, z0 - 1, z1 + 1)
        part = part - cyl_z(x, y, M3_HEAD_D / 2, z1 - M3_HEAD_H, z1 + 1)
    for y, z in LOWER_SCREWS_YZ:
        part = part - cyl_x(y, z, M3_CLEAR / 2, P.TOWER_X[0] - 1, P.TOWER_X[1] + 1)
    return part


def lower_finger(with_tof_pocket: bool = True) -> Part:
    b = P.BLADE["lower_z"]
    hy = P.FINGER_HALF_Y
    tan_w = math.tan(math.radians(P.WEDGE_ANGLE_DEG))
    x_face, x_back = P.GRIP_X, P.LOWER_BACK_X
    z_wedge = P.TIP_Z - ((x_face - x_back) - P.WEDGE_TIP) / tan_w
    finger = prism_xz(
        [(x_face, P.LOWER_BOTTOM_Z), (x_face, P.TIP_Z), (x_face - P.WEDGE_TIP, P.TIP_Z), (x_back, z_wedge),
         (x_back, P.LOWER_BOTTOM_Z)],
        -hy, hy,
    )
    plate_x0 = P.TOWER_X[1]
    plate_x1 = plate_x0 + 3.0
    plate = box(plate_x0, plate_x1, -hy, hy, P.DECK_Z[1] + 1.0, P.TOWER_TOP_Z)
    blades = None
    for zb in b["z"]:
        bl = box(plate_x1 - 0.01, x_back + 0.01, -hy, -hy + b["b"], zb, zb + b["t"])
        blades = bl if blades is None else blades + bl
    part = finger + plate + blades
    for y, z in LOWER_SCREWS_YZ:
        part = part - cyl_x(y, z, M3_CLEAR / 2, plate_x0 - 1, plate_x1 + 1)
    # pad pocket: a dovetail slot along y (0.5 mm undercut per side), flush with the grip plane
    pz0, pz1 = P.LOWER_PAD_Z
    part = part - prism_xz([(x_face + 0.01, pz0 + 0.5), (x_face - P.PAD_T, pz0), (x_face - P.PAD_T, pz1),
                            (x_face + 0.01, pz1 - 0.5)], -hy - 1, hy + 1)
    if with_tof_pocket:
        tz0, tz1 = P.TOF_POCKET_Z
        tw = P.TOF_BOARD["size_mm"][0] / 2 + 0.5
        part = part - box(x_face - P.TOF_POCKET_DEPTH, x_face + 0.01, -tw, tw, tz0, tz1)
        # cable path: through the back at the pocket's foot, then a groove down the back face
        part = part - box(x_back - 0.01, x_face - P.TOF_POCKET_DEPTH + 0.01, -1.5, 1.5, tz0, tz0 + 2.0)
        part = part - box(x_back - 0.01, x_back + 1.5, -1.5, 1.5, P.LOWER_BOTTOM_Z + 2.5, tz0 + 2.0)
    return part


def upper_finger() -> Part:
    hy = P.FINGER_HALF_Y
    bx = P.BLADE["upper_x"]
    bz = P.BLADE["upper_z"]
    bu = box(P.BRIDGE_X0[0], P.BRIDGE_X0[1], -hy, hy, P.BRIDGE_Z[1], P.BRIDGE_Z[1] + UPPER_BLOCK_T)
    z_bu, z_h0 = P.BRIDGE_Z[1] + UPPER_BLOCK_T, P.BRIDGE_Z[1] + UPPER_BLOCK_T + bx["L"]
    z_h1 = z_h0 + 3.0
    xb0, xb1 = bx["x"]
    xblades = box(xb0, xb0 + bx["t"], -hy, hy, z_bu - 0.01, z_h0 + 0.01) + box(xb1, xb1 + bx["t"], -hy, hy, z_bu - 0.01, z_h0 + 0.01)
    head = box(P.BRIDGE_X0[0], P.BRIDGE_X0[1], -hy, hy, z_h0, z_h1)
    # x-stage hard stop: a tab under the head meets a block on the bridge block after `travel` of grip deflection
    tab = box(5.0, 7.0, -hy, hy, 62.0, z_h0 + 0.01)
    block = box(7.0 + bx["travel"], 10.0 + bx["travel"], -hy, hy, z_bu - 0.01, 66.0)
    post = box(UPPER_POST_X[0], UPPER_POST_X[1], -hy, hy, z_h1 - 0.01, 100.0)
    x_face = P.GRIP_X + P.UPPER_PAD_PROUD  # body face at g = 0
    s_bottom = z_h1 + bz["travel"]
    tip = prism_xz([(x_face, s_bottom), (x_face, P.TIP_Z), (x_face + P.WEDGE_TIP, P.TIP_Z), (-2.0, 102.5),
                    (-2.0, s_bottom)], -hy, hy)
    zblades = None
    for zb in bz["z"]:
        bl = box(-2.01, UPPER_POST_X[0] + 0.01, -hy, -hy + bz["b"], zb, zb + bz["t"])
        zblades = bl if zblades is None else zblades + bl
    part = bu + xblades + head + tab + block + post + tip + zblades
    # carrier pocket: dovetail slot along y, 4.9 mm deep, 0.5 mm undercut per side
    d = P.UPPER_POCKET_DEPTH
    pz0, pz1 = P.UPPER_PAD_Z
    part = part - prism_xz([(x_face - 0.01, pz0 + 0.25), (x_face + d, pz0 - 0.25), (x_face + d, pz1 + 0.25),
                            (x_face - 0.01, pz1 - 0.25)], -hy - 1, hy + 1)
    for x, y in UPPER_SCREWS_XY:
        part = part - cyl_z(x, y, M3_CLEAR / 2, P.BRIDGE_Z[1] - 1, z_bu + 1)
    return part


def _bar_band_section(side: int) -> list[tuple[float, float]]:
    """(y, z) section of a bar's guide band with its groove cut out (side -1: rack bar, +1: guide bar)."""
    yi = P.BAR_INNER_Y
    yo = P.DECK_HALF_Y  # back wall of the groove
    zt = P.BAR_Z[1]
    zg = P.DECK_Z[1] + GROOVE_CLEAR
    # deck chamfer line z = DECK_Z0 + (|y| - (DECK_HALF_Y - 0.3 - c)), offset GROOVE_CLEAR along its normal
    c = DECK_EDGE_CHAMFER
    y_c0 = P.DECK_HALF_Y - 0.3 - c
    off = GROOVE_CLEAR * math.sqrt(2)

    def zc(y: float) -> float:
        return P.DECK_Z[0] + (y - y_c0) - off

    pts = [(yi, LIP_BOTTOM_Z), (yo + 0.5, LIP_BOTTOM_Z), (yo + 0.5, zt), (yi, zt), (yi, zg), (yo, zg), (yo, zc(yo)),
           (yi, zc(yi))]
    return [(side * y, z) for y, z in pts]


def carriage() -> Part:
    x0, x1 = P.BAR_X0
    zt = P.BAR_Z[1]
    gy0, gy1 = P.GEAR_Y
    _, _, zr = rack_z()
    rack = prism_xz(rack_outline(x0, x1, zt), gy0, gy1)
    web = box(x0, x1, gy1 - 0.01, -(P.DECK_HALF_Y + 0.5) + 0.01, LIP_BOTTOM_Z, zt)
    rack_band = prism_yz(_bar_band_section(-1), x0, x1)
    guide_band = prism_yz(_bar_band_section(+1), x0, x1)
    guide_back = box(x0, x1, P.DECK_HALF_Y + 0.49, P.GUIDE_BAR_OUTER_Y, LIP_BOTTOM_Z, zt)
    bridge = box(P.BRIDGE_X0[0], P.BRIDGE_X0[1], gy0, P.GUIDE_BAR_OUTER_Y, P.BRIDGE_Z[0], zt)
    part = rack + web + rack_band + guide_band + guide_back + bridge
    for wx0, wx1, wy0, wy1 in BRIDGE_WINDOWS:
        part = part - box(wx0, wx1, wy0, wy1, P.BRIDGE_Z[0] - 1, zt + 1)
    for wx0, wx1 in RACK_WINDOWS_X:
        part = part - box(wx0, wx1, gy0 - 1, -(P.DECK_HALF_Y + 0.5) + 0.01, *RACK_WINDOW_Z)
    for x, y in UPPER_SCREWS_XY:
        part = part - cyl_z(x, y, M3_CLEAR / 2, P.BRIDGE_Z[0] - 1, zt + 1)
        part = part - hex_z(x, y, M3_NUT_AF, zt - M3_NUT_H, zt + 1)
    return part


def pinion() -> Part:
    gy0, gy1 = P.GEAR_Y
    g_end = gy1 - P.PINION_FACE_CLEAR  # axial clearance to the carriage web, which is flush with the rack face
    gear = prism_xz(pinion_outline(), gy0, g_end)
    boss = cyl_y(P.SERVO_AXIS_X, P.SERVO_AXIS_Z, P.BOSS_R, g_end - 0.01, P.HORN_FACE_Y)
    part = gear + boss
    part = part - cyl_y(P.SERVO_AXIS_X, P.SERVO_AXIS_Z, P.HORN_CENTRE_HOLE_D / 2, gy0 - 1, P.HORN_FACE_Y + 1)
    h = P.HORN_HOLE_SQUARE / 2
    for dx, dz in ((h, h), (-h, h), (-h, -h), (h, -h)):
        x, z = P.SERVO_AXIS_X + dx, P.SERVO_AXIS_Z + dz
        part = part - cyl_y(x, z, P.HORN_SCREW_HOLE_D / 2, gy0 - 1, P.HORN_FACE_Y + 1)
        part = part - cyl_y(x, z, P.HORN_CBORE_D / 2, gy0 - 1, gy0 + P.HORN_CBORE_DEPTH)
    return part


def _upper_slot_section(x_front: float, x_back: float) -> list[tuple[float, float]]:
    """(x, z) section of the upper pocket's dovetail between two x planes (the pocket narrows toward the face)."""
    x_face = P.GRIP_X + P.UPPER_PAD_PROUD
    d = P.UPPER_POCKET_DEPTH
    pz0, pz1 = P.UPPER_PAD_Z

    def half_lo(x: float) -> float:  # z of the slot's lower wall at x (0.5 mm narrower at the face)
        return pz0 + 0.25 - 0.5 * (x - x_face) / d

    def half_hi(x: float) -> float:
        return pz1 - 0.25 + 0.5 * (x - x_face) / d

    c = 0.1  # sliding clearance per side
    return [(x_front, half_lo(x_front) + c), (x_back, half_lo(x_back) + c), (x_back, half_hi(x_back) - c),
            (x_front, half_hi(x_front) - c)]


PAD_PEGS_YZ = ((-6.0, 94.0), (6.0, 94.0))


def carrier(sensor: bool = False) -> Part:
    """Upper pad carrier (slides into the upper finger's dovetail along y); sensor=True: magnetometer pocket."""
    hy = P.FINGER_HALF_Y
    x_face = P.GRIP_X + P.UPPER_PAD_PROUD
    x_back = x_face + P.UPPER_POCKET_DEPTH
    x_front = x_back - P.CARRIER_T
    part = prism_xz(_upper_slot_section(x_front, x_back), -hy, hy)
    for y, z in PAD_PEGS_YZ:
        part = part - cyl_x(y, z, 1.1, x_front - 0.01, x_front + 1.5)
    if sensor:
        ay, az, ad = P.MAG_BOARD["allowance_mm"]
        zc = sum(P.UPPER_PAD_Z) / 2
        part = part - box(x_front - 0.01, x_front + ad, -ay / 2, ay / 2, zc - az / 2, zc + az / 2)
        part = part - box(x_front - 0.01, x_front + ad, ay / 2 - 0.01, hy + 0.01, zc - 1.5, zc + 1.5)  # cable exit
    return part


def upper_pad() -> Part:
    hy = P.FINGER_HALF_Y
    x_face = P.GRIP_X + P.UPPER_PAD_PROUD
    x_front = x_face + P.UPPER_POCKET_DEPTH - P.CARRIER_T
    sec = _upper_slot_section(x_face, x_front)
    pz0, pz1 = sec[0][1], sec[3][1]
    part = prism_xz([(P.GRIP_X, pz0 + 0.3), (x_face, pz0), (x_front, sec[1][1]), (x_front, sec[2][1]), (x_face, pz1),
                     (P.GRIP_X, pz1 - 0.3)], -hy + 0.1, hy - 0.1)
    for y, z in PAD_PEGS_YZ:
        part = part + cyl_x(y, z, 1.0, x_front - 0.01, x_front + 1.2)
    return part


def lower_pad() -> Part:
    hy = P.FINGER_HALF_Y
    pz0, pz1 = P.LOWER_PAD_Z
    c = 0.1
    x_face = P.GRIP_X
    return prism_xz([(x_face, pz0 + 0.5 + c), (x_face - P.PAD_T, pz0 + c), (x_face - P.PAD_T, pz1 - c),
                     (x_face, pz1 - 0.5 - c)], -hy + 0.1, hy - 0.1)


# ---------------------------------------------------------------------------
# Catalogue
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PartSpec:
    name: str
    build: Callable[[], Part | Solid]
    material: str  # "PETG" or "TPU"
    moves: bool  # rides on the gripper joint (Moving_Jaw link) or not (Fixed_Jaw link)
    print_rot: tuple[float, float, float]  # build123d Rot angles (deg) taking F to the print orientation
    print_note: str
    qty: int = 1
    optional: bool = False  # sensor provision: not part of the base build


PARTS: tuple[PartSpec, ...] = (
    PartSpec("base", upstream.base, "PETG", False, (0, 0, 0),
             "upstream body below z = 35: print as upstream's 3d-print.md (default orientation, supports as upstream), then drill nothing: the pilots are modelled"),
    PartSpec("deck", deck, "PETG", False, (0, 0, 0), "flat, bottom face (z = 35) on the bed; the tower stands up"),
    PartSpec("lower_finger", lower_finger, "PETG", False, (90, 0, 0),
             "on its side, the -y face on the bed: wedge, grip face, dovetail and flexure blades are vertical walls"),
    PartSpec("lower_pad", lower_pad, "TPU", False, (0, -90, 0), "flat, the dovetail base on the bed"),
    PartSpec("pinion", pinion, "PETG", False, (90, 0, 0), "gear face (y = -33.5) on the bed, boss up: teeth in the XY plane"),
    PartSpec("carriage", carriage, "PETG", True, (180, 0, 0),
             "upside down, the top face (z = 46) on the bed: rack teeth point up, groove lips are 45 deg"),
    PartSpec("upper_finger", upper_finger, "PETG", True, (90, 0, 0),
             "on its side, the -y face on the bed: both flexure stages and the dovetail are vertical walls"),
    PartSpec("carrier", carrier, "PETG", True, (0, 90, 0), "flat, back face on the bed"),
    PartSpec("upper_pad", upper_pad, "TPU", True, (0, -90, 0), "grip face on the bed, pegs up"),
    PartSpec("carrier_sensor", lambda: carrier(sensor=True), "PETG", True, (0, 90, 0),
             "optional (decision 033): flat, back face on the bed", optional=True),
)


def spec(name: str) -> PartSpec:
    for p in PARTS:
        if p.name == name:
            return p
    raise KeyError(name)


@lru_cache(maxsize=None)
def built(name: str) -> Part | Solid:
    return spec(name).build()


def placed(name: str, gap: float = 0.0, grip_defl: float = 0.0, dz_lower: float = 0.0, dz_upper: float = 0.0) -> Part:
    """A part at an assembly state: pad gap `gap` (mm), grip-flexure deflection, and z give of each finger.

    The carriage, upper finger, carrier and pad translate by `gap + grip_defl` along x (the carriage carries the
    rack); the upper finger's fingertip block, carrier and pad move back by grip_defl relative to the carriage
    (approximated as a rigid shift: the blades are not redrawn) and down by dz_upper. The lower finger and pad
    move down by dz_lower. The pinion turns with the rack.
    """
    shape = built(name)
    sp = spec(name)
    if name == "pinion":
        ang = math.degrees((gap + grip_defl) / P.R_PITCH)
        return Pos(P.SERVO_AXIS_X, 0, P.SERVO_AXIS_Z) * Rot(0, ang, 0) * Pos(-P.SERVO_AXIS_X, 0, -P.SERVO_AXIS_Z) * shape
    if name in ("lower_finger", "lower_pad"):
        return Pos(0, 0, -dz_lower) * shape
    if sp.moves:
        dx = gap + (grip_defl if name == "carriage" else 0.0)
        dz = -dz_upper if name in ("carrier", "upper_pad", "carrier_sensor") else 0.0
        return Pos(dx, 0, dz) * shape
    return shape


def located(shape: Part | Solid, loc: Location) -> Part | Solid:
    return shape.moved(loc)
