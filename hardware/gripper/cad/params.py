"""Every number the cloth gripper is built from, with where it comes from (decision 031).

Lengths are millimetres in the frame F of the stock arm's `<side>_Fixed_Jaw` link
(URDF of decision 002): +z is the approach axis (fingertips at z = 104), +x the
closing axis from the fixed lower finger to the moving upper finger, y the
servo shaft axis. Moving parts are drawn at gap g = 0 (pads touching) unless a
function takes the gap. Status words follow the repo rules: "datasheet" and
"measured" values cite a fetched page or a measurement on a committed file,
"design" values are choices made here, "UNVERIFIED" values wait for the bench.
"""

from __future__ import annotations

import math

FETCHED = "2026-12-04"

# ---------------------------------------------------------------------------
# Sources (fetched pages and measured files); refs.bib keys in brackets
# ---------------------------------------------------------------------------

SOURCES = {
    "petg": {
        "what": "Prusament PETG technical data sheet [prusament_petg_tds]",
        "url": "https://cdn.shopify.com/s/files/1/1745/6181/files/PETG_TechSheet_ENG.pdf",
        "fetched": FETCHED,
        "values": "specific gravity 1.27 g/cm3 (ISO 1183); printed specimens, horizontal/vertical XY: tensile "
        "modulus 1.5 +- 0.1 GPa, yield 47 +- 2 / 50 +- 1 MPa, elongation at yield 5.1 +- 0.1 %; Z: modulus "
        "1.4 +- 0.1 GPa, yield 30 +- 5 MPa, elongation at yield 2.5 +- 0.5 % (ISO 527-1; Prusa i3 MK3, 0.2 mm "
        "layers, 100 % rectilinear infill, 260 C nozzle, 90 C bed)",
    },
    "tpu": {
        "what": "Ultimaker TPU 95A technical data sheet, version 3.005, 28/02/2017 [ultimaker_tpu95a_tds]",
        "url": "https://www.utwente.nl/en/rpl/Data%20sheets/Ultimaker%203/TPU%2095A.pdf",
        "fetched": FETCHED,
        "values": "specific gravity 1.22 (ASTM D782); Shore A 95 (ASTM D2240); printed tensile modulus 26.0 MPa, "
        "stress at yield 8.6 MPa, elongation at yield 55 % (ASTM D638)",
    },
    "sts3215": {
        "what": "STS3215 stall torque 30 kgf.cm, 55 g (models/servos.json, decision 003; DFRobot and Feetech pages)",
        "url": "https://www.dfrobot.com/product-2962.html",
        "fetched": "2026-12-01",
    },
    "upstream": {
        "what": "AM-ARM200 J7 gripper body STEP (OB_F_J7_Gripper.stp) and jaw STEP (OB_F_J7_Jaw.stp), Apache-2.0",
        "url": "https://github.com/liyiteng/AM-ARM/tree/5b03af1ef6c80595bd988e0137cf8e7c35811eb6/am-arm200",
        "fetched": FETCHED,
    },
    "upstream_print": {
        "what": "AM-ARM 3d-print.md: follower parts 4-6 walls ('6 walls strongly recommended'), 15-20 % infill, "
        "PLA/PETG/ABS; bom.md: M3x10 hex socket screws throughout",
        "url": "https://github.com/liyiteng/AM-ARM/blob/5b03af1ef6c80595bd988e0137cf8e7c35811eb6/am-arm200/3d-print.md",
        "fetched": FETCHED,
    },
}

# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------

PETG_DENSITY_G_CM3 = 1.27  # datasheet (SOURCES["petg"])
PETG_E_MPA = 1500.0  # datasheet, printed XY (in-plane) tensile modulus
PETG_YIELD_MPA = 47.0  # datasheet, printed horizontal specimens (the lower of the two in-plane values)
PETG_YIELD_STRAIN = 0.051  # datasheet, elongation at yield, in-plane
TPU_DENSITY_G_CM3 = 1.22  # datasheet (SOURCES["tpu"])
TPU_E_MPA = 26.0  # datasheet, printed tensile modulus
TPU_SHORE_A = 95  # datasheet
# C3 / R4: mu >= 1.2 against cotton is not on either datasheet and no fetched measurement of TPU (or silicone)
# on cotton was found: UNVERIFIED, listed for the bench (hardware/gripper/README.md, bench list).
PAD_MU_COTTON = None

# ---------------------------------------------------------------------------
# Stock geometry this design keeps (measured on committed or fetched files)
# ---------------------------------------------------------------------------

SERVO_AXIS_X = 20.214  # gripper joint origin in the stock URDF (models/am-arm200-left, joint left_gripper), mm
SERVO_AXIS_Z = 21.614
HORN_FACE_Y = -18.3  # inner face of the stock jaw's horn-side hub (stock Moving_Jaw mesh at q = 0), mm
BODY_HOLE_R = 10.44  # clearance hole around the shaft in the stock body's -y wall (registered upstream STEP), mm
BODY_MIN_Y = -24.05  # stock body (upstream STEP in F) y range, mm
BODY_MAX_Y = 27.95
# Horn bolt pattern, copied from the stock jaw (upstream OB_F_J7_Jaw.stp sliced through the hub): 4 holes of
# 3.0 mm on a 9.90 mm square around the shaft, 5.7 mm counterbores, 3.5 mm of plastic under the screw head.
HORN_HOLE_SQUARE = 9.90
STOCK_JAW_CLAMP = 3.5
TIP_Z = 104.0  # stock fingertip plane (training/kinematics/grasp.py FINGERTIP_PLANE_Z_F)
GRIP_X = -10.0  # stock fixed grip face (grasp.py FIXED_GRIP_FACE_X_F); the new lower grip plane
SERVO_CASE_TOP_Z = 34.0  # gripper servo case top in F at q = 0 (tools/servo_shells.py), mm
# Stock printed jaw volumes (upstream STEP solids): the C5 reference.
STOCK_GRIPPER_BODY_CM3 = 61.73
STOCK_JAW_CM3 = 28.18

# ---------------------------------------------------------------------------
# Design: transmission (rack and pinion on the stock horn)
# ---------------------------------------------------------------------------

GEAR_MODULE = 1.25
PINION_TEETH = 20
PRESSURE_ANGLE_DEG = 20.0
BACKLASH = 0.15  # total, mm, split over both flanks of each pinion tooth (printing clearance)
R_PITCH = GEAR_MODULE * PINION_TEETH / 2  # 12.5 mm: gap change per radian of servo rotation
R_TIP = R_PITCH + GEAR_MODULE
R_ROOT = R_PITCH - 1.25 * GEAR_MODULE
GEAR_Y = (-33.5, -28.5)  # pinion gear and rack face width band (a 1.5 mm web joins the rack to the lip)
PINION_FACE_CLEAR = 0.3  # the gear's face stops 0.3 mm short of the rack's inner face (axial running clearance)
BOSS_R = 9.5  # pinion boss through the body's shaft clearance hole (BODY_HOLE_R)
HORN_SCREW_HOLE_D = 3.2
HORN_CBORE_D = 5.7
HORN_CBORE_DEPTH = 1.5  # leaves 13.7 mm under the head: an M3x20 reaches 6.3 mm past the horn face
HORN_CENTRE_HOLE_D = 8.0  # access to the horn's centre screw; lightens the boss

APERTURE = 48.0  # R2 >= 45 mm; the open gap between the pads
OVERTRAVEL_CMD = 4.0  # closing command past pad contact (sim joint upper limit), mm
GAP_MIN = -OVERTRAVEL_CMD

# ---------------------------------------------------------------------------
# Design: frame (deck on the upstream body) and carriage
# ---------------------------------------------------------------------------

BASE_CUT_Z = 35.0  # the upstream body is kept below this plane
DECK_Z = (35.0, 41.0)
DECK_X = (-50.0, 30.0)
DECK_HALF_Y = 27.0
TOWER_X = (-50.0, -45.0)  # lower-finger mount on the deck's back
TOWER_TOP_Z = 64.0
BAR_INNER_Y = 24.5  # carriage side bars run outside the stock body (BODY_MIN_Y)
GROOVE_DEPTH = 2.8  # bar groove that rides on the deck edge
GROOVE_Z = (34.8, 41.2)
BAR_Z = (33.0, 46.0)
GUIDE_BAR_OUTER_Y = 29.0
BAR_X0 = (-40.0, 34.0)  # bar length at g = 0: the rack meshes from g = -4 to 48 and >= 22 mm stays on the deck
BRIDGE_X0 = (-5.0, 25.0)
BRIDGE_Z = (41.5, 46.0)

# ---------------------------------------------------------------------------
# Design: fingers and flexures (guided parallel blades; k = 2 E b t^3 / L^3, strain = 3 t d / L^2)
# ---------------------------------------------------------------------------

FINGER_HALF_Y = 12.0
WEDGE_TIP = 1.0  # C1: <= 1.5 mm
WEDGE_ANGLE_DEG = 12.0  # C1: 10-15 deg included angle (grip face flat, outer face inclined)
LOWER_BACK_X = -16.0  # the lower finger is 6 mm thick behind the wedge
LOWER_BOTTOM_Z = 45.5  # 4.5 mm above the deck: the C2 travel stop
PAD_T = 2.0  # R4: >= 2 mm
LOWER_PAD_Z = (79.0, 94.0)  # flush pocket; the last 10 mm of the wedge is bare (the C1 tip stays 1 mm)
UPPER_PAD_Z = (86.5, 101.5)
UPPER_PAD_PROUD = 0.5  # the upper pad stands 0.5 mm proud, so the pads meet at gap 0 before the PETG tips
CARRIER_T = 3.4  # plain carrier; the sensor carrier is the same envelope with a board pocket
UPPER_POCKET_DEPTH = PAD_T + CARRIER_T - UPPER_PAD_PROUD  # 4.9 mm into the upper finger's front face

BLADE = {
    # lower finger, z give (C2): blades along x from the tower plate to the finger's back. They also carry the grip force
    # end-on, pushed and pulled by its moment (review of PR #21, round 3, measured its line on the exported faces): at
    # 15 N the more compressed blade carries 0.76 (pad centroid) to 0.92 (fingertips, z 104) of its Euler load, over the
    # 0.6 per-blade bar (checks.z_blades_under_grip; decision 031 states the margin, question 6). 1.2 mm blades meet the
    # bar (0.53) but are 1.73x stiffer: the arm's servos give more in the C2 press, and 6 of its 34 presses (50-55 deg)
    # stop short of 3 mm (run 20261204-163128-C-gripper-sim-checks). Kept at 1.0 mm.
    "lower_z": {"t": 1.0, "L": 26.0, "b": 8.0, "travel": 4.5, "z": (46.0, 62.0)},
    # upper finger, z give (C2): blades along x from the rear post to the fingertip block, which hangs from the post
    # by these two blades only, so the grip force runs along them. 1.0 mm (0.8 mm as first drawn, whose pair would buckle
    # sideways at 14.3 N, inside C4's range; review of PR #21): sway load 28.0 N, 0.54 of it at 15 N (checks.blades_axial)
    "upper_z": {"t": 1.0, "L": 23.0, "b": 6.0, "travel": 3.5, "z": (86.5, 98.0)},
    # upper finger, grip compliance (C4): blades along z from the bridge block to the head
    "upper_x": {"t": 0.8, "L": 28.0, "b": 24.0, "travel": 8.8, "x": (-5.0, 24.2)},  # travel = hard stop
}


def blade_stiffness(t: float, L: float, b: float, E: float = PETG_E_MPA) -> float:
    """Two guided (fixed-guided) blades in parallel, N/mm: k = 2 * 12 E I / L^3, I = b t^3 / 12."""
    return 2.0 * E * b * t**3 / L**3


def blade_strain(t: float, L: float, d: float) -> float:
    """Peak bending strain of a fixed-guided blade deflected d: M = 6 E I d / L^2 at each end."""
    return 3.0 * t * d / L**2


def blade_buckling(t: float, L: float, b: float, E: float = PETG_E_MPA) -> float:
    """Euler load of one fixed-fixed blade (K = 0.5), N."""
    i = b * t**3 / 12.0
    return math.pi**2 * E * i / (0.5 * L) ** 2


def blade_pair_sway(t: float, L: float, b: float, E: float = PETG_E_MPA) -> float:
    """Sideways (sway) buckling load of two parallel blades whose free ends a rigid block guides (each fixed-guided,
    K = 1), N: 2 pi^2 E I / L^2. It is the pair's compliant direction, so an axial load P lowers its stiffness by
    about (1 - P / P_sway)."""
    i = b * t**3 / 12.0
    return 2.0 * math.pi**2 * E * i / L**2


def k(name: str) -> float:
    p = BLADE[name]
    return blade_stiffness(p["t"], p["L"], p["b"])


# ---------------------------------------------------------------------------
# Sensor provision (decision 033 evaluates; the base design does not depend on either)
# ---------------------------------------------------------------------------

TOF_BOARD = {
    "what": "Pololu VL53L0X Time-of-Flight Distance Sensor Carrier with Voltage Regulator, #2490",
    "url": "https://www.pololu.com/product/2490",
    "fetched": FETCHED,
    "size_mm": (13.0, 18.0, 2.0),  # 0.5" x 0.7" x 0.085" without header pins
    "mass_g": 0.5,
    "holes": "two mounting holes 0.5 in apart for #2 or M2 screws",
    "price_usd": 19.95,
}
TOF_POCKET_Z = (59.0, 78.0)
TOF_POCKET_DEPTH = 3.5
MAG_BOARD = {
    "what": "Adafruit Wide-Range Triple-axis Magnetometer - MLX90393 (STEMMA QT), #4022",
    "url": "https://www.adafruit.com/product/4022",
    "fetched": FETCHED,
    "size_mm": None,  # UNVERIFIED: the product page gives no dimensions
    "price_usd": 9.95,
    "allowance_mm": (20.0, 13.0, 2.6),  # design allowance of the sensor carrier's pocket (y, z, depth); UNVERIFIED fit
}

# ---------------------------------------------------------------------------
# Bought parts (Pololu, fetched 2026-12-04; no part is bought by the agent)
# ---------------------------------------------------------------------------

FASTENERS = {
    "M3x20": {"item": "Machine Screw: M3, 20mm Length, Phillips (25-pack)", "url": "https://www.pololu.com/product/2699",
              "pack": 25, "price_usd": 3.31, "per_gripper": 2, "mass_g_each": None},
    "M3x12": {"item": "Machine Screw: M3, 12mm Length, Phillips (25-pack)", "url": "https://www.pololu.com/product/2696",
              "pack": 25, "price_usd": 2.38, "per_gripper": 5, "mass_g_each": None},
    "M3x8": {"item": "Machine Screw: M3, 8mm Length, Phillips (25-pack)", "url": "https://www.pololu.com/product/1076",
             "pack": 25, "price_usd": 2.38, "per_gripper": 2, "mass_g_each": None},
    "M3nut": {"item": "Machine Hex Nut: M3 (25-pack)", "url": "https://www.pololu.com/product/1069",
              "pack": 25, "price_usd": 2.97, "per_gripper": 4, "mass_g_each": None},
}
STEEL_DENSITY_G_CM3 = 7.85  # prior for the steel screw mass bound (UNVERIFIED: Pololu gives no screw mass)

# ---------------------------------------------------------------------------
# Print settings (C6). Mass model: shell of WALLS lines of LINE_W, top/bottom included, plus infill
# ---------------------------------------------------------------------------

LINE_W = 0.45
WALLS = 4  # within upstream's 4-6
INFILL = 0.20  # within upstream's 15-20 %
NOZZLE = 0.4
LAYER_H = 0.15
