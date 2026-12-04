"""Every number of the camera stand (decision 032), with where it comes from.

Units: metres in the zone frame (models/rig/camera.json "frame": origin at the nominal shirt centre on the
table, +x from the left arm base to the right, +y toward the collar, z up; table top z = 0) unless a name
ends in _MM (millimetres, CAD) or says otherwise. Status words follow the repo rules: "datasheet" and
"vendor page" values cite a fetched page (SOURCES), "design" values are choices made here (decision 032),
"PRIOR" values are labelled guesses, "UNVERIFIED" values wait for the hardware phase.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLATFORM_DIR = HERE.parent
REPO = PLATFORM_DIR.parents[1]
CAMERA_JSON = REPO / "models" / "rig" / "camera.json"
FETCHED = "2026-12-04"

# ---------------------------------------------------------------------------
# Sources (fetched 2026-12-04 unless noted; sha256 of the bytes read; refs.bib keys in brackets)
# ---------------------------------------------------------------------------

SOURCES = {
    "item_2020": {
        "what": "item Industrietechnik, Profile 5 20x20 natural, art. 0.0.448.04 (product page)",
        "url": "https://www.item24.com/en-ae/profil-5-20x20-natur-44804",
        "fetched": FETCHED,
        "values": "A = 1.8 cm2, m = 0.48 kg/m, Ix = Iy = 0.72 cm4, It = 0.07 cm4, Wx = Wy = 0.72 cm3",
    },
    "item_2040": {
        "what": "item Industrietechnik, Profile 5 40x20 natural, art. 0.0.448.07 (product page)",
        "url": "https://www.item24.com/en-at/profil-5-40x20-natur-44807",
        "fetched": FETCHED,
        "values": "A = 3.32 cm2, m = 0.89 kg/m, Ix = 1.41 cm4, Iy = 5.14 cm4, It = 0.62 cm4, Wx = 1.41 cm3, Wy = 2.57 cm3 "
                  "(the page does not name the axes; Iy, the larger, is about the axis parallel to the 20 mm side)",
    },
    "item_4040_light": {
        "what": "item Industrietechnik, Profile 8 40x40 light, natural, art. 0.0.026.33 (product page); used only for "
                "decision 032's screening of a single 4040 post (decision 008 reserved a 60 mm post section)",
        "url": "https://www.item24.com/en-us/profile-8-40x40-light-natural-2633",
        "fetched": FETCHED,
        "values": "A = 6.46 cm2, m = 1.74 kg/m, Ix = Iy = 9 cm4, It = 1.36 cm4, Wx = Wy = 4.5 cm3; Al, anodized",
    },
    "hydro_6063": {
        "what": "Hydro, Technical datasheet - Extruded products, Alloy EN AW-6063, Rev.4 03/2023 [hydro_6063]",
        "url": "https://hydro.com/globalassets/08-about-hydro/hydro-worldwide/austria/nenzing/alloy-data-sheets/hydro-en-aw-6063.pdf",
        "fetched": FETCHED,
        "sha256": "e064c0504ebdda734e5fd8cd784bf310f60fc7dec429cb16bb5266fe1541b31f",
        "values": "modulus of elasticity 69 GPa, modulus of rigidity 26 GPa, density 2.70 g/cm3 (typical, 20 C)",
    },
    "prusament_petg": {
        "what": "Prusament PETG technical data sheet [prusament_petg_tds]",
        "url": "https://cdn.shopify.com/s/files/1/1745/6181/files/PETG_TechSheet_ENG.pdf",
        "fetched": FETCHED,
        "sha256": "bb9738507b151e0423dde21fb77e92b263b6d9ac7004b1032f7c41cde97eb84d",
        "values": "specific gravity 1.27; printed specimens: tensile modulus 1.5 +- 0.1 GPa (horizontal and vertical X,Y), "
                  "1.4 +- 0.1 GPa (Z); yield 47 +- 2 / 50 +- 1 / 30 +- 5 MPa; heat deflection 68 C (0.45 MPa); "
                  "nozzle 250 +- 10 C, bed 80 +- 10 C",
    },
    "zed_datasheet": {
        "what": "Stereolabs, ZED Mini Camera Overview & Datasheet Rev1.4 (models/rig/camera.json citations.datasheet)",
        "url": "https://cdn.sanity.io/files/s18ewfw4/staging/42d4565bf4075b166968566a75d8a8f2294e56e0.pdf/ZED%20Mini%20-%20Datasheet.pdf",
        "fetched": FETCHED,
        "sha256": "1024298d4dc89b7b69afd593a240ef0780ff15d1bda2cbfcf86582ce325f3c02",
        "values": "62.9 g; 124.5 x 30.5 x 26.5 mm; USB 3.0 Type-C port; page 4 drawings: 'O2 02x Mounting holes, Use M2X0.4, "
                  "Max Length 2.3mm' on the top view, holes 56 mm apart; top view body depth 14.44 mm (13 mm band with "
                  "the holes); front view height 26.6 mm; side view: the USB-C port (9.5 x 3.5 mm) on an end face; "
                  "Motion: 'Motion Sensors Gyroscope, Accelerometer', 'Sampling Rate 800Hz' (the tap test H1 uses them)",
    },
    "zed_store": {
        "what": "Stereolabs store, ZED Mini (what is in the box)",
        "url": "https://www.stereolabs.com/store/products/zed-mini",
        "fetched": FETCHED,
        "values": "'1x USB 3.0 Type-C to Type-A cable 4m', '1x USB 3.0 Type-C to Type-A cable 1.5m'; mounting '4x M2 thread "
                  "mounts'; USD 399",
    },
    "slocum_2010": {
        "what": "Slocum, Kinematic couplings: a review of design principles and applications, Int. J. Machine Tools and "
                "Manufacture 50(4), 2010, 310-327 (author's manuscript, MIT Open Access) [slocum2010kinematic]",
        "url": "http://hdl.handle.net/1721.1/69013",
        "fetched": FETCHED,
        "sha256": "9ac774f6e6aa3a8a753cff55b816469f824a60660c0bcd4fde9effc64a3410ab",
        "values": "steel ball / steel groove at 80 % of allowable contact stress: sub-micron repeatability at first, 'on the "
                  "order of ten microns' after several hundred cycles (fretting); compliant sheet-metal vees: "
                  "'repeatability on the order of tens of microns is to be expected ... very good for a low cost coupling'; "
                  "stability when the normals of the planes of the contact forces bisect the angles of the coupling triangle",
    },
    "kim_2022": {
        "what": "Kim, Slocum, Scott, A miniature kinematic coupling device for mouse head fixation, J. Neurosci. Methods "
                "372 (2022) 109549 [kim2022kinematic]",
        "url": "https://doi.org/10.1016/j.jneumeth.2022.109549",
        "fetched": FETCHED,
        "sha256": "a2833d5fbef886e179b9228b281082ba4919a2ad674b14aa024b3cb78b91e324",
        "values": "Maxwell (three-vee) clamp preloaded by magnets opposite the vee grooves; stainless bearing-ball headplate "
                  "re-insertion RMS: horizontal 3.06 um, vertical 3.74 um; table 2: stainless (SS) bearing balls E = 200 GPa, "
                  "Poisson 0.29",
    },
    "bc_2020_1000": {"what": "BC Robotics, T-Slot 20 Series - 2020 x 1000mm (EXT-007)", "fetched": FETCHED,
                     "url": "https://bc-robotics.com/shop/t-slot-20-series-2020-x-1000mm/",
                     "sha256": "8978cb665300ebafde5db18cd5907afce46973a623bca5730c3ab661ee73bddc",
                     "values": "CAD 17.10, back order; 20 x 20 mm, 5 mm centre bore, 'Weight: 460g ( 0.458g / mm)', "
                               "'Standard 6 mm T-slots', black-oxide sandblasted"},
    "bc_2020_330": {"what": "BC Robotics, T-Slot 20 Series - 2020 x 330mm (EXT-006)", "fetched": FETCHED,
                    "url": "https://bc-robotics.com/shop/t-slot-20-series-2020-x-330mm/",
                    "sha256": "ff84d8a9908994e56b54bcee9c4d17d44636859ac956e6938f94559ffcbc01c7",
                    "values": "CAD 5.50 (sale; 'Original price was: $7.15'; the page's offer data: sale price valid "
                              "through 2026-12-10, list price 7.15), in stock"},
    "bc_2020_200": {"what": "BC Robotics, T-Slot 20 Series - 2020 x 200mm (EXT-005)", "fetched": FETCHED,
                    "url": "https://bc-robotics.com/shop/t-slot-20-series-2020-x-200mm/",
                    "sha256": "fe265dd103114dfb2fb483130003eff99849aae5bec1b5a6a3a6d974cad14c6c",
                    "values": "CAD 5.25 (sale; 'Original price was: $6.15'; the page's offer data: sale price valid "
                              "through 2026-12-10, list price 6.15), in stock"},
    "bc_2040_1060": {"what": "BC Robotics, T-Slot 20 Series - 2040 x 1060mm (EXT-104)", "fetched": FETCHED,
                     "url": "https://bc-robotics.com/shop/t-slot-20-series-2040-x-1060mm/",
                     "sha256": "ef06e248cda440ed4f5dd3eb10de87d42426c6eef0deacc568c189baaeb7ae37",
                     "values": "CAD 35.15, back order; 20 x 40 mm, two 6 mm slots per wide face"},
    "bc_m3_set": {"what": "BC Robotics, M3 Screw Set - 340 Pieces (KIT-055)", "fetched": FETCHED,
                  "url": "https://bc-robotics.com/shop/m3-screw-set-340-pcs/",
                  "sha256": "15888db19e14a32c083b96a32a3849601eb57f3b7a76c0bbd639633a19455c83",
                  "values": "CAD 11.50 (sale; 'Original price was: $14.95'; the page's offer data: sale price valid "
                            "through 2026-12-10, list price 14.95), back order ('Temporarily Out Of Stock', 'Out of Stock - Available on Backorder'); "
                            "A2-70 stainless pan head hex drive; 20 each of M3 x 5, 6, 8, 10, 12, 14, 16, 18, 20 mm; "
                            "160 nuts: 'The nuts are 6mm diameter and 2.3mm thick' (across flats or across corners is not "
                            "said, so the printed pockets are not sized for them: M3_NUT_SOURCE)"},
    "bc_m3_nut": {"what": "BC Robotics, M3 Nut - 20 Pack (KIT-051)", "fetched": FETCHED,
                  "url": "https://bc-robotics.com/shop/m3-nut-20-pack/",
                  "sha256": "0e913083200ca29debaa168ecc0f4a690ad1513bd59622a78e311f209831ad00",
                  "values": "CAD 1.00 (sale; 'Original price was: $1.95'; the page's offer data: sale price valid "
                            "through 2026-12-10, list price 1.95), in stock; 20 x M3 nut; 'The nuts measure 5.5mm "
                            "in diameter and 2.5mm thick' ('Thickness: 2.5mm', 'Diameter: 5.5mm')"},
    "wiki_iso_metric": {"what": "Wikipedia, ISO metric screw thread, section 'Spanner (wrench) sizes' (hex nut widths "
                                "across flats for DIN 934 hex nuts)", "fetched": FETCHED,
                        "url": "https://en.wikipedia.org/wiki/ISO_metric_screw_thread",
                        "sha256": "e5ebba295dab7228429b63a28b92a4ffd3aaa0847a94d9e0bbaa6064d9c4649b",
                        "values": "M3: hex nut and bolt spanner size 5.5 mm (DIN 934-1987 / ISO 4014-1999 columns)"},
    "bc_m2_set": {"what": "BC Robotics, M2 x 10mm Socket Cap Screw Set - 20 pcs (KIT-049)", "fetched": FETCHED,
                  "url": "https://bc-robotics.com/shop/m2-x-10-10-set/",
                  "sha256": "f0294b4cb3099fa1393b1deb842d512e99530b93ef6d6239689441cb3288a387",
                  "values": "CAD 1.95; 10 x M2 x 10 mm socket cap (stainless) + 10 nuts"},
    "bc_magnet": {"what": "BC Robotics, 10mm x 5mm Neodymium Rare Earth Magnet (MAG-001)", "fetched": FETCHED,
                  "url": "https://bc-robotics.com/shop/rare-earth-magnet/",
                  "sha256": "3886d81b2f30ee82989d3022f688d02bef6ca5b229749e00dbb916698818fdb6",
                  "values": "CAD 3.95, back order ('Temporarily Out Of Stock', 'Out of Stock - Available on Backorder'); "
                            "10 x 5 mm, N52; no pull force given"},
    "bc_ties": {"what": "BC Robotics, 4\" White Cable Ties - 100 Pack (OTH-041)", "fetched": FETCHED,
                "url": "https://bc-robotics.com/shop/4-white-cable-ties-100-pack/",
                "sha256": "282fa92d22873be19173202b63f2b68ae67b9dea163cf54135438dee7819ed63",
                "values": "CAD 0.75 (sale; 'Original price was: $0.95'; the page's offer data: sale price valid "
                          "through 2026-12-10, list price 0.95); ~100 mm nylon"},
    "bc_feet": {"what": "BC Robotics, Adhesive Rubber Feet (ACC-004)", "fetched": FETCHED,
                "url": "https://bc-robotics.com/shop/adhesive-rubber-feet/",
                "sha256": "dbfe7002b2a54d6e7ada499175e6807a0885294815e49e6968f603e0336b2fb5", "values": "CAD 1.00; 4 x 3M feet"},
}

# Vendors tried for the steel balls on 2026-12-04, each refused an automated read (HTTP 403 / bot check) or had no
# price on the fetched page: smallbearings.com, zoro.com, vxb.com, bocabearings.com, applied.com, thomsonlinear.com,
# ebay.com, mcmaster.com (catalogue page without prices), uxcell.com (script-only page), thebigbearingstore.com (no
# balls in its search), bc-robotics.com and adafruit.com (no steel balls). Price: UNVERIFIED.
BALL_VENDORS_TRIED = ("smallbearings.com", "zoro.com", "vxb.com", "bocabearings.com", "applied.com", "thomsonlinear.com",
                      "ebay.com", "mcmaster.com", "uxcell.com", "thebigbearingstore.com", "bc-robotics.com", "adafruit.com")


def camera() -> dict:
    """models/rig/camera.json (decision 008): the camera pose, intrinsics prior, body and the placeholder boxes."""
    return json.loads(CAMERA_JSON.read_text())


# ---------------------------------------------------------------------------
# Materials and sections
# ---------------------------------------------------------------------------

AL_E_PA = 69e9  # datasheet (hydro_6063); the vendor's alloy is not named on its page: UNVERIFIED that it is 6063
AL_G_PA = 26e9  # datasheet (hydro_6063)
PETG_E_PA = 1.5e9  # datasheet (prusament_petg), printed X,Y
PETG_E_Z_PA = 1.4e9  # datasheet, printed Z
PETG_DENSITY_G_CM3 = 1.27  # datasheet
PETG_POISSON_PRIOR = 0.4  # PRIOR (not on the datasheet): only the rough PETG saddle variant's shear modulus uses it
PETG_YIELD_Z_MPA = 30.0  # datasheet, the weakest (between layers)
STEEL_E_PA = 200e9  # kim_2022 table 2 (stainless bearing balls); used for chrome steel balls as well (PRIOR that they match)
STEEL_POISSON = 0.29  # kim_2022 table 2
STEEL_DENSITY_G_CM3 = 7.8  # PRIOR (not fetched): only the 9 balls' 9 g of mass depend on it

# Section properties: item's Profile 5 (fetched). The bought profile (BC Robotics 20 series, 6 mm slot) publishes no
# section properties: its mass per metre (0.458 kg/m, page) is within 5 % of item's 0.48 kg/m, so item's are used as
# the nearest cited values. UNVERIFIED for the bought profile; the hardware-phase tap test checks the result.
S2020 = {"A": 1.8e-4, "I": 0.72e-8, "J": 0.07e-8, "mass_per_m": 0.48}
S2040 = {"A": 3.32e-4, "I_strong": 5.14e-8, "I_weak": 1.41e-8, "J": 0.62e-8, "mass_per_m": 0.89}
# A 4040 for the screening only (item_4040_light, an 8-series light profile; a 20-series 4040's section is not published
# by the vendor: UNVERIFIED that it matches)
S4040 = {"A": 6.46e-4, "I": 9e-8, "J": 1.36e-8, "mass_per_m": 1.74}

# ---------------------------------------------------------------------------
# Frame geometry (design, decision 032)
# ---------------------------------------------------------------------------

SQ = 0.020  # 2020 side
X_POST = 0.110  # post centre |x|: the 200 mm stock cross rails fit between the side rails with no cut (step 1 matches them)
Y_FRONT = 0.580  # front posts' centre y (column y >= 0.55, decision 008's footprint)
Y_BACK = 0.835  # back posts' centre y (column y <= 0.85)
Z_BASE = (0.000, 0.020)  # base rails on the table
Z_POST = (0.020, 1.020)  # 1000 mm stock posts, no cut (length tolerance unpublished: assembly step 1 matches them)
Z_TOP = (1.020, 1.040)  # top rails on the posts
Y_RAIL = (Y_FRONT - SQ / 2, Y_BACK + SQ / 2)  # side rails (base and top): 275 mm, cut from 330 mm stock
DIAG_TOP_Z = 0.970  # where each wall's diagonal centreline meets the post centreline (FE sweep: 0.97 beat 0.80 and 0.90)
X_BOOM = -0.005  # boom centre x = the camera centre's x
BOOM_Z = (1.040, 1.080)  # 2040 on edge (strong axis vertical) resting on the two top cross rails
BOOM_Y = (-0.020, Y_BACK + SQ / 2)  # 865 mm, cut from 1060 mm stock; the front end stays inside the boom box (y >= -0.03)
SAW_KERF_MARGIN = 0.005  # every cut piece is at least this much shorter than its stock (design)

STOCK = {  # bought lengths (m) -> source key
    "2020x1000": (1.000, "bc_2020_1000"),
    "2020x330": (0.330, "bc_2020_330"),
    "2020x200": (0.200, "bc_2020_200"),
    "2040x1060": (1.060, "bc_2040_1060"),
}

# ---------------------------------------------------------------------------
# Printed parts (design)
# ---------------------------------------------------------------------------

GUSSET_T = 0.004  # flat gusset plates on the walls' outer faces
GUSSET_STRIP = 0.070  # how far a gusset runs along each member from the joint
M3_CLEAR_MM = 3.4
M3_HEAD_MM = 6.0
# The M3 nut of every printed pocket (the 100 slot keys and the cheeks' 4 nut slots) is bought as KIT-051
# (M3_NUT_SOURCE; review round 3). Its page gives '5.5mm in diameter and 2.5mm thick'. 5.5 mm is read as across flats:
# it is DIN 934's spanner size for M3 (wiki_iso_metric); read as across corners the flats would be 4.76 mm. The reading
# is UNVERIFIED until H5 (README) presses a bought nut into the test key and a cheek slot. The M3 set's nuts
# ('6mm diameter and 2.3mm thick', bc_m3_set) are not used in pockets: across flats or across corners is not said, and
# 6.0 mm across flats would not fit a 5.7 mm pocket.
M3_NUT_SOURCE = "bc_m3_nut"
M3_NUT_AF_MM = 5.5  # vendor page (bc_m3_nut): 'Diameter: 5.5mm', read as across flats (above)
M3_NUT_T_MM = 2.5  # vendor page (bc_m3_nut): 'Thickness: 2.5mm'
M3_NUT_CORNER_R_MM = M3_NUT_AF_MM / 2 / math.cos(math.pi / 6)  # 3.175 mm: a sharp-cornered hexagon (real corners are
# chamfered, so less: H5 checks that a nut cannot turn in its pocket when the screw is tightened)
NUT_CLEAR_MM = 0.2  # design: in-plane clearance of a printed nut pocket over the nut (across flats; thickness in a slot)
KEY_NUT_POCKET_AF_MM = M3_NUT_AF_MM + NUT_CLEAR_MM  # 5.7 mm, < 2 x M3_NUT_CORNER_R_MM: the nut cannot turn
KEY_NUT_POCKET_DEPTH_MM = M3_NUT_T_MM + 0.1  # along the layers, opening onto the bed
CHEEK_NUT_SLOT_W_MM = M3_NUT_AF_MM + 2 * NUT_CLEAR_MM  # 5.9 mm between the flats (the nut slides in flats to the walls)
CHEEK_NUT_SLOT_H_MM = M3_NUT_T_MM + NUT_CLEAR_MM  # 2.7 mm (was 2.6 before review round 3)
CHEEK_NUT_SLOT_PAST_AXIS_MM = M3_NUT_CORNER_R_MM + 0.1  # 3.28 mm: the slot's end lies past the screw axis by the nut's
# corner plus 0.1 mm, so a nut pushed home is centred on the axis to within 0.1 mm (the M3 hole's radial clearance is
# 0.2 mm). Before review round 3 the end was 3.0 mm past the axis and stopped the nut 0.18 mm short of it.
CHEEK_NUT_SLOT_Z_MM = 6.0  # slot centre above the web's bottom face
M2_CLEAR_MM = 2.4
SLOT_OPEN_MM = 6.0  # vendor page: 'standard 6 mm T-slots'
# The slot's inner cavity is not on the vendor's page: the sliding key below is a DESIGN for a 20-series 6 mm slot and is
# UNVERIFIED against the bought profile (README: print one key and slide it in before printing the rest).
KEY_NECK_W_MM = 5.6
KEY_NECK_H_MM = 1.8
KEY_FLANGE_W_MM = 9.6
KEY_FLANGE_H_MM = 3.0
KEY_LEN_MM = 12.0

# Print settings (design; PETG at the datasheet's temperatures). Every printed part lies on a flat face; the overhang
# check (checks.py) finds no downward face steeper than 45 deg except bridges and holes listed per part.
PRINT = {"material": "PETG", "nozzle_C": 250, "bed_C": 80, "layer_mm": 0.2, "walls": 4, "infill": "40 % gyroid",
         "top_bottom_layers": 5, "supports": "none"}
OVERHANG_MAX_DEG = 45.0

# ---------------------------------------------------------------------------
# Camera, cradle, kinematic mount (design unless marked)
# ---------------------------------------------------------------------------

BALL_D = 0.00635  # 1/4 in chrome steel balls (grade 25 or better); price UNVERIFIED (BALL_VENDORS_TRIED)
VEE_HALF_ANGLE_DEG = 45.0  # contact normals 45 deg from the preload direction: two balls sqrt(2) d apart form the vee
BALL_PROUD = 0.001  # cradle ball centres this far above the cradle's top face (glued, socket depth r - 1 mm)
PAIR_SUNK = 0.0005  # vee-pair ball centres this far inside the adapter's lower face (socket r + 0.5 mm deep: pressed past
# the equator and glued)
RELIEF_D, RELIEF_DEPTH = 0.0024, 0.001  # relief above each cradle ball, between its pair's sockets
VEE_PLATE_T = 0.011  # the adapter's vee plate (magnet pocket 7.3 mm deep above the pair balls)
MAGNET_D, MAGNET_T = 0.010, 0.005  # vendor page (bc_magnet): 10 x 5 mm N52; pull force not published (UNVERIFIED)
CRADLE_WALL_T = 0.008  # M2 x 10 through 8 mm: 2.0 mm in the camera (datasheet max 2.3 mm)
M2_SCREW_LEN = 0.010  # vendor page (bc_m2_set)
CRADLE_TOP_T = 0.010
CAMERA_TOP_GAP = 0.003  # between the camera's back face and the cradle's top plate
COUPLING_BALLS_XY = ((-0.060, -0.015), (0.060, -0.015), (0.000, 0.017))  # relative to the camera centre (design)
DESIGN_PRELOAD_N = 3.0  # per ball, for the contact-stiffness estimate only; the magnets' real pull is UNVERIFIED
CABLE_TIE_SLOT_MM = (5.0, 2.0)  # the ties are ~100 mm nylon (bc_ties); slot fits a tie up to ~4.8 x 1.5 mm (design)

# Disturbances for the stiffness report (stated, not measured): a 1 m/s^2 quasi-static table acceleration along each
# axis and a 1 N force at the camera along each axis. The arms' real excitation of the table is UNVERIFIED; the
# hardware phase measures image shift with the arms running (README, check H3).
DISTURBANCE_ACCEL = 1.0
DISTURBANCE_FORCE = 1.0
DAMPING_PRIOR = (0.01, 0.05)  # PRIOR (unsourced) damping ratio range of a bolted aluminium frame; the tap test measures it

# Clearance (decision 006 / 008): the guaranteed envelope and margin of models/rig/camera.json's platform_keepout.
CLEARANCE_MARGIN = 0.03
PLACEHOLDER_SAMPLE = 0.005  # containment check grid (m)


def deg(x: float) -> float:
    return math.degrees(x)
