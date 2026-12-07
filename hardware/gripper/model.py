"""Arm model variants with the cloth gripper (C8): URDFs, meshes, profiles, the rig variant manifest.

Writes NEW files only (models/rig and models/am-arm200-{left,right} are what
recorded gates used and stay untouched):

- models/am-arm200-<side>-cloth/am-arm200-<side>-cloth.urdf: the stock URDF
  with the Fixed_Jaw and Moving_Jaw links replaced, the gripper joint made
  prismatic (q = closing travel of the upper finger in m: q = 0 is the 48 mm
  open gap, q = 0.048 the pads touching, q = 0.052 the closing command 4 mm
  past contact), and the gripper camera link removed (C7: decision 008 put
  the camera on a fixed platform). Collisions are explicit primitives,
  <= 8 per link (END-EFFECTOR-REQUIREMENTS.md section 3); visuals are the CAD
  meshes; inertials come from the exported CAD at the cited PETG/TPU
  densities, solid (100 % infill, the heavier bound), plus the screws.
  The gripper servo stays in wrist_yaw, as decision 003 placed it.
- .../assets: the two gripper meshes, and relative symlinks to the stock
  arm meshes (identical bytes; no copies).
- models/profiles/am-arm200-<side>-cloth.profile.json: the stock profile with
  the gripper entry for the rack: ticksPerRadian holds ticks per metre of
  travel (651.9 / pitch radius), the joint range is in metres, kp is the
  grip-flexure stiffness in N/m and the force range is the torque cap over
  the pitch radius. The slide also takes the profile's defaultArmature (0.1)
  and defaultFrictionloss (0.1), as every joint does (Simulo's actuatorConfig
  has no per-joint armature or friction): on a slide they are 0.1 kg and
  0.1 N, not the rotary 0.1 kg m^2 and 0.1 N m reflected through the pinion
  (640 kg, 8 N). The jaw then closes on a step with omega_n = 110 rad/s
  (stock jaw 28 rad/s); decision 031 question 2 and sim_checks.closing_study.
- models/rig-cloth/rig.json and rig.xml: the rig manifest with the variant
  arms (same base poses, table, camera and keyframes; camera-link excludes
  dropped), composed by tools.rig_model exactly as models/rig is.
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

import mujoco
import numpy as np

from tools import arm_model as am

from .cad import params as P
from .cad import parts as G
from .cad.export import STL_DIR

REPO = am.REPO_ROOT
SIDES = am.SIDES
LINK_PARTS = {
    "Fixed_Jaw": ("base", "deck", "lower_finger", "lower_pad", "pinion"),
    "Moving_Jaw": ("carriage", "upper_finger", "carrier", "upper_pad"),
}
Q_OPEN_GAP_MM = P.APERTURE  # gap at q = 0
Q_MAX = (P.APERTURE + P.OVERTRAVEL_CMD) / 1000.0
TIP_POINT_F_M = (-(abs(P.GRIP_X) + P.WEDGE_TIP) / 1000.0, 0.0, P.TIP_Z / 1000.0)  # lower finger's outer tip edge
UPPER_TIP_F_MM = (P.GRIP_X + P.UPPER_PAD_PROUD, 0.0, P.TIP_Z)  # at gap 0


def variant_dir(side: str) -> Path:
    return REPO / "models" / f"am-arm200-{side}-cloth"


def variant_urdf_path(side: str) -> Path:
    return variant_dir(side) / f"am-arm200-{side}-cloth.urdf"


def variant_profile_path(side: str) -> Path:
    return REPO / "models" / "profiles" / f"am-arm200-{side}-cloth.profile.json"


RIG_DIR = REPO / "models" / "rig-cloth"


def read_variant_assets(side: str) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted((variant_dir(side) / "assets").glob("*.STL"))}


# ---------------------------------------------------------------------------
# Hardware (point masses; steel density prior) and link inertials
# ---------------------------------------------------------------------------


def screw_mass_g(length_mm: float) -> float:
    """Upper bound from geometry: M3 shank (r 1.5) plus a pan head (5.5 x 2.1 mm), steel prior. UNVERIFIED."""
    v = math.pi * 1.5**2 * length_mm + math.pi * 2.75**2 * 2.1
    return v * P.STEEL_DENSITY_G_CM3 / 1000.0


def nut_mass_g() -> float:
    af, h = 5.5, 2.4
    v = (math.sqrt(3) / 2 * af**2 - math.pi * 1.5**2) * h
    return v * P.STEEL_DENSITY_G_CM3 / 1000.0


def hardware_items() -> dict[str, list[tuple[str, float, tuple[float, float, float]]]]:
    """(label, grams, position in F mm at gap 0) per link."""
    from .cad import upstream

    h = P.HORN_HOLE_SQUARE / 2
    fixed = [("M3x20 horn", screw_mass_g(20), (P.SERVO_AXIS_X + s * h, -25.0, P.SERVO_AXIS_Z + s * h)) for s in (1, -1)]
    fixed += [("M3x12 deck", screw_mass_g(12), (x, y, 36.0)) for x, y in upstream.DECK_SCREWS_XY]
    fixed += [("M3x12 tower", screw_mass_g(12), (-46.0, y, z)) for y, z in G.LOWER_SCREWS_YZ]
    fixed += [("M3 nut tower", nut_mass_g(), (-51.0, y, z)) for y, z in G.LOWER_SCREWS_YZ]
    moving = [("M3x8 bridge", screw_mass_g(8), (x, y, 47.0)) for x, y in G.UPPER_SCREWS_XY]
    moving += [("M3 nut bridge", nut_mass_g(), (x, y, 44.8)) for x, y in G.UPPER_SCREWS_XY]
    return {"Fixed_Jaw": fixed, "Moving_Jaw": moving}


def part_mass_properties(name: str) -> tuple[float, np.ndarray, np.ndarray]:
    """(kg, CoM m, inertia about CoM kg m^2) of one exported part in F at gap 0, solid at its material density."""
    tris = am.stl_triangles((STL_DIR / f"{name}.stl").read_bytes()) / 1000.0
    mp = am.mesh_mass_properties(tris)
    rho = (P.PETG_DENSITY_G_CM3 if G.spec(name).material == "PETG" else P.TPU_DENSITY_G_CM3) * 1000.0
    m = rho * mp.volume_m3
    return m, mp.com, mp.inertia_per_kg * m


def link_inertials() -> dict[str, dict]:
    """Per link: mass, CoM and inertia in the link frame (Moving_Jaw: at q = 0, the open gap)."""
    out = {}
    hw = hardware_items()
    for link, names in LINK_PARTS.items():
        shift = np.array([Q_OPEN_GAP_MM / 1000.0, 0, 0]) if link == "Moving_Jaw" else np.zeros(3)
        items, rows = [], []
        for n in names:
            m, c, i = part_mass_properties(n)
            items.append((m, c + shift, i))
            rows.append({"part": n, "material": G.spec(n).material, "mass_g": round(m * 1000, 2)})
        for label, g, pos in hw[link]:
            items.append((g / 1000.0, np.array(pos) / 1000.0 + shift, np.zeros((3, 3))))
            rows.append({"part": label, "material": "steel (prior)", "mass_g": round(g, 2)})
        m, c, i = am.combine_inertials(items)
        out[link] = {"mass_kg": m, "com_m": c, "inertia": i, "items": rows}
    return out


# ---------------------------------------------------------------------------
# Collision primitives (F, metres); Moving_Jaw at q = 0 (gap 48 mm)
# ---------------------------------------------------------------------------


def _b(name, x0, x1, y0, y1, z0, z1, rpy=(0.0, 0.0, 0.0)):
    return {"name": name, "type": "box", "xyz": ((x0 + x1) / 2e3, (y0 + y1) / 2e3, (z0 + z1) / 2e3),
            "size": ((x1 - x0) / 1e3, (y1 - y0) / 1e3, (z1 - z0) / 1e3), "rpy": rpy}


def collision_primitives() -> dict[str, list[dict]]:
    hy = P.FINGER_HALF_Y
    tan_w = math.tan(math.radians(P.WEDGE_ANGLE_DEG))
    x_face = P.GRIP_X
    x_tip_out = x_face - P.WEDGE_TIP
    z_wedge = P.TIP_Z - ((x_face - P.LOWER_BACK_X) - P.WEDGE_TIP) / tan_w
    # outer wedge plate: 1 mm thick, its outer face on the wedge's outer face (tip edge to the wedge root)
    a = np.array([x_tip_out, P.TIP_Z])
    b = np.array([P.LOWER_BACK_X, z_wedge])
    d = b - a
    length = float(np.linalg.norm(d))
    n = np.array([-d[1], d[0]]) / length  # inward normal (+x)
    if n[0] < 0:
        n = -n
    c = (a + b) / 2 + 0.5 * n
    beta = math.atan2(-d[0], -d[1])  # rotation about y taking local z to the tip-ward direction
    outer = {"name": "lower_wedge_outer", "type": "box", "xyz": (c[0] / 1e3, 0.0, c[1] / 1e3),
             "size": (1.0 / 1e3, 2 * hy / 1e3, length / 1e3), "rpy": (0.0, beta, 0.0)}
    fixed = [
        _b("base", -35.15, 30.05, -24.05, 27.95, -2.77, P.BASE_CUT_Z),
        {"name": "pinion", "type": "cylinder", "xyz": (P.SERVO_AXIS_X / 1e3, (P.GEAR_Y[0] + P.HORN_FACE_Y) / 2e3, P.SERVO_AXIS_Z / 1e3),
         "radius": P.R_TIP / 1e3, "length": (P.HORN_FACE_Y - P.GEAR_Y[0]) / 1e3, "rpy": (math.pi / 2, 0.0, 0.0)},
        _b("deck", P.DECK_X[0], P.DECK_X[1], -P.DECK_HALF_Y, P.DECK_HALF_Y, *P.DECK_Z),
        _b("tower", *P.TOWER_X, -hy, hy, P.DECK_Z[1], P.TOWER_TOP_Z),
        _b("lower_flexure", P.TOWER_X[1], P.LOWER_BACK_X, -hy, hy, P.DECK_Z[1] + 1.0, P.TOWER_TOP_Z),
        _b("lower_body", P.LOWER_BACK_X, x_face, -hy, hy, P.LOWER_BOTTOM_Z, z_wedge),
        _b("lower_wedge_grip", x_tip_out, x_face, -hy, hy, z_wedge, P.TIP_Z),
        outer,
    ]
    g = Q_OPEN_GAP_MM
    up_face = P.GRIP_X + P.UPPER_PAD_PROUD
    z_bu = P.BRIDGE_Z[1] + G.UPPER_BLOCK_T
    z_h1 = z_bu + P.BLADE["upper_x"]["L"] + 3.0
    s_bottom = z_h1 + P.BLADE["upper_z"]["travel"]
    moving = [
        _b("rack_bar", P.BAR_X0[0] + g, P.BAR_X0[1] + g, P.GEAR_Y[0], -P.BAR_INNER_Y, G.LIP_BOTTOM_Z, P.BAR_Z[1]),
        _b("guide_bar", P.BAR_X0[0] + g, P.BAR_X0[1] + g, P.BAR_INNER_Y, P.GUIDE_BAR_OUTER_Y, G.LIP_BOTTOM_Z, P.BAR_Z[1]),
        _b("bridge", P.BRIDGE_X0[0] + g, P.BRIDGE_X0[1] + g, -P.BAR_INNER_Y, P.BAR_INNER_Y, *P.BRIDGE_Z),
        _b("upper_stage", P.BRIDGE_X0[0] + g, P.BRIDGE_X0[1] + g, -hy, hy, P.BRIDGE_Z[1], z_h1),
        _b("upper_post", -2.0 + g, G.UPPER_POST_X[1] + g, -hy, hy, z_h1, 100.0),
        _b("upper_tip_block", P.GRIP_X + g, -2.0 + g, -hy, hy, s_bottom, 102.5),
        _b("upper_tip", up_face + g, up_face + 3.5 + g, -hy, hy, 102.5, P.TIP_Z),
    ]
    return {"Fixed_Jaw": fixed, "Moving_Jaw": moving}


# ---------------------------------------------------------------------------
# URDF
# ---------------------------------------------------------------------------


def _fmt(v) -> str:
    return " ".join(f"{float(x):.6g}" for x in v)


def _collision_xml(c: dict, side: str) -> str:
    if c["type"] == "box":
        geom = f'<box size="{_fmt(c["size"])}" />'
    else:
        geom = f'<cylinder radius="{c["radius"]:.6g}" length="{c["length"]:.6g}" />'
    return (f'    <collision name="{side}_{c["name"]}">\n      <origin xyz="{_fmt(c["xyz"])}" rpy="{_fmt(c["rpy"])}" />\n'
            f"      <geometry>\n        {geom}\n      </geometry>\n    </collision>\n")


def _link_xml(side: str, link: str, inertial: dict, prims: list[dict], comment: str) -> str:
    i = inertial["inertia"]
    mesh = f"package://am-arm200/am-arm200-meshes/{side}_cloth_{link}.STL"
    out = [f'  <link\n    name="{side}_{link}">\n', f"    <!-- {comment} -->\n",
           "    <inertial>\n", f'      <origin xyz="{_fmt(inertial["com_m"])}" rpy="0 0 0" />\n',
           f'      <mass value="{inertial["mass_kg"]:.6g}" />\n',
           f'      <inertia ixx="{i[0, 0]:.6g}" ixy="{i[0, 1]:.6g}" ixz="{i[0, 2]:.6g}" iyy="{i[1, 1]:.6g}" '
           f'iyz="{i[1, 2]:.6g}" izz="{i[2, 2]:.6g}" />\n', "    </inertial>\n",
           '    <visual>\n      <origin xyz="0 0 0" rpy="0 0 0" />\n      <geometry>\n'
           f'        <mesh filename="{mesh}" />\n      </geometry>\n      <material name="">\n'
           '        <color rgba="0.752941176470588 0.752941176470588 0.752941176470588 1" />\n'
           "      </material>\n    </visual>\n"]
    out += [_collision_xml(c, side) for c in prims]
    out.append("  </link>\n")
    return "".join(out)


def _block(xml: str, tag: str, name: str) -> re.Match:
    m = re.search(rf"  <{tag}\s+name=\"{re.escape(name)}\"[\s\S]*?</{tag}>\n", xml)
    if not m:
        raise KeyError(f"{tag} {name} not in the URDF")
    return m


def variant_urdf(side: str, inertials: dict | None = None) -> str:
    xml = am.urdf_path(side).read_text()
    inertials = inertials or link_inertials()
    prims = collision_primitives()
    fixed = _link_xml(side, "Fixed_Jaw", inertials["Fixed_Jaw"], prims["Fixed_Jaw"],
                      "bimanual-fold decision 031: cloth gripper frame side (upstream body below z = 35 mm, deck, "
                      "pinion, wedge lower finger with its pad). Inertial from the exported CAD, solid PETG 1.27 / "
                      "TPU 1.22 g/cm3 (cited in hardware/gripper/cad/params.py) plus screws; the gripper servo stays "
                      "in wrist_yaw (decision 003). Explicit primitive collisions; lower_wedge_grip's +x face at "
                      "x = -0.010 is the lower grip plane, the tip edge is at (-0.011, 0.104).")
    moving = _link_xml(side, "Moving_Jaw", inertials["Moving_Jaw"], prims["Moving_Jaw"],
                       "bimanual-fold decision 031: carriage, upper finger, carrier and pad at q = 0 (48 mm open). "
                       "The upper pad face is at x = -0.010 + 0.048 - q.")
    joint = (f'  <joint\n    name="{side}_gripper"\n    type="prismatic">\n'
             "    <!-- decision 031: rack and pinion. q is the closing travel of the upper finger (m): q = 0 open "
             f"(48 mm between the pads), q = {P.APERTURE / 1000:.3f} pads touching, q = {Q_MAX:.3f} the closing "
             "command past contact that loads the grip flexure. -->\n"
             '    <origin\n      xyz="0 0 0"\n      rpy="0 0 0" />\n'
             f'    <parent\n      link="{side}_Fixed_Jaw" />\n    <child\n      link="{side}_Moving_Jaw" />\n'
             '    <axis\n      xyz="-1 0 0" />\n'
             f'    <limit\n      lower="0"\n      upper="{Q_MAX:.4f}"\n      effort="0"\n      velocity="0" />\n'
             "  </joint>\n")
    for tag, name, new in (("link", f"{side}_Fixed_Jaw", fixed), ("link", f"{side}_Moving_Jaw", moving),
                           ("joint", f"{side}_gripper", joint)):
        m = _block(xml, tag, name)
        xml = xml[: m.start()] + new + xml[m.end():]
    for tag, name in (("link", f"{side}_camera"), ("joint", f"{side}_camera_joint")):
        try:
            m = _block(xml, tag, name)
        except KeyError:
            m = None
        if m is None and tag == "joint":
            # the camera joint's name: whichever joint has the camera link as child
            m = re.search(rf"  <joint\s+name=\"[^\"]+\"[^>]*>(?:(?!</joint>)[\s\S])*?link=\"{side}_camera\"[\s\S]*?</joint>\n", xml)
        if m is None:
            raise KeyError(f"no {tag} for {side}_camera")
        xml = xml[: m.start()] + xml[m.end():]
    xml = re.sub(r'<robot\s+name="[^"]*"', f'<robot\n  name="am-arm200-{side}-cloth"', xml, count=1)
    return xml


def combined_link_mesh(link: str) -> np.ndarray:
    tris = []
    shift = np.array([Q_OPEN_GAP_MM / 1000.0, 0, 0]) if link == "Moving_Jaw" else np.zeros(3)
    for n in LINK_PARTS[link]:
        tris.append(am.stl_triangles((STL_DIR / f"{n}.stl").read_bytes()) / 1000.0 + shift)
    return np.concatenate(tris)


def write_binary_stl(path: Path, tris: np.ndarray) -> None:
    tris = np.asarray(tris, dtype=np.float32)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(ln > 0, n / np.maximum(ln, 1e-30), 0).astype(np.float32)
    rec = np.zeros(len(tris), dtype=am._STL_DTYPE)
    rec["n"], rec["v"] = n, tris
    header = b"bimanual-fold cloth gripper (decision 031), metres".ljust(80, b" ")
    path.write_bytes(header + np.uint32(len(tris)).tobytes() + rec.tobytes())


NOTICE = """AM-ARM200 robot model with the bimanual-fold cloth gripper (decision 031)

Copyright (c) Li Yiteng and Wu Zhiyong
Source: https://github.com/liyiteng/AM-ARM

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

----------------------------------------------------------------------
Modified files (Apache-2.0 section 4(b)), by the bimanual-fold project:
- am-arm200-{side}-cloth.urdf: generated by hardware/gripper/build.py from
  models/am-arm200-{side}/am-arm200-{side}.urdf. Changes: robot name; the
  Fixed_Jaw and Moving_Jaw links replaced by the cloth gripper (inertials,
  visual meshes and primitive collisions from its CAD); the gripper joint
  made prismatic; the gripper camera link and its joint removed.
- assets/{side}_cloth_Fixed_Jaw.STL: contains the upstream gripper body
  (OB_F_J7_Gripper.stp) cut below z = 35 mm, plus new parts.
- assets/{side}_cloth_Moving_Jaw.STL: new parts.
- The other assets are symlinks to the unmodified upstream meshes in
  models/am-arm200-{side}/assets.
"""


def write_variant(side: str, inertials: dict | None = None) -> list[Path]:
    d = variant_dir(side)
    (d / "assets").mkdir(parents=True, exist_ok=True)
    written = []
    p = variant_urdf_path(side)
    p.write_text(variant_urdf(side, inertials))
    written.append(p)
    for link in LINK_PARTS:
        q = d / "assets" / f"{side}_cloth_{link}.STL"
        write_binary_stl(q, combined_link_mesh(link))
        written.append(q)
    keep = {"Fixed_Jaw", "Moving_Jaw", "camera"}
    for src in sorted(am.asset_dir(side).glob("*.STL")):
        if src.stem.split("_", 1)[1] in keep:
            continue
        link = d / "assets" / src.name
        if link.is_symlink() or link.exists():
            link.unlink()
        os.symlink(os.path.relpath(src, link.parent), link)
        written.append(link)
    (d / "LICENSE").write_text((am.arm_dir(side) / "LICENSE").read_text())
    (d / "NOTICE").write_text(NOTICE.replace("{side}", side))
    written += [d / "LICENSE", d / "NOTICE"]
    return written


# ---------------------------------------------------------------------------
# Profiles and the rig variant manifest
# ---------------------------------------------------------------------------

TICKS_PER_M = 651.9 / (P.R_PITCH / 1000.0)


def grip_kp_n_per_m() -> float:
    return P.k("upper_x") * 1000.0


def gripper_force_cap_n() -> float:
    s = json.loads((REPO / "models" / "servos.json").read_text())
    return float(s["servos"]["STS3215"]["derived"]["capped_torque_N_m"]) / (P.R_PITCH / 1000.0)


# Connor, 7 Dec 2026 (answers 15 and 17; decision 049): "lower the gripper servo's torque limit so tip force tops out
# near 10 N". Taken as 10.0 N exactly: 0.125 N m on the 12.5 mm pinion (decision 031's force path: servo, pinion,
# rack, carriage, grip x-flexure, head, post, upper z-flexure, fingertips). A second cap below the variant's 1.765 N m
# (0.6 of stall, the bridge's cap, unchanged): in the profile the gripper's new `actuatorfrcrange` key (slide units,
# N), in the model the gripper joint's actuator force range (MuJoCo `actuatorfrcrange`), which clamps the force the
# actuator puts on the slide whatever its own forcerange. How the real servo is set to it (a torque-limit register
# or a per-joint cap in the bridge) is UNVERIFIED; Simulo's profile parser keeps only kp, forcerange and range per
# joint (robot-sim packages/robot-sim-bridge/src/realrobot/profileDefaults.ts at the lock), so Simulo ignores the key.
GRIPPER_TIP_FORCE_LIMIT_N = 10.0


def gripper_torque_limit_n_m() -> float:
    """The gripper servo's torque limit (N m) for GRIPPER_TIP_FORCE_LIMIT_N at the pads."""
    return GRIPPER_TIP_FORCE_LIMIT_N * P.R_PITCH / 1000.0


def variant_profile(side: str) -> dict:
    prof = json.loads(am.profile_path(side).read_text())
    prof["profileId"] = f"{prof['profileId']}-cloth"
    for j in prof["joints"]:
        if j["jointName"] == f"{side}_gripper":
            j["ticksPerRadian"] = round(TICKS_PER_M, 1)
            j["simJointRange"] = [0.0, round(Q_MAX, 4)]
    per = prof["actuatorConfig"].setdefault("perJoint", {})
    cap = round(gripper_force_cap_n(), 1)
    lim = GRIPPER_TIP_FORCE_LIMIT_N
    per[f"{side}_gripper"] = {"kp": round(grip_kp_n_per_m(), 1), "forcerange": [-cap, cap], "actuatorfrcrange": [-lim, lim]}
    return prof


def variant_manifest() -> dict:
    base = json.loads((REPO / "models" / "rig" / "rig.json").read_text())
    m = json.loads(json.dumps(base))
    m["status"] = ("Phase C design variant (decision 031): models/rig with the cloth gripper on both arms. Not used by "
                   "any recorded gate; Gate C's cloth checks are pending. Everything but the arms' gripper links, the "
                   "gripper joint and its profile entry is models/rig/rig.json's.")
    m["decision"] = "docs/decisions/031-cloth-gripper.md"
    m["generated_by"] = "python -m hardware.gripper.build"
    m["native_model"] = "models/rig-cloth/rig.xml"
    m["variant_of"] = {"path": "models/rig/rig.json", "sha256": _sha256(REPO / "models" / "rig" / "rig.json")}
    for r in m["robots"]:
        side = r["id"]
        r["urdf"] = f"models/am-arm200-{side}-cloth/am-arm200-{side}-cloth.urdf"
        r["meshDir"] = f"models/am-arm200-{side}-cloth/assets"
        r["servoProfile"] = f"models/profiles/am-arm200-{side}-cloth.profile.json"
        r["gripper"] = ("cloth gripper (decision 031): prismatic rack-and-pinion jaw, q = closing travel in m "
                        f"(0 = 48 mm open, {P.APERTURE / 1000:.3f} = pads touching, {Q_MAX:.3f} = closing command)")
        r["collision"] = "explicit primitive collisions in the URDF (<= 8 per gripper link); every other link as models/rig"
    m["contacts"]["exclude"] = [p for p in m["contacts"]["exclude"] if not any(s.endswith("_camera") for s in p)]
    return m


def _sha256(p: Path) -> str:
    import hashlib

    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_rig_variant() -> list[Path]:
    from tools import rig_model as rmod

    RIG_DIR.mkdir(parents=True, exist_ok=True)
    written = []
    for side in SIDES:
        p = variant_profile_path(side)
        p.write_text(json.dumps(variant_profile(side), indent=1) + "\n")
        written.append(p)
    man = variant_manifest()
    pj = RIG_DIR / "rig.json"
    pj.write_text(json.dumps(man, indent=1) + "\n")
    spec = rmod.compose(man)
    px = RIG_DIR / "rig.xml"
    px.write_text(rmod.to_xml(spec, man))
    return written + [pj, px]


# ---------------------------------------------------------------------------
# Native analysis composition (as training.kinematics.rig.compose_rig, with the variant arms)
# ---------------------------------------------------------------------------


def variant_arm_spec(side: str, jaw_q: float | None = None) -> mujoco.MjSpec:
    """The variant arm as training.kinematics.rig loads arms (Simulo's URDF boxes for mesh collisions).

    jaw_q locks the jaw for kinematic analysis: training.kinematics.collision (decision 006) computes
    trajectory levers for hinge joints only, so the slide is replaced by a hinge with zero range and the
    Moving_Jaw is placed at closing travel jaw_q (m). Geometry at that opening is exact; the jaw cannot move.
    """
    xml = variant_urdf_path(side).read_text()
    assets = read_variant_assets(side)
    bounds = {n: am.stl_bounds(d) for n, d in assets.items()}
    spec = mujoco.MjSpec.from_string(am.simulo_box_urdf(xml, bounds))
    if jaw_q is not None:
        j = spec.joint(f"{side}_gripper")
        j.type = mujoco.mjtJoint.mjJNT_HINGE
        j.axis = [0.0, -1.0, 0.0]
        j.range = [0.0, 0.0]
        body = spec.body(f"{side}_Moving_Jaw")
        body.pos = [body.pos[0] - jaw_q, body.pos[1], body.pos[2]]
    return spec


def compose_cloth_rig(arms, table: bool = True, jaw_q: float | None = 0.0):
    """training.kinematics.rig.Rig of variant arms (box colliders, table top at z = 0), jaw locked at jaw_q."""
    from training.kinematics import rig as krig

    parent = mujoco.MjSpec()
    parent.modelname = "bimanual_fold_cloth_analysis_rig"
    if table:
        hx, hy, hz = krig.TABLE_HALF_EXTENTS
        parent.worldbody.add_geom(name=krig.TABLE_GEOM, type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, hy, hz], pos=[0, 0, -hz])
    for a in arms:
        half = a.base_yaw / 2
        frame = parent.worldbody.add_frame(pos=list(a.base_pos), quat=[math.cos(half), 0, 0, math.sin(half)])
        parent.attach(variant_arm_spec(a.side, jaw_q), frame=frame, prefix=a.prefix)
    return krig.Rig(parent.compile(), tuple(arms), "box")


def actuated_variant_spec(side: str, prefix: str) -> mujoco.MjSpec:
    from tools.actuator_study import actuated_spec

    xml = variant_urdf_path(side).read_text()
    prof = json.loads(variant_profile_path(side).read_text())
    return actuated_spec(xml, read_variant_assets(side), prof["actuatorConfig"], prefix)
