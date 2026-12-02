"""The servo bodies inside the AM-ARM200 CAD meshes, and their mass against the datasheets.

The SolidWorks export gives every link the mass of its mesh volume at the
no-material default of 1 g/cm^3 (decision 003). The link meshes contain the
servo cases as separate closed shells, so each servo is in the CAD at the
mass of its case shells at 1 g/cm^3, far below its datasheet mass. This
module finds those shells and computes the shortfall that decision 003 adds
back to the rig URDFs.

Identification (CAD geometry, models/am-arm200-left/assets, metres):
- Case parts: a shell whose axis-aligned bounding box has both footprint
  dimensions of the servo's datasheet case (models/servos.json size_mm:
  STS3095 65 x 30 mm, STS3215 45.2 x 24.7 mm) to within TOL_MM. An STS3095
  case is one shell of 65 x 53.3 x 30 mm; an STS3215 case is three stacked
  shells of 45.2 x 24.7 mm footprint.
- Output shaft: the CAD's shaft shell, with the extents in SHAFT_EXTENTS_MM;
  its axis is the bounding-box axis of the long extent. Each case part
  belongs to the nearest shaft (bounding-box centres).
- Driven joint: the joint whose axis (native MuJoCo kinematics at q = 0)
  passes within AXIS_TOL_MM of the shaft's centroid, parallel to the shaft's
  symmetry axis to within AXIS_TOL_DEG.

Shortfall = datasheet mass - case-part volume x 1 g/cm^3. It is added to the
link that holds the case in the CAD, distributed like the case parts (the
case shells at the density that gives the datasheet mass).

Usage:
    python -m tools.servo_shells            # print the report
    python -m tools.servo_shells --write    # also write models/servo-shells.txt
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from tools.arm_model import (
    JOINTS,
    LINKS,
    MODELS_DIR,
    MassProperties,
    combine_inertials,
    mesh_mass_properties,
    read_assets,
    shell_ids,
    simulo_box_urdf,
    stl_bounds,
    stl_triangles,
    urdf_path,
)

REPORT_PATH = MODELS_DIR / "servo-shells.txt"
SERVOS_PATH = MODELS_DIR / "servos.json"
CAD_DENSITY_KG_M3 = 1000.0  # SolidWorks no-material default (tests/test_arm_models.py)
TOL_MM = 0.15
AXIS_TOL_MM = 1.0
AXIS_TOL_DEG = 1.0
# CAD shaft-shell extents (mm), an observation of these meshes, not a datasheet value.
SHAFT_EXTENTS_MM = {"STS3095": (22.6, 22.6, 25.3), "STS3215": (17.4, 17.4, 21.4)}
CAD_LINK_SIDE = "left"  # the right arm is a byte copy (decision 002)


@dataclass(eq=False)
class Shell:
    tris: np.ndarray
    extents_mm: np.ndarray
    center_mm: np.ndarray  # bounding-box centre, link frame
    mp: MassProperties


@dataclass
class Servo:
    link: str
    model: str
    case_parts: list[Shell]
    shaft: Shell
    shaft_axis: np.ndarray  # unit, link frame
    joint: str = ""
    joint_distance_mm: float = float("nan")
    joint_angle_deg: float = float("nan")
    on_joint_body: bool = False
    datasheet_mass_kg: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def case_volume_m3(self) -> float:
        return float(sum(p.mp.volume_m3 for p in self.case_parts))

    @property
    def cad_mass_kg(self) -> float:
        return self.case_volume_m3 * CAD_DENSITY_KG_M3

    @property
    def shortfall_kg(self) -> float:
        return self.datasheet_mass_kg - self.cad_mass_kg

    def addition(self) -> tuple[float, np.ndarray, np.ndarray]:
        """(mass, CoM, inertia about CoM) of the shortfall, spread over the case parts by volume."""
        parts = []
        for p in self.case_parts:
            m = self.shortfall_kg * p.mp.volume_m3 / self.case_volume_m3
            parts.append((m, p.mp.com, p.mp.inertia_per_kg * m))
        return combine_inertials(parts)


def servo_specs() -> dict[str, dict]:
    """{model: {"footprint_mm": (a, b), "mass_kg": m}} from models/servos.json."""
    d = json.loads(SERVOS_PATH.read_text())["servos"]
    out = {}
    for model, block in d.items():
        size = sorted(block["size_mm"]["value"], reverse=True)
        # The footprint is the two case dimensions every case part spans: STS3095 65 x 30
        # (48 is the height), STS3215 45.2 x 24.7 (35 is the height).
        out[model] = {
            "footprint_mm": (size[0], size[2]),
            "mass_kg": block["mass_g"]["value"] / 1000.0,
        }
    return out


def _shells(stl: bytes) -> list[Shell]:
    tris = stl_triangles(stl)
    lab = shell_ids(tris)
    out = []
    for i in np.unique(lab):
        t = tris[lab == i]
        p = t.reshape(-1, 3)
        try:
            mp = mesh_mass_properties(t)
        except ValueError:
            continue  # degenerate or inward-facing slivers (< 0.5 cm^3), not servo parts
        out.append(Shell(t, (p.max(0) - p.min(0)) * 1000, (p.max(0) + p.min(0)) / 2 * 1000, mp))
    return out


def _has(ext: np.ndarray, dims: tuple[float, ...]) -> bool:
    """True if the extents contain each of dims (a multiset match) to TOL_MM."""
    left = list(ext)
    for d in dims:
        k = int(np.argmin([abs(e - d) for e in left]))
        if abs(left[k] - d) > TOL_MM:
            return False
        left.pop(k)
    return True


def find_servos(urdf_xml: str | None = None, assets: dict[str, bytes] | None = None) -> list[Servo]:
    """Servos in a left-arm URDF and its meshes (default: the committed models/am-arm200-left).

    `assets` maps mesh basenames (left_<Link>.STL) to bytes. tools/build_arm_models.py passes
    robot-sim's bundled files; only the kinematics and meshes are used, never the inertials.
    """
    specs = servo_specs()
    if urdf_xml is None:
        urdf_xml, assets = urdf_path(CAD_LINK_SIDE).read_text(), read_assets(CAD_LINK_SIDE)
    assert assets is not None
    bounds = {n: stl_bounds(b) for n, b in assets.items()}
    model = mujoco.MjModel.from_xml_string(simulo_box_urdf(urdf_xml, bounds))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    p = f"{CAD_LINK_SIDE}_"
    jnt_parent = {}
    for jid, name in enumerate(JOINTS):
        child = int(model.jnt_bodyid[jid])
        jnt_parent[name] = (int(model.body_parentid[child]), child)
    servos: list[Servo] = []
    for link in LINKS:
        shells = _shells(assets[f"{p}{link}.STL"])
        bid = 0 if link == "Base" else mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, p + link)
        if bid < 0:
            continue  # the camera is fused into Fixed_Jaw and holds no servo
        r_link, t_link = data.xmat[bid].reshape(3, 3), data.xpos[bid]
        for name, spec in specs.items():
            shafts = [s for s in shells if _has(s.extents_mm, SHAFT_EXTENTS_MM[name])]
            cases = [s for s in shells if _has(s.extents_mm, spec["footprint_mm"]) and s not in shafts]
            if not shafts:
                assert not cases, (link, name)
                continue
            groups: list[list[Shell]] = [[] for _ in shafts]
            for c in cases:
                k = int(np.argmin([np.linalg.norm(c.center_mm - s.center_mm) for s in shafts]))
                groups[k].append(c)
            for shaft, parts in zip(shafts, groups):
                # Shaft axis: the bounding-box axis of the shaft's distinct (long) extent; the
                # shells are axis-aligned in their link frames.
                k = int(np.argmin(np.abs(shaft.extents_mm - SHAFT_EXTENTS_MM[name][2])))
                s = Servo(link, name, parts, shaft, np.eye(3)[k], datasheet_mass_kg=spec["mass_kg"])
                c_w = r_link @ shaft.mp.com + t_link
                a_w = r_link @ s.shaft_axis
                best = (np.inf, 0.0, "")
                for jid, jn in enumerate(JOINTS):
                    anchor, axis = data.xanchor[jid], data.xaxis[jid]
                    rel = c_w - anchor
                    dist = np.linalg.norm(rel - (rel @ axis) * axis) * 1000
                    ang = np.degrees(np.arccos(min(1.0, abs(float(a_w @ axis)))))
                    if dist < best[0]:
                        best = (dist, ang, jn)
                s.joint_distance_mm, s.joint_angle_deg, s.joint = best
                if best[0] > AXIS_TOL_MM or best[1] > AXIS_TOL_DEG:
                    s.joint = ""
                else:
                    s.on_joint_body = bid in jnt_parent[s.joint]
                servos.append(s)
    return servos


def link_additions(servos: list[Servo] | None = None) -> dict[str, tuple[float, np.ndarray, np.ndarray]]:
    """{link: (mass, CoM, inertia about CoM)} of the summed shortfall of the servos the CAD puts in it."""
    out: dict[str, list] = {}
    for s in find_servos() if servos is None else servos:
        out.setdefault(s.link, []).append(s.addition())
    return {k: combine_inertials(v) for k, v in out.items()}


def report() -> str:
    buf = io.StringIO()

    def w(line: str = "") -> None:
        buf.write(line + "\n")

    servos = find_servos()
    w("AM-ARM200 servo bodies in the CAD meshes vs datasheet masses (decision 003)")
    w("Generated by: python -m tools.servo_shells --write  (do not edit by hand)")
    w(f"Meshes: models/am-arm200-{CAD_LINK_SIDE}/assets; CAD density {CAD_DENSITY_KG_M3 / 1000:g} g/cm^3; MuJoCo {mujoco.mj_versionString()}")
    w()
    w("link            model    parts  case cm^3  CAD g  datasheet g  shortfall g  drives (axis offset mm, deg)   on that joint's bodies")
    for s in servos:
        w(
            f"{s.link:<15} {s.model:<8} {len(s.case_parts):>5}  {s.case_volume_m3 * 1e6:9.2f}  {s.cad_mass_kg * 1000:5.1f}"
            f"  {s.datasheet_mass_kg * 1000:11.1f}  {s.shortfall_kg * 1000:11.1f}  {s.joint or 'NONE':<16}"
            f"({s.joint_distance_mm:.2f}, {s.joint_angle_deg:.2f})   {'yes' if s.on_joint_body else 'NO'}"
        )
    w()
    total = sum(s.shortfall_kg for s in servos)
    moving = sum(s.shortfall_kg for s in servos if s.link != "Base")
    w(f"Servos: {len(servos)} ({sum(s.model == 'STS3095' for s in servos)} STS3095, {sum(s.model == 'STS3215' for s in servos)} STS3215)")
    w(f"Shortfall: {total * 1000:.1f} g in all, {moving * 1000:.1f} g on moving links (Base is fixed)")
    w()
    w("Shortfall added per link (mass g; CoM mm, link frame):")
    for link, (m, c, _) in link_additions(servos).items():
        w(f"   {link:<15} {m * 1000:7.1f}   ({c[0] * 1000:.1f}, {c[1] * 1000:.1f}, {c[2] * 1000:.1f})")
    for s in servos:
        if s.joint and not s.on_joint_body:
            w()
            w(
                f"Note: the {s.model} in {s.link} drives {s.joint}, but {s.link} is neither body of that joint, "
                f"so its shaft leaves the {s.joint} axis as soon as an intermediate joint turns. On the arm it must "
                "be mounted on a body of its joint; the CAD export put it in the wrong link. The model keeps the "
                "CAD assignment (decision 003; tools/joint_limit_sweep.py notes the overlaps this causes)."
            )
    return buf.getvalue()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Servo bodies in the CAD meshes vs datasheet masses.")
    ap.add_argument("--write", action="store_true", help=f"write {REPORT_PATH.relative_to(MODELS_DIR.parent)}")
    args = ap.parse_args(argv)
    text = report()
    sys.stdout.write(text)
    if args.write:
        REPORT_PATH.write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
