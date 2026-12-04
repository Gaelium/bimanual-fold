"""STEP/STL exports and every image of the gripper (renders, exploded view, assembly steps, turntable).

All images are rendered from the exported STL files, so what is shown is what
would be printed. Moving parts are drawn at a gap (pad to pad) in mm.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from build123d import export_step, export_stl

from tools.arm_model import stl_triangles

from . import params as P
from . import parts as G
from .render import MeshItem, View, build_scene, render, save_png, turntable

GRIPPER_DIR = Path(__file__).resolve().parents[1]
STEP_DIR = GRIPPER_DIR / "step"
STL_DIR = GRIPPER_DIR / "stl"
RENDER_DIR = GRIPPER_DIR / "renders"
STL_TOL_MM = 0.03
STL_ANG_TOL = 0.15

COLOURS = {
    "base": (0.78, 0.78, 0.80, 1.0),
    "deck": (0.36, 0.55, 0.78, 1.0),
    "lower_finger": (0.93, 0.55, 0.20, 1.0),
    "lower_pad": (0.15, 0.15, 0.17, 1.0),
    "pinion": (0.85, 0.75, 0.25, 1.0),
    "carriage": (0.30, 0.66, 0.50, 1.0),
    "upper_finger": (0.80, 0.35, 0.35, 1.0),
    "carrier": (0.55, 0.45, 0.75, 1.0),
    "upper_pad": (0.15, 0.15, 0.17, 1.0),
    "carrier_sensor": (0.55, 0.45, 0.75, 1.0),
}
EXPLODE_MM = {
    "base": (0, 0, -25), "pinion": (0, -30, -10), "deck": (0, 0, 0), "lower_finger": (-25, 0, 25),
    "lower_pad": (-10, 0, 25), "carriage": (0, 0, 15), "upper_finger": (25, 0, 45), "carrier": (40, 0, 45),
    "upper_pad": (25, 0, 45),
}
BASE_PARTS = [p.name for p in G.PARTS if not p.optional]
STEP_TIMESTAMP = "2026-12-04T00:00:00"  # fixed FILE_NAME time stamp, so a rebuild reproduces the committed STEP bytes


def normalize_step_header(text: str) -> str:
    """Replace the FILE_NAME time stamp OpenCascade writes (the export's wall-clock time) with STEP_TIMESTAMP."""
    import re

    out, n = re.subn(r"(FILE_NAME\('[^']*',)'[^']*'", rf"\1'{STEP_TIMESTAMP}'", text, count=1)
    if n != 1:
        raise ValueError("no FILE_NAME header in the STEP text")
    return out


def export_parts() -> dict[str, dict]:
    """Write STEP and STL of every part (in F, mm, moving parts at gap 0). Returns per-part file info.

    No assembly STEP is written (5 MB of duplicate geometry): every part STEP is already in the assembly frame F."""
    STEP_DIR.mkdir(parents=True, exist_ok=True)
    STL_DIR.mkdir(parents=True, exist_ok=True)
    info: dict[str, dict] = {}
    for sp in G.PARTS:
        shape = G.built(sp.name)
        step = STEP_DIR / f"{sp.name}.step"
        stl = STL_DIR / f"{sp.name}.stl"
        export_step(shape, str(step))
        step.write_bytes(normalize_step_header(step.read_bytes().decode("latin-1")).encode("latin-1"))
        export_stl(shape, str(stl), tolerance=STL_TOL_MM, angular_tolerance=STL_ANG_TOL)
        info[sp.name] = {"step": step, "stl": stl}
    return info


def tris_m(name: str) -> np.ndarray:
    """Exported STL of a part as triangles in metres (frame F)."""
    return stl_triangles((STL_DIR / f"{name}.stl").read_bytes()) / 1000.0


def _placed_tris(name: str, gap: float) -> np.ndarray:
    t = tris_m(name)
    if name == "pinion":
        ang = gap / P.R_PITCH
        c, s = math.cos(ang), math.sin(ang)
        r = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        o = np.array([P.SERVO_AXIS_X, 0, P.SERVO_AXIS_Z]) / 1000
        return (t - o) @ r.T + o
    if G.spec(name).moves:
        return t + np.array([gap / 1000, 0, 0])
    return t


# F is drawn with the fingertips pointing down (approach axis -z in the image), as on the arm over the table.
_F_TO_VIEW = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])


def assembly_items(gap: float = 0.0, names=None, explode: float = 0.0) -> list[MeshItem]:
    items = []
    for n in names or BASE_PARTS:
        t = _placed_tris(n, gap)
        if explode:
            t = t + np.array(EXPLODE_MM.get(n, (0, 0, 0))) * explode / 1000
        items.append(MeshItem(n, t @ _F_TO_VIEW.T, COLOURS[n]))
    return items


ISO = View(azimuth=135, elevation=-25, distance=0.22, lookat=(0.0, 0.0, -0.055))


def render_all(size=(1280, 960)) -> list[Path]:
    RENDER_DIR.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    # each part, alone, as exported
    for sp in G.PARTS:
        t = tris_m(sp.name) @ _F_TO_VIEW.T
        c = (t.reshape(-1, 3).min(0) + t.reshape(-1, 3).max(0)) / 2
        ext = float(np.max(t.reshape(-1, 3).max(0) - t.reshape(-1, 3).min(0)))
        model = build_scene([MeshItem(sp.name, t, COLOURS[sp.name])])
        img = render(model, View(135, -30, max(0.06, 2.2 * ext), tuple(c)), size)
        p = RENDER_DIR / f"part_{sp.name}.png"
        save_png(img, p, f"{sp.name} ({sp.material}) - print: {sp.print_note[:90]}")
        out.append(p)
    # assemblies
    for gap, tag in ((0.0, "closed"), (24.0, "half"), (P.APERTURE, "open")):
        model = build_scene(assembly_items(gap))
        p = RENDER_DIR / f"assembly_{tag}.png"
        save_png(render(model, ISO, size), p, f"cloth gripper, gap {gap:.0f} mm (pads); tips down")
        out.append(p)
    model = build_scene(assembly_items(24.0))
    p = RENDER_DIR / "assembly_side.png"
    save_png(render(model, View(90, 0, 0.22, (0.0, 0.0, -0.055)), size, ortho=False), p,
             "side view (looking along -y): wedge lower finger left, upper finger and carriage right")
    out.append(p)
    model = build_scene(assembly_items(24.0, explode=1.0))
    p = RENDER_DIR / "exploded.png"
    save_png(render(model, View(135, -20, 0.32, (0.0, 0.0, -0.06)), size), p, "exploded view")
    out.append(p)
    # assembly steps
    steps = [
        (["base"], "1. Servo in the upstream body (as upstream); body on the wrist-roll horn"),
        (["base", "pinion"], "2. Pinion on the gripper horn: 2 x M3x20 through the counterbores"),
        (["base", "pinion", "deck"], "3. Deck on the body: 3 x M3x12 into the pilots"),
        (["base", "pinion", "deck", "lower_finger", "lower_pad"], "4. Lower pad into its dovetail; lower finger to the tower: 2 x M3x12 + nuts"),
        (["base", "pinion", "deck", "lower_finger", "lower_pad", "carriage"], "5. Carriage slid onto the deck edges from +x; rack meshes the pinion"),
        (BASE_PARTS, "6. Nuts in the bridge; upper finger: 2 x M3x8; carrier and pad slid in along y"),
    ]
    for i, (names, cap) in enumerate(steps, 1):
        model = build_scene(assembly_items(P.APERTURE if i >= 5 else 0.0, names=names))
        p = RENDER_DIR / f"assembly_step{i}.png"
        save_png(render(model, ISO, size), p, cap)
        out.append(p)
    return out


def turntable_clip(path: Path, frames: int = 120) -> int:
    model = build_scene(assembly_items(24.0))
    return turntable(model, View(0, -20, 0.24, (0.0, 0.0, -0.055)), path, frames=frames,
                     caption="bimanual-fold cloth gripper (decision 031), CAD turntable, gap 24 mm")
