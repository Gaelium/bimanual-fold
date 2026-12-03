"""Placement drawing and 1:1 printable template from models/rig/placement.json (decision 007).

Outputs (hardware/template/):
- placement-drawing.svg / .pdf: one A3 landscape sheet at a reduced scale,
  dimensioned in mm: base positions and yaws, base separation, the nominal
  shirt and Tier-1 zone, base footprints with mounting holes, and the camera
  platform's table footprint from models/rig/camera.json (decision 008; while
  that file is absent, placement.json's placeholder keep-out).
- placement-template-letter.pdf / -a4.pdf: the same content at 1:1, tiled
  over US Letter or A4 pages. Page 1 is an assembly map. Every page has a
  label, its neighbours, a 100 mm scale-check bar, world-fixed registration
  crosses every 100 mm, a cut line on its left and top edges and an overlap
  band on its right and bottom edges.

All drawing happens in table millimetres in the zone frame (x right, y away
from the arms). Template pages map 1 data unit to 1 mm of paper exactly: the
axes fill the page and their limits are the page size in mm.

Usage:
    python -m training.studies.placement.drawing            # write hardware/template/*
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle  # noqa: E402

from tools.arm_model import REPO_ROOT  # noqa: E402

PLACEMENT_PATH = REPO_ROOT / "models" / "rig" / "placement.json"
CAMERA_PATH = REPO_ROOT / "models" / "rig" / "camera.json"
OUT_DIR = REPO_ROOT / "hardware" / "template"
MM_PER_IN = 25.4
PAGES = {"letter": (215.9, 279.4), "a4": (210.0, 297.0)}  # portrait (w, h) mm
MARGIN_MM = 10.0  # unprinted border allowed for every page edge (most printers need <= 6.35 mm)
OVERLAP_MM = 20.0
CROSS_PITCH_MM = 100.0
SCALE_BAR_MM = 100.0
CONTENT_PAD_MM = 30.0
COLORS = {"shirt": "#1f5fbf", "zone": "#1f5fbf", "base": "#111111", "x": "#c62828", "y": "#2e7d32", "cam": "#8e5a00", "grid": "#9e9e9e"}

matplotlib.rcParams.update({"svg.hashsalt": "bimanual-fold-placement", "svg.fonttype": "none", "pdf.compression": 6, "path.simplify": False})
_META = {"Creator": "bimanual-fold training.studies.placement.drawing", "CreationDate": None, "Producer": None}
_SVG_META = {"Creator": "bimanual-fold training.studies.placement.drawing", "Date": None}


@dataclass(frozen=True)
class Layout:
    """Everything the drawings need, in mm, zone frame."""

    data: dict
    bases: dict[str, dict]  # side -> {"xy", "yaw", "contact", "hull", "holes": [(xy, d)], "pan"}
    shirt: np.ndarray
    zone: np.ndarray
    target: np.ndarray
    camera: np.ndarray
    status: str
    tag: str  # short id printed on every page
    camera_label: str = "CAMERA PLATFORM\nKEEP-OUT\nPLACEHOLDER\n(spec 5.5 sets it)"
    post: np.ndarray | None = None  # the platform post's square (mm), when camera.json gives it

    @property
    def provisional(self) -> bool:
        return self.status.upper().startswith("PROVISIONAL")

    def content_bounds(self) -> tuple[float, float, float, float]:
        pts = [self.zone, self.camera, self.shirt] + [b["hull"] for b in self.bases.values()]
        a = np.vstack(pts)
        return (float(a[:, 0].min()) - CONTENT_PAD_MM, float(a[:, 0].max()) + CONTENT_PAD_MM,
                float(a[:, 1].min()) - CONTENT_PAD_MM, float(a[:, 1].max()) + CONTENT_PAD_MM)


def zone_label(data: dict) -> str:
    """The Tier-1 zone of a placement.json, as printed: position and yaw ranges (decision 020: +-2 cm, +-7.5 deg)."""
    z = data["zone"]
    return f"±{z['position_range_m'] * 100:g} cm and ±{z['yaw_range_deg']:g}°"


def gate_lines(data: dict) -> list[str]:
    """Gate A reachability as printed on the drawing: the verdict under its reading, then the top-down-only line."""
    g = data["gate_a_reachability"]
    if "policy" not in g:  # placement.json schema 1 (before decision 020): top-down only
        return [f"Gate A reachability (top-down, spec wording): {g['verdict']}. Worst item {g['worst_item']}: "
                f"{g['worst_fraction'] * 100:.1f}% of the 375 zone samples.", ""]
    td = g["top_down_only"]
    worst = (f"every fold keypoint and the hem fold on all {g['samples']} zone samples" if g["worst_fraction"] >= 1.0 else
             f"worst item {g['worst_item']}: {g['worst_fraction'] * 100:.1f}% of the {g['samples']} zone samples")
    return [
        f"Gate A reachability (decision 020: top-down or pinches tilted down to 45°, hem fold with both arms at once; "
        f"exact IK): {g['verdict']}, {worst}.",
        f"With top-down only (spec 5's words): {td['verdict']}, worst item {td['worst_item']} "
        f"{td['worst_fraction'] * 100:.1f}% (information).",
    ]


def _tf(pts: np.ndarray, xy: np.ndarray, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.atleast_2d(pts) @ np.array([[c, -s], [s, c]]).T + xy


def load_layout(path: Path = PLACEMENT_PATH, camera_path: Path | None = CAMERA_PATH) -> Layout:
    """Layout from placement.json; the camera platform's footprint from camera.json when it exists (decision 008)."""
    raw = path.read_bytes()
    d = json.loads(raw)
    fp = d["base_footprint"]
    bases = {}
    for side, a in d["arms"].items():
        xy = np.array(a["base_xy"]) * 1000.0
        yaw = math.radians(a["base_yaw_deg"])
        bases[side] = {
            "xy": xy,
            "yaw": yaw,
            "contact": _tf(np.array(fp["contact_outline"]) * 1000.0, xy, yaw),
            "hull": _tf(np.array(fp["plan_hull"]) * 1000.0, xy, yaw),
            "holes": [(_tf(np.array(h["centre"]) * 1000.0, xy, yaw)[0], h["diameter"] * 1000.0) for h in fp["mounting_holes"]],
        }
    tag = f"{d.get('run_id') or 'unrecorded'} · placement.json sha256 {hashlib.sha256(raw).hexdigest()[:12]}"
    camera = np.array(d["camera_keepout_placeholder"]["polygon"]) * 1000.0
    status = d["status"]
    extra = {}
    if camera_path is not None and Path(camera_path).exists():
        craw = Path(camera_path).read_bytes()
        c = json.loads(craw)
        k = c["platform_keepout"]
        camera = np.array(k["table_footprint"]) * 1000.0
        post = next(b for b in k["boxes"] if b["name"] == "post")
        px, py = np.array(post["centre_m"][:2]) * 1000.0
        hx, hy = np.array(post["half_size_m"][:2]) * 1000.0
        extra = {
            "camera_label": "CAMERA PLATFORM\nFOOTPRINT\n(decision 008):\nthe stand's post and\nbase go here, nothing else",
            "post": np.array([[px - hx, py - hy], [px + hx, py - hy], [px + hx, py + hy], [px - hx, py + hy]]),
        }
        tag += f" · camera.json {c.get('run_id') or 'unrecorded'} sha256 {hashlib.sha256(craw).hexdigest()[:12]}"
        # placement.json's status still says its keep-out is a placeholder; camera.json now sets the footprint.
        sentences = re.split(r"(?<=\.)\s+", status)
        status = " ".join(x for x in sentences if "placeholder" not in x.lower())
        status += " Camera platform footprint: models/rig/camera.json (decision 008)."
    return Layout(
        d, bases,
        np.array(d["shirt"]["nominal_outline"]) * 1000.0,
        np.array(d["zone"]["footprint_hull"]) * 1000.0,
        np.array(d["shirt"]["target_rect_polygon"]) * 1000.0,
        camera,
        status, tag, **extra,
    )


def camera_line(L: Layout) -> str:
    """The camera platform as the drawing's title block prints it (decision 008)."""
    fp = L.camera
    px, py = L.post.mean(axis=0)
    return (f"Camera platform (decision 008): hatched = table footprint x {fp[:, 0].min():+.0f} to {fp[:, 0].max():+.0f}, "
            f"y {fp[:, 1].min():+.0f} to {fp[:, 1].max():+.0f} mm, clear of both arms' reach with the stock gripper jaws "
            "(Phase C's new jaws: re-check); white square = the post "
            f"(centre {px:+.0f}, {py:+.0f} mm). The ZED Mini hangs from a boom above the shirt; its pose is in "
            "models/rig/camera.json.")


# ---------------------------------------------------------------------------
# Content (shared by the drawing and the template)
# ---------------------------------------------------------------------------


def _arrow(ax, p0, p1, color, lw, scale=1.0, label=None, fs=6, z=5):
    ax.add_patch(FancyArrowPatch(tuple(p0), tuple(p1), arrowstyle=f"-|>,head_length={4 * scale},head_width={2 * scale}",
                                 color=color, lw=lw, mutation_scale=1.0, zorder=z, shrinkA=0, shrinkB=0))
    if label:
        d = np.asarray(p1) - np.asarray(p0)
        d = d / max(np.linalg.norm(d), 1e-9)
        ax.text(*(np.asarray(p1) + d * 6 * scale), label, color=color, fontsize=fs, ha="center", va="center", zorder=z)


def draw_content(ax, L: Layout, *, lw: float = 1.0, fs: float = 7.0, crosses: bool = True, labels: bool = True) -> None:
    """Draw the layout in world mm onto `ax` (lw and fs scale line widths and font sizes)."""
    if crosses:
        x0, x1, y0, y1 = L.content_bounds()
        for x in np.arange(math.floor(x0 / CROSS_PITCH_MM) * CROSS_PITCH_MM, x1 + 1, CROSS_PITCH_MM):
            for y in np.arange(math.floor(y0 / CROSS_PITCH_MM) * CROSS_PITCH_MM, y1 + 1, CROSS_PITCH_MM):
                ax.plot([x - 5, x + 5], [y, y], color=COLORS["grid"], lw=0.4 * lw, zorder=1)
                ax.plot([x, x], [y - 5, y + 5], color=COLORS["grid"], lw=0.4 * lw, zorder=1)
                if labels:
                    ax.text(x + 1.5, y + 1.5, f"{x:+.0f},{y:+.0f}", color=COLORS["grid"], fontsize=fs * 0.55, zorder=1)
    # Camera platform footprint (camera.json, decision 008) or, before the camera study, the placeholder keep-out.
    ax.add_patch(Polygon(L.camera, closed=True, fill=False, hatch="///", ec=COLORS["cam"], lw=0.8 * lw, zorder=2))
    if L.post is not None:
        ax.add_patch(Polygon(L.post, closed=True, fill=True, fc="white", ec=COLORS["cam"], lw=1.0 * lw, zorder=2.5))
    if labels:
        c = L.camera.mean(axis=0)
        ax.text(c[0], c[1], L.camera_label, color=COLORS["cam"],
                fontsize=fs, ha="center", va="center", zorder=3, bbox=dict(fc="white", ec="none", pad=1.0))
    # Shirt: zone hull, nominal outline, target rectangle, centre and position square.
    ax.add_patch(Polygon(L.zone, closed=True, fill=False, ec=COLORS["zone"], lw=0.8 * lw, ls=(0, (6, 3)), zorder=3))
    ax.add_patch(Polygon(L.shirt, closed=True, fill=True, fc="#e3edf9", ec=COLORS["shirt"], lw=1.4 * lw, zorder=3))
    ax.add_patch(Polygon(L.target, closed=True, fill=False, ec=COLORS["shirt"], lw=0.6 * lw, ls=":", zorder=4))
    pr = L.data["zone"]["position_range_m"] * 1000.0
    ax.add_patch(Rectangle((-pr, -pr), 2 * pr, 2 * pr, fill=False, ec=COLORS["shirt"], lw=0.6 * lw, ls="--", zorder=4))
    ax.plot([-12, 12], [0, 0], color=COLORS["shirt"], lw=0.8 * lw, zorder=5)
    ax.plot([0, 0], [-12, 12], color=COLORS["shirt"], lw=0.8 * lw, zorder=5)
    yaw = math.radians(L.data["shirt"]["nominal_pose"]["yaw_deg"])
    collar = np.array([-math.sin(yaw), math.cos(yaw)])
    _arrow(ax, (0, 0), collar * 120, COLORS["shirt"], 1.0 * lw, label="collar" if labels else None, fs=fs)
    if labels:
        zb = L.zone[:, 1].min()
        ax.text(0, zb - 8, f"Tier-1 zone (dashed): every shirt pose, {zone_label(L.data)}, sizes ×0.9–1.1", color=COLORS["zone"],
                fontsize=fs, ha="center", va="top", zorder=5)
        ax.text(pr + 3, -pr - 3, f"shirt centre stays in this ±{pr:g} mm square", color=COLORS["shirt"], fontsize=fs * 0.8,
                va="top", zorder=5)
        ax.text(0, -40, "SHIRT CENTRE", color=COLORS["shirt"], fontsize=fs, ha="center", va="center", zorder=5,
                bbox=dict(fc="#e3edf9", ec="none", pad=0.5))
    # Bases.
    for side, b in L.bases.items():
        ax.add_patch(Polygon(b["hull"], closed=True, fill=False, ec=COLORS["base"], lw=0.6 * lw, ls=(0, (3, 2)), zorder=6))
        ax.add_patch(Polygon(b["contact"], closed=True, fill=True, fc="#f2f2f2", ec=COLORS["base"], lw=1.2 * lw, zorder=6))
        for c, dia in b["holes"]:
            ax.add_patch(Circle(tuple(c), dia / 2, fill=False, ec=COLORS["base"], lw=0.8 * lw, zorder=7))
            ax.plot([c[0] - dia, c[0] + dia], [c[1], c[1]], color=COLORS["base"], lw=0.4 * lw, zorder=7)
            ax.plot([c[0], c[0]], [c[1] - dia, c[1] + dia], color=COLORS["base"], lw=0.4 * lw, zorder=7)
        p = b["xy"]
        ex = _tf(np.array([[1.0, 0.0]]), np.zeros(2), b["yaw"])[0]
        ey = _tf(np.array([[0.0, 1.0]]), np.zeros(2), b["yaw"])[0]
        _arrow(ax, p, p + 55 * ex, COLORS["x"], 1.0 * lw, label="x" if labels else None, fs=fs)
        _arrow(ax, p, p + 55 * ey, COLORS["y"], 1.0 * lw, label="y" if labels else None, fs=fs)
        _arrow(ax, p, p - 95 * ey, COLORS["base"], 0.7 * lw)
        ax.add_patch(Circle(tuple(p), 2.0, fill=False, ec=COLORS["base"], lw=0.8 * lw, zorder=8))
        if labels:
            q = p - 110 * ey
            ax.text(*q, "arm faces here\nat q = 0 (−y)", color=COLORS["base"], fontsize=fs * 0.75, ha="center", va="center",
                    zorder=8, rotation=0)
            t = p + 30 * ey - 30 * ex
            a = L.data["arms"][side]
            ax.text(*b["hull"].mean(axis=0), f"{side.upper()} ARM BASE",
                    fontsize=fs * 1.1, ha="center", va="center", zorder=9, fontweight="bold",
                    bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.8))
            ax.text(*(t + np.array([0.0, -32.0])), f"pan axis x {a['base_xy'][0] * 1000:+.0f}, y {a['base_xy'][1] * 1000:+.0f} mm\nyaw {a['base_yaw_deg']:+.1f}°",
                    fontsize=fs * 0.75, ha="center", va="center", zorder=9, bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.8))


# ---------------------------------------------------------------------------
# Dimensioned drawing
# ---------------------------------------------------------------------------


def _dim(ax, p, q, off, text, fs, axis=None, color="#333333", lw=0.5):
    """Linear dimension from p to q, offset perpendicular by `off` (mm, world). axis='x'/'y' projects."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    if axis == "x":
        q2 = np.array([q[0], p[1]])
        n = np.array([0.0, 1.0])
    elif axis == "y":
        q2 = np.array([p[0], q[1]])
        n = np.array([1.0, 0.0])
    else:
        q2 = q
        d = (q - p) / max(np.linalg.norm(q - p), 1e-9)
        n = np.array([-d[1], d[0]])
    a, b = p + off * n, q2 + off * n
    ax.plot([p[0], a[0]], [p[1], a[1]], color=color, lw=lw * 0.6)
    ax.plot([q[0], b[0]], [q[1], b[1]], color=color, lw=lw * 0.6)
    ax.add_patch(FancyArrowPatch(tuple(a), tuple(b), arrowstyle="<|-|>,head_length=6,head_width=2", color=color, lw=lw,
                                 mutation_scale=1.0, shrinkA=0, shrinkB=0))
    m = (a + b) / 2
    ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    if ang > 90 or ang < -90:
        ang += 180
    ax.text(*(m + n * 6 * np.sign(off if off else 1)), text, fontsize=fs, ha="center", va="center", rotation=ang, color=color,
            bbox=dict(fc="white", ec="none", pad=0.3))


DRAWING_SCALES = (4, 5, 6, 8, 10, 12, 15, 20)
DIM_PAD_MM = 170.0  # room around the content for dimension lines (table mm)


def make_drawing(L: Layout, out_svg: Path, out_pdf: Path) -> float:
    """A3 landscape dimensioned drawing (drawing area on the left, title block on the right). Returns N of 1:N."""
    import textwrap

    pw, ph = 420.0, 297.0
    area_w, area_h = 300.0, 277.0
    cx0, cx1, cy0, cy1 = L.content_bounds()
    x0, x1, y0, y1 = cx0 - DIM_PAD_MM, cx1 + DIM_PAD_MM, cy0 - DIM_PAD_MM, cy1 + DIM_PAD_MM
    need = max((x1 - x0) / area_w, (y1 - y0) / area_h)
    scale = float(next((k for k in DRAWING_SCALES if k >= need), math.ceil(need)))
    fig = plt.figure(figsize=(pw / MM_PER_IN, ph / MM_PER_IN))
    # Axes covering the whole drawing area at exactly 1:scale, centred on the content.
    mx, my = (cx0 + cx1) / 2, (cy0 + cy1) / 2
    ax = fig.add_axes([10 / pw, 10 / ph, area_w / pw, area_h / ph])
    ax.set_xlim(mx - area_w * scale / 2, mx + area_w * scale / 2)
    ax.set_ylim(my - area_h * scale / 2, my + area_h * scale / 2)
    ax.set_autoscale_on(False)
    ax.axis("off")
    fs = 5.5
    draw_content(ax, L, lw=0.6, fs=fs, crosses=False)
    left, right = L.bases["left"], L.bases["right"]
    lo_y = min(cy0, left["xy"][1], right["xy"][1])
    # Base pan axes from the shirt centre: x below everything, y outside each base.
    _dim(ax, (0, 0), left["xy"], (lo_y - 40) - 0.0, f"x {left['xy'][0]:+.0f}", fs, axis="x")
    _dim(ax, (0, 0), right["xy"], (lo_y - 80) - 0.0, f"x {right['xy'][0]:+.0f}", fs, axis="x")
    _dim(ax, (0, 0), left["xy"], (cx0 - 40) - 0.0, f"y {left['xy'][1]:+.0f}", fs, axis="y")
    _dim(ax, (0, 0), right["xy"], (cx1 + 40) - 0.0, f"y {right['xy'][1]:+.0f}", fs, axis="y")
    sep_v = right["xy"] - left["xy"]
    sep = float(np.linalg.norm(sep_v))
    nrm = np.array([-sep_v[1], sep_v[0]]) / max(sep, 1e-9)
    mid = (left["xy"] + right["xy"]) / 2
    off = -120.0 if float(nrm @ (-mid)) > 0 else 120.0  # away from the shirt centre
    _dim(ax, left["xy"], right["xy"], off, f"{sep:.0f} pan axis to pan axis", fs)
    zx0, zx1, zy0, zy1 = L.zone[:, 0].min(), L.zone[:, 0].max(), L.zone[:, 1].min(), L.zone[:, 1].max()
    # Just above the zone (the camera platform's footprint, further up, would stretch the extension lines).
    _dim(ax, (zx0, zy1), (zx1, zy1), 40.0, f"Tier-1 zone {zx1 - zx0:.0f}", fs, axis="x", color=COLORS["zone"])
    _dim(ax, (zx1, zy0), (zx1, zy1), (cx1 + 110) - zx1, f"zone {zy1 - zy0:.0f}", fs, axis="y", color=COLORS["zone"])
    # Flat span along the shirt's own axes (the nominal shirt may be turned in the canonical frame).
    yaw = math.radians(L.data["shirt"]["nominal_pose"]["yaw_deg"])
    local = _tf(L.shirt, np.zeros(2), -yaw)
    lx0, lx1, ly0, ly1 = local[:, 0].min(), local[:, 0].max(), local[:, 1].min(), local[:, 1].max()
    c00, c10, c01 = (_tf(np.array([[x, y]]), np.zeros(2), yaw)[0] for x, y in ((lx0, ly0), (lx1, ly0), (lx0, ly1)))
    _dim(ax, c00, c10, -22, f"flat span {lx1 - lx0:.0f}", fs * 0.9, color=COLORS["shirt"])
    _dim(ax, c00, c01, 22, f"flat length {ly1 - ly0:.0f}", fs * 0.9, color=COLORS["shirt"])
    # Title block.
    d = L.data
    sh = d["shirt"]
    holes = d["base_footprint"]["mounting_holes"]
    para = [
        ("ARM PLACEMENT · bimanual-fold", 10, "bold"),
        (f"Scale 1:{scale:.0f} on A3 · dimensions in mm", 6.5, None),
        (L.status, 5.6, "bold" if L.provisional else None),
        ("Frame: " + d["frame"], 5.4, None),
        (f"Left base: pan axis ({left['xy'][0]:+.0f}, {left['xy'][1]:+.0f}) mm, yaw {d['arms']['left']['base_yaw_deg']:+.1f}°. "
         f"Right base: pan axis ({right['xy'][0]:+.0f}, {right['xy'][1]:+.0f}) mm, yaw {d['arms']['right']['base_yaw_deg']:+.1f}°. "
         "Yaw = base x axis from table +x, counter-clockwise positive. "
         f"Separation {sep:.0f} mm.", 5.8, None),
        (f"Shirt: {sh['size_candidate']} ({sh['source_row']}), flat span {sh['flat_span_m'][0] * 1000:.0f} × "
         f"{sh['flat_span_m'][1] * 1000:.0f} mm at ×1.0, sizes ×0.9–1.1. Collar: {sh['collar']}. Dotted: folded target. "
         f"Dashed square: where the shirt centre may be (±{d['zone']['position_range_m'] * 1000:g} mm). "
         f"Tier-1 zone: {zone_label(d)} (decision 020).", 5.6, None),
        ("Base outlines: solid = bottom face (touches the table); dashed = plan view of the whole base. "
         f"Mounting holes: {len(holes)} × Ø{holes[0]['diameter'] * 1000:.1f} mm through the bottom plate, measured from the base STL "
         "(fastener size UNVERIFIED). In the base frame (mm): "
         + ", ".join(f"({h['centre'][0] * 1000:+.1f}, {h['centre'][1] * 1000:+.1f})" for h in holes) + ".", 5.4, None),
        (gate_lines(d)[0], 6.2, "bold"),
        (gate_lines(d)[1], 5.6, None),
        *([(camera_line(L), 5.6, None)] if L.post is not None else []),
        ("Source: models/rig/placement.json" + (" and camera.json" if L.post is not None else "") + " · " + L.tag, 5.0, None),
    ]
    tx, y = 10 + area_w + 6, ph - 12
    width_chars = 78
    for text, size, weight in para:
        wrapped = textwrap.wrap(text, int(width_chars * 5.6 / size)) or [""]
        for line in wrapped:
            fig.text(tx / pw, y / ph, line, fontsize=size, fontweight=weight or "normal", va="top", ha="left")
            y -= size * 0.42
        y -= 2.5
    bar_mm = 200.0
    bx, by = tx, 14
    fig.add_artist(Rectangle((bx / pw, by / ph), bar_mm / scale / pw, 1.2 / ph, transform=fig.transFigure, fc="black"))
    fig.text((bx + bar_mm / scale + 2) / pw, (by + 0.6) / ph, f"{bar_mm:.0f} mm on the table at 1:{scale:.0f}", fontsize=5.5, va="center")
    fig.savefig(out_svg, format="svg", metadata=_SVG_META)
    fig.savefig(out_pdf, format="pdf", metadata=_META)
    plt.close(fig)
    return scale


# ---------------------------------------------------------------------------
# Tiled 1:1 template
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Tiling:
    page_w: float
    page_h: float
    nx: int
    ny: int
    x0: float  # world x at the left printable edge of column 0
    ytop: float  # world y at the top printable edge of row 0

    @property
    def pw(self) -> float:
        return self.page_w - 2 * MARGIN_MM

    @property
    def ph(self) -> float:
        return self.page_h - 2 * MARGIN_MM

    @property
    def step_x(self) -> float:
        return self.pw - OVERLAP_MM

    @property
    def step_y(self) -> float:
        return self.ph - OVERLAP_MM

    def page_origin(self, r: int, c: int) -> tuple[float, float]:
        """World (x, y) of the page's bottom-left paper corner."""
        return self.x0 + c * self.step_x - MARGIN_MM, self.ytop - r * self.step_y - self.ph - MARGIN_MM


def tiling(L: Layout, paper: str) -> Tiling:
    """Portrait or landscape, whichever needs fewer pages; content centred in the tiled area."""
    x0, x1, y0, y1 = L.content_bounds()
    best = None
    for w, h in (PAGES[paper], PAGES[paper][::-1]):
        sx, sy = w - 2 * MARGIN_MM - OVERLAP_MM, h - 2 * MARGIN_MM - OVERLAP_MM
        nx = max(1, math.ceil((x1 - x0 - OVERLAP_MM) / sx))
        ny = max(1, math.ceil((y1 - y0 - OVERLAP_MM) / sy))
        if best is None or nx * ny < best[0]:
            tot_w, tot_h = nx * sx + OVERLAP_MM, ny * sy + OVERLAP_MM
            best = (nx * ny, Tiling(w, h, nx, ny, (x0 + x1) / 2 - tot_w / 2, (y0 + y1) / 2 + tot_h / 2))
    return best[1]


SCALE_BOX_MM = (-3.0, -9.0, SCALE_BAR_MM + 6.0, 19.0)  # white box behind the bar: x, y, w, h relative to the bar's (x, y)
SCALE_BOX_GAP_MM = 3.0  # page text keeps at least this much clear of the box


def _scale_bar(ax, x, y, gid: str | None = None) -> None:
    """100 mm bar with 10 mm ticks at page position (x, y) mm; one label centred under each tick."""
    bx, by, bw, bh = SCALE_BOX_MM
    ax.add_patch(Rectangle((x + bx, y + by), bw, bh, fc="white", ec="black", lw=0.4, zorder=50))
    bar = Rectangle((x, y), SCALE_BAR_MM, 2.0, fc="black", ec="none", zorder=51)
    if gid:
        bar.set_gid(gid)
    ax.add_patch(bar)
    for k in range(11):
        h = 4.0 if k % 5 == 0 else 2.5
        ax.plot([x + 10 * k, x + 10 * k], [y - h, y], color="black", lw=0.4, zorder=51)
        ax.text(x + 10 * k, y - 4.6, f"{10 * k}", fontsize=4.5, ha="center", va="top", zorder=52)
    ax.text(x + SCALE_BAR_MM / 2, y + 3.5, "SCALE CHECK: this bar must measure 100 mm (±1 mm); labels in mm", fontsize=5.5,
            ha="center", va="bottom", zorder=52)


def _page_axes(fig, w, h):
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_autoscale_on(False)
    ax.axis("off")
    return ax


def template_page(L: Layout, T: Tiling, r: int, c: int, paper: str, n_pages: int, page_no: int):
    """One 1:1 tile. Page axes in paper mm; content drawn in a child axes in world mm over the printable area."""
    fig = plt.figure(figsize=(T.page_w / MM_PER_IN, T.page_h / MM_PER_IN))
    ox, oy = T.page_origin(r, c)
    world = fig.add_axes([MARGIN_MM / T.page_w, MARGIN_MM / T.page_h, T.pw / T.page_w, T.ph / T.page_h])
    world.set_xlim(ox + MARGIN_MM, ox + MARGIN_MM + T.pw)
    world.set_ylim(oy + MARGIN_MM, oy + MARGIN_MM + T.ph)
    world.set_autoscale_on(False)
    world.axis("off")
    draw_content(world, L, lw=1.0, fs=7.0)
    for art in world.get_children():
        art.set_clip_on(True)
    page = _page_axes(fig, T.page_w, T.page_h)  # added last: page marks print on top of the content
    # Printable-area border, cut lines (left/top), overlap bands (right/bottom).
    m = MARGIN_MM
    page.add_patch(Rectangle((m, m), T.pw, T.ph, fill=False, ec="#bdbdbd", lw=0.3, zorder=40))
    if c + 1 < T.nx:
        page.add_patch(Rectangle((m + T.step_x, m), OVERLAP_MM, T.ph, fc="#9e9e9e", alpha=0.10, ec="none", zorder=39))
        page.plot([m + T.step_x] * 2, [m, m + T.ph], color="#616161", lw=0.4, ls="--", zorder=41)
        page.text(m + T.step_x + OVERLAP_MM / 2, m + T.ph / 2, f"OVERLAP: lay page R{r + 1}C{c + 2}'s cut edge on the dashed line",
                  rotation=90, fontsize=5, ha="center", va="center", color="#616161", zorder=41)
    if r + 1 < T.ny:
        page.add_patch(Rectangle((m, m), T.pw, OVERLAP_MM, fc="#9e9e9e", alpha=0.10, ec="none", zorder=39))
        page.plot([m, m + T.pw], [m + OVERLAP_MM] * 2, color="#616161", lw=0.4, ls="--", zorder=41)
        page.text(m + T.pw / 2, m + OVERLAP_MM / 2, f"OVERLAP: lay page R{r + 2}C{c + 1}'s cut edge on the dashed line",
                  fontsize=5, ha="center", va="center", color="#616161", zorder=41)
    if c > 0:
        page.plot([m, m], [m, m + T.ph], color="black", lw=0.6, zorder=42)
        page.text(m + 1.5, m + T.ph / 2, "CUT along this edge", rotation=90, fontsize=5, ha="left", va="center", zorder=42)
    if r > 0:
        page.plot([m, m + T.pw], [m + T.ph] * 2, color="black", lw=0.6, zorder=42)
        page.text(m + T.pw / 2, m + T.ph - 1.5, "CUT along this edge", fontsize=5, ha="center", va="top", zorder=42)
    # Label, neighbours, scale bar, status.
    lbl = f"R{r + 1}C{c + 1}"
    page.text(m + 4, m + T.ph - 6, lbl, fontsize=16, fontweight="bold", ha="left", va="top", zorder=60,
              bbox=dict(fc="white", ec="black", lw=0.4, pad=1.5))
    nb = []
    if r > 0:
        nb.append(f"above R{r}C{c + 1}")
    if r + 1 < T.ny:
        nb.append(f"below R{r + 2}C{c + 1}")
    if c > 0:
        nb.append(f"left R{r + 1}C{c}")
    if c + 1 < T.nx:
        nb.append(f"right R{r + 1}C{c + 2}")
    page.text(m + 4, m + T.ph - 19, f"page {page_no} of {n_pages} · {paper.upper()} · 1:1 · {T.ny} rows × {T.nx} cols\n" + " · ".join(nb),
              fontsize=5.5, ha="left", va="top", zorder=60, bbox=dict(fc="white", ec="none", pad=0.8))
    _scale_bar(page, m + 6, m + (OVERLAP_MM if r + 1 < T.ny else 0) + 14, gid="scalebar")
    if L.provisional:
        page.text(T.page_w - m - 4, m + T.ph - 6, "PROVISIONAL — see decisions 007 and 020\nGate A reachability FAILS; do not set up yet",
                  fontsize=6.5, color="#b71c1c", fontweight="bold", ha="right", va="top", zorder=60,
                  bbox=dict(fc="white", ec="#b71c1c", lw=0.5, pad=1.0))
    page.text(T.page_w - m - 2, m + 2 + (OVERLAP_MM if r + 1 < T.ny else 0), L.tag, fontsize=3.8, ha="right", va="bottom",
              color="#616161", zorder=60)
    return fig


COVER_STEPS = (
    "1. Print every page at 100% / 'Actual size' (never 'Fit to page'). Measure the 100 mm bar on each page;",
    "   it must measure 100 mm ±1 mm. If not, fix the printer setting and reprint.",
    "2. On every page with a neighbour to its left or above, cut along the solid CUT edge.",
    f"3. Lay each cut edge on the dashed line of the neighbour's grey overlap band ({OVERLAP_MM:.0f} mm). The grey",
    "   registration crosses (every 100 mm, labelled with their table coordinates) must sit on top of each other.",
    "   Tape the seams. Check one long diagonal against the cross labels with a tape measure.",
    "4. Tape the assembled sheet flat on the table. Set each arm base on its solid outline (the bottom face):",
    "   the mounting-hole circles must line up with the holes in the base plate.",
    "5. The shirt centre goes on the cross at the origin, collar along the 'collar' arrow, for the nominal pose.",
)


def cover_steps(L: Layout) -> tuple[str, ...]:
    """The cover page's steps; step 6 follows the footprint's source (camera.json, or placement.json's placeholder)."""
    if L.post is not None:
        last = "6. The camera platform's post and base stand in the hatched footprint (decision 008); the white square marks the post."
    else:
        last = "6. Keep the camera platform out of the hatched keep-out until the camera study (spec 5.5) replaces it."
    return (*COVER_STEPS, last)


COVER_STEP_MM = 4.4  # line pitch of the steps (6.3 pt)
COVER_STATUS_MM = 4.0  # line pitch of the status lines (6.3 pt bold)


def cover_page(L: Layout, T: Tiling, paper: str, n_pages: int):
    w, h = PAGES[paper]
    import textwrap

    fig = plt.figure(figsize=(w / MM_PER_IN, h / MM_PER_IN))
    page = _page_axes(fig, w, h)
    page.set_zorder(5)
    m = MARGIN_MM
    tot_w, tot_h = T.nx * T.step_x + OVERLAP_MM, T.ny * T.step_y + OVERLAP_MM
    status = textwrap.wrap(L.data["status"], 120) if L.provisional else []
    # Text under the map: 6 mm gap, the steps, then the status; it must end above the scale-check box (bar at m + 18).
    bar_y = m + 18
    steps = cover_steps(L)
    text_h = 6 + len(steps) * COVER_STEP_MM + (2 + len(status) * COVER_STATUS_MM if status else 0)
    text_floor = bar_y + SCALE_BOX_MM[1] + SCALE_BOX_MM[3] + SCALE_BOX_GAP_MM  # the last line's top sits a line pitch higher
    avail_w, avail_h = w - 2 * m, min(h * 0.55, (h - m - 22) - text_floor - text_h)
    s = max(tot_w / avail_w, tot_h / avail_h)
    mw, mh = tot_w / s, tot_h / s
    mx0, my0 = (w - mw) / 2, h - m - 22 - mh
    world = fig.add_axes([mx0 / w, my0 / h, mw / w, mh / h])
    world.set_xlim(T.x0, T.x0 + tot_w)
    world.set_ylim(T.ytop - tot_h, T.ytop)
    world.set_autoscale_on(False)
    world.axis("off")
    draw_content(world, L, lw=0.4, fs=3.2, crosses=False, labels=False)
    for r in range(T.ny):
        for c in range(T.nx):
            ox, oy = T.page_origin(r, c)
            world.add_patch(Rectangle((ox + MARGIN_MM, oy + MARGIN_MM), T.pw, T.ph, fill=False, ec="#757575", lw=0.3))
            world.text(ox + MARGIN_MM + T.pw / 2, oy + MARGIN_MM + T.ph / 2, f"R{r + 1}C{c + 1}", fontsize=5, ha="center",
                       va="center", color="#424242")
    page.text(m, h - m, f"Arm placement template — {paper.upper()} — {n_pages} pages", fontsize=13, fontweight="bold", va="top")
    page.text(m, h - m - 8, f"Assembly map (1:{s:.0f}). Page labels R(ow)C(olumn); row 1 is the top row (+y), column 1 the left (-x).", fontsize=7, va="top")
    y = my0 - 6
    for line in steps:
        page.text(m, y, line, fontsize=6.3, va="top")
        y -= COVER_STEP_MM
    if status:
        y -= 2
        for line in status:
            page.text(m, y, line, fontsize=6.3, color="#b71c1c", fontweight="bold", va="top")
            y -= COVER_STATUS_MM
    _scale_bar(page, m + 6, bar_y, gid="scalebar")
    page.text(w - m - 2, m + 2, L.tag, fontsize=4.5, ha="right", va="bottom", color="#616161")
    return fig


def make_template(L: Layout, paper: str, out_pdf: Path) -> Tiling:
    T = tiling(L, paper)
    n_pages = 1 + T.nx * T.ny
    with PdfPages(out_pdf, metadata=_META) as pdf:
        fig = cover_page(L, T, paper, n_pages)
        pdf.savefig(fig)
        plt.close(fig)
        k = 2
        for r in range(T.ny):
            for c in range(T.nx):
                fig = template_page(L, T, r, c, paper, n_pages, k)
                pdf.savefig(fig)
                plt.close(fig)
                k += 1
    return T


def template_page_svg(L: Layout, paper: str, r: int = 0, c: int = 0) -> str:
    """One template page as SVG text (tests check the scale bar's printed length)."""
    T = tiling(L, paper)
    fig = template_page(L, T, r, c, paper, 1 + T.nx * T.ny, 2 + r * T.nx + c)
    buf = io.StringIO()
    fig.savefig(buf, format="svg", metadata=_SVG_META)
    plt.close(fig)
    return buf.getvalue()


def write_all(path: Path = PLACEMENT_PATH, out_dir: Path = OUT_DIR) -> dict:
    L = load_layout(path)
    out_dir.mkdir(parents=True, exist_ok=True)
    scale = make_drawing(L, out_dir / "placement-drawing.svg", out_dir / "placement-drawing.pdf")
    info = {"drawing_scale": f"1:{scale:.0f}"}
    for paper in PAGES:
        T = make_template(L, paper, out_dir / f"placement-template-{paper}.pdf")
        info[paper] = {"pages": 1 + T.nx * T.ny, "rows": T.ny, "cols": T.nx,
                       "orientation": "portrait" if T.page_w < T.page_h else "landscape"}
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--placement", default=str(PLACEMENT_PATH))
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args(argv)
    print(json.dumps(write_all(Path(args.placement), Path(args.out)), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
