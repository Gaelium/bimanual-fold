"""Printable 1:1 calibration sheets (decision 035): the 9-point grid and the ChArUco board, US Letter and A4.

Outputs (hardware/calibration/):
- grid-sheet-<paper>.pdf: the 9 crosses P1..P9 of grid.py (80 mm across,
  85 mm up the page), each with its approach-heading arrow, the sheet axes,
  where to lay it for each arm, and a 100 mm scale-check bar.
- charuco-board-<paper>.pdf: the 5 x 7 ChArUco board of charuco.py drawn in
  vectors from OpenCV's dictionary bits (27 mm squares, 20 mm markers), with
  chess-style coordinates in the margin (columns a-d, rows 1-6 name the
  interior corners), the shared touch crosses T1-T4 around it (160 x 200 mm
  apart), the check corners C1-C4 listed, and a 100 mm scale-check bar.

Pages map 1 data unit to 1 mm of paper exactly (the axes fill the page and
their limits are the page size in mm), as the placement template does
(training.studies.placement.drawing, whose scale bar and page sizes are reused).

Usage:
    python -m real.calibration.sheets            # write hardware/calibration/*.pdf
"""

from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle  # noqa: E402

from real.calibration import charuco, grid  # noqa: E402
from real.calibration import frames as fr  # noqa: E402
from tools.arm_model import REPO_ROOT  # noqa: E402
from training.studies.placement.drawing import MARGIN_MM, MM_PER_IN, PAGES, SCALE_BOX_MM, _page_axes, _scale_bar  # noqa: E402

OUT_DIR = REPO_ROOT / "hardware" / "calibration"
CROSS_HALF_MM = 6.0
CROSS_LW_PT = 0.7  # about 0.25 mm
ARROW_FROM_MM, ARROW_TO_MM = 22.0, 8.0  # approach arrow: tail and head distance from the cross, along -heading
HEADER_MM = 24.0  # title and instructions at the top of the page, below the margin
GRID_TOP_GAP_MM = 8.0  # from the header's bottom to the top row of crosses
BOARD_CENTRE_UP_MM = 4.0
SCALE_BAR_Y_MM = 18.0  # bar height above the bottom margin
BOARD_SCALE_BAR_Y_MM = 12.0  # on the board page, below the bottom touch crosses
COORD_COLS = "abcd"
_META = {"Creator": "bimanual-fold real.calibration.sheets", "CreationDate": None, "Producer": None}
_SVG_META = {"Creator": "bimanual-fold real.calibration.sheets", "Date": None}
matplotlib.rcParams.update({"svg.hashsalt": "bimanual-fold-calibration", "svg.fonttype": "none", "pdf.compression": 6,
                            "path.simplify": False})


def corner_label(cid: int) -> str:
    """Chess-style name of an interior corner: column a-d from the page's left, row 1-6 from its top."""
    nx = charuco.SQUARES[0] - 1
    return f"{COORD_COLS[cid % nx]}{cid // nx + 1}"


def _page(paper: str):
    w, h = PAGES[paper]
    fig = plt.figure(figsize=(w / MM_PER_IN, h / MM_PER_IN))
    return fig, _page_axes(fig, w, h), w, h


def _footer(ax, w: float, text: str) -> None:
    ax.text(w - MARGIN_MM, MARGIN_MM + 1, text, fontsize=4.5, ha="right", va="bottom", color="#616161")


def grid_centre_mm(paper: str) -> tuple[float, float]:
    """Page position (mm) of the centre cross P5: the top row GRID_TOP_GAP_MM below the header."""
    w, h = PAGES[paper]
    return w / 2, h - MARGIN_MM - HEADER_MM - GRID_TOP_GAP_MM - grid.GRID_PITCH_M[1] * 1e3


def board_centre_mm(paper: str) -> tuple[float, float]:
    w, h = PAGES[paper]
    return w / 2, h / 2 + BOARD_CENTRE_UP_MM


def placement_lines() -> list[str]:
    out = []
    for side, other in (("left", "right"), ("right", "left")):
        rp = grid.recommended_placement(side)
        c = rp["T_W_S"][:3, 3] * 1e3
        out.append(f"{side.upper()} arm: centre cross P5 on template point ({c[0]:+.0f}, {c[1]:+.0f}) mm, page top pointing "
                   f"away from the {side} base (toward the {other} arm). Within 3 cm and 10° is fine: the fit finds the sheet.")
    return out


def grid_page(paper: str):
    fig, ax, w, h = _page(paper)
    cx, cy = grid_centre_mm(paper)
    pts = grid.grid_points_S()[:, :2] * 1e3 + (cx, cy)
    heads = grid.recommended_placement("left")["headings_S"]
    for k, ((x, y), hd, lab) in enumerate(zip(pts, heads, grid.GRID_LABELS)):
        ax.plot([x - CROSS_HALF_MM, x + CROSS_HALF_MM], [y, y], color="black", lw=CROSS_LW_PT, gid=f"cross_{lab}_h")
        ax.plot([x, x], [y - CROSS_HALF_MM, y + CROSS_HALF_MM], color="black", lw=CROSS_LW_PT, gid=f"cross_{lab}_v")
        ax.add_patch(Circle((x, y), 2.5, fill=False, ec="black", lw=0.4))
        u = np.array([math.cos(hd), math.sin(hd)])
        a, b = np.array([x, y]) - ARROW_FROM_MM * u, np.array([x, y]) - ARROW_TO_MM * u
        ax.add_patch(FancyArrowPatch(tuple(a), tuple(b), arrowstyle="-|>", mutation_scale=7, lw=0.8, color="#1f5fbf"))
        n = np.array([-u[1], u[0]])
        lp = np.array([x, y]) + 7.5 * n + 4.0 * u
        ax.text(*lp, lab, fontsize=9, fontweight="bold", ha="center", va="center")
        tilt = grid.TILT_BY_ROW_DEG[k // 3]
        ax.text(*(a - 4.0 * u), f"heading {math.degrees(hd):.0f}°\ntilt ~{tilt:.0f}°", fontsize=4.5, ha="center", va="center",
                color="#1f5fbf", linespacing=1.1)
    # Sheet axes at the bottom right, above the footer.
    ox, oy = w - MARGIN_MM - 62, MARGIN_MM + 10
    ax.add_patch(FancyArrowPatch((ox, oy), (ox + 15, oy), arrowstyle="-|>", mutation_scale=6, lw=0.8, color="#c62828"))
    ax.add_patch(FancyArrowPatch((ox, oy), (ox, oy + 15), arrowstyle="-|>", mutation_scale=6, lw=0.8, color="#2e7d32"))
    ax.text(ox + 17, oy, "x_S", fontsize=5, va="center", color="#c62828")
    ax.text(ox, oy + 17, "y_S (page up: away from the arm base)", fontsize=5, va="bottom", color="#2e7d32")
    m = MARGIN_MM
    ax.text(m, h - m, f"Grid touch sheet (E3, decision 035) — {paper.upper()} — print at 100% / Actual size", fontsize=10,
            fontweight="bold", va="top")
    lines = [
        "Touch each cross with the lower finger's tip edge (the gripper's touch point), coming in along its blue arrow",
        "and tilted down by about the printed tilt (anything from 20° to 70° works); then capture the reading.",
        "Crosses are 80 mm apart across and 85 mm up the page. Tape the sheet flat at all four corners.",
        *placement_lines(),
    ]
    for i, line in enumerate(lines):
        ax.text(m, h - m - 7 - 3.4 * i, line, fontsize=5.3, va="top")
    _scale_bar(ax, m + 6, m + SCALE_BAR_Y_MM, gid="scalebar")
    _footer(ax, w, "bimanual-fold hardware/calibration · generated by python -m real.calibration.sheets")
    return fig


def board_page(paper: str):
    fig, ax, w, h = _page(paper)
    cx, cy = board_centre_mm(paper)
    bw, bh = (v * 1e3 for v in charuco.board_size_m())
    x0, ytop = cx - bw / 2, cy + bh / 2  # page position of the board's top-left corner (origin of OpenCV's frame O)
    sq = charuco.SQUARE_M * 1e3
    for c, r in charuco.black_squares():
        ax.add_patch(Rectangle((x0 + c * sq, ytop - (r + 1) * sq), sq, sq, fc="black", ec="none", lw=0, gid="square"))
    for mid, tl, bits in charuco.marker_cells():
        cell = charuco.MARKER_M * 1e3 / bits.shape[0]
        mx, my = x0 + tl[0] * 1e3, ytop - tl[1] * 1e3
        for i in range(bits.shape[0]):
            for j in range(bits.shape[1]):
                if bits[i, j] == 0:
                    ax.add_patch(Rectangle((mx + j * cell, my - (i + 1) * cell), cell, cell, fc="black", ec="none", lw=0))
    for (tx, ty), lab in zip(charuco.TOUCH_POINTS_S, charuco.TOUCH_LABELS):
        x, y = cx + tx * 1e3, cy + ty * 1e3
        ax.plot([x - CROSS_HALF_MM, x + CROSS_HALF_MM], [y, y], color="black", lw=CROSS_LW_PT, gid=f"cross_{lab}_h")
        ax.plot([x, x], [y - CROSS_HALF_MM, y + CROSS_HALF_MM], color="black", lw=CROSS_LW_PT, gid=f"cross_{lab}_v")
        ax.add_patch(Circle((x, y), 2.5, fill=False, ec="black", lw=0.4))
        ax.text(x + (-1 if tx < 0 else 1) * 8.0, y + (4.0 if ty > 0 else -4.0), lab, fontsize=9, fontweight="bold",
                ha="center", va="center")
    nx, ny = charuco.SQUARES
    for k in range(1, nx):
        ax.text(x0 + k * sq, ytop + 3.0, COORD_COLS[k - 1], fontsize=7, ha="center", va="bottom", color="#424242")
        ax.text(x0 + k * sq, ytop - bh - 3.0, COORD_COLS[k - 1], fontsize=7, ha="center", va="top", color="#424242")
    for k in range(1, ny):
        ax.text(x0 - 3.0, ytop - k * sq, str(k), fontsize=7, ha="right", va="center", color="#424242")
        ax.text(x0 + bw + 3.0, ytop - k * sq, str(k), fontsize=7, ha="left", va="center", color="#424242")
    # Centre ticks on the page edges (the sheet frame's axes) for laying the board square to the template.
    ax.plot([cx, cx], [ytop + 9, ytop + 13], color="#2e7d32", lw=0.6)
    for y in (cy,):
        ax.plot([x0 - 9, x0 - 15], [y, y], color="#c62828", lw=0.6)
        ax.plot([x0 + bw + 9, x0 + bw + 15], [y, y], color="#c62828", lw=0.6)
    m = MARGIN_MM
    ax.text(m, h - m, f"ChArUco board (E3, decision 035) — {paper.upper()} — print at 100% / Actual size", fontsize=10,
            fontweight="bold", va="top")
    cc = ", ".join(f"{lab} = {corner_label(c)}" for lab, c in zip(charuco.CHECK_LABELS, charuco.CHECK_CORNERS))
    lines = [
        f"OpenCV DICT_4X4_50, {nx} x {ny} squares of {sq:.0f} mm, markers {charuco.MARKER_M * 1e3:.0f} mm. Board corners are named"
        " by the letters and numbers in the margin (column, row).",
        f"Both arms touch the crosses T1-T4 (160 x 200 mm apart). Check corners (camera cross-check): {cc}.",
        "Page top toward the collar (+y). Tape it flat; keep the squares unmarked, matte and uncreased.",
    ]
    for i, line in enumerate(lines):
        ax.text(m, h - m - 7 - 3.4 * i, line, fontsize=5.3, va="top")
    _scale_bar(ax, w / 2 - 50.0, m + BOARD_SCALE_BAR_Y_MM, gid="scalebar")  # centred between the bottom crosses
    _footer(ax, w, "bimanual-fold hardware/calibration · generated by python -m real.calibration.sheets")
    return fig


def page_svg(kind: str, paper: str) -> str:
    fig = (grid_page if kind == "grid" else board_page)(paper)
    buf = io.StringIO()
    fig.savefig(buf, format="svg", metadata=_SVG_META)
    plt.close(fig)
    return buf.getvalue()


def page_raster(kind: str, paper: str, px_per_mm: float = 10.0) -> np.ndarray:
    """The page as an 8-bit grey image at px_per_mm (row 0 = the page's top edge)."""
    fig = (grid_page if kind == "grid" else board_page)(paper)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=px_per_mm * MM_PER_IN)
    plt.close(fig)
    import cv2

    img = cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_GRAYSCALE)
    return img


def write_all(out_dir: Path = OUT_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    info = {}
    for paper in PAGES:
        for kind, fn, name in (("grid", grid_page, "grid-sheet"), ("board", board_page, "charuco-board")):
            path = out_dir / f"{name}-{paper}.pdf"
            with PdfPages(path, metadata=_META) as pdf:
                fig = fn(paper)
                pdf.savefig(fig)
                plt.close(fig)
            info[path.name] = {"paper": paper, "page_mm": list(PAGES[paper])}
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args(argv)
    print(json.dumps(write_all(Path(args.out)), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
