"""real.calibration.sheets: the printable grid sheet and ChArUco board at 1:1, Letter and A4 (spec 9 E3)."""

from __future__ import annotations

import re

import numpy as np
import pytest

from real.calibration import charuco as ch
from real.calibration import grid as g
from real.calibration import sheets as sh
from training.studies.placement.drawing import MARGIN_MM, PAGES, SCALE_BOX_MM

PT_PER_MM = 72.0 / 25.4
PAPERS = ["letter", "a4"]


@pytest.mark.parametrize("paper", PAPERS)
@pytest.mark.parametrize("kind", ["grid", "board"])
def test_scale_bar_prints_at_100_mm(kind, paper):
    svg = sh.page_svg(kind, paper)
    w, h = PAGES[paper]
    m = re.search(r'<svg[^>]*width="([\d.]+)pt"[^>]*height="([\d.]+)pt"', svg)
    assert m and float(m.group(1)) == pytest.approx(w * PT_PER_MM, abs=0.01) and float(m.group(2)) == pytest.approx(h * PT_PER_MM, abs=0.01)
    grp = re.search(r'<g id="scalebar">(.*?)</g>', svg, re.S)
    assert grp, "scale bar element missing"
    xs = [float(v) for v in re.findall(r"([-\d.]+) [-\d.]+", re.search(r'd="([^"]+)"', grp.group(1)).group(1))]
    assert max(xs) - min(xs) == pytest.approx(100.0 * PT_PER_MM, abs=0.05)


@pytest.mark.parametrize("paper", PAPERS)
def test_printed_board_is_the_model_board(paper):
    """Rasterise the vector board and detect it: every corner where corners_S says, to 0.1 mm of paper."""
    px = 10.0
    img = sh.page_raster("board", paper, px)
    d = ch.detect(img)
    assert len(d.ids) == 24 and d.n_markers == 17
    w, h = PAGES[paper]
    cx, cy = sh.board_centre_mm(paper)
    xs = d.corners_px[:, 0] / px + 0.5 / px
    ys = h - (d.corners_px[:, 1] / px + 0.5 / px)
    exp = ch.corners_S()[d.ids][:, :2] * 1e3 + (cx, cy)
    assert np.max(np.hypot(xs - exp[:, 0], ys - exp[:, 1])) < 0.1


def _lines(fig, prefix):
    ax = fig.axes[0]
    return {ln.get_gid(): np.c_[ln.get_xdata(), ln.get_ydata()] for ln in ax.lines if (ln.get_gid() or "").startswith(prefix)}


def _inside_page(paper, pts, clear_of_scale_bar):
    w, h = PAGES[paper]
    pts = np.asarray(pts)
    assert np.all(pts[:, 0] >= MARGIN_MM) and np.all(pts[:, 0] <= w - MARGIN_MM)
    assert np.all(pts[:, 1] >= MARGIN_MM) and np.all(pts[:, 1] <= h - MARGIN_MM)
    x0, y0 = clear_of_scale_bar
    bx, by, bw, bh = SCALE_BOX_MM
    inside = (pts[:, 0] > x0 + bx) & (pts[:, 0] < x0 + bx + bw) & (pts[:, 1] > y0 + by) & (pts[:, 1] < y0 + by + bh)
    assert not np.any(inside), "a cross overlaps the scale bar"


@pytest.mark.parametrize("paper", PAPERS)
def test_grid_crosses_are_where_the_fit_expects(paper):
    import matplotlib.pyplot as plt

    fig = sh.grid_page(paper)
    cx, cy = sh.grid_centre_mm(paper)
    lines = _lines(fig, "cross_P")
    for lab, p in zip(g.GRID_LABELS, g.grid_points_S()):
        hz, vt = lines[f"cross_{lab}_h"], lines[f"cross_{lab}_v"]
        assert hz[:, 1].mean() == pytest.approx(cy + p[1] * 1e3) and vt[:, 0].mean() == pytest.approx(cx + p[0] * 1e3)
        _inside_page(paper, np.r_[hz, vt], (MARGIN_MM + 6, MARGIN_MM + sh.SCALE_BAR_Y_MM))
    plt.close(fig)


@pytest.mark.parametrize("paper", PAPERS)
def test_board_touch_crosses_are_where_the_fit_expects(paper):
    import matplotlib.pyplot as plt

    fig = sh.board_page(paper)
    cx, cy = sh.board_centre_mm(paper)
    lines = _lines(fig, "cross_T")
    w, _ = PAGES[paper]
    for lab, p in zip(ch.TOUCH_LABELS, ch.touch_points_S()):
        hz, vt = lines[f"cross_{lab}_h"], lines[f"cross_{lab}_v"]
        assert hz[:, 1].mean() == pytest.approx(cy + p[1] * 1e3) and vt[:, 0].mean() == pytest.approx(cx + p[0] * 1e3)
        _inside_page(paper, np.r_[hz, vt], (w / 2 - 50.0, MARGIN_MM + sh.BOARD_SCALE_BAR_Y_MM))
    plt.close(fig)


def test_corner_labels_are_chess_style():
    assert [sh.corner_label(c) for c in (0, 3, 20, 23)] == ["a1", "d1", "a6", "d6"]
    assert [sh.corner_label(c) for c in ch.CHECK_CORNERS] == ["b2", "c3", "b4", "c5"]


def test_write_all_makes_one_page_pdfs_at_paper_size(tmp_path):
    info = sh.write_all(tmp_path)
    assert set(info) == {f"{k}-{p}.pdf" for k in ("grid-sheet", "charuco-board") for p in PAPERS}
    for name, meta in info.items():
        pdf = (tmp_path / name).read_bytes()
        assert len(re.findall(rb"/Type /Page\b", pdf)) == 1
        boxes = {tuple(round(float(v)) for v in b.split()) for b in re.findall(rb"/MediaBox \[ ?([\d. ]+?) ?\]", pdf)}
        w, h = (round(x * PT_PER_MM) for x in PAGES[meta["paper"]])
        assert boxes == {(0, 0, w, h)}


@pytest.mark.parametrize("paper", PAPERS)
def test_committed_sheets_match_the_paper(paper):
    for name in ("grid-sheet", "charuco-board"):
        pdf = (sh.OUT_DIR / f"{name}-{paper}.pdf").read_bytes()
        assert pdf.startswith(b"%PDF")
        boxes = {tuple(round(float(v)) for v in b.split()) for b in re.findall(rb"/MediaBox \[ ?([\d. ]+?) ?\]", pdf)}
        assert boxes == {tuple(round(x) for x in (0, 0, PAGES[paper][0] * PT_PER_MM, PAGES[paper][1] * PT_PER_MM))}
