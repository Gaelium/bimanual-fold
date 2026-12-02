"""Placement drawing, 1:1 template and placement.json (decision 007).

The template is only useful if it prints at exactly 1:1: these tests check
page sizes, that the 100 mm scale bar is 100 mm on the page, and that the
tiles overlap by the stated band and cover the content.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict

import numpy as np
import pytest

from tools.arm_model import REPO_ROOT
from training.garment import flat_shirt as fs
from training.garment.tier1 import Tier1Config
from training.studies.placement import drawing as dr
from training.studies.placement import geometry as geo
from training.studies.placement import search as se

PT_PER_MM = 72.0 / 25.4
TEMPLATE = REPO_ROOT / "hardware" / "template"


@pytest.fixture(scope="module")
def layout() -> dr.Layout:
    return dr.load_layout()


def test_placement_json_is_consistent(layout):
    d = layout.data
    assert set(d["arms"]) == {"left", "right"}
    params = fs.ShirtParams(**d["shirt"]["params_m"])
    assert d["shirt"]["size_candidate"] in fs.size_candidates()
    exact = fs.size_candidates()[d["shirt"]["size_candidate"]].params
    for k, v in asdict(exact).items():  # placement.json stores lengths to 5 decimals (10 um)
        assert getattr(params, k) == (v if v is None else pytest.approx(v, abs=1e-5)), k
    assert d["shirt"]["size_scale_range"] == [0.9, 1.1]
    theta = math.radians(d["shirt"]["nominal_pose"]["yaw_deg"])
    poses = {s: se.Pose(a["base_xy"][0], a["base_xy"][1], math.radians(a["base_yaw_deg"])) for s, a in d["arms"].items()}
    # Both bases clear of the shirt keep-out, checked on the search's own raster: rotate back into the shirt frame
    # (nominal yaw 0), where the search placed them on its grid.
    zone = Tier1Config(pos_range=d["zone"]["position_range_m"], yaw_range=math.radians(d["zone"]["yaw_range_deg"]))
    valid, _ = se.make_validator(params, zone, geo.base_footprint())
    c, s_ = math.cos(-theta), math.sin(-theta)
    for p in poses.values():
        q = se.Pose(c * p.x - s_ * p.y, s_ * p.x + c * p.y, p.yaw - theta)
        assert valid(q), p
    sep = math.hypot(poses["left"].x - poses["right"].x, poses["left"].y - poses["right"].y)
    assert sep == pytest.approx(d["base_separation_m"], abs=1e-4)
    assert sep >= d["base_footprint"]["min_base_centre_distance_m"]
    # Canonical frame: one_side puts the bases' midpoint on -y; flanking puts the base-to-base line on x.
    mx = (poses["left"].x + poses["right"].x) / 2
    my = (poses["left"].y + poses["right"].y) / 2
    if d["layout"] == "one_side":
        assert abs(mx) < 2e-4 and my < 0
    else:
        assert d["layout"] == "flanking" and abs(poses["left"].y - poses["right"].y) < 2e-4
    assert poses["left"].x < poses["right"].x
    # The verdict follows the from_above numbers (decision 020's reading), exact IK; top-down is reported beside it.
    g = d["gate_a_reachability"]
    fa = d["reachability"]["from_above"]
    assert g["policy"] == "from_above" and g["method"] == "exact IK"
    assert (g["verdict"] == "PASS") == fa["gate_a_items_all_covered"]
    assert g["worst_fraction"] == fa["gate_a_worst_fraction"]
    assert (g["top_down_only"]["verdict"] == "PASS") == d["reachability"]["top_down"]["gate_a_items_all_covered"]
    assert d["status"].startswith("PROVISIONAL") == (g["verdict"] == "FAIL")
    assert len(d["base_footprint"]["mounting_holes"]) == 4
    # Decision 020's zone, and both bases clear of the swept shirt by the keep-out margin (exact polygon distance).
    assert d["zone"]["position_range_m"] == 0.02 and d["zone"]["yaw_range_deg"] == 7.5
    for square in ("canonical_square", "shirt_aligned_square"):
        for side in ("left", "right"):
            assert d["base_clearance_to_shirt_m"][square][side] >= d["zone"]["keepout_clearance_m"], (square, side)


def _texts(fig) -> str:
    return "\n".join(t.get_text() for ax in fig.axes for t in ax.texts) + "\n".join(t.get_text() for t in fig.texts)


def test_zone_labels_come_from_placement_json(layout):
    """The drawing and the template print the zone of placement.json (decision 020: +-2 cm, +-7.5 deg), not spec 1's."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.set_xlim(-1500, 1500)
    ax.set_ylim(-1500, 1500)
    dr.draw_content(ax, layout)
    txt = _texts(fig)
    plt.close(fig)
    assert "±2 cm and ±7.5°" in txt and "±20 mm square" in txt
    assert "±8 cm" not in txt and "±80 mm" not in txt and "±20°" not in txt
    assert dr.zone_label(layout.data) == "±2 cm and ±7.5°"
    assert dr.zone_label({"zone": {"position_range_m": 0.08, "yaw_range_deg": 20.0}}) == "±8 cm and ±20°"
    T = dr.tiling(layout, "a4")
    fig = dr.template_page(layout, T, 0, 0, "a4", 1 + T.nx * T.ny, 2)
    txt = _texts(fig)
    plt.close(fig)
    assert ("PROVISIONAL" in txt) == layout.provisional


def test_gate_line_names_the_reading(layout):
    lines = dr.gate_lines(layout.data)
    assert "from_above" in lines[0] or "tilted down to 45°" in lines[0]
    assert layout.data["gate_a_reachability"]["verdict"] in lines[0]
    assert "top-down only" in lines[1]
    g = layout.data["gate_a_reachability"]
    if g["worst_fraction"] >= 1.0:  # no "worst item" when every item is covered
        assert f"on all {g['samples']} zone samples" in lines[0] and "worst item" not in lines[0]
    failing = {"gate_a_reachability": {**g, "verdict": "FAIL", "worst_item": "kp:collar_back", "worst_fraction": 0.5}}
    assert "worst item kp:collar_back: 50.0%" in dr.gate_lines(failing)[0]


def test_nominal_outline_matches_the_shirt(layout):
    d = layout.data
    params = fs.ShirtParams(**d["shirt"]["params_m"])
    poly = np.array(d["shirt"]["nominal_outline"])
    assert geo.polygon_signed_area(poly) == pytest.approx(fs.polygon_area(fs.outline(params)), rel=1e-3)
    w = math.hypot(*(poly[0] - poly[1]))  # hem_left -> hem_right = body width
    assert w == pytest.approx(params.body_width, abs=2e-4)


@pytest.mark.parametrize("paper", ["letter", "a4"])
def test_tiles_overlap_and_cover_the_content(layout, paper):
    T = dr.tiling(layout, paper)
    x0, x1, y0, y1 = layout.content_bounds()
    left = T.page_origin(0, 0)[0] + dr.MARGIN_MM
    right = T.page_origin(0, T.nx - 1)[0] + dr.MARGIN_MM + T.pw
    top = T.page_origin(0, 0)[1] + dr.MARGIN_MM + T.ph
    bottom = T.page_origin(T.ny - 1, 0)[1] + dr.MARGIN_MM
    assert left <= x0 and right >= x1 and bottom <= y0 and top >= y1
    # neighbouring printable areas overlap by exactly OVERLAP_MM
    if T.nx > 1:
        a = T.page_origin(0, 0)[0] + dr.MARGIN_MM + T.pw
        b = T.page_origin(0, 1)[0] + dr.MARGIN_MM
        assert a - b == pytest.approx(dr.OVERLAP_MM)
    if T.ny > 1:
        a = T.page_origin(0, 0)[1] + dr.MARGIN_MM
        b = T.page_origin(1, 0)[1] + dr.MARGIN_MM + T.ph
        assert b - a == pytest.approx(dr.OVERLAP_MM)
    assert {T.page_w, T.page_h} == set(dr.PAGES[paper])


@pytest.mark.parametrize("paper", ["letter", "a4"])
def test_scale_bar_prints_at_100_mm(layout, paper):
    svg = dr.template_page_svg(layout, paper)
    w, h = dr.tiling(layout, paper).page_w, dr.tiling(layout, paper).page_h
    m = re.search(r'<svg[^>]*width="([\d.]+)pt"[^>]*height="([\d.]+)pt"', svg)
    assert m and float(m.group(1)) == pytest.approx(w * PT_PER_MM, abs=0.01) and float(m.group(2)) == pytest.approx(h * PT_PER_MM, abs=0.01)
    g = re.search(r'<g id="scalebar">(.*?)</g>', svg, re.S)
    assert g, "scale bar element missing"
    path = re.search(r'd="([^"]+)"', g.group(1)).group(1)
    xs = [float(v) for v in re.findall(r"([-\d.]+) [-\d.]+", path)]
    assert max(xs) - min(xs) == pytest.approx(100.0 * PT_PER_MM, abs=0.05)


@pytest.mark.parametrize("paper", ["letter", "a4"])
def test_committed_template_pdf(layout, paper):
    pdf = (TEMPLATE / f"placement-template-{paper}.pdf").read_bytes()
    T = dr.tiling(layout, paper)
    pages = len(re.findall(rb"/Type /Page\b", pdf))
    assert pages == 1 + T.nx * T.ny
    boxes = {tuple(round(float(v)) for v in b.split()) for b in re.findall(rb"/MediaBox \[ ?([\d. ]+?) ?\]", pdf)}
    w, h = (round(x * PT_PER_MM) for x in dr.PAGES[paper])
    assert boxes <= {(0, 0, w, h), (0, 0, h, w)} and boxes


def test_committed_drawing_files_exist():
    assert (TEMPLATE / "placement-drawing.pdf").read_bytes().startswith(b"%PDF")
    svg = (TEMPLATE / "placement-drawing.svg").read_text()
    assert "<svg" in svg and "Gate A reachability" in svg


# ---------------------------------------------------------------------------
# Scale-check bar labels and the cover page layout (review of PR #5, round 3)
# ---------------------------------------------------------------------------


def _scale_bar_axes(fig):
    """(axes, bar Rectangle, white box Rectangle) of the page's scale-check bar."""
    for ax in fig.axes:
        bars = [p for p in ax.patches if p.get_gid() == "scalebar"]
        if bars:
            bar = bars[0]
            bx0, bx1 = bar.get_x(), bar.get_x() + bar.get_width()
            boxes = [p for p in ax.patches if p is not bar and hasattr(p, "get_width")
                     and tuple(p.get_facecolor()[:3]) == (1.0, 1.0, 1.0)
                     and p.get_x() <= bx0 and p.get_x() + p.get_width() >= bx1
                     and p.get_y() <= bar.get_y() and p.get_y() + p.get_height() >= bar.get_y() + bar.get_height()]
            assert boxes, "white box behind the scale bar missing"
            return ax, bar, min(boxes, key=lambda p: p.get_width() * p.get_height())
    raise AssertionError("no scale bar on this page")


def _extent_mm(ax, artist, renderer):
    """Rendered bounding box of an artist in the axes' data units (paper mm for the page axes)."""
    bb = artist.get_window_extent(renderer).transformed(ax.transData.inverted())
    return bb.x0, bb.x1, bb.y0, bb.y1


def _pages(layout, paper):
    T = dr.tiling(layout, paper)
    n = 1 + T.nx * T.ny
    yield "cover", dr.cover_page(layout, T, paper, n)
    yield "R1C1", dr.template_page(layout, T, 0, 0, paper, n, 2)
    yield f"R{T.ny}C{T.nx}", dr.template_page(layout, T, T.ny - 1, T.nx - 1, paper, n, n)


@pytest.mark.parametrize("paper", ["letter", "a4"])
def test_scale_bar_labels_sit_on_their_ticks(layout, paper):
    """One label per 10 mm tick, each centred on its tick (a 1:1 check bar must read like a ruler)."""
    import matplotlib.pyplot as plt

    for name, fig in _pages(layout, paper):
        ax, bar, _ = _scale_bar_axes(fig)
        assert bar.get_width() == pytest.approx(dr.SCALE_BAR_MM)
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        x0 = bar.get_x()
        for k in range(11):
            want = 10 * k
            hits = [t for t in ax.texts if t.get_text().strip() == f"{want}"]
            assert len(hits) == 1, f"{paper} {name}: label {want} missing or repeated"
            a, b, _, _ = _extent_mm(ax, hits[0], r)
            assert (a + b) / 2 == pytest.approx(x0 + want, abs=0.3), f"{paper} {name}: label {want} off its tick"
        plt.close(fig)


@pytest.mark.parametrize("paper", ["letter", "a4"])
def test_page_text_clear_of_the_scale_check_box(layout, paper):
    """No page text (status, instructions, labels) runs under the white scale-check box."""
    import matplotlib.pyplot as plt

    for name, fig in _pages(layout, paper):
        ax, _, box = _scale_bar_axes(fig)
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        bx0, by0 = box.get_x(), box.get_y()
        bx1, by1 = bx0 + box.get_width(), by0 + box.get_height()
        for t in ax.texts:
            if not t.get_text().strip() or not t.get_visible():
                continue
            a, b, c, d = _extent_mm(ax, t, r)
            inside = a >= bx0 and b <= bx1 and c >= by0 and d <= by1
            overlap = a < bx1 and b > bx0 and c < by1 and d > by0
            assert inside or not overlap, f"{paper} {name}: {t.get_text()[:60]!r} runs under the scale-check box"
        plt.close(fig)
