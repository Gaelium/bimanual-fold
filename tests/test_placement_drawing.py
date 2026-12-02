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
    valid, _ = se.make_validator(params, Tier1Config(), geo.base_footprint())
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
    # The verdict follows the top-down numbers.
    td = d["reachability"]["top_down"]
    assert (d["gate_a_reachability"]["verdict"] == "PASS") == td["gate_a_items_all_covered"]
    assert d["gate_a_reachability"]["worst_fraction"] == td["gate_a_worst_fraction"]
    assert d["status"].startswith("PROVISIONAL") == (d["gate_a_reachability"]["verdict"] == "FAIL")
    assert len(d["base_footprint"]["mounting_holes"]) == 4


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
