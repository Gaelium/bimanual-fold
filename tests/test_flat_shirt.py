"""Flat T-shirt geometry: keypoints, outline, fold plan and target invariants (decision 005)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from training.garment import flat_shirt as fs

CANDIDATES = fs.size_candidates()
NAMES = sorted(CANDIDATES)


def _params(name: str) -> fs.ShirtParams:
    return CANDIDATES[name].params


def _segments_intersect(p1, p2, p3, p4) -> bool:
    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    d1, d2 = orient(p3, p4, p1), orient(p3, p4, p2)
    d3, d4 = orient(p1, p2, p3), orient(p1, p2, p4)
    return (d1 * d2 < 0) and (d3 * d4 < 0)


def _inside(poly: np.ndarray, pts: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Point in polygon (even-odd), counting points within tol of an edge as inside."""
    out = np.zeros(len(pts), dtype=bool)
    n = len(poly)
    for k, p in enumerate(pts):
        inside = False
        on_edge = False
        for i in range(n):
            a, b = poly[i], poly[(i + 1) % n]
            ab = b - a
            t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1)
            if np.linalg.norm(a + t * ab - p) <= tol:
                on_edge = True
                break
            if (a[1] > p[1]) != (b[1] > p[1]):
                x = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
                if p[0] < x:
                    inside = not inside
        out[k] = inside or on_edge
    return out


@pytest.mark.parametrize("name", NAMES)
def test_keypoints_labelled_symmetric_and_ordered(name: str) -> None:
    p = _params(name)
    k = fs.keypoints(p)
    assert set(fs.FOLD_KEYPOINTS) <= set(k)
    for key, v in k.items():
        if key.endswith("_right"):
            mirror = k[key[: -len("_right")] + "_left"]
            np.testing.assert_allclose(mirror, [-v[0], v[1]], atol=1e-15)
    W, L = p.body_width, p.body_length
    np.testing.assert_allclose(k["hem_right"], [W / 2, -L / 2])
    np.testing.assert_allclose(k["hem_left"], [-W / 2, -L / 2])
    assert k["hem_right"][1] < k["armpit_right"][1] < k["shoulder_right"][1] <= k["hps_right"][1]
    assert k["collar_front"][1] < k["collar_back"][1] <= L / 2
    # +y toward the collar; viewer's right is +x.
    assert k["collar_front"][1] > 0 > k["hem_centre"][1]
    assert k["sleeve_tip_right"][0] > k["shoulder_right"][0] > 0
    # Body centre is the origin: HPS line and hem are symmetric about y = 0.
    assert math.isclose(k["hps_right"][1], -k["hem_right"][1])


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("panel", ["footprint", "front"])
def test_outline_is_simple_ccw_and_holds_keypoints(name: str, panel: str) -> None:
    p = _params(name)
    poly = fs.outline(p, panel)
    assert fs.polygon_area(poly) > 0, "outline must be counter-clockwise"
    n = len(poly)
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            assert not _segments_intersect(poly[i], poly[(i + 1) % n], poly[j], poly[(j + 1) % n]), (i, j)
    k = fs.keypoints(p)
    # collar_back lies in the front panel's neck opening (the back panel shows there).
    names = [key for key in k if not (panel == "front" and key == "collar_back")]
    pts = np.array([k[key] for key in names])
    assert _inside(poly, pts, tol=1e-9).all(), [nm for nm, ok in zip(names, _inside(poly, pts)) if not ok]


@pytest.mark.parametrize("name", NAMES)
def test_front_panel_neck_dips_deeper_than_footprint(name: str) -> None:
    p = _params(name)
    assert fs.polygon_area(fs.outline(p, "front")) < fs.polygon_area(fs.outline(p, "footprint"))


@pytest.mark.parametrize("name", NAMES)
def test_sleeve_construction_constant_width(name: str) -> None:
    """Default sleeve angle: underarm edge parallel to the top fold and the sleeve SO wide."""
    p = _params(name)
    k = fs.keypoints(p)
    top = k["sleeve_hem_top_right"] - k["shoulder_right"]
    under = k["sleeve_hem_bottom_right"] - k["armpit_right"]
    assert abs(top[0] * under[1] - top[1] * under[0]) < 1e-12
    d = top / np.linalg.norm(top)
    n = np.array([-d[1], d[0]])  # left normal of d
    width = abs(np.dot(k["shoulder_right"] - k["armpit_right"], n))
    assert math.isclose(width, p.sleeve_opening, rel_tol=1e-12)
    assert math.isclose(np.linalg.norm(top), p.sleeve_length, rel_tol=1e-12)
    assert 0 < fs.sleeve_angle(p) < math.pi / 2
    assert fs.underarm_length(p) > 0


@pytest.mark.parametrize("name", NAMES)
def test_three_folds_map_the_whole_shirt_into_the_target(name: str) -> None:
    p = _params(name)
    rect = fs.target_rect(p)
    assert math.isclose(rect.width, p.body_width / 2)
    assert math.isclose(rect.height, p.body_length / 2)
    assert (rect.xmin, rect.ymin) == (-p.body_width / 4, 0.0)
    poly = fs.outline(p)
    lo, hi = poly.min(0), poly.max(0)
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 81), np.linspace(lo[1], hi[1], 81))
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    pts = np.vstack([poly, grid[_inside(poly, grid)]])
    folded = fs.fold_map(p, pts)
    assert rect.contains(folded, tol=1e-12).all()
    # The folded shirt also spans the whole target (to the 81 x 81 grid's resolution).
    np.testing.assert_allclose(folded.min(0), [rect.xmin, rect.ymin], atol=0.02)
    np.testing.assert_allclose(folded.max(0), [rect.xmax, rect.ymax], atol=0.02)


@pytest.mark.parametrize("name", NAMES)
def test_fold_plan_picks_and_places(name: str) -> None:
    p = _params(name)
    steps = fs.fold_plan(p)
    assert [s.name for s in steps] == ["left_side", "right_side", "hem_up"]
    rect = fs.target_rect(p)
    k = fs.keypoints(p)
    left, right, hem = steps
    # Side folds: picks are the flat keypoints on the moving side; places are mirror images.
    for step, side in ((left, "left"), (right, "right")):
        assert set(step.picks) == set(step.places) == set(step.place_in_target)
        for key, pick in step.picks.items():
            assert key.endswith(side)
            np.testing.assert_array_equal(pick, k[key])
            assert step.line.moving(pick)[0]
            place = step.places[key]
            n = np.asarray(step.line.normal)
            s_pick = np.dot(pick - step.line.point, n)
            s_place = np.dot(place - step.line.point, n)
            assert math.isclose(s_place, -s_pick, abs_tol=1e-12)
            assert rect.xmin - 1e-12 <= step.place_in_target[key][0] <= rect.xmax + 1e-12
        # "side and sleeve to the centre line": the hem corner lands on x = 0.
        assert abs(step.places[f"hem_{side}"][0]) < 1e-12
        assert step.places[f"hem_{side}"][1] == k[f"hem_{side}"][1]
    # Hem up: the strip's bottom corners go to the top corners of the target.
    np.testing.assert_allclose(hem.places["bottom_left_corner"], [rect.xmin, rect.ymax])
    np.testing.assert_allclose(hem.places["bottom_right_corner"], [rect.xmax, rect.ymax])
    np.testing.assert_allclose(hem.places["hem_centre"], [0.0, rect.ymax])


@pytest.mark.parametrize("name", NAMES)
def test_target_matches_spec_wording(name: str) -> None:
    """Spec 1: 'about one third of the flat width and half the flat length'; success covers <= 40%."""
    m = fs.target_metrics(_params(name))
    assert 0.28 <= m["width_over_flat_span"] <= 0.36, m
    assert m["length_over_body_length"] == 0.5
    assert m["area_over_flat_footprint"] <= 0.40


def test_size_candidates_match_cited_rows() -> None:
    pri = fs.load_size_priors()
    assert set(CANDIDATES) == set(pri["candidates"])
    for name, c in CANDIDATES.items():
        row = pri["candidates"][name]
        assert c.source_url == pri["sources"][row["source"]]["url"]
        assert c.source_url.startswith("https://")
        assert math.isclose(c.params.body_width, row["chest"] * fs.INCH)
        assert math.isclose(c.params.body_length, row["body_length_at_back"] * fs.INCH)
        if row["sleeve_length_from_center_back"] is not None:
            assert math.isclose(
                c.params.sleeve_length + c.params.shoulder_width / 2, row["sleeve_length_from_center_back"] * fs.INCH
            )
            assert c.provenance["sleeve_length"].startswith("chart:")
        else:
            assert c.provenance["sleeve_length"].startswith("UNVERIFIED")
        for f in ("shoulder_width", "sleeve_opening", "collar_width", "armhole_depth", "collar_depth", "shoulder_drop"):
            assert "UNVERIFIED" in c.provenance[f]
    # The exact rows transcribed from the Gildan 5000B / 5000 sheets (inches).
    rows = {n: (r["body_length_at_back"], r["chest"], r["sleeve_length_from_center_back"]) for n, r in pri["candidates"].items()}
    assert rows["gildan_5000B_youth_XS"] == (20.5, 16, 13.5)
    assert rows["gildan_5000B_youth_S"] == (22, 17, 14.5)
    assert rows["gildan_5000_adult_S"] == (28, 18, 15.625)
    assert rows["bella_canvas_3001_adult_XS"] == (27, 16.5, None)


def test_scaling_and_validation() -> None:
    p = _params("gildan_5000B_youth_S")
    q = p.scaled(1.1)
    assert math.isclose(q.body_width, 1.1 * p.body_width)
    assert math.isclose(q.collar_depth, 1.1 * p.collar_depth)
    assert math.isclose(fs.sleeve_angle(q), fs.sleeve_angle(p), rel_tol=1e-12)
    for s in (0.0, -1.0, math.nan):
        with pytest.raises(ValueError):
            p.scaled(s)
    from dataclasses import replace

    for bad in (
        replace(p, collar_width=p.shoulder_width * 1.01),
        replace(p, collar_depth=p.armhole_depth),
        replace(p, body_width=-0.1),
        replace(p, sleeve_opening=10.0),
        replace(p, armhole_depth=p.body_length / 2 + 0.01),
    ):
        with pytest.raises(ValueError):
            fs.keypoints(bad)


def test_size_sampling_stays_in_range() -> None:
    from training.seeds import training_rng

    lo, hi = fs.size_scale_range()
    assert (lo, hi) == (0.9, 1.1)
    base = _params("gildan_5000B_youth_S")
    rng = training_rng(5)
    scales = []
    for _ in range(2000):
        q, s = fs.sample_size(base, rng)
        assert lo <= s <= hi
        assert math.isclose(q.body_length, s * base.body_length, rel_tol=1e-12)
        scales.append(s)
    assert min(scales) < lo + 0.01 and max(scales) > hi - 0.01
