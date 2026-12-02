"""Placement study geometry: zone samples, targets, base footprint from the STL, shirt keep-out (decision 007)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from training.garment import flat_shirt as fs
from training.garment.tier1 import Tier1Config, sample_tier1_start, shirt_to_zone
from training.studies.placement import geometry as geo


@pytest.fixture(scope="module")
def shirt() -> fs.ShirtParams:
    return fs.size_candidates()["gildan_5000B_youth_XS"].params


def test_zone_samples_cover_the_grid_and_every_corner():
    # The default grid is the Tier-1 zone of decision 020: +-2 cm, +-7.5 deg.
    s = geo.zone_samples()
    assert len(s) == 5 * 5 * 5 * 3
    assert sum(x.is_corner for x in s) == 16
    assert {round(x.dx, 4) for x in s} == {-0.02, -0.01, 0.0, 0.01, 0.02}
    assert {round(x.dy, 4) for x in s} == {-0.02, -0.01, 0.0, 0.01, 0.02}
    assert {round(math.degrees(x.dyaw), 4) for x in s} == {-7.5, -3.75, 0.0, 3.75, 7.5}
    assert {x.scale for x in s} == {0.9, 1.0, 1.1}
    corners = [x for x in s if x.is_corner]
    assert all(abs(x.dx) == abs(x.dy) == 0.02 and x.scale in (0.9, 1.1) for x in corners)
    assert {round(abs(math.degrees(x.dyaw)), 6) for x in corners} == {7.5}


@pytest.mark.parametrize("pr, yr", [(0.08, 20.0), (0.04, 10.0), (0.02, 5.0), (0.03, 7.5)])
def test_scaled_zone_grids_keep_their_16_corners(pr, yr):
    """Any zone's grid is the same fractions (-1, -1/2, 0, 1/2, 1) of its ranges; its 16 corners are its own extremes."""
    s = geo.zone_samples(pr, yr)
    assert len(s) == 375 and sum(x.is_corner for x in s) == 16
    assert max(abs(x.dx) for x in s) == pr and max(abs(math.degrees(x.dyaw)) for x in s) == pytest.approx(yr)
    assert all(abs(x.dx) == pr and abs(abs(math.degrees(x.dyaw)) - yr) < 1e-9 for x in s if x.is_corner)


def test_a_single_pose_zone_has_no_corners():
    s = geo.zone_samples(0.0, 0.0)
    assert len(s) == 375 and not any(x.is_corner for x in s)


def test_targets_match_keypoints_and_fold_plan(shirt):
    names = geo.target_names()
    assert len(names) == len(set(names)) == 44
    cfg = Tier1Config(nominal_yaw=0.7)
    samp = [geo.ZoneSample(0.03, -0.05, math.radians(12), 1.1)]
    t = geo.targets_zone(shirt, samp, cfg)[0]
    p = shirt.scaled(1.1)
    kp = fs.keypoints(p)
    plan = {s.name: s for s in fs.fold_plan(p)}

    def zone(v):
        return shirt_to_zone(np.atleast_2d(v), 0.03, -0.05, 0.7 + math.radians(12))[0]

    idx = {n: i for i, n in enumerate(names)}
    for k in fs.FOLD_KEYPOINTS:
        np.testing.assert_allclose(t[idx[f"kp:{k}"]], zone(kp[k]), atol=1e-12)
    np.testing.assert_allclose(t[idx["left_side:shoulder_left@place"]], zone(plan["left_side"].place_in_target["shoulder_left"]), atol=1e-12)
    np.testing.assert_allclose(t[idx["hem_up:bottom_right_corner@place"]], zone(plan["hem_up"].place_in_target["bottom_right_corner"]), atol=1e-12)
    corner = plan["hem_up"].picks["bottom_left_corner"]
    np.testing.assert_allclose(t[idx["hem_up:bottom_left_corner@mid"]], zone([corner[0], 0.0]), atol=1e-12)
    np.testing.assert_allclose(t[idx["hem_up:bottom_left_corner@mid@place"]], zone([corner[0], 0.0]), atol=1e-12)


def test_items_follow_gate_a_wording():
    it = geo.items()
    assert it.gate_a == [f"kp:{k}" for k in fs.FOLD_KEYPOINTS] + ["hem2"]
    assert it.names[-3:] == ["hem2", "hem_relay", "hem_any"] and it.single == it.names[:-3]
    assert it.gate_a_relay == [f"kp:{k}" for k in fs.FOLD_KEYPOINTS] + ["hem_any"]
    names = geo.target_names()
    (bl, blp), (br, brp) = it.hem2
    assert names[bl] == "hem_up:bottom_left_corner" and names[blp] == "hem_up:bottom_left_corner@place"
    assert names[br] == "hem_up:bottom_right_corner" and names[brp] == "hem_up:bottom_right_corner@place"
    assert len(it.pair) == 15 and len(it.relay) == 4 and len(it.names) == 10 + 15 + 4 + 3
    # relay: stage 1 lays the corner on the hem fold line, stage 2 takes it from there to the place point
    (p1, q1) = it.relay["relay:bottom_left_corner:1"]
    (p2, q2) = it.relay["relay:bottom_left_corner:2"]
    assert (names[p1], names[q1]) == ("hem_up:bottom_left_corner", "hem_up:bottom_left_corner@mid@place")
    assert (names[p2], names[q2]) == ("hem_up:bottom_left_corner@mid", "hem_up:bottom_left_corner@place")


def test_base_footprint_from_the_stl():
    fp = geo.base_footprint("left")
    lo, hi = fp.contact_outline.min(axis=0), fp.contact_outline.max(axis=0)
    np.testing.assert_allclose(lo * 1e3, [-69.285, -45.430], atol=0.01)
    np.testing.assert_allclose(hi * 1e3, [69.296, 66.159], atol=0.01)
    assert fp.plan_hull[:, 1].max() * 1e3 == pytest.approx(81.140, abs=0.01)  # the controller-cover slot overhangs the bottom face
    assert geo.polygon_signed_area(fp.contact_outline) > 0  # CCW
    assert fp.plate_top_z * 1e3 == pytest.approx(15.1, abs=0.05)
    # Four 5.0 mm holes through the 15.1 mm bottom plate on an 80.2 x 60.0 mm pattern.
    assert len(fp.holes) == 4
    c = np.array([h.centre for h in fp.holes]) * 1e3
    np.testing.assert_allclose(sorted(c[:, 0]), [-40.09, -40.09, 40.10, 40.10], atol=0.02)
    np.testing.assert_allclose(sorted(c[:, 1]), [-14.43, -14.43, 45.57, 45.57], atol=0.02)
    for h in fp.holes:
        assert h.diameter * 1e3 == pytest.approx(5.0, abs=0.02)
        assert 10e-3 < h.wall_depth <= fp.plate_top_z + 1e-6
    rec = [h.top_recess_diameter for h in fp.holes if h.top_recess_diameter is not None]
    assert len(rec) >= 3 and all(r * 1e3 == pytest.approx(9.69, abs=0.05) for r in rec)
    # Every hole lies inside the bottom outline.
    from matplotlib.path import Path

    assert Path(fp.contact_outline).contains_points(c / 1e3).all()


def test_right_base_is_the_same_part():
    a, b = geo.base_footprint("left"), geo.base_footprint("right")
    np.testing.assert_allclose(a.contact_outline, b.contact_outline)
    assert [h.centre for h in a.holes] == [h.centre for h in b.holes]


def test_keepout_holds_every_sampled_tier1_footprint(shirt):
    cfg = Tier1Config()
    grid = geo.Grid()
    keep = geo.shirt_keepout(shirt, cfg, clearance=0.0, grid=grid)
    for seed in range(40):
        st = sample_tier1_start(seed, shirt, cfg)
        o = st.outline_zone()
        # densify the outline so edges are tested too
        pts = np.vstack([o[i] + t * (o[(i + 1) % len(o)] - o[i]) for i in range(len(o)) for t in np.linspace(0, 1, 6)])
        i, j = grid.index(pts)
        # a boundary point may sit in a cell whose centre is just outside: allow one cell
        near = np.zeros(len(pts), bool)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                near |= keep[i + di, j + dj]
        assert near.all(), seed
    i, j = grid.index(np.array([[1.2, 1.2], [0.0, -0.9]]))
    assert not keep[i, j].any()


def test_keepout_clearance_grows_the_region(shirt):
    cfg = Tier1Config()
    a = geo.shirt_keepout(shirt, cfg, 0.0)
    b = geo.shirt_keepout(shirt, cfg, 0.05)
    assert (a <= b).all() and b.sum() > a.sum()


def test_forbidden_cells_match_the_footprint(shirt):
    cfg = Tier1Config()
    grid = geo.Grid()
    keep = geo.shirt_keepout(shirt, cfg, 0.02, grid)
    hull = geo.base_footprint().plan_hull
    yaw = math.radians(30)
    forb = geo.forbidden_base_cells(keep, hull, yaw, grid)
    off = geo.footprint_cells(hull, yaw, grid)
    rng = np.random.default_rng(0)
    for _ in range(200):
        i, j = rng.integers(60, grid.n - 60, size=2)
        overlap = keep[i + off[:, 0], j + off[:, 1]].any()
        assert forb[i, j] == overlap


def test_frame_transforms_round_trip():
    rng = np.random.default_rng(1)
    pts = rng.normal(size=(50, 2))
    x, y, yaw = 0.3, -0.4, 1.1
    world = geo.transform(pts, x, y, yaw)
    np.testing.assert_allclose(geo.to_base_frame(world, x, y, yaw), pts, atol=1e-12)


def test_polygons_clear_is_exact_for_squares():
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    other = sq + [1.5, 0.0]
    assert geo.polygons_clear(sq, other, 0.49)
    assert not geo.polygons_clear(sq, other, 0.51)
    diag = sq + [1.3, 1.4]  # corner-to-corner distance 0.5
    assert geo.polygons_clear(diag, sq, 0.49) and not geo.polygons_clear(diag, sq, 0.51)
    assert not geo.polygons_clear(sq, sq + 0.5, 0.0)
