"""Post-hoc checks of the placement study (checks.py, decision 007): hem-fold lens, exact-IK example, two Tier-1 squares."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from training.garment import flat_shirt as fs
from training.garment.tier1 import Tier1Config
from training.studies.placement import checks as ck
from training.studies.placement import geometry as geo
from training.studies.placement import reach_map as rm
from training.studies.placement import search as se

REPO = Path(__file__).resolve().parents[1]
COARSE = geo.Grid(x0=-1.4, y0=-1.4, h=0.02, n=141)


def _annulus(r_lo: float, r_hi: float) -> np.ndarray:
    r = np.array(rm.R_GRID_M)[:, None]
    return np.broadcast_to((r >= r_lo - 1e-9) & (r <= r_hi + 1e-9), (len(rm.R_GRID_M), len(rm.PHI_GRID_DEG))).copy()


def test_keepout_scales_default_is_the_union_of_the_single_sizes():
    p = fs.size_candidates()[ck.SIZE].params
    cfg = Tier1Config(pos_range=0.04, yaw_range=math.radians(10))
    full = geo.shirt_keepout(p, cfg, 0.02, COARSE)
    parts = [geo.shirt_keepout(p, cfg, 0.02, COARSE, scales=(s,)) for s in geo.SCALE_STEPS]
    np.testing.assert_array_equal(full, parts[0] | parts[1] | parts[2])
    assert parts[0].sum() < parts[2].sum()


def test_lens_keepout_variants():
    p = fs.size_candidates()[ck.SIZE].params
    cfg = Tier1Config(pos_range=0.04, yaw_range=math.radians(10))
    nom = ck.lens_keepout(p, cfg, "nominal_own", 0.9, COARSE)
    swept = ck.lens_keepout(p, cfg, "swept_own", 0.9, COARSE)
    study = ck.lens_keepout(p, cfg, "study", None, COARSE)
    assert not (nom & ~swept).any() and swept.sum() > nom.sum()
    assert not (swept & ~study).any() and study.sum() > swept.sum()


def _lens(r_hi: float, keep: np.ndarray, grid: geo.Grid = geo.Grid()) -> dict:
    p = fs.size_candidates()[ck.SIZE].params
    cfg = Tier1Config(pos_range=0.0, yaw_range=0.0)
    samples = geo.zone_samples(0.0, 0.0)
    targets = geo.targets_zone(p, samples, cfg)
    counted = np.array([abs(s.scale - 0.9) < 1e-12 for s in samples])
    tables = {"t": np.stack([_annulus(0.12, r_hi), _annulus(0.12, r_hi)])}
    return ck.corner_coverage(targets, keep, tables, geo.base_footprint("left"), counted, grid,
                              step=0.03, yaw_step_deg=30.0, corners=("bottom_right_corner",))["bottom_right_corner"]["t"]


def test_a_034_m_reach_finds_the_lens_beside_a_fixed_x09_shirt():
    # hem corner (0.091, -0.234) and its place (0.091, +0.234): two 0.34 m discs overlap out to x = 0.34,
    # past the body's side (0.183) plus 2 cm plus the base, so a base fits beside the body below the sleeve.
    p = fs.size_candidates()[ck.SIZE].params
    keep = ck.lens_keepout(p, Tier1Config(pos_range=0.0, yaw_range=0.0), "nominal_own", 0.9)
    b = _lens(0.34, keep)
    assert b["count"] == 125
    assert 0.25 <= b["pose"][0] <= 0.34 and abs(b["pose"][1]) <= 0.04


def test_a_025_m_reach_puts_the_lens_on_the_shirt():
    p = fs.size_candidates()[ck.SIZE].params
    keep = ck.lens_keepout(p, Tier1Config(pos_range=0.0, yaw_range=0.0), "nominal_own", 0.9)
    assert _lens(0.25, keep)["count"] == 0


def test_a_keepout_over_the_whole_table_leaves_no_legal_pose():
    keep = np.ones((geo.Grid().n, geo.Grid().n), bool)
    assert _lens(0.34, keep) == {"count": 0, "pose": None}


def test_lens_table_bounds_both_corners_by_the_worse_one():
    raw = [{"zone": [0.02, 5.0], "variant": "study", "by_scale": {"0.9": {"n": 125, "corners": {
        "bottom_left_corner": {"top_down|full": {"count": 7, "pose": [0, 0, 0]}},
        "bottom_right_corner": {"top_down|full": {"count": 3, "pose": [1, 0, 0]}}}}}}]
    t = ck.lens_table(raw)
    cell = t["top_down|full"]["+-2 cm, +-5 deg"]["study"]["0.9"]
    assert cell["count_both_corners_bound"] == 3 and cell["n"] == 125


def test_lens_tasks_cover_every_zone_and_variant():
    tasks = ck.lens_tasks()
    assert len(tasks) == len(ck.LENS_ZONES) * (2 * len(geo.SCALE_STEPS) + 1)
    assert ((0.08, 20.0), "study", None) in tasks and ((0.0, 0.0), "nominal_own", 0.9) in tasks


def test_polygon_distance_exact():
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    assert ck.polygon_distance_exact(sq, sq + [2.0, 0.0]) == 1.0
    assert abs(ck.polygon_distance_exact(sq, sq + [2.0, 3.0]) - math.hypot(1.0, 2.0)) < 1e-12
    assert ck.polygon_distance_exact(sq, sq + [0.5, 0.5]) == 0.0
    # a plus sign: the bars cross without either holding a vertex of the other
    h = np.array([[-2, -0.1], [2, -0.1], [2, 0.1], [-2, 0.1]])
    assert ck.polygon_distance_exact(h, h[:, ::-1].copy()) == 0.0


def test_swept_clearance_against_hand_cases():
    p = fs.size_candidates()[ck.SIZE].params
    o = fs.outline(p.scaled(max(geo.SCALE_STEPS)))
    k = int(np.argmax(o[:, 0]))
    xmax, y = o[k]
    tiny = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float) * 0.001
    hull = tiny + [xmax + 0.08 + 0.05 + 0.001, y]
    # axis-aligned +-8 cm square: the swept set ends at xmax + 0.08, so the gap is 5 cm
    d0 = ck.swept_clearance(p, 0.0, 0.0, [hull], pos_range=0.08, yaw_range=0.0, yaw_steps=3)[0]
    assert abs(d0 - 0.05) < 1e-4
    # the same square turned 45 deg reaches 0.08 * sqrt(2) along x
    d45 = ck.swept_clearance(p, 0.0, math.radians(45), [hull], pos_range=0.08, yaw_range=0.0, yaw_steps=3)[0]
    assert abs(d45 - (0.13 - 0.08 * math.sqrt(2))) < 1e-4
    # decision 020's +-2 cm square: the gap grows by the 6 cm the square shrank
    d2 = ck.swept_clearance(p, 0.0, 0.0, [hull], pos_range=0.02, yaw_range=0.0, yaw_steps=3)[0]
    assert abs(d2 - 0.11) < 1e-4


def test_the_clearance_check_names_its_zone():
    """No default zone: the post-hoc checks re-check placement files made on spec 1's zone and on decision 020's."""
    import pytest

    p = fs.size_candidates()[ck.SIZE].params
    with pytest.raises(TypeError):
        ck.swept_clearance(p, 0.0, 0.0, [np.zeros((3, 2))])  # type: ignore[call-arg]
    pj = {"zone": {"position_range_m": 0.08, "yaw_range_deg": 20.0}}
    assert ck.placement_zone(pj) == (0.08, math.radians(20.0))


def test_the_published_bases_clear_the_shirt_under_both_squares():
    pj = json.loads((REPO / "models" / "rig" / "placement.json").read_text())
    f = ck.frames_check(pj)
    for square in ("canonical_square", "shirt_aligned_square"):
        for side in ("left", "right"):
            assert f["clearance_m"][square][side] >= se.SHIRT_CLEARANCE_M, (square, side)


def test_exact_ik_reaches_the_hem_corner_and_the_collar_line_from_beside_a_fixed_x09_shirt():
    # Synthetic all-reachable maps: the IK tries every yaw, so the test does not need the study's maps.
    shape = (len(rm.R_GRID_M), len(rm.PHI_GRID_DEG), len(rm.PSI_GRID_DEG))
    maps = {n: rm.ReachMap(n, np.ones(shape, bool), np.ones(shape, bool), np.zeros(shape + (6,)),
                           *(np.zeros(shape),) * 5) for n in rm.FAMILIES}
    pj = json.loads((REPO / "models" / "rig" / "placement.json").read_text())
    park = np.array(pj["arms"]["right"]["park_q_rad"])
    e = ck.exact_example(maps, park)
    assert e["pick"]["ok"] and e["place"]["ok"]
    assert e["pick"]["family"] == "td_pick" and e["place"]["family"] == "td_place"
    assert abs(e["pick"]["r_base"] - 0.3137) < 5e-4
    assert e["base_hull_to_shirt_m"] >= se.SHIRT_CLEARANCE_M
    assert e["legal_one_pose"] == {"x0.9 shirt alone": True, "x0.9-1.1 (the study's sizes)": False}


def _rows(sets_l: list[set], sets_r: list[set], S: int = 16) -> np.ndarray:
    def pack(s):
        v = np.zeros(S, bool)
        v[list(s)] = True
        return np.packbits(v)

    return np.array([np.concatenate([pack(a), pack(b)]) for a, b in zip(sets_l, sets_r)])


def test_best_hem2_pair_takes_one_arm_per_corner_on_the_same_samples():
    rows = _rows([set(range(8)), set(), set(), set(range(16))],
                 [set(), set(range(4, 12)), set(range(4)), set()])
    # row 3 (left corner on every sample) with row 1 (right corner on 4..11): 8 samples
    c, a, b = ck.best_hem2_pair(rows)
    assert c == 8 and {a, b} == {1, 3}


def test_best_hem2_pair_never_pairs_a_pose_with_itself():
    rows = _rows([set(range(10)), set()], [set(range(10)), {0}])
    c, a, b = ck.best_hem2_pair(rows, chunk=1)
    assert c == 1 and {a, b} == {0, 1}
    assert ck.best_hem2_pair(rows[:1]) == (0, -1, -1)


def test_coverage_rows_and_the_pair_bound_beside_a_fixed_x09_shirt():
    p = fs.size_candidates()[ck.SIZE].params
    cfg = Tier1Config(pos_range=0.0, yaw_range=0.0)
    samples = geo.zone_samples(0.0, 0.0)
    targets = geo.targets_zone(p, samples, cfg)
    keep = ck.lens_keepout(p, cfg, "nominal_own", 0.9)
    tables = {"t": np.stack([_annulus(0.12, 0.34), _annulus(0.12, 0.34)])}
    U, X = ck.coverage_rows(targets[:125], keep, tables, geo.base_footprint("left"), step=0.03, yaw_step_deg=30.0)["t"]
    assert U.shape[0] == X.shape[0] > 0
    c, a, b = ck.best_hem2_pair(U)
    assert c == 125  # the x0.9 samples (one pose): an arm on each side of the body, each beside its corner
    assert X[a][0] * X[b][0] < 0


# Review of PR #5, round 3: two distinct base poses can share one coverage row (rows are unique); the pair of them
# is a legal pair when they stand at least min_base_distance apart, so the bound must allow that row with itself.


def test_best_hem2_pair_pairs_a_row_with_itself_when_two_far_poses_share_it():
    rows = _rows([set(range(10)), set()], [set(range(10)), {0}])
    assert ck.best_hem2_pair(rows, chunk=1)[0] == 1  # one pose per row: never with itself
    c, a, b = ck.best_hem2_pair(rows, chunk=1, self_ok=np.array([True, False]))
    assert (c, a, b) == (10, 0, 0)
    # ties go to two distinct rows
    rows = _rows([set(range(4)), set()], [set(range(4)), set(range(4))])
    c, a, b = ck.best_hem2_pair(rows, self_ok=np.array([True, True]))
    assert c == 4 and a != b


def test_farthest_pair_is_exact_for_hull_and_collinear_points():
    rng = np.random.default_rng(0)
    pts = rng.uniform(-1, 1, (300, 2))
    i, j, d = ck.farthest_pair(pts)
    D = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    assert d == np.max(D) and np.linalg.norm(pts[i] - pts[j]) == d
    line = np.column_stack([np.linspace(0, 1, 50), 2 * np.linspace(0, 1, 50)])
    i, j, d = ck.farthest_pair(line[::-1])
    assert d == np.linalg.norm(line[0] - line[-1])
    assert ck.farthest_pair(np.zeros((3, 2)))[2] == 0.0


def test_coverage_rows_pairs_two_far_poses_with_the_same_row():
    p = fs.size_candidates()[ck.SIZE].params
    cfg = Tier1Config(pos_range=0.0, yaw_range=0.0)
    samples = geo.zone_samples(0.0, 0.0)
    targets = geo.targets_zone(p, samples, cfg)
    keep = ck.lens_keepout(p, cfg, "nominal_own", 0.9)
    fp = geo.base_footprint("left")
    full = _annulus(0.04, 0.56)  # a base anywhere near the body reaches every corner and place point
    dmin = se.min_base_distance(fp)
    U, X, far = ck.coverage_rows(targets[:125], keep, {"t": np.stack([full, full])}, fp, step=0.03, yaw_step_deg=30.0,
                                 self_distance=dmin)["t"]
    assert far, "no row shared by two legal poses far enough apart"
    for k, (pa, pb) in far.items():
        assert math.hypot(pa[0] - pb[0], pa[1] - pb[1]) >= dmin
    ok = np.zeros(len(U), bool)
    ok[list(far)] = True
    c, a, b = ck.best_hem2_pair(U, self_ok=ok)
    assert c == 125
    # without the far flag the same call keeps its old meaning
    assert ck.coverage_rows(targets[:125], keep, {"t": np.stack([full, full])}, fp, step=0.03, yaw_step_deg=30.0)["t"][0].shape == U.shape


def test_hem2_registry_line_carries_supersedes_and_the_self_pair_flags(tmp_path, monkeypatch):
    import datetime as dt

    monkeypatch.setattr(ck, "REPO_ROOT", tmp_path)
    (tmp_path / "experiments").mkdir()
    doc = {"zones": [{"zone": [0.08, 20.0], "n": 375, "tables": {
        "with_scoop|full": {"bound": 7, "unique_rows": 9, "self_pair_rows": 0, "self_pair": False,
                            "poses": [[0.1, 0.2, 30.0], [-0.4, 0.2, 90.0]], "base_distance_ok": True},
        "top_down|full": {"bound": 0, "unique_rows": 0, "self_pair_rows": 0, "self_pair": False}}}],
        "search_hem2_map": {}}
    ck._record_hem2_line("RUN", dt.datetime(2026, 12, 2), {"dirty": False}, {"k": 1}, 1.0, doc, "maps.npz", "OLD")
    line = json.loads((tmp_path / "experiments" / "registry.jsonl").read_text())
    assert line["supersedes"] == "OLD"
    m = line["metrics"]["hem2_bound"]
    assert m["with_scoop|full|+-8 cm, +-20 deg"]["self_pair"] is False
    assert m["with_scoop|full|+-8 cm, +-20 deg"]["self_pair_rows"] == 0
    assert "poses" not in m["top_down|full|+-8 cm, +-20 deg"]
    ck._record_hem2_line("RUN2", dt.datetime(2026, 12, 2), {"dirty": False}, {"k": 1}, 1.0, doc, "maps.npz")
    assert "supersedes" not in json.loads((tmp_path / "experiments" / "registry.jsonl").read_text().splitlines()[1])
