"""Placement search (decision 007): leximin ranking, two-arm item logic, frames, choice rule."""

from __future__ import annotations

import math

import numpy as np
import pytest

from training.garment import flat_shirt as fs
from training.garment.tier1 import Tier1Config
from training.studies.placement import geometry as geo
from training.studies.placement import reach_map as rm
from training.studies.placement import search as se
from training.studies.placement import study as st
from training.studies.placement import verify as ve


def test_leximin_prefers_the_better_worst_case():
    c = np.array([
        [10, 50, 90],  # worst 10
        [11, 12, 13],  # worst 11: wins although its sum is smaller
        [11, 12, 12],
    ])
    assert se.leximin_best(c) == 1
    assert se.leximin_key(c[1]) > se.leximin_key(c[2]) > se.leximin_key(c[0])
    tie = np.array([[5, 7], [7, 5]])  # equal sorted rows: either is fine, the result is one of them
    assert se.leximin_best(tie) in (0, 1)


def test_grouped_leximin_ranks_the_first_group_first():
    # columns: group 1 = (0, 1), group 2 = (2,)
    c = np.array([
        [5, 6, 100],
        [6, 6, 0],  # better worst case in group 1 wins despite group 2
        [6, 6, 1],  # ... and group 2 breaks the tie
    ])
    g = [[0, 1], [2]]
    assert se.leximin_best(c, g) == 2
    assert se.leximin_key(c[2], g) > se.leximin_key(c[1], g) > se.leximin_key(c[0], g)


def test_objective_groups_are_keypoints_then_hem_then_core_pairs():
    it = geo.items()
    g = se.objective_groups(it)
    assert [it.names[i] for i in g[0]] == list(it.kp)
    assert [it.names[i] for i in g[1]] == ["hem_any"]
    assert [it.names[i] for i in g[2]] == it.core_side_pairs
    assert it.core_side_pairs == ["pair:left_side:hem_left", "pair:left_side:shoulder_left",
                                  "pair:right_side:hem_right", "pair:right_side:shoulder_right"]


def test_pair_counts_two_arm_hem_logic():
    names = ["kp:a", "pair:hem_up:bottom_left_corner", "pair:hem_up:bottom_right_corner", "relay:x:1", "relay:x:2"]
    S = 8
    cov = np.zeros((3, 5, S), bool)
    cov[0, 3, :] = True  # stage 1 by pose 0 everywhere
    cov[1, 4, 2:] = True  # stage 2 by pose 1 on 2-7
    cov[0, 0, :4] = True  # pose 0 covers kp:a on samples 0-3
    cov[1, 0, 4:] = True  # pose 1 on samples 4-7
    cov[0, 1, :] = True  # pose 0 reaches the left corner everywhere
    cov[1, 2, :6] = True  # pose 1 reaches the right corner on 0-5
    cov[2, 1, :] = True
    cov[2, 2, :] = True  # pose 2 reaches both corners everywhere, alone
    bits = np.packbits(cov, axis=2)
    c = se.pair_counts(bits, 0, np.array([1, 2]), names)
    # kp OR; right corner by pose 1 on 0-5; relays; hem2 = left by 0 + right by 1 on 0-5; relay = stage 1 and 2 on 2-7;
    # hem_any = hem2 or relay = 0-7
    assert list(c[0]) == [8, 8, 6, 8, 6, 6, 6, 8]
    assert c[1][5] == 8  # pose 0 left + pose 2 right
    assert c[1][6] == 0  # pose 2 has no stage 2
    assert c[1][7] == 8
    c2 = se.pair_counts(bits, 1, np.array([0]), names)
    assert c2[0][5] == 6 and c2[0][6] == 6 and c2[0][7] == 8  # same pair the other way round


def test_canonical_frame_puts_the_bases_toward_minus_y():
    pa, pb = se.Pose(0.6, 0.1, 0.3), se.Pose(0.2, 0.7, -1.0)
    theta, qa, qb = st.canonicalize(pa, pb)
    mid = np.array([(qa.x + qb.x) / 2, (qa.y + qb.y) / 2])
    assert abs(mid[0]) < 1e-12 and mid[1] < 0
    assert math.hypot(qa.x - qb.x, qa.y - qb.y) == pytest.approx(math.hypot(pa.x - pb.x, pa.y - pb.y))
    assert math.hypot(qa.x, qa.y) == pytest.approx(math.hypot(pa.x, pa.y))
    # base yaw relative to the shirt is preserved: (base yaw - shirt yaw) is the same in both frames
    d0 = (pa.yaw - 0.0) % (2 * math.pi)
    d1 = (qa.yaw - theta) % (2 * math.pi)
    assert d0 == pytest.approx(d1)


def test_flanking_layout_puts_the_bases_on_the_x_axis():
    pa, pb = se.Pose(0.45, 0.30, 0.3), se.Pose(-0.47, -0.25, -1.0)  # across the shirt centre
    assert st.layout_kind(pa, pb) == "flanking"
    theta, qa, qb = st.canonicalize(pa, pb)
    assert abs(qa.y - qb.y) < 1e-12  # base-to-base line horizontal
    assert abs(theta) <= math.pi / 2 + 1e-12  # the collar keeps a +y component
    p = ve.assign_sides(qa, qb)
    assert p.left.x < p.right.x
    assert "flank" in st.collar_direction(theta, "flanking")


def test_assign_sides_names_the_left_arm_from_the_arms_view():
    p = ve.assign_sides(se.Pose(0.3, -0.5, 0.0), se.Pose(-0.3, -0.5, 0.0))
    assert p.left.x < 0 < p.right.x
    q = ve.assign_sides(se.Pose(0.6, 0.2, 0.0), se.Pose(0.6, -0.2, 0.0))  # arms at +x looking toward -x
    assert q.left.y < 0 < q.right.y
    assert st.layout_kind(se.Pose(0.3, -0.5, 0.0), se.Pose(-0.3, -0.5, 0.0)) == "one_side"


def test_choose_rules():
    sizes = {n: {"params": c.params} for n, c in list(fs.size_candidates().items())[:3]}
    names = list(sizes)

    def r(size, pol, gate, relay, key=(1,)):
        return {"size": size, "policy": pol, "gate_a_worst_eroded": gate, "gate_a_relay_worst_eroded": relay,
                "key_eroded": list(key), "hypothetical": None}

    def area(n):
        return np.prod(fs.flat_span(sizes[n]["params"]))

    base = [r(n, p, 0.5, 0.5) for n in names for p in st.POLICY_ORDER]
    res = list(base)
    res[0] = r(names[0], "top_down", 1.0, 1.0)
    res[3] = r(names[1], "top_down", 1.0, 1.0)
    assert st.choose(res, sizes) == {"rule": 1, "size": max(names[:2], key=area), "policy": "top_down"}
    res = list(base)
    res[3] = r(names[1], "top_down", 0.0, 1.0)
    assert st.choose(res, sizes) == {"rule": 2, "size": names[1], "policy": "top_down"}
    res = list(base)
    res[-1] = r(names[2], "with_scoop", 0.0, 1.0)
    assert st.choose(res, sizes) == {"rule": 3, "size": names[2], "policy": "with_scoop"}
    res = [r(n, p, 0.5, 0.4, key=(k,)) for k, n in enumerate(names) for p in st.POLICY_ORDER]
    res.append({**r(names[0], "with_scoop", 1.0, 1.0, key=(99,)), "hypothetical": "x0.5"})  # never chosen
    assert st.choose(res, sizes) == {"rule": 4, "size": names[2], "policy": "with_scoop"}


def test_hypothetical_jobs_scale_the_smallest_size_and_shrink_the_zone():
    sizes = st.size_options()
    jobs = st.hypothetical_jobs(sizes)
    assert all(j["hypothetical"] for j in jobs)
    assert len(jobs) == (len(st.HYPOTHETICAL_SCALES) + len(st.HYPOTHETICAL_ZONES)) * len(st.POLICY_ORDER)
    xs = sizes["gildan_5000B_youth_XS"]["params"]
    j = next(j for j in jobs if j["size"].endswith("x0.5"))
    assert j["params"].body_width == pytest.approx(0.5 * xs.body_width)
    z = [j for j in jobs if "pos_range" in j]
    assert {(j["pos_range"], j["yaw_range_deg"]) for j in z} == set(st.HYPOTHETICAL_ZONES)


def test_scaled_zone_samples():
    s = geo.zone_samples(0.04, 10.0)
    assert max(abs(x.dx) for x in s) == pytest.approx(0.04)
    assert max(abs(math.degrees(x.dyaw)) for x in s) == pytest.approx(10.0)
    assert st.coarse_mask_scaled(s, Tier1Config(pos_range=0.04, yaw_range=math.radians(10))).sum() == 81
    assert st.coarse_mask_scaled(geo.zone_samples(), Tier1Config()).sum() == 81


def test_evaluate_pair_extremes():
    shirt = fs.size_candidates()["gildan_5000B_youth_XS"].params
    samples = geo.zone_samples()[:10]
    targets = geo.targets_zone(shirt, samples, Tier1Config())
    items = geo.items()
    full = np.ones((len(rm.R_GRID_M), len(rm.PHI_GRID_DEG)), bool)
    empty = np.zeros_like(full)
    a, b = se.Pose(-0.3, -0.7, 0.0), se.Pose(0.3, -0.7, 0.0)
    ev = se.evaluate_pair(full, full, a, b, targets, items)
    # everything within the maps' radius (0.56 m) of a base counts; far targets do not
    ev0 = se.evaluate_pair(empty, empty, a, b, targets, items)
    assert not any(ev0[n].any() for n in items.names)
    near = se.evaluate_pair(full, full, se.Pose(0.0, -0.05, 0.0), se.Pose(0.0, 0.05, 0.0), targets, items)
    assert near["kp:collar_back"].all()
    assert ev["hem2"].dtype == bool


def test_policies_grow_monotonically():
    fams = [set(se.POLICIES[p]["pick"]) for p in st.POLICY_ORDER]
    assert fams[0] < fams[1] < fams[2]
    assert set(se.POLICIES["top_down"]["pick"]) == {"td_pick"}
    for p in se.POLICIES.values():
        assert "scoop30" not in p["place"]
        assert set(p["pick"]) | set(p["place"]) <= set(rm.FAMILIES)


def test_min_base_distance_clears_any_two_yaws():
    fp = geo.base_footprint()
    d = se.min_base_distance(fp)
    rng = np.random.default_rng(3)
    for _ in range(50):
        y1, y2, ang = rng.uniform(-math.pi, math.pi, 3)
        a = geo.transform(fp.plan_hull, 0.0, 0.0, y1)
        b = geo.transform(fp.plan_hull, d * math.cos(ang), d * math.sin(ang), y2)
        assert geo.polygons_clear(a, b, se.BASE_CLEARANCE_M - 1e-9)
