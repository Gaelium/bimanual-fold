"""Gate A zone frontier (placement study 3.8, decision 007): policies, zone order, pruning, frontier, targets, re-evaluation."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from training.garment import flat_shirt as fs
from training.studies.placement import frontier as fr
from training.studies.placement import geometry as geo
from training.studies.placement import reach_map as rm
from training.studies.placement import search as se
from training.studies.placement import study as st

REPO = Path(__file__).resolve().parents[1]


def test_the_steep_policy_is_top_down_plus_the_75_and_60_deg_pinches():
    assert se.policy_families("from_above_60") == {"pick": ("td_pick", "tilt75", "tilt60"),
                                                   "place": ("td_place", "tilt75", "tilt60")}
    for p in st.POLICY_ORDER:
        assert se.policy_families(p) is se.POLICIES[p]
    with pytest.raises(KeyError):
        se.policy_families("nope")


def test_the_study_config_does_not_change():
    # the extra policy lives outside POLICIES, so the study's own run, config and hash are unchanged
    assert set(se.POLICIES) == {"top_down", "from_above", "with_scoop"}
    assert set(st.study_config()["policies"]) == set(st.POLICY_ORDER)


def test_policies_are_nested_least_tilted_first():
    P = fr.POLICY_ORDER
    assert P == ("top_down", "from_above_60", "from_above", "with_scoop")
    for i, p in enumerate(P):
        for j, q in enumerate(P):
            assert fr.policy_within(p, q) == (i <= j), (p, q)


def test_policy_tables_of_the_steep_policy_are_the_union_of_its_families():
    shape = (len(rm.R_GRID_M), len(rm.PHI_GRID_DEG), len(rm.PSI_GRID_DEG))
    maps = {}
    for k, n in enumerate(rm.FAMILIES):
        ok = np.zeros(shape, bool)
        ok[10 + 3 * k, 5 * k, 0] = True  # one distinct reachable cell per family
        maps[n] = rm.ReachMap(n, ok, ok.copy(), np.zeros(shape + (6,)), *(np.zeros(shape),) * 5)
    pick, place = se.policy_tables(maps, "from_above_60", eroded=False)
    want_pick = maps["td_pick"].any_yaw | maps["tilt75"].any_yaw | maps["tilt60"].any_yaw
    np.testing.assert_array_equal(pick, want_pick)
    assert not (pick & maps["tilt45"].any_yaw).any() and not (pick & maps["scoop30"].any_yaw).any()
    assert not (place & maps["td_pick"].any_yaw).any()


def test_zone_grid_order_and_volume():
    cs = fr.cells()
    assert len(cs) == 16 and (0.02, 5.0) in cs and (0.06, 15.0) in cs
    assert fr.inside((0.02, 5.0), (0.06, 15.0)) and fr.inside((0.03, 10.0), (0.03, 10.0))
    assert not fr.inside((0.03, 15.0), (0.06, 10.0)) and not fr.inside((0.06, 10.0), (0.03, 15.0))
    assert fr.level((0.02, 5.0)) == 0 and fr.level((0.06, 15.0)) == 6
    for a in cs:
        for b in cs:
            if a != b and fr.inside(a, b):
                assert fr.level(a) < fr.level(b)
    assert fr.zone_volume(fr.FROZEN_ZONE) == 1.0
    assert fr.zone_volume((0.04, 10.0)) == pytest.approx(0.125)
    assert fr.label((0.03, 7.5)) == "+-3 cm, +-7.5 deg"


def test_the_study_cells_are_its_two_hypothetical_zones_on_the_grid():
    assert fr.study_cells() == [(0.02, 5.0), (0.04, 10.0)]


def _rec(policy, cell, ok, source="searched", pose=0.0):
    return {"policy": policy, "d_m": cell[0], "theta_deg": cell[1], "label": fr.label(cell), "source": source, "from": None,
            "pose_a": [pose, 0.0, 0.0], "pose_b": [-pose, 0.0, 0.0], "pass": ok, "relay_pass": ok,
            "eroded": {}, "map": {}}


class World:
    """A fake landscape: under policy p the search finds a pass iff zone_volume <= cap[p] (except the `miss`
    keys). A placement found for a zone passes every zone inside it under that policy or a more tilted one;
    under a less tilted policy only where that policy passes anyway, or for the `cross` (key, from-policy) pairs."""

    def __init__(self, cap, miss=(), cross=()):
        self.cap, self.miss, self.cross = cap, set(miss), set(cross)
        self.searched: list = []
        self.reevaluated: list = []

    def ok(self, k):
        return fr.zone_volume(k[1]) <= self.cap[k[0]] + 1e-12

    def search(self, keys):
        self.searched += keys
        return [_rec(k[0], k[1], self.ok(k) and k not in self.miss) for k in keys]

    def reevaluate(self, k, container):
        c2 = (container["d_m"], container["theta_deg"])
        self.reevaluated.append((k, container["policy"], c2))
        ok = fr.inside(k[1], c2) and (fr.policy_within(container["policy"], k[0]) or self.ok(k)
                                      or (k, container["policy"]) in self.cross)
        return _rec(k[0], k[1], ok, "reevaluated")


def test_resolve_prunes_cells_inside_a_passing_cell():
    caps = {"top_down": -1.0, "from_above_60": fr.zone_volume((0.03, 7.5)), "from_above": fr.zone_volume((0.04, 7.5)),
            "with_scoop": fr.zone_volume((0.04, 7.5))}
    w = World(caps)
    recs, stats = fr.resolve(fr.POLICY_ORDER, {}, w.search, w.reevaluate)
    assert len(recs) == 64
    # every fake pass is found, and no cell inside a passing cell was searched
    for k, r in recs.items():
        assert r["pass"] == w.ok(k), k
    for k in w.searched:  # bigger zones are resolved first, so a passing container would have pruned k
        assert not any(recs[k2]["pass"] and fr.inside(k[1], k2[1]) and fr.policy_within(k2[0], k[0])
                       for k2 in recs if fr.level(k2[1]) > fr.level(k[1]))
    assert ("from_above_60", (0.02, 5.0)) not in w.searched  # inside the passing +-3 cm, +-7.5 deg
    assert recs[("from_above_60", (0.02, 5.0))]["source"] == "inherited"
    src = recs[("from_above_60", (0.02, 5.0))]["from"]  # the closest passing container (itself possibly inherited)
    assert src["policy"] == "from_above_60" and recs[("from_above_60", (src["d_m"], src["theta_deg"]))]["pass"]
    assert fr.level((src["d_m"], src["theta_deg"])) == 1
    assert stats["searched"] == len(w.searched) < 64
    assert stats["inherited"] > 0
    for p in fr.POLICY_ORDER:  # the frontier is the set of maximal passing cells of the fake landscape
        ok = [c for c in fr.cells() if w.ok((p, c))]
        assert sorted(fr.frontier(recs, p)) == sorted(c for c in ok if not any(c2 != c and fr.inside(c, c2) for c2 in ok))
    assert (0.03, 7.5) in fr.frontier(recs, "from_above_60") and (0.04, 7.5) in fr.frontier(recs, "from_above")
    assert fr.frontier(recs, "top_down") == []


def test_closure_repairs_a_search_that_missed_a_pass():
    caps = {p: fr.zone_volume((0.03, 7.5)) for p in fr.POLICY_ORDER} | {"top_down": -1.0}
    # the local search misses from_above at +-3 cm/+-7.5 deg, although from_above_60 passes there
    w = World(caps, miss={("from_above", (0.03, 7.5))})
    recs, stats = fr.resolve(fr.POLICY_ORDER, {}, w.search, w.reevaluate)
    r = recs[("from_above", (0.03, 7.5))]
    assert r["pass"] and r["source"] in ("closure", "inherited")
    assert r["from"]["policy"] == "from_above_60"


def test_known_rows_are_not_searched():
    known = {("from_above", (0.02, 5.0)): _rec("from_above", (0.02, 5.0), True, "study"),
             ("from_above", (0.04, 10.0)): _rec("from_above", (0.04, 10.0), False, "study")}
    w = World({p: -1.0 for p in fr.POLICY_ORDER})
    recs, stats = fr.resolve(fr.POLICY_ORDER, known, w.search, w.reevaluate)
    assert not set(known) & set(w.searched)
    assert recs[("from_above", (0.02, 5.0))]["source"] == "study" and stats["from_study"] == 2


def test_verification_targets_take_the_least_tilted_policy_and_its_neighbours():
    recs = {(p, c): _rec(p, c, False) for p in fr.POLICY_ORDER for c in fr.cells()}
    for c in ((0.02, 5.0), (0.03, 5.0), (0.02, 7.5), (0.03, 7.5), (0.02, 10.0)):
        recs[("from_above_60", c)]["pass"] = True
    for c in fr.cells():
        if fr.inside(c, (0.04, 15.0)):
            recs[("from_above", c)]["pass"] = True
    t = fr.verification_targets(recs)
    assert [x["policy"] for x in t] == ["from_above_60"] * 3
    # maximal passing cells: +-3/7.5 (volume 0.053) and +-2/10 (0.031): the larger wins
    assert t[0] == {"role": "largest passing zone", "policy": "from_above_60", "cell": (0.03, 7.5)}
    assert [x["cell"] for x in t[1:]] == [(0.04, 7.5), (0.03, 10.0)]
    assert fr.verification_targets({k: v | {"pass": False} for k, v in recs.items()}) == []


def test_largest_passing_zone_on_the_grid_edge_has_one_neighbour():
    recs = {(p, c): _rec(p, c, False) for p in fr.POLICY_ORDER for c in fr.cells()}
    for c in fr.cells():
        if c[0] <= 0.06 and c[1] <= 5.0:
            recs[("with_scoop", c)]["pass"] = True
    t = fr.verification_targets(recs)
    assert [x["cell"] for x in t] == [(0.06, 5.0), (0.06, 7.5)]


def test_evaluator_matches_a_direct_evaluation_and_checks_the_keep_out():
    params = fs.size_candidates()[fr.SIZE].params
    full = np.ones((len(rm.R_GRID_M), len(rm.PHI_GRID_DEG)), bool)
    tables = {p: {"eroded": (full, full), "full": (full, full)} for p in fr.POLICY_ORDER}
    ev = fr.Evaluator(params, tables)
    far = {"policy": "from_above", "d_m": 0.04, "theta_deg": 10.0, "pose_a": [-0.6, 0.0, 90.0], "pose_b": [0.6, 0.0, -90.0]}
    r = ev(("from_above", (0.02, 5.0)), far)
    assert r is not None and r["policy"] == "from_above" and r["d_m"] == 0.02
    targets, _ = ev.zone((0.02, 5.0))
    assert targets.shape == (375, len(geo.target_names()), 2)
    direct = se.evaluate_pair(full, full, se.Pose(-0.6, 0.0, math.radians(90.0)), se.Pose(0.6, 0.0, math.radians(-90.0)),
                              targets, geo.items())
    assert r["eroded"]["hem2"] == round(float(direct["hem2"].mean()), 4)
    assert r["pass"] == all(direct[n].all() for n in geo.items().gate_a)
    on_shirt = far | {"pose_a": [0.0, 0.0, 0.0]}  # a base on the shirt is not a valid placement
    assert ev(("from_above", (0.02, 5.0)), on_shirt) is None


def test_known_rows_come_from_the_study_result_format():
    items = geo.items()
    cov = {n: 1.0 for n in items.names}
    rows = [{"size": fr.SIZE, "policy": p, "default_orientation": False, "scale": 1.0, "pos_range_m": pr, "yaw_range_deg": yr,
             "pose_a": [0.1, 0.2, 30.0], "pose_b": [-0.1, -0.2, -150.0], "coverage_eroded": cov,
             "coverage_map": cov | {"hem2": 0.5}} for p in st.POLICY_ORDER for pr, yr in st.HYPOTHETICAL_ZONES]
    rows.append(rows[0] | {"scale": 0.5})  # a scaled-shirt row is not a zone row
    known = fr.known_from_study({"comparisons": rows})
    assert set(known) == {(p, c) for p in st.POLICY_ORDER for c in fr.study_cells()}
    r = known[("with_scoop", (0.04, 10.0))]
    assert r["pass"] and r["map"]["hem2"] == 0.5 and r["source"].startswith("study")


def test_the_figure_script_draws_a_frontier_document(tmp_path):
    recs = {(p, c): _rec(p, c, p != "top_down" and fr.inside(c, (0.03, 7.5))) for p in fr.POLICY_ORDER for c in fr.cells()}
    for r in recs.values():
        r["eroded"] = r["map"] = {"keypoints_worst": 1.0 if r["pass"] else 0.5, "hem2": 1.0 if r["pass"] else 0.0,
                                  "hem_any": 1.0, "keypoints_worst_item": "kp:sleeve_tip_left"}
    doc = {"size": fr.SIZE, "grid": {"d_m": fr.D_M, "theta_deg": fr.THETA_DEG}, "policies": {p: {} for p in fr.POLICY_ORDER},
           "cells": list(recs.values()), "frontier": {p: [list(c) for c in fr.frontier(recs, p)] for p in fr.POLICY_ORDER},
           "verified": [{"policy": "from_above_60", "cell": [0.03, 7.5], "gate_a_pass": True},
                        {"policy": "from_above_60", "cell": [0.04, 7.5], "gate_a_pass": False}], "run_id": None}
    src = tmp_path / "frontier.json"
    src.write_text(json.dumps(doc))
    out = tmp_path / "frontier.png"
    res = subprocess.run([sys.executable, str(REPO / "figures" / "placement_frontier.py"), "--json", str(src), "--out", str(out)],
                         capture_output=True, text=True, cwd=REPO)
    assert res.returncode == 0, res.stderr
    assert out.exists() and out.stat().st_size > 10_000


def test_a_more_tilted_policys_placement_is_cross_checked():
    # the search never finds a from_above_60 pass, but the from_above placement happens to pass under it at +-2/5
    caps = {"top_down": -1.0, "from_above_60": -1.0, "from_above": fr.zone_volume((0.02, 5.0)), "with_scoop": -1.0}
    w = World(caps, cross={(("from_above_60", (0.02, 5.0)), "from_above")})
    recs, stats = fr.resolve(fr.POLICY_ORDER, {}, w.search, w.reevaluate)
    r = recs[("from_above_60", (0.02, 5.0))]
    assert r["pass"] and r["source"] == "cross-check" and r["from"]["policy"] == "from_above"
    assert recs[("with_scoop", (0.02, 5.0))]["pass"]
    assert recs[("with_scoop", (0.02, 5.0))]["source"] in ("closure", "inherited", "cross-check")
    assert not recs[("top_down", (0.02, 5.0))]["pass"]
    assert stats["cross-check"] >= 1


def test_cross_check_all_reports_flips_and_improvements():
    def rec(policy, cell, ok, worst, pose):
        r = _rec(policy, cell, ok, pose=pose)
        r["eroded"] = r["map"] = {"gate_a_worst": worst, "gate_a_worst_item": "hem2"}
        return r

    recs = {("from_above", (0.03, 7.5)): rec("from_above", (0.03, 7.5), False, 0.5, 1.0),
            ("from_above", (0.02, 5.0)): rec("from_above", (0.02, 5.0), False, 0.0, 2.0),
            ("with_scoop", (0.02, 5.0)): rec("with_scoop", (0.02, 5.0), True, 1.0, 3.0),
            ("with_scoop", (0.06, 15.0)): rec("with_scoop", (0.06, 15.0), False, 0.1, 4.0)}
    calls = []

    def reevaluate(k, r2):  # the placement found at +-3 cm/7.5 deg (pose 1.0) passes on the smaller cell
        calls.append((k, r2["pose_a"][0]))
        ok = r2["pose_a"][0] == 1.0 and k == ("from_above", (0.02, 5.0))
        return rec(k[0], k[1], ok, 1.0 if ok else 0.2, r2["pose_a"][0])

    out = fr.cross_check_all(recs, reevaluate)
    assert out["flipped"] == [{"policy": "from_above", "cell": [0.02, 5.0], "from": {"policy": "from_above", "d_m": 0.03, "theta_deg": 7.5}}]
    assert out["improved"]["from_above|+-2 cm, +-5 deg"]["pass"]
    assert "from_above|+-3 cm, +-7.5 deg" not in out["improved"]  # 0.2 < its own 0.5
    assert "with_scoop|+-6 cm, +-15 deg" not in out["improved"]  # no other zone contains it
    # only placements of zones that contain the failing cell are tried; passing cells are not re-checked
    assert all(fr.inside(k[1], (0.06, 15.0)) for k, _ in calls) and ("with_scoop", (0.02, 5.0)) not in [k for k, _ in calls]
    assert out["evaluations"] == len(calls) == 1 + 3 + 0  # +-3/7.5 <- 6/15; +-2/5 <- 3/7.5, 2/5 scoop, 6/15; 6/15 <- none


def test_toddler_size_context_matches_the_chart_and_the_scaled_rows():
    ctx = fr.size_context()
    assert fr.TODDLER_CHART["rows"]["2T"] == (15.0, 11.0, 9.0)  # body length at front, chest, sleeve (in)
    assert ctx["youth_xs"]["chest_in"] == 16 and ctx["youth_xs"]["body_length_in"] == 20.5
    assert ctx["scaled"]["x0.5"]["chest_in"] == 8.0 and ctx["scaled"]["x0.6"]["body_length_in"] == 12.3
    two_t = ctx["toddler"]["2T"]
    assert two_t["chest_vs_xs"] == pytest.approx(11 / 16, abs=1e-3) and two_t["length_vs_xs"] == pytest.approx(15 / 20.5, abs=1e-3)
    # the smallest toddler size is bigger than the x0.6 row in chest and body length
    assert two_t["chest_in"] > ctx["scaled"]["x0.6"]["chest_in"] and two_t["body_length_in"] > ctx["scaled"]["x0.6"]["body_length_in"]
    w, l = two_t["flat_span_m_UNVERIFIED_proportions"]
    assert l == pytest.approx(15 * 0.0254, abs=1e-3) and 0.3 < w < 0.6
    assert ctx["scaled"]["x0.5"]["flat_span_m"][0] == pytest.approx(ctx["youth_xs"]["flat_span_m"][0] * 0.5, abs=1e-4)


def test_the_figure_rounds_like_the_report_and_never_prints_100_for_a_miss():
    """Review of PR #5, round 3: frontier.png printed 373/375 as 99.4% (floored) where report 3.8 prints 99.5%."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("placement_frontier_fig", REPO / "figures" / "placement_frontier.py")
    fig = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fig)
    assert fig.pct(373 / 375) == "99.5%"
    assert fig.pct(372 / 375) == "99.2%" and fig.pct(374 / 375) == "99.7%"
    assert fig.pct(1.0) == "100%"
    assert fig.pct(0.9996) == "99.9%"  # would round to 100.0: a miss never prints as 100
    for k in range(375):
        assert not fig.pct(k / 375).startswith("100")
