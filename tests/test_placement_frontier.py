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
    # Volumes are shares of spec 1's original zone (+-8 cm, +-20 deg), which decision 020 replaced by +-2 cm, +-7.5 deg.
    assert fr.ORIGINAL_ZONE == (0.08, 20.0) and not hasattr(fr, "FROZEN_ZONE")
    assert fr.zone_volume(fr.ORIGINAL_ZONE) == 1.0
    assert fr.zone_volume((0.04, 10.0)) == pytest.approx(0.125)
    assert fr.zone_volume((0.02, 7.5)) == pytest.approx(0.0234375)  # decision 020's zone: 2.3% (report 3.8)
    assert fr.label((0.03, 7.5)) == "+-3 cm, +-7.5 deg"


def test_the_study_cells_are_its_two_hypothetical_zones_on_the_grid():
    assert fr.study_cells() == [(0.02, 5.0), (0.04, 10.0)]
    # the zones run 20261201-233049-A-arm-placement searched (its section 3.6 rows), kept here since the study
    # itself now runs decision 020's zone only
    assert fr.STUDY_RUN_ZONES == ((0.04, 10.0), (0.02, 5.0), (0.0, 0.0))


def test_frontier_labels_name_the_original_zone_not_a_frozen_one():
    j = fr.job(fs.size_candidates()[fr.SIZE].params, ("from_above", (0.02, 7.5)))
    assert "frozen" not in j["hypothetical"] and "+-8 cm, +-20 deg" in j["hypothetical"]
    assert "spec 1" in j["hypothetical"]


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
             "coverage_map": cov | {"hem2": 0.5}} for p in st.POLICY_ORDER for pr, yr in fr.STUDY_RUN_ZONES]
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
    assert fig.pct(1.0) == "100.0%"
    assert fig.pct(0.9996) == "99.9%"  # would round to 100.0: a miss never prints as 100
    for k in range(375):
        assert not fig.pct(k / 375).startswith("100")


def test_the_figure_prints_one_decimal_everywhere_as_report_3_8():
    """Review of PR #5 at 384ba78: 371/375 printed as '99%' next to cells reading '99.2%', so 98.9% looked higher."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("placement_frontier_fig", REPO / "figures" / "placement_frontier.py")
    fig = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fig)
    assert fig.pct(371 / 375) == "98.9%"  # report 3.8: from_above +-2 cm / +-10 deg, kp 98.9 eroded
    assert fig.pct(41 / 375) == "10.9%" and fig.pct(0.5) == "50.0%"
    assert fig.pct(0.0) == "0.0%" and fig.pct(1 / 375) == "0.3%"
    for k in range(376):
        assert fig.pct(k / 375) == f"{min(round(k / 375 * 100, 1), 99.9 if k < 375 else 100.0):.1f}%"


# ---------------------------------------------------------------------------
# Exact IK on chosen cells of a finished frontier run (review of PR #5 at 384ba78: +-2 cm / +-10 deg under from_above)
# ---------------------------------------------------------------------------


def _fake_summary(gate_a_pass: bool) -> dict:
    items = {n: {"fraction": 1.0 if gate_a_pass else 0.9} for n in ("hem2", "hem_relay", "hem_any")}
    return {
        "items": items, "gate_a_items_all_covered": gate_a_pass, "gate_a_worst_item": "kp:collar_back",
        "gate_a_worst_fraction": 1.0 if gate_a_pass else 0.98, "gate_a_relay_items_all_covered": gate_a_pass,
        "gate_a_relay_worst_item": "kp:collar_back", "gate_a_relay_worst_fraction": 1.0 if gate_a_pass else 0.98,
        "keypoints_worst_item": "kp:collar_back", "keypoints_worst_fraction": 1.0 if gate_a_pass else 0.98,
        "core_side_pairs_worst_fraction": 0.89, "pos_err_mm": {"max": 0.5}, "rot_err_mrad": {"max": 5.0},
        "sigma_min_m_per_rad": {"min": 0.0001}, "joint_margin_rad": {"min": 0.0}, "arm_arm_min_mm": 80.0,
        "table_min_mm": 5.0, "solutions_by_family": {"td_pick": 1}, "map_said_reachable_but_ik_failed": 3,
        "map_skipped_exhaustively_checked": 4, "map_skipped_but_reachable": 0,
    }


def _frontier_doc() -> dict:
    recs = {(p, c): _rec(p, c, False) for p in fr.POLICY_ORDER for c in fr.cells()}
    for k, r in recs.items():
        r["pose_a"], r["pose_b"] = [-0.36, -0.06, 160.0], [0.36, -0.06, -160.0 + 10 * fr.THETA_DEG.index(k[1][1])]
    return {"size": fr.SIZE, "run_id": "SRC", "cells": [json.loads(json.dumps(r)) for r in recs.values()],
            "config": {"reach_maps": {"path": "maps.npz", "config_hash": "H"}, "verify": {"exhaustive_frac": 0.02}}}


def test_a_cell_spec_names_a_policy_and_a_grid_cell_in_cm_and_deg():
    assert fr.parse_cell("from_above:2:10") == ("from_above", (0.02, 10.0))
    assert fr.parse_cell("with_scoop:3:7.5") == ("with_scoop", (0.03, 7.5))
    for bad in ("from_above:5:10", "from_above:2:12", "sideways:2:10", "from_above:2", "from_above:x:10"):
        with pytest.raises(ValueError):
            fr.parse_cell(bad)


def test_verify_cells_uses_the_recorded_search_placement_of_each_cell():
    doc = _frontier_doc()
    seen = []

    def fake_verify_row(r, params, maps, park, workers):
        seen.append(r)
        return {"placement": {"left": r["pose_a"], "right": r["pose_b"]}, "nominal_shirt_yaw_deg": 0.0, "layout": "flanking",
                "summary": _fake_summary(r["yaw_range_deg"] == 10.0), "wall_s": 1.0, "_raw": {"x": 1}}

    keys = [("from_above", (0.02, 10.0)), ("from_above", (0.02, 15.0))]
    out, raw = fr.verify_cells(doc, keys, fs.size_candidates()[fr.SIZE].params, {}, np.zeros(6), 1, verify_row=fake_verify_row)
    assert [s["pose_b"] for s in seen] == [[0.36, -0.06, -140.0], [0.36, -0.06, -130.0]]
    assert seen[0] == {"policy": "from_above", "pose_a": [-0.36, -0.06, 160.0], "pose_b": [0.36, -0.06, -140.0],
                       "pos_range_m": 0.02, "yaw_range_deg": 10.0}
    assert [v["label"] for v in out] == ["+-2 cm, +-10 deg", "+-2 cm, +-15 deg"]
    assert out[0]["gate_a_pass"] and not out[1]["gate_a_pass"]
    assert out[0]["map_pass"] is False and out[0]["map_source"] == "searched" and out[0]["role"] == "extra check"
    assert out[0]["cell"] == [0.02, 10.0] and out[0]["policy"] == "from_above"
    assert set(raw) == {"from_above|+-2 cm, +-10 deg", "from_above|+-2 cm, +-15 deg"}
    assert "_raw" not in out[0]


def test_the_ik_registry_line_names_its_source_frontier_run(tmp_path, monkeypatch):
    import datetime as dt

    monkeypatch.setattr(fr, "REPO_ROOT", tmp_path)
    (tmp_path / "experiments").mkdir()
    v = {"role": "extra check", "policy": "from_above", "cell": [0.02, 10.0], "label": "+-2 cm, +-10 deg", "map_pass": False,
         "gate_a_pass": True, "gate_a_worst_item": "kp:x", "gate_a_worst_fraction": 1.0, "keypoints_worst_item": "kp:x",
         "keypoints_worst_fraction": 1.0, "hem2": 1.0, "hem_any": 1.0, "relay_pass": True, "relay_worst_fraction": 1.0,
         "core_side_pairs_worst_fraction": 0.9, "arm_arm_min_mm": 80.0, "table_min_mm": 5.0,
         "pos_err_mm": {"max": 0.5}, "rot_err_mrad": {"max": 5.0}}
    cfg = fr.ik_config(_frontier_doc(), ["from_above:2:10"])
    assert cfg["source_run"] == "SRC" and cfg["cells"] == ["from_above|+-2 cm, +-10 deg"]
    fr._record_ik_line("RUN", dt.datetime(2026, 12, 2), {"dirty": False}, cfg, 1.0, [v], "maps.npz")
    line = json.loads((tmp_path / "experiments" / "registry.jsonl").read_text())
    assert line["run_id"] == "RUN" and line["config"]["source_run"] == "SRC" and "supersedes" not in line
    m = line["metrics"]["verified"]["from_above|+-2 cm, +-10 deg"]
    assert m["gate_a_pass"] is True and m["map_pass"] is False and m["arm_arm_min_mm"] == 80.0
    assert "runs/RUN/frontier_ik.json" in line["logs"] and "runs/SRC/frontier.json" in line["logs"]


def test_the_figure_adds_exact_ik_cells_of_a_later_run_on_the_same_frontier(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("placement_frontier_fig", REPO / "figures" / "placement_frontier.py")
    fig = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fig)
    doc = {"run_id": "SRC", "verified": [{"policy": "from_above", "cell": [0.02, 5.0], "gate_a_pass": True}]}
    ik = {"source_run": "SRC", "run_id": "IK", "verified": [{"policy": "from_above", "cell": [0.02, 10.0], "gate_a_pass": False}]}
    v = fig.merge_verified(doc, [ik])
    assert set(v) == {("from_above", 0.02, 5.0), ("from_above", 0.02, 10.0)}
    assert v[("from_above", 0.02, 10.0)]["gate_a_pass"] is False
    with pytest.raises(SystemExit):
        fig.merge_verified(doc, [ik | {"source_run": "OTHER"}])
    # the script draws it
    recs = {(p, c): _rec(p, c, False) for p in fr.POLICY_ORDER for c in fr.cells()}
    for r in recs.values():
        r["eroded"] = r["map"] = {"keypoints_worst": 0.5, "hem2": 0.0, "hem_any": 1.0, "keypoints_worst_item": "kp:x"}
    full = {"size": fr.SIZE, "grid": {"d_m": fr.D_M, "theta_deg": fr.THETA_DEG}, "policies": {p: {} for p in fr.POLICY_ORDER},
            "cells": list(recs.values()), "verified": doc["verified"], "run_id": "SRC"}
    src, ikp, out = tmp_path / "frontier.json", tmp_path / "frontier_ik.json", tmp_path / "frontier.png"
    src.write_text(json.dumps(full))
    ikp.write_text(json.dumps(ik))
    res = subprocess.run([sys.executable, str(REPO / "figures" / "placement_frontier.py"), "--json", str(src), "--ik", str(ikp),
                          "--out", str(out)], capture_output=True, text=True, cwd=REPO)
    assert res.returncode == 0, res.stderr
    assert out.exists() and out.stat().st_size > 10_000
