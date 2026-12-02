"""The decision 020 placement run (study.py): published-pose verification, the frontier fallback, cross-policy
zone, and placement.json's Gate A verdict from exact IK under the from_above reading."""

from __future__ import annotations

import json
import math
from dataclasses import asdict

import numpy as np
import pytest

from training.garment import flat_shirt as fs
from training.garment.tier1 import Tier1Config
from training.studies.placement import geometry as geo
from training.studies.placement import reach_map as rm
from training.studies.placement import search as se
from training.studies.placement import study as st
from training.studies.placement import verify as ve

SHAPE = (len(rm.R_GRID_M), len(rm.PHI_GRID_DEG), len(rm.PSI_GRID_DEG))


def _maps():
    return {n: rm.ReachMap(n, np.ones(SHAPE, bool), np.ones(SHAPE, bool), np.zeros(SHAPE + (6,)), *(np.zeros(SHAPE),) * 5)
            for n in rm.FAMILIES}


def _arm(ok: bool) -> dict:
    if not ok:
        return {"ok": False, "tried": 0, "map_skip": True, "r_base": 0.5}
    return {"ok": True, "family": "td_pick", "q": [0.0] * 6, "pos_err": 1e-4, "rot_err": 1e-3, "sigma_min": 0.05,
            "joint_margin": 0.2, "table_min": 0.006, "arm_arm_min": 0.05, "tried": 1, "r_base": 0.2}


def _two(ok: bool, mm: float = 0.04) -> dict:
    return {"ok": ok, "pick": {"ok": ok, "arm_arm_min": mm}, "place": {"ok": True, "arm_arm_min": mm + 0.01}} if ok else {"ok": False}


def _fake_raw(S: int, T: int, all_ok: bool) -> list[dict]:
    out = []
    for s in range(S):
        ok = all_ok or s > 0  # when not all_ok, sample 0 fails everywhere
        out.append({"sample": s, "arms": {p: [_arm(ok) for _ in range(T)] for p in ("left_", "right_")},
                    "hem2": {"left_BL+right_BR": _two(ok), "right_BL+left_BR": {"ok": False}},
                    "side2": {side: {"left_HEM+right_SHOULDER": _two(ok, 0.03), "right_HEM+left_SHOULDER": {"ok": False}}
                              for side in ("left", "right")}})
    return out


PL = ve.Placement(se.Pose(-0.36, -0.055, math.radians(160.8)), se.Pose(0.36, -0.055, math.radians(-134.2)))


def _summary(all_ok: bool, policy: str = "from_above") -> dict:
    shirt = fs.size_candidates()[st.TARGET_SIZE].params
    samples = geo.zone_samples()
    targets = geo.targets_zone(shirt, samples, Tier1Config())
    return ve.summarize(_fake_raw(len(samples), targets.shape[1], all_ok), PL, _maps(), targets, policy, samples)


def test_summary_reports_side_folds_and_two_arm_clearances():
    s = _summary(False)
    n = 375
    for side in ("left", "right"):
        assert s["items"][f"side:{side}"]["covered"] == n - 1
        assert s["items"][f"side2:{side}"]["covered"] == n - 1
        assert s["items"][f"side2:{side}"]["by_assignment"]["left_HEM+right_SHOULDER"] == round((n - 1) / n, 4)
        assert s["items"][f"side:{side}"]["pairs"] == [f"pair:{side}_side:hem_{side}", f"pair:{side}_side:shoulder_{side}"]
    assert s["items"]["sides"]["covered"] == n - 1 and s["items"]["three_folds"]["covered"] == n - 1
    assert s["side_folds_worst_fraction"] == round((n - 1) / n, 4)
    # per sample, the passing assignment's smaller clearance over pick and place
    assert s["hem2_arm_arm_min_mm"]["min"] == 40.0 and s["side2_arm_arm_min_mm"]["left"]["min"] == 30.0
    assert s["items"]["kp:collar_back"]["corners_n"] == 16  # decision 020's grid has its 16 corners


def test_summary_without_side2_results_still_reports_one_arm_side_folds():
    shirt = fs.size_candidates()[st.TARGET_SIZE].params
    samples = geo.zone_samples()[:5]
    targets = geo.targets_zone(shirt, samples, Tier1Config())
    raw = _fake_raw(5, targets.shape[1], True)
    for r in raw:
        del r["side2"]  # raw files of runs before decision 020's re-run
    s = ve.summarize(raw, PL, _maps(), targets, "from_above", samples)
    assert "side2:left" not in s["items"] and s["items"]["side:left"]["fraction"] == 1.0
    assert s["side2_arm_arm_min_mm"] is None


def test_items_side2_are_each_sides_hem_corner_and_shoulder_pairs():
    it = geo.items()
    names = geo.target_names()
    for side in ("left", "right"):
        (hp, hq), (sp, sq) = it.side2[side]
        assert names[hp] == f"{side}_side:hem_{side}" and names[hq] == f"{side}_side:hem_{side}@place"
        assert names[sp] == f"{side}_side:shoulder_{side}" and names[sq] == f"{side}_side:shoulder_{side}@place"
    assert not any(n.startswith("side") for n in it.names)  # not a search item: the search is unchanged


def test_verify_row_checks_the_published_poses(monkeypatch):
    seen = {}

    def fake_verify(placement, park, maps, targets, pol, workers):
        seen["placement"], seen["targets"], seen["pol"] = placement, targets, pol
        return []

    monkeypatch.setattr(ve, "verify", fake_verify)
    monkeypatch.setattr(ve, "summarize", lambda *a, **k: {"gate_a_items_all_covered": True})
    shirt = fs.size_candidates()[st.TARGET_SIZE].params
    r = {"policy": "from_above", "pose_a": [-0.36, -0.05, 160.0], "pose_b": [0.36, -0.06, -135.0],
         "pos_range_m": 0.02, "yaw_range_deg": 7.5}
    v = st.verify_row(r, shirt, {}, np.zeros(6), 1, published=True)
    pl = seen["placement"]
    for side in ("left", "right"):
        p = getattr(pl, side)
        x, y, yaw_deg = v["placement"][side]
        assert (p.x, p.y) == (x, y) and p.yaw == math.radians(yaw_deg)  # what was verified is what is published
        assert x == round(x, 4) and yaw_deg == round(yaw_deg, 3)
    theta = math.radians(v["nominal_shirt_yaw_deg"])
    cfg = Tier1Config(nominal_yaw=theta, pos_range=0.02, yaw_range=math.radians(7.5))
    np.testing.assert_array_equal(seen["targets"], geo.targets_zone(shirt, geo.zone_samples(0.02, 7.5), cfg))
    assert v["zone"] == {"position_range_m": 0.02, "yaw_range_deg": 7.5} and v["published_poses"] is True
    v0 = st.verify_row(r, shirt, {}, np.zeros(6), 1)  # the default verifies the unrounded canonical poses
    assert v0["published_poses"] is False and seen["placement"].left.x != pl.left.x


def _frontier_doc(pass_: bool = True) -> dict:
    cell = {"policy": "from_above", "d_m": 0.02, "theta_deg": 7.5, "pose_a": [-0.36, -0.05, 160.0], "pose_b": [0.36, -0.06, -135.0]}
    other = {**cell, "policy": "with_scoop", "pose_a": [-0.36, -0.05, 165.0]}
    ver = {"policy": "from_above", "cell": [0.02, 7.5], "gate_a_pass": pass_,
           "placement": {"left": [-0.3593, -0.055, 160.796], "right": [0.3608, -0.055, -134.204]}}
    return {"run_id": st.FALLBACK["run_id"], "cells": [other, cell], "verified": [ver]}


def test_the_fallback_is_the_frontier_cell_that_passed_exact_ik(tmp_path):
    assert st.FALLBACK == {"run_id": "20261202-015648-A-placement-frontier", "policy": "from_above", "cell": (0.02, 7.5)}
    rec = st.fallback_record(_frontier_doc())
    assert rec["pose_a"] == [-0.36, -0.05, 160.0] and rec["pose_b"] == [0.36, -0.06, -135.0]
    assert (rec["policy"], rec["pos_range_m"], rec["yaw_range_deg"]) == ("from_above", 0.02, 7.5)
    with pytest.raises(ValueError):
        st.fallback_record(_frontier_doc(pass_=False))
    p = tmp_path / "frontier.json"
    p.write_text(json.dumps(_frontier_doc()))
    assert st.load_frontier(p)["run_id"] == st.FALLBACK["run_id"]
    p.write_text(json.dumps({**_frontier_doc(), "run_id": "another"}))
    with pytest.raises(ValueError):
        st.load_frontier(p)


def _out(all_ok: bool) -> dict:
    sizes = {k: {kk: vv for kk, vv in v.items() if kk != "params"} | {"params": asdict(v["params"])}
             for k, v in st.size_options().items()}
    chosen = {"placement": {"left": PL.left.as_list(), "right": PL.right.as_list()}, "nominal_shirt_yaw_deg": 0.796,
              "zone": {"position_range_m": 0.02, "yaw_range_deg": 7.5}, "layout": "flanking", "collar": "arms flank the shirt",
              "summary": _summary(all_ok)}
    return {"sizes": sizes, "choice": {"rule": "decision 020", "size": st.TARGET_SIZE, "policy": "from_above",
                                       "map_pass_eroded": False, "map_pass_full": True, "placement_source": "search",
                                       "gate_a_pass": all_ok},
            "chosen": chosen, "park_q_rad": [0.0] * 6,
            "cross_policy": {"top_down": _summary(False, "top_down"), "from_above": chosen["summary"],
                             "with_scoop": _summary(True, "with_scoop")}}


@pytest.mark.parametrize("all_ok", [True, False])
def test_placement_json_verdict_is_exact_ik_under_from_above(all_ok):
    pj = st.placement_json(_out(all_ok), "20261202-000000-A-arm-placement", {"config_hash": "x"})
    g = pj["gate_a_reachability"]
    assert g["policy"] == "from_above" and g["method"] == "exact IK"
    assert g["verdict"] == ("PASS" if all_ok else "FAIL")
    assert g["top_down_only"]["verdict"] == "FAIL"  # reported, not the verdict
    assert pj["status"].startswith("PROVISIONAL") == (not all_ok)
    assert "020" in pj["zone_decision"] and pj["zone"]["position_range_m"] == 0.02 and pj["zone"]["yaw_range_deg"] == 7.5
    assert "{-2,-1,0,1,2} cm" in pj["zone"]["samples"] and "{-7.5,-3.75,0,3.75,7.5} deg" in pj["zone"]["samples"]
    assert pj["side_folds"]["policy"] == "from_above" and pj["side_folds"]["left"]["one_arm_per_step"] == (1.0 if all_ok else 0.9973)
    c = pj["base_clearance_to_shirt_m"]
    assert set(c["canonical_square"]) == {"left", "right"} and all(v > 0 for v in c["canonical_square"].values())
    assert pj["reachability"]["from_above"]["hem2_arm_arm_min_mm"]["min"] == 40.0


def test_pick_placement_prefers_the_search_then_a_different_passing_fallback():
    def v(ok, **kw):
        return {"summary": {"gate_a_items_all_covered": ok}, "published_poses": True, **kw}

    s_ok, s_bad = v(True), v(False)
    assert st.pick_placement(s_ok, None) == (s_ok, "search")
    assert st.pick_placement(s_ok, v(True)) == (s_ok, "search")  # never replaced when it passes
    fb = v(True)
    assert st.pick_placement(s_bad, fb) == (fb, "fallback")
    assert st.pick_placement(s_bad, v(False)) == (s_bad, "search")  # both fail: the gate fails
    assert st.pick_placement(s_bad, None) == (s_bad, "search")
    # the same poses re-checked unrounded may pass, but the template prints the rounded ones: not chosen
    same = v(True, same_as_search=True)
    same["published_poses"] = False
    assert st.pick_placement(s_bad, same) == (s_bad, "search")


def test_a_registered_study_run_can_supersede_an_earlier_one(tmp_path, monkeypatch):
    """A correction is a new run whose line names the run it corrects (experiments/README.md)."""
    import datetime as dt

    (tmp_path / "experiments").mkdir()
    monkeypatch.setattr(st, "REPO_ROOT", tmp_path)
    now = dt.datetime(2026, 12, 2, 10, 0, 0)
    rec = {"bimanual_fold_commit": "a" * 40, "robot_sim_commit": "b" * 40, "dirty": False}
    st._record("r2", now, rec, {"x": 1}, 1.0, {}, "n", supersedes="r1")
    st._record("r3", now, rec, {"x": 1}, 1.0, {}, "n")
    lines = [json.loads(x) for x in (tmp_path / "experiments" / "registry.jsonl").read_text().splitlines()]
    assert lines[0]["supersedes"] == "r1" and "supersedes" not in lines[1]
    assert lines[0]["gate"] == "A-reachability"
    assert st.build_parser().parse_args(["--supersedes", "r1"]).supersedes == "r1"
    assert st.build_parser().parse_args([]).supersedes is None
