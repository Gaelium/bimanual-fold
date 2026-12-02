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


# --- Review round 1 of PR #11 -------------------------------------------------------------------------------------


def _radius_tables(radius_m: float) -> dict:
    """Synthetic any-yaw tables: every grasp family reaches every azimuth out to radius_m from the pan axis."""
    t = np.zeros((len(rm.R_GRID_M), len(rm.PHI_GRID_DEG)), bool)
    t[np.array(rm.R_GRID_M) <= radius_m] = True
    return {p: {"eroded": (t, t), "full": (t, t)} for p in st.POLICY_ORDER}


def _coarse_search(monkeypatch, default_orientation: bool) -> dict:
    import functools

    monkeypatch.setattr(se, "candidate_poses", functools.partial(se.candidate_poses, step=0.09, yaw_step_deg=45.0))
    monkeypatch.setitem(st._S, "tables", _radius_tables(0.45))
    job = {"size": st.TARGET_SIZE, "params": st.size_options()[st.TARGET_SIZE]["params"], "policy": "from_above"}
    if default_orientation:
        job |= {"default_orientation": True, "hypothetical": "default orientation"}
    return st._search_one(job)


def test_the_default_orientation_search_keeps_both_bases_on_the_hem_side(monkeypatch):
    """The refinement must not walk a base off the hem side (run 20261202-100023-A-arm-placement's rows ended at y = -0.08 m)."""
    free = _coarse_search(monkeypatch, False)
    # on these tables the unconstrained search ends beside the body: the constraint below binds
    assert max(free["pose_a"][1], free["pose_b"][1]) > -st.DEFAULT_SIDE_DEPTH_M
    r = _coarse_search(monkeypatch, True)
    for pose in (r["pose_a"], r["pose_b"]):
        assert pose[1] <= -st.DEFAULT_SIDE_DEPTH_M + 1e-9
    pa, pb = (se.Pose(x, y, math.radians(t)) for x, y, t in (r["pose_a"], r["pose_b"]))
    assert st.layout_kind(pa, pb) == "one_side"  # the label and the study's own classification agree
    assert r["default_orientation"] is True


def test_on_hem_side_is_the_default_orientation_rule():
    d = st.DEFAULT_SIDE_DEPTH_M
    assert st.on_hem_side(se.Pose(0.4, -d, 1.0)) and st.on_hem_side(se.Pose(-0.4, -0.5, 0.0))
    assert not st.on_hem_side(se.Pose(0.4, -d + 0.001, 0.0)) and not st.on_hem_side(se.Pose(0.36, -0.08, 0.0))


def test_a_dirty_study_run_decides_no_gate(tmp_path, monkeypatch):
    """experiments/README.md: dirty runs never decide a gate, so their line's gate is null."""
    import datetime as dt

    (tmp_path / "experiments").mkdir()
    monkeypatch.setattr(st, "REPO_ROOT", tmp_path)
    now = dt.datetime(2026, 12, 2, 10, 0, 0)
    st._record("dirty", now, {"bimanual_fold_commit": "a" * 40, "robot_sim_commit": "b" * 40, "dirty": True}, {"x": 1}, 1.0, {}, "n")
    st._record("clean", now, {"bimanual_fold_commit": "a" * 40, "robot_sim_commit": "b" * 40, "dirty": False}, {"x": 1}, 1.0, {}, "n")
    lines = [json.loads(x) for x in (tmp_path / "experiments" / "registry.jsonl").read_text().splitlines()]
    assert lines[0]["gate"] is None and lines[0]["dirty"] is True
    assert lines[1]["gate"] == "A-reachability"


class _AA:
    def __init__(self, ok: bool, d: float):
        self.ok, self.min_distance = ok, d


class _FakeCC:
    """arm_arm() clears unless both arms hold a q listed in `clash` (q[0] values identify solutions)."""

    def __init__(self, clash: set[tuple[float, float]]):
        self.clash, self.calls = clash, []

    def arm_arm(self, qs: dict) -> _AA:
        key = tuple(float(qs[p][0]) for p in ("left_", "right_"))
        self.calls.append(key)
        return _AA(key not in self.clash, -0.001 if key in self.clash else 0.02 + 0.001 * sum(key))


def _sol(q0: float) -> dict:
    return {"ok": True, "q": [q0] + [0.0] * 5}


def test_two_arm_checks_both_assignments_and_both_stages(monkeypatch):
    # targets 0, 1: pair 1 (pick, place); 2, 3: pair 2. Left solves everything; right cannot place pair 1.
    arms = {"left_": [_sol(1.0), _sol(2.0), _sol(3.0), _sol(4.0)],
            "right_": [_sol(5.0), {"ok": False}, _sol(7.0), _sol(8.0)]}
    cc = _FakeCC(set())
    monkeypatch.setitem(ve._V, "cc", cc)
    monkeypatch.setattr(ve, "solve_target", lambda *a, **k: pytest.fail("no re-solve when the arms clear"))
    res = ve.two_arm(arms, np.zeros((4, 2)), ve.policy_families("from_above"), ((0, 1), (2, 3)), ("HEM", "SHOULDER"))
    assert set(res) == {"left_HEM+right_SHOULDER", "right_HEM+left_SHOULDER"}
    ok = res["left_HEM+right_SHOULDER"]
    assert ok["ok"] and ok["pick"]["ok"] and ok["place"]["ok"]
    assert cc.calls == [(1.0, 7.0), (2.0, 8.0)]  # left at pair 1's pick and place, right at pair 2's
    assert res["right_HEM+left_SHOULDER"] == {"ok": False}  # right cannot do pair 1 alone: no two-arm check


def test_two_arm_re_solves_the_second_arm_when_the_first_solutions_collide(monkeypatch):
    arms = {"left_": [_sol(1.0), _sol(2.0), _sol(3.0), _sol(4.0)],
            "right_": [{"ok": False}, {"ok": False}, _sol(7.0), _sol(8.0)]}
    cc = _FakeCC({(1.0, 7.0), (2.0, 8.0)})
    monkeypatch.setitem(ve._V, "cc", cc)
    seen = []
    targets = np.arange(8, dtype=float).reshape(4, 2)
    pol = ve.policy_families("from_above")

    def resolve(prefix, xy, fams, exhaustive=False, hold=None):
        seen.append((prefix, tuple(xy), fams, {k: float(v[0]) for k, v in hold.items()}))
        return _sol(70.0) if len(seen) == 1 else {"ok": False}  # the pick re-solve succeeds, the place one fails

    monkeypatch.setattr(ve, "solve_target", resolve)
    res = ve.two_arm(arms, targets, pol, ((0, 1), (2, 3)), ("BL", "BR"))
    d = res["left_BL+right_BR"]
    assert seen[0] == ("right_", (4.0, 5.0), pol["pick"], {"left_": 1.0})  # pair 2's pick, left held at its pick
    assert seen[1] == ("right_", (6.0, 7.0), pol["place"], {"left_": 2.0})
    assert d["pick"]["ok"] and not d["place"]["ok"] and d["ok"] is False
    assert d["pick"]["arm_arm_min"] == pytest.approx(0.02 + 0.001 * 71.0)  # the re-solved configuration's clearance


def test_verify_sample_wires_hem2_and_each_side_fold_into_two_arm(monkeypatch):
    items = geo.items()
    T = len(geo.target_names())
    monkeypatch.setattr(ve, "solve_target", lambda prefix, xy, fams, exhaustive=False, hold=None: _sol(1.0 if prefix == "left_" else 2.0))
    calls = []

    def fake_two_arm(arms, targets_s, pol, pairs, tags):
        calls.append((pairs, tags))
        assert len(arms["left_"]) == T and len(arms["right_"]) == T
        return {"tag": tags}

    monkeypatch.setattr(ve, "two_arm", fake_two_arm)
    idx = {"hem2": items.hem2, "side2": items.side2}
    out = ve._verify_sample((7, np.zeros((T, 2)), "from_above", idx, np.zeros((2, T), bool)))
    assert out["sample"] == 7 and out["hem2"] == {"tag": ("BL", "BR")}
    assert set(out["side2"]) == {"left", "right"}
    assert calls == [(items.hem2, ("BL", "BR")), (items.side2["left"], ("HEM", "SHOULDER")),
                     (items.side2["right"], ("HEM", "SHOULDER"))]
    # verify() hands _verify_sample both two-arm checks
    assert ve.two_arm_items(items) == idx


def test_checks_refuse_a_placement_from_another_run(tmp_path):
    """checks.py compares a placement with the checked run's summary: both must come from the same run."""
    from training.studies.placement import checks as ck

    p = tmp_path / "placement.json"
    p.write_text(json.dumps({"run_id": "20261202-100023-A-arm-placement"}))
    assert ck.study_run_id("runs/20261201-233049-A-arm-placement/result.json") == "20261201-233049-A-arm-placement"
    with pytest.raises(SystemExit, match="20261201-233049-A-arm-placement"):
        ck.load_placement(p, "20261201-233049-A-arm-placement")
    assert ck.load_placement(p, "20261202-100023-A-arm-placement")["run_id"] == "20261202-100023-A-arm-placement"


def test_the_coverage_figure_writes_the_final_figure_by_default():
    """A plain run must not overwrite coverage.png, the provisional placement's figure (report 3.3)."""
    from figures import placement_coverage as fc

    assert fc.build_parser().parse_args([]).out == "final-coverage.png"


def test_a_recorded_check_names_an_outside_placement_by_file_name_and_sha256(tmp_path):
    """A placement passed from outside the repo (e.g. a git-show copy in a temp folder) must not put an absolute path
    into the registry config; the file name and its sha256 identify it."""
    import hashlib

    from training.studies.placement import checks as ck

    p = tmp_path / "placement-233049.json"
    p.write_text(json.dumps({"run_id": "20261201-233049-A-arm-placement"}))
    cfg = ck.checks_config({"config_hash": "h"}, "runs/r/reach_maps.npz", str(p))
    assert str(tmp_path) not in json.dumps(cfg)
    assert cfg["reverify"]["poses"] == "placement-233049.json"
    assert cfg["reverify"]["poses_sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
    default = ck.checks_config({"config_hash": "h"}, "runs/r/reach_maps.npz")
    assert default["reverify"]["poses"] == "models/rig/placement.json"
    assert default["reverify"]["poses_sha256"] == hashlib.sha256((ck.REPO_ROOT / "models/rig/placement.json").read_bytes()).hexdigest()


def test_the_placement_figures_find_a_run_in_the_raw_folder(tmp_path, monkeypatch):
    """figures/_placement_common.run_dir: runs/<run_id> in the checkout first, then ../bimanual-fold-raw/runs/<run_id>
    (where a fresh worktree finds the raw logs), as figures/garment_mesh.py does."""
    from figures import _placement_common as pc

    repo, raw = tmp_path / "repo", tmp_path / "bimanual-fold-raw"
    monkeypatch.setattr(pc, "REPO_ROOT", repo)
    monkeypatch.setattr(pc, "RAW_ROOT", raw)
    rid = "20261202-112528-A-arm-placement"
    with pytest.raises(SystemExit, match="bimanual-fold-raw"):
        pc.run_dir(rid)
    (raw / "runs" / rid).mkdir(parents=True)
    assert pc.run_dir(rid) == raw / "runs" / rid
    (repo / "runs" / rid).mkdir(parents=True)
    assert pc.run_dir(rid) == repo / "runs" / rid


def test_the_frontier_figure_finds_its_runs_in_the_raw_folder(tmp_path, monkeypatch):
    """figures/placement_frontier.py reads frontier.json and frontier_ik.json through run_dir, so the raw folder works too."""
    import argparse

    from figures import _placement_common as pc
    from figures import placement_frontier as pf

    monkeypatch.setattr(pc, "REPO_ROOT", tmp_path / "repo")
    monkeypatch.setattr(pc, "RAW_ROOT", tmp_path / "raw")
    for rid, name in (("20261202-015648-A-placement-frontier", "frontier.json"),
                      ("20261202-042603-A-placement-frontier-ik", "frontier_ik.json")):
        (tmp_path / "raw" / "runs" / rid).mkdir(parents=True)
        (tmp_path / "raw" / "runs" / rid / name).write_text(json.dumps({"run": rid}))
    args = argparse.Namespace(json=None, run="20261202-015648-A-placement-frontier")
    assert pf.load(args) == {"run": "20261202-015648-A-placement-frontier"}
    assert pf.load_ik("20261202-042603-A-placement-frontier-ik") == {"run": "20261202-042603-A-placement-frontier-ik"}
