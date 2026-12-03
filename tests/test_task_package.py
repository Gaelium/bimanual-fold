"""The Tier-1 task package (decision 021): generated from the code that defines each value, and loadable."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from training import task_package as tp
from training.eval import fold_metric as fm
from training.garment import flat_shirt as fs
from training.garment import randomize
from training.garment import tier1


@pytest.fixture(scope="module")
def task() -> tp.TaskPackage:
    return tp.load_task()


def test_committed_package_matches_a_fresh_build():
    assert tp.main(["--check"]) == 0


def test_start_distribution_is_decision_020s_zone_at_the_placement_nominal_pose(task):
    sd = task.data["start_distribution"]
    assert sd["position_range_m"] == tier1.POS_RANGE_M == 0.02
    assert math.radians(sd["yaw_range_deg"]) == pytest.approx(tier1.YAW_RANGE_RAD, abs=1e-15)
    assert sd["yaw_range_deg"] == pytest.approx(7.5)
    assert tuple(sd["size_scale_range"]) == fs.size_scale_range() == (0.9, 1.1)
    pl = json.loads((tp.REPO_ROOT / tp.PLACEMENT).read_text())
    n = pl["shirt"]["nominal_pose"]
    cfg = task.tier1_config()
    assert (cfg.nominal_x, cfg.nominal_y) == (n["x"], n["y"])
    assert math.degrees(cfg.nominal_yaw) == pytest.approx(n["yaw_deg"])
    assert (cfg.pos_range, cfg.yaw_range) == pytest.approx((tier1.POS_RANGE_M, tier1.YAW_RANGE_RAD))


def test_wrinkle_tuck_and_proportion_priors_are_decision_027s(task):
    rnd = randomize.load_randomization()
    sd = task.data["start_distribution"]
    assert sd["wrinkles"] == rnd["wrinkles"]
    assert sd["tuck"] == rnd["tuck"]
    assert sd["proportions"] == rnd["proportions"]["factors"]
    assert sd["randomization_source"]["sha256"] == tp._sha256(tp.RANDOMIZATION)


def test_starts_drawn_with_the_package_config_stay_in_its_ranges(task):
    cfg, base = task.tier1_config(), task.target_params()
    sd = task.data["start_distribution"]
    for seed in range(1, 41):
        s = tier1.sample_tier1_start(seed, base, cfg)
        assert abs(s.x - cfg.nominal_x) <= sd["position_range_m"] and abs(s.y - cfg.nominal_y) <= sd["position_range_m"]
        assert abs(math.degrees(s.yaw - cfg.nominal_yaw)) <= sd["yaw_range_deg"] + 1e-12
        assert sd["size_scale_range"][0] <= s.size_scale <= sd["size_scale_range"][1]


def test_success_metric_reuses_fold_metric_constants(task):
    assert task.metric_params() == fm.MetricParams()
    sm = task.data["success_metric"]
    assert (sm["iou_min"], sm["area_ratio_max"], sm["max_steps"]) == (fm.IOU_MIN, fm.AREA_RATIO_MAX, fm.MAX_STEPS)


def test_table_bounds_are_the_rig_work_surface_and_hold_the_whole_tier1_sweep(task):
    rig = json.loads((tp.REPO_ROOT / tp.RIG_JSON).read_text())
    ws = next(o for o in rig["staticObjects"] if o["id"] == "work_surface")
    xmin, xmax, ymin, ymax = task.table_bounds()
    assert [xmin, xmax, ymin, ymax] == ws["bounds_xy_m"]
    hull = np.array(json.loads((tp.REPO_ROOT / tp.PLACEMENT).read_text())["zone"]["footprint_hull"])
    assert (hull[:, 0] > xmin).all() and (hull[:, 0] < xmax).all()
    assert (hull[:, 1] > ymin).all() and (hull[:, 1] < ymax).all()


def test_keypoints_and_fold_sequence_follow_flat_shirt(task):
    p = task.target_params()
    kp = fs.keypoints(p)
    names = {k["name"] for k in task.data["keypoints"]}
    assert names == set(kp)
    assert {k["name"] for k in task.data["keypoints"] if k["fold_keypoint"]} == set(fs.FOLD_KEYPOINTS)
    cfg = task.tier1_config()
    for k in task.data["keypoints"]:
        assert k["shirt_frame_m"] == pytest.approx(kp[k["name"]], abs=1e-6)
        z = tier1.shirt_to_zone(kp[k["name"]], cfg.nominal_x, cfg.nominal_y, cfg.nominal_yaw)[0]
        assert k["nominal_zone_m"] == pytest.approx(z, abs=1e-6)
    steps = task.data["fold_sequence"]["steps"]
    assert [s["name"] for s in steps] == ["left_side", "right_side", "hem_up"]
    plan = {s.name: s for s in fs.fold_plan(p)}
    for s in steps:
        assert s["picks"] == sorted(plan[s["name"]].picks)
    r = fs.target_rect(p)
    assert task.data["fold_sequence"]["target_rect_shirt_m"] == pytest.approx(
        {"xmin": r.xmin, "xmax": r.xmax, "ymin": r.ymin, "ymax": r.ymax}, abs=1e-6)
    # Folding the nominal outline by the package's three steps lands it in the target rectangle.
    folded = fs.fold_map(p, fs.outline(p))
    assert fs.Rect(**task.data["fold_sequence"]["target_rect_shirt_m"]).contains(folded, tol=1e-6).all()


def test_heldout_seeds_are_referenced_by_name_never_copied(task):
    hs = task.data["heldout_seeds"]
    assert set(hs["sets"]) == set(tp.GATE_SETS)
    lo, hi = hs["reserved_range"]

    def ints(x):
        if isinstance(x, bool):
            return
        if isinstance(x, int):
            yield x
        elif isinstance(x, dict):
            for v in x.values():
                yield from ints(v)
        elif isinstance(x, list):
            for v in x:
                yield from ints(v)

    others = {k: v for k, v in task.data.items() if k != "heldout_seeds"}
    assert not [v for v in ints(others) if lo <= v <= hi]
    assert [v for v in ints(hs) if lo <= v <= hi] == [hs["training_range"][1], *hs["reserved_range"]]
    s1 = task.heldout_seeds("S1")
    assert len(s1) == 50 and all(lo <= s <= hi for s in s1)
    with pytest.raises(KeyError):
        task.heldout_seeds("gateC_grasps")


def test_the_package_lists_only_the_tier1_heldout_sets(task):
    # Review round 2 (PR #14): T2 is Gate T2's crumpled start (Tier 2, spec 1). This package's start distribution is
    # Tier 1's, so T2's seeds are not offered through it.
    assert set(task.data["heldout_seeds"]["sets"]) == {"S1", "S2", "validation", "benchmark"}
    with pytest.raises(KeyError):
        task.heldout_seeds("T2")


def test_loader_rejects_another_format(tmp_path):
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"format": "something-else/1"}))
    with pytest.raises(ValueError):
        tp.load_task(p)
