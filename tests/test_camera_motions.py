"""Fold motions against the camera platform, the study's JSON output and the render's shirt (decision 008)."""

from __future__ import annotations

import json
import math

import mujoco
import numpy as np
import pytest

from tools.arm_model import REPO_ROOT
from training.kinematics.collision import box_box_distance
from training.kinematics.ik import load_planning_limits
from training.studies.camera import motions as mo
from training.studies.camera import platform as pf
from training.studies.camera.pose import rot_x, rot_z
from training.studies.placement import geometry as geo

RIG = REPO_ROOT / "models" / "rig"


@pytest.fixture(scope="module")
def placement() -> dict:
    return json.loads((RIG / "placement.json").read_text())


@pytest.fixture(scope="module")
def parks() -> dict[str, np.ndarray]:
    return {s: np.array(a["q_rad"]) for s, a in json.loads((RIG / "park_poses.json").read_text())["arms"].items()}


@pytest.fixture(scope="module")
def platform_boxes() -> list[pf.Box]:
    """The platform keep-out boxes the study checked the fold motions against (camera.json)."""
    k = json.loads((RIG / "camera.json").read_text())["platform_keepout"]
    return [pf.Box(b["name"], tuple(b["centre_m"]), tuple(b["half_size_m"]), tuple(tuple(r) for r in b["R_world_from_box"]))
            for b in k["boxes"]]


def _brute_platform_distance(boxes: list[pf.Box]) -> float:
    """Exact box-box distance from every arm box to every platform box at the checker's state (no bounds, no pruning)."""
    cc = mo._W["cc"]
    m, d = cc.model, cc.data
    return min(box_box_distance(d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g],
                                np.array(b.centre), np.array(b.R), np.array(b.half))
               for g in mo._W["geoms"] for b in boxes)


def _geom_of_body(body: str) -> int:
    cc = mo._W["cc"]
    return next(int(g) for g in mo._W["geoms"]
                if mujoco.mj_id2name(cc.model, mujoco.mjtObj.mjOBJ_BODY, cc.model.geom_bodyid[g]) == body)


def test_platform_distance_is_exact_when_near_and_a_lower_bound_when_far(placement, parks, platform_boxes):
    """platform_distance() against the exact box-box distance to every platform box, brute force over every arm box."""
    mo._init(placement, parks, platform_boxes)
    cc = mo._W["cc"]
    # The bound treats every arm geom as a box (geom_size = half-sizes): the analysis rig must have no other kind.
    assert all(cc.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX for g in mo._W["geoms"])
    # The real platform at the parks and at random configurations: the arms are far from it, so the bound branch.
    lim = load_planning_limits()
    rng = np.random.default_rng(20261202)
    configs = [{"left_": parks["left"], "right_": parks["right"]}]
    configs += [{p: rng.uniform(lim[:, 0], lim[:, 1]) for p in ("left_", "right_")} for _ in range(6)]
    for q in configs:
        cc.set_config(q)
        got, exact = mo.platform_distance(), _brute_platform_distance(platform_boxes)
        assert got <= exact + 1e-12
        if exact < mo.PLATFORM_EXACT_BELOW_M:
            assert got == pytest.approx(exact, abs=1e-9)
    # Turned probe boxes beside the left fixed jaw at the park: a block from overlapping to 200 mm away, and a 600 mm rod
    # whose END is near the jaw (its centre 300 mm away), which only the box's own frame (R^T, not R) puts near.
    cc.set_config(configs[0])
    jaw = cc.data.geom_xpos[_geom_of_body("left_Fixed_Jaw")].copy()
    u = np.array([1.0, 1.0, 0.5]) / 1.5
    turn = rot_z(0.7) @ rot_x(0.4)
    along, across = turn[:, 0], turn[:, 1]
    probes = [pf.Box("block", tuple(jaw + u * s), (0.03, 0.02, 0.04), tuple(tuple(r) for r in turn))
              for s in (0.0, 0.05, 0.07, 0.09, 0.12, 0.20)]
    probes += [pf.Box("rod", tuple(jaw + 0.30 * along + s * across), (0.30, 0.005, 0.005), tuple(tuple(r) for r in turn))
               for s in (0.03, 0.05, 0.07)]
    seen = []
    for probe in probes:
        mo._init(placement, parks, platform_boxes + [probe])
        mo._W["cc"].set_config(configs[0])
        got, exact = mo.platform_distance(), _brute_platform_distance(platform_boxes + [probe])
        assert got <= exact + 1e-12
        if exact < mo.PLATFORM_EXACT_BELOW_M:
            assert got == pytest.approx(exact, abs=1e-9)
        seen.append(exact)
    # The probes cover both branches: overlapping, near (0-50 mm, exact) and far (the bound); a rod is near too.
    assert min(seen) < 0 and any(0 < x < mo.PLATFORM_EXACT_BELOW_M for x in seen) and max(seen) > mo.PLATFORM_EXACT_BELOW_M
    assert any(x < mo.PLATFORM_EXACT_BELOW_M for x, b in zip(seen, probes) if b.name == "rod")


def test_check_motion_flags_a_segment_through_a_platform_box(placement, parks, platform_boxes):
    """A probe box where the left jaw passes mid-segment, far from every waypoint: only the swept samples can find it."""
    L, R = parks["left"], parks["right"]
    q_roll = L + np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.4])  # wrist roll only
    q_out = L + np.array([0.0, -1.0, -0.6, 0.0, 0.0, 0.0])  # shoulder lift and elbow: the jaw swings out and down
    wps = [{"left_": q, "right_": R} for q in (L, q_roll, q_out, L)]
    mo._init(placement, parks, platform_boxes)
    control = mo.check_motion(wps)
    assert control["ok"] and control["first_bad"] is None and control["min_platform_m"] >= mo.PLATFORM_CLEARANCE_M
    cc = mo._W["cc"]
    cc.set_config({"left_": (q_roll + q_out) / 2, "right_": R})  # halfway along segment 1
    probe = pf.Box("probe", tuple(cc.data.geom_xpos[_geom_of_body("left_Fixed_Jaw")]), (0.01, 0.01, 0.01))
    mo._init(placement, parks, platform_boxes + [probe])
    cc = mo._W["cc"]
    for w in wps:  # every waypoint is clear by more than three times the required clearance
        cc.set_config(w)
        assert mo.platform_distance() > 3 * mo.PLATFORM_CLEARANCE_M
    r = mo.check_motion(wps)
    assert not r["ok"] and r["min_platform_m"] < 0
    assert r["first_bad"] == {"segment": 1, "arm_arm": False, "table": False, "platform": True, "self_collision": False}
    assert r["samples"] == control["samples"]
    s = mo.summarize([{"sample": 0, "item": "probe", "arms": ["left_"], "lifts_m": [], **r}])
    assert s["platform_violations"] == 1 and s["first_failure_by_segment"] == {mo.SEGMENTS[1]: 1}


def test_nominal_sample_is_the_zone_centre(placement):
    z = placement["zone"]
    samples = geo.zone_samples(z["position_range_m"], z["yaw_range_deg"])
    k = mo.nominal_sample_index(placement)
    s = samples[k]
    assert (s.dx, s.dy, s.dyaw, s.scale) == (0.0, 0.0, 0.0, 1.0)


def test_self_collision_subset_spans_the_zone(placement):
    z = placement["zone"]
    samples = geo.zone_samples(z["position_range_m"], z["yaw_range_deg"])
    sub = mo.self_collision_samples(len(samples), mo.nominal_sample_index(placement))
    assert mo.nominal_sample_index(placement) in sub
    chosen = [samples[k] for k in sorted(sub)]
    # Every yaw, every offset and every size of the grid appears (a stride that divides 5 or 25 would pin the yaw).
    assert {round(math.degrees(s.dyaw), 3) for s in chosen} == {round(math.degrees(s.dyaw), 3) for s in samples}
    assert {s.dx for s in chosen} == {s.dx for s in samples}
    assert {s.dy for s in chosen} == {s.dy for s in samples}
    assert {s.scale for s in chosen} == {s.scale for s in samples}
    assert 20 <= len(sub) <= 30


def test_summarize_counts_first_failures():
    ok = {"sample": 0, "item": "a", "arms": ["left_"], "lifts_m": [0.05, 0.03], "ok": True, "samples": 10,
          "min_platform_m": 0.2, "min_arm_arm_m": 0.3, "min_table_m": 0.01, "first_bad": None, "self_checked": 4, "self_hits": 0}
    bad = dict(ok, item="hem2", ok=False, min_arm_arm_m=-0.01, self_checked=0,
               first_bad={"segment": 3, "arm_arm": True, "table": False, "platform": False, "self_collision": False})
    s = mo.summarize([ok, bad])
    assert (s["motions"], s["clear"], s["platform_violations"]) == (2, 1, 0)
    assert s["first_failure_by_kind"] == {"arm_arm": 1, "table": 0, "platform": 0, "self_collision": 0}
    assert s["first_failure_by_segment"] == {mo.SEGMENTS[3]: 1}
    assert s["self_collision_park_segments"] == {"zone_samples": [0], "motions": 1, "arm_configurations_checked": 4, "hits": 0}
    assert s["by_item"] == {"a": {"motions": 1, "clear": 1}, "hem2": {"motions": 1, "clear": 0}}
    assert s["approach_lifts_used"]["0.05"] == 2


def test_park_segments_are_the_ones_touching_park():
    assert mo.SEGMENTS[mo.PARK_SEGMENTS[0]].startswith("park->")
    assert mo.SEGMENTS[mo.PARK_SEGMENTS[1]].endswith("->park")


def test_study_json_handles_numpy_values():
    from training.studies.camera.study import _plain

    out = json.dumps({"a": np.bool_(True), "b": np.int64(3), "c": np.float32(0.5), "d": np.arange(3)}, default=_plain)
    assert json.loads(out) == {"a": True, "b": 3, "c": 0.5, "d": [0, 1, 2]}
    with pytest.raises(TypeError):
        json.dumps({"x": object()}, default=_plain)


def test_render_shirt_is_the_garment_mesh_at_the_nominal_pose(placement):
    from training.studies.camera import render as rd

    v, f = rd.shirt_mesh(placement)
    o = np.array(placement["shirt"]["nominal_outline"])
    # The sewn mesh's plan extent matches placement.json's nominal outline (stored to 0.1 mm).
    assert np.allclose(v[:, :2].min(axis=0), o.min(axis=0), atol=2e-4)
    assert np.allclose(v[:, :2].max(axis=0), o.max(axis=0), atol=2e-4)
    assert v[:, 2].min() > 0 and v[:, 2].max() < 0.01  # two layers just above the table
    assert f.max() < len(v)
    bb = rd.region_bbox(placement)
    assert bb[0] < o[:, 0].min() and bb[1] > o[:, 0].max() and bb[2] < o[:, 1].min() and bb[3] > o[:, 1].max()
