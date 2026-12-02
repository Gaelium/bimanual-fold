"""Fold motions against the camera platform, the study's JSON output and the render's shirt (decision 008)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from tools.arm_model import REPO_ROOT
from training.studies.camera import motions as mo
from training.studies.placement import geometry as geo


@pytest.fixture(scope="module")
def placement() -> dict:
    return json.loads((REPO_ROOT / "models" / "rig" / "placement.json").read_text())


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
