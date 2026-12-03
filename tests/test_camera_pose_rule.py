"""Decision 008's pose rule: sweep()'s feasibility test and choose()'s pick (training/studies/camera/study.py)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from training.studies.camera import platform as pf
from training.studies.camera import pose as ps
from training.studies.camera import study as st
from training.studies.camera import zed


def _row(h: float, nominal_mm: float, *, feasible: bool = True, pitch: float = 0.0) -> dict:
    return {"mode": "HD2K", "pitch_deg": pitch, "h_m": h, "feasible": feasible,
            "sigma_height_max_mm": {"best": nominal_mm / 2, "nominal": nominal_mm, "pessimistic": 2 * nominal_mm}}


def test_choose_takes_the_smallest_nominal_error_and_ties_go_to_the_lower_camera():
    rows = [
        _row(0.80, 0.50, feasible=False),  # the smallest error of all, but infeasible
        _row(0.90, 1.20),  # the lowest feasible camera, but a larger error
        _row(0.96, 0.94),
        _row(0.95, 0.94, pitch=10.0),
        _row(0.95, 0.94),
    ]
    got = st.choose(rows)
    assert (got["h_m"], got["pitch_deg"]) == (0.95, 0.0)
    assert st.choose(rows[:2]) is rows[1]


def test_choose_stops_when_nothing_is_feasible():
    with pytest.raises(SystemExit, match="stop and ask"):
        st.choose([_row(0.9, 1.0, feasible=False), _row(1.0, 1.1, feasible=False)])


COVER_FROM_H_M = 0.85  # the fake coverage: every region cell is covered from this height up, none below it


def test_sweep_feasibility_needs_clearance_accuracy_and_tolerance_coverage(monkeypatch):
    """sweep() on a fake coverage model with one criterion deciding each height.

    Heights 0.80-1.00 m, straight down. The envelope is set so 0.80 m misses the platform margin; the fake coverage
    covers from 0.85 m up, so 0.85 m covers at its nominal pose but not at the tolerance corners 10 mm lower; the fake
    pessimistic error is 2 mm x (h / 0.95 m)^2, so 0.95 m sits exactly on E1's 2 mm and 1.00 m is over it.
    """
    calls = {"tolerance": 0}

    def fake_matcher(pose, mode, pts, focal_px, z_pad):
        return SimpleNamespace(min_disparity=0, num_disparities=16)

    def fake_coverage(pose, mode, pts, occ, matcher=None):
        if not np.allclose(pose.R, ps.R_NADIR):
            calls["tolerance"] += 1  # every tolerance corner is turned by +-1 deg about x, y and z
        return {"depth_ok": np.full(len(pts), pose.centre[2] >= COVER_FROM_H_M - 1e-9), "h": float(pose.centre[2])}

    def fake_summarize(c):
        scale = (c["h"] / 0.95) ** 2
        s = {"depth_fraction": float(c["depth_ok"].mean()), "max_mm_per_px": 0.6, "min_roi_margin_px": 50.0}
        for k, sd in zed.SIGMA_D_PRIORS.items():
            s[f"sigma_height_{k}_max_mm"] = 2.0 * scale * sd / zed.SIGMA_D_PRIORS["pessimistic"]
            s[f"sigma_height_{k}_rms_mm"] = s[f"sigma_height_{k}_max_mm"] / 2
        return s

    monkeypatch.setattr(st.cv, "matcher_setup", fake_matcher)
    monkeypatch.setattr(st.cv, "coverage", fake_coverage)
    monkeypatch.setattr(st.cv, "summarize", fake_summarize)
    monkeypatch.setattr(st.zed, "MODES", {"HD2K": zed.MODES["HD2K"]})
    monkeypatch.setattr(st, "PITCHES_DEG", (0.0,))
    monkeypatch.setattr(st, "SWEEP_H", (0.80, 0.85, 0.90, 0.95, 1.00))
    region = np.array([[-0.3, -0.2, 0.0], [0.3, -0.2, 0.0], [0.3, 0.2, 0.0], [-0.3, 0.2, 0.0]])
    bbox = st.region_bbox(region)
    # The platform margin is met from 0.85 m: the camera box's bottom there is just above height bound + margin.
    bottom_085 = st.camera_box_bottom(st.candidate_pose(bbox, 0.85, 0.0))
    env = pf.Envelope(bottom_085 - st.PLATFORM_MARGIN_M - 1e-6, 0.6, 0.0, 0.0, (0.0, 0.0, 0.0), 0.0)
    assert st.camera_box_bottom(st.candidate_pose(bbox, 0.80, 0.0)) < env.height_bound_m + st.PLATFORM_MARGIN_M

    rows = {r["h_m"]: r for r in st.sweep(region, bbox, env)}
    assert sorted(rows) == [0.80, 0.85, 0.90, 0.95, 1.00]
    want = {  # h: (clears_envelope, accuracy_ok, nominal coverage, tolerance_depth_fraction_min, feasible)
        0.80: (False, True, 0.0, None, False),  # clearance (and coverage) fail: no tolerance check
        0.85: (True, True, 1.0, 0.0, False),  # covers at the nominal pose only: the -10 mm corners miss
        0.90: (True, True, 1.0, 1.0, True),
        0.95: (True, True, 1.0, 1.0, True),  # pessimistic error exactly 2 mm: within E1's bar
        1.00: (True, False, 1.0, None, False),  # over E1's bar at the pessimistic prior: no tolerance check
    }
    for h, (clears, acc, cov, tol, feas) in want.items():
        r = rows[h]
        assert (r["clears_envelope"], r["accuracy_ok"], r["depth_fraction_nominal"], r["tolerance_depth_fraction_min"],
                r["feasible"]) == (clears, acc, cov, tol, feas), h
    assert rows[0.95]["sigma_height_max_mm"]["pessimistic"] == pytest.approx(2.0)
    # The tolerance poses were checked for 0.85 (stopping at the first miss), 0.90 and 0.95 only: 1 + 64 + 64.
    assert calls["tolerance"] == 1 + 64 + 64
    assert st.choose(list(rows.values()))["h_m"] == 0.90
