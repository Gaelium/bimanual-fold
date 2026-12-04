"""real.calibration.study runs the session's own grid rule (review round 2 of PR #22, required change 1).

The whole-chain numbers in decision 035 and the procedure must describe the code Connor runs: the study's chain
takes its grid offsets from grid.grid_outcome with grid.OFFSET_RULE, the same call session.grid_step makes, and
reports the other rule on the same draws. Synthetic corners stand in for the renders (no MuJoCo rendering here).
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from real.calibration import charuco as ch
from real.calibration import grid as g
from real.calibration import render as rr
from real.calibration import session as se
from real.calibration import study as st


@pytest.fixture(scope="module")
def chain():
    k, t_w_c = rr.camera_truth()
    sheets = st._sheets()
    dets = [ch.Detection(rr.truth_corners_px(k, t_w_c, t), np.arange(24), 17) for t in sheets]
    calls = []
    real = g.grid_outcome

    def spy(arm, q, rule=g.OFFSET_RULE):
        calls.append((arm.side, rule))
        return real(arm, q, rule)

    mp = pytest.MonkeyPatch()
    mp.setattr(g, "grid_outcome", spy)
    try:
        res = st.pipeline_section(2, np.random.default_rng(35_003), dets, k, t_w_c, sheets)
    finally:
        mp.undo()
    return res, calls


def test_the_study_chain_uses_the_session_rule(chain):
    res, calls = chain
    assert inspect.signature(se.grid_step).parameters["offset_rule"].default == g.OFFSET_RULE
    assert res["offset_rule"] == g.OFFSET_RULE
    assert all(r["grids"][s]["rule"] == g.OFFSET_RULE for r in res["rows"] for s in ("left", "right"))
    assert {rule for _, rule in calls} == set(g.OFFSET_RULES)
    assert sum(rule == g.OFFSET_RULE for _, rule in calls) == 2 * 2  # two trials, two arms


def test_the_other_rule_runs_on_the_same_draws(chain):
    """Where both rules apply the same offsets (every grid over the bar), the two chains are identical."""
    res, _ = chain
    other = [r for r in g.OFFSET_RULES if r != g.OFFSET_RULE]
    compared = 0
    for rule in other:
        alt = res["by_offset_rule"][rule]
        assert alt["trials"] == res["trials"]
        for main, row in zip(res["rows"], alt["rows"]):
            assert row["separation_true_mm"] == main["separation_true_mm"]  # the same bases were drawn
            same = all(main["grids"][s]["applied"] == row["grids"][s]["applied"] for s in ("left", "right"))
            if same:
                compared += 1
                assert row["cross_check"]["far"]["rms_mm"] == pytest.approx(main["cross_check"]["far"]["rms_mm"], abs=1e-9)
                assert row["separation_error_mm"] == pytest.approx(main["separation_error_mm"], abs=1e-9)
    assert compared >= 1
    assert set(res["grids"]) >= {"n", "under_bar", "zone_error_max_mm"}
