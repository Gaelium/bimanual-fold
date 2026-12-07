"""The readiness gate's timeline figure (figures/e4_readiness.py, decision 046) on a synthetic trial: each event label
is anchored to the vertical line it names (review round 4 of PR #36, suggestion 5: in panel (b) the label boxes sat
left of their lines, so they were hard to match)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def _fig():
    spec = importlib.util.spec_from_file_location("e4_readiness_fig", REPO / "figures" / "e4_readiness.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fault_trial(t0=100.0):
    """Shaped as the gate's thermal-left-stream case: one step, the injection about 11.05 s in, the latch and both
    torque-offs within a millisecond at about 13.2 s, at the end of the step's execute."""
    return {"steps": [{"step": 0, "observe": {"t_observe": [t0, t0 + 0.75]}, "t_policy": [t0 + 0.75, t0 + 0.8],
                       "t_plan": [t0 + 0.8, t0 + 3.35], "t_execute": [t0 + 3.35, t0 + 13.2],
                       "arrive_barriers": [{"t": [t0 + 9.7, t0 + 10.2]}, {"t": [t0 + 12.1, t0 + 12.4]}]}],
            "t_injected": t0 + 11.05, "t_fault": t0 + 13.1905, "case": {"kind": "thermal", "arm": "left"},
            "torque_off": {"left": t0 + 13.19, "right": t0 + 13.1907}}


def _labels_and_lines(ax):
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = [(t.get_text(), t.get_bbox_patch().get_window_extent(r)) for t in ax.texts if t.get_bbox_patch()]
    lines = [ln for ln in ax.lines if len(set(ln.get_xdata())) == 1]  # axvline
    xs = [float(ax.transData.transform((ln.get_xdata()[0], 0))[0]) for ln in lines]
    return boxes, xs


def test_each_event_label_touches_its_own_line_and_no_other():
    mod = _fig()
    trial = _fault_trial()
    fig, ax = plt.subplots(figsize=(12, 2.7))
    mod.draw_timeline(ax, trial, "(b)", mod.fault_markers(trial))
    boxes, xs = _labels_and_lines(ax)
    assert len(xs) == 2 and len(boxes) == 2  # the injection; the latch and both torque-offs share one line
    texts = [t for t, _ in boxes]
    assert "inject thermal (left)" in texts[0]
    assert all(s in texts[1] for s in ("fault reaches the loop", "left torque off", "right torque off"))
    for k, (_, bb) in enumerate(boxes):
        assert bb.x0 - 1.0 <= xs[k] <= bb.x1 + 1.0, (k, bb, xs)  # the line runs along or through its own box
        for j, x in enumerate(xs):
            if j != k:
                assert not (bb.x0 - 1.0 <= x <= bb.x1 + 1.0), (k, j, bb, xs)  # and clear of the other line
    plt.close(fig)
