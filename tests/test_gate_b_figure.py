"""Gate B figure and table (figures/gate_b.py, decision 029) on synthetic records."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def _fig():
    spec = importlib.util.spec_from_file_location("gate_b_fig", REPO / "figures" / "gate_b.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ep(seed, kind, lay=(0.001, 0.003, 0.006), rest=1.1):
    steps = [{"ok": True, "layering": {"fraction": v}, "rest_stretch": rest} for v in lay] if kind == "fold" else \
        [{"ok": True, "rest_stretch": rest}]
    return {"seed": seed, "kind": kind, "ok": True, "finite": True, "exploded": False, "warnings": {}, "error": None,
            "rest_stretch": 1.02, "final_rest_stretch": rest, "steps": steps, "metric": {"success": False}}


def test_table_counts_per_kind_and_layering():
    fig = _fig()
    eps = [_ep(s, "fold") for s in range(10)] + [_ep(100 + s, "pick_place") for s in range(5)] + [_ep(200, "drop", rest=1.35)]
    eps[0]["steps"][2]["layering"]["fraction"] = 0.02
    t = fig.table(eps)
    lines = t.splitlines()
    assert lines[2].startswith("| fold (three folds) | 10 | 10 | 1.100x | 0 / 0 / 0 / 0 | 0.10% / 0.30% / 0.74% | 0 / 0 / 1 |")
    assert lines[3].startswith("| pick-and-place | 5 | 5 |")
    assert lines[4].startswith("| drop | 1 | 0 | 1.350x |")


def test_figures_are_written(tmp_path):
    fig = _fig()
    eps = [_ep(s, "fold", lay=(0.0, 0.002 * (s % 3), 0.004 + 0.001 * s)) for s in range(30)] + \
          [_ep(100 + s, "drop") for s in range(10)] + [_ep(200 + s, "pick_place") for s in range(10)]
    fig.figure(eps, tmp_path / "gate-b.png", throughput=432.0)
    assert (tmp_path / "gate-b.png").stat().st_size > 10000
    E = np.zeros((120, 200), dtype=np.uint8)
    E[20:100, 30:170] = 4
    E[40:80, 60:140] = 8
    D = E.copy()
    D[45:50, 60:140] = 7
    inner = np.zeros_like(E, dtype=bool)
    inner[25:95, 35:165] = True
    depth = (0.94 - 0.0023 * E).astype(np.float32)
    np.savez_compressed(tmp_path / "f.npz", depth=depth, E=E, D=D, interior=inner, core=inner, cam_height=0.94)
    summary = {"figure_seed": 20000, "scored": 50, "pass_share": 0.9,
               "interior": {"share_equal": 0.93, "share_within_1": 0.99},
               "per_E": {"4": {"pixels": 5000, "equal": 4900}, "8": {"pixels": 3200, "equal": 2800}}}
    fig.depth_figure(tmp_path / "f.npz", json.loads(json.dumps(summary)), tmp_path / "depth.png")
    assert (tmp_path / "depth.png").stat().st_size > 10000


def test_order_figure_is_written(tmp_path):
    """Decision 029's depth reading: the figure shirt's matching pixels and the heights per count."""
    fig = _fig()
    E = np.zeros((120, 200), dtype=np.uint8)
    E[20:100, 30:170] = 4
    E[40:80, 60:140] = 8
    inner = np.zeros_like(E, dtype=bool)
    inner[25:95, 35:165] = True
    depth = (0.94 - 0.003 * E).astype(np.float32)
    depth[30:35, 40:60] = 0.94 - 0.03  # lofted: closer to the 8-layer median than to its own
    np.savez_compressed(tmp_path / "f.npz", depth=depth, E=E, D=E, interior=inner, core=inner, cam_height=0.94)
    summary = {"figure_seed": 20000, "order": {"shirts": 50, "share_match": 0.62, "pass_share": 0.9, "shirts_medians_increase": 48,
               "per_E": {"4": {"pixels": 50000, "share_match": 0.7, "height_mm": {"p10": 9.0, "median": 12.0, "p90": 20.0}},
                         "8": {"pixels": 32000, "share_match": 0.5, "height_mm": {"p10": 18.0, "median": 26.0, "p90": 40.0}},
                         "2": {"pixels": 10, "share_match": 1.0, "height_mm": {"p10": 4.0, "median": 5.0, "p90": 6.0}}}}}
    fig.order_figure(tmp_path / "f.npz", json.loads(json.dumps(summary)), tmp_path / "order.png")
    assert (tmp_path / "order.png").stat().st_size > 10000


def test_stretch_panel_reads_decision_029_from_a_score_run(tmp_path):
    """With a score run's summary, a shirt that fell off the table is stable and counted apart, and the throughput line
    is the throughput run's measured rate; without one, the protocol's counts and the fold run's rate."""
    fig = _fig()
    fell = {**_ep(21744, "drop"), "exploded": True}
    eps = [_ep(21500, "drop"), fell]
    assert fig.stretch_label("drop", eps, 1.15) == "drop: 1/2 stable, max 1.150x"
    readings = {"by_kind": {"drop": {"stable": 2, "fell_stopped_by_runner": [21744]}},
                "throughput": {"episodes_per_hour_measured": 423.8, "processes": 14}}
    assert fig.stretch_label("drop", eps, 1.15, readings) == "drop: 2/2 stable (1 fell off the table), max 1.150x"
    assert fig.throughput_note(421.2, readings) == "\n(throughput run: 424 episodes/h on 14 processes; bar 500)"
    assert fig.throughput_note(421.2) == "\n(fold run: 421 episodes/h on 10 processes; bar 500)"
    assert fig.throughput_note(None) == ""
    fig.figure(eps + [_ep(s, "fold") for s in range(5)], tmp_path / "gate-b.png", 421.2, readings)
    assert (tmp_path / "gate-b.png").stat().st_size > 10000
