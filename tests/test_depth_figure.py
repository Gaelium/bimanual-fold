"""figures/depth_e1.py renders from an evaluation run's files (a tiny synthetic run directory)."""

from __future__ import annotations

import json

import numpy as np

from figures import depth_e1
from real.depth.grid import DEFAULT_GRID

PHASES = depth_e1.PHASES


def fake_run(tmp_path, seed: int = 20600):
    run = tmp_path / "20990101-000000-E-depth-eval"
    run.mkdir()
    h, w = 60, 80
    K = np.array([[60.0, 0, 39.5], [0, 60.0, 29.5], [0, 0, 1]])
    R = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])
    t = np.array([0.0, 0.0, 0.94])
    rng = np.random.default_rng(0)
    for ph in PHASES:
        gm = np.zeros(DEFAULT_GRID.shape, np.uint8)
        gm[40:90, 50:110] = 1
        np.savez_compressed(run / f"figure_{seed}_{ph}.npz", left=rng.integers(0, 255, (h, w, 3), dtype=np.uint8),
                            right=rng.integers(0, 255, (h, w, 3), dtype=np.uint8), gt_depth=np.full((h, w), 0.93, np.float32),
                            mask=np.zeros((h, w), bool), roi=np.array([5, 5, 75, 55]),
                            depth=np.full((50, 70), 0.93, np.float32), grid_mask=gm,
                            grid_height=gm * np.float32(0.012), gt_grid_height=gm * np.float32(0.010),
                            layers=gm * 2, K=K, R=R, t=t)
    layers = {k: {"cells": 10, "mae_mm": 1.0 + i} for i, k in enumerate(["1", "2", "3", "4", "5", "6", "7", "8", "9+"])}
    cfg = {"cloth_cells": {"all": {"by_layers": layers}, "flat": {"mae_mm": 2.0}, "folded": {"mae_mm": 5.0}},
           "texture_ablation": {"0": {"start_settle": {"mae_mm": 4.0}, "final_settle": {"mae_mm": 9.0}},
                                "0.08": {"start_settle": {"mae_mm": 1.5}, "final_settle": {"mae_mm": 4.0}}}}
    (run / "summary.json").write_text(json.dumps({"run_id": run.name, "figures": [f"figure_{seed}_{p}.npz" for p in PHASES],
                                                  "summary": {"configs": {"frozen": cfg, "baseline": cfg}}}))
    frames = [{"seed": seed, "config": "frozen", "kind": "empty", "phase": None, "table_kind": "speckle",
               "plane_rms_mm": 2.5, "plane_region_rms_mm": 0.6, "ablation_texture": None}]
    frames += [{"seed": seed, "config": "frozen", "kind": "cloth", "phase": p, "table_kind": "speckle",
                "cell_mae_mm": 2.0 + i, "ablation_texture": None} for i, p in enumerate(PHASES)]
    (run / "frames.jsonl").write_text("\n".join(json.dumps(f) for f in frames) + "\n")
    return run


def test_figure_and_per_capture_mae(tmp_path) -> None:
    run = fake_run(tmp_path)
    assert depth_e1.capture_mae(run, 20600) == {p: 2.0 + i for i, p in enumerate(PHASES)}
    out = depth_e1.figure(run, tmp_path / "fig.png")
    assert out.exists() and out.stat().st_size > 10_000
    d = depth_e1.load_phase(run, 20600, "final_settle")
    assert np.nanmax(np.abs(d["grid_err_mm"] - 2.0)) < 1e-3
    assert np.isnan(d["grid_err_mm"][0, 0])
