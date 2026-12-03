"""Gate B clips (training/cloth/gate_b_render.py, decision 029): the re-run check and the captions."""

from __future__ import annotations

import json

import pytest

from training.cloth import gate_b_render as gr


def _rec(**kw):
    r = {"seed": 20004, "kind": "fold", "rest_stretch_worst": 1.08, "peak_stretch": 1.9, "physics_steps": 2170,
         "metric": {"success": True, "iou": 0.81},
         "steps": [{"layering": {"fraction": 0.001}}, {"layering": {"fraction": 0.002}}, {"layering": {"fraction": 0.0061}}]}
    r.update(kw)
    return r


def test_reproduces_compares_the_recorded_fields():
    assert gr.reproduces(_rec(), None) == {"compared": False}
    assert gr.reproduces(_rec(), _rec()) == {"compared": True, "identical": True, "diffs": {}}
    out = gr.reproduces(_rec(peak_stretch=1.91), _rec())
    assert not out["identical"] and out["diffs"] == {"peak_stretch": [1.91, 1.9]}
    other = _rec()
    other["steps"][2]["layering"]["fraction"] = 0.0062
    assert "layering_per_step" in gr.reproduces(_rec(), other)["diffs"]
    assert gr.reproduces(_rec(rest_stretch_worst=float("nan")), _rec(rest_stretch_worst=float("nan")))["identical"]


def test_verdicts_per_kind():
    assert gr.verdict(_rec()) == ("seed 20004: success under spec 1's metric (IoU 0.81), inside another layer after folds "
                                  "1/2/3: 0.10% / 0.20% / 0.61%, worst stretch at rest 1.080x")
    d = _rec(kind="drop", seed=21600, steps=[{"tip_height_m": 0.284}])
    assert gr.verdict(d) == "seed 21600: dropped from 28 cm, worst stretch at rest 1.080x"
    p = _rec(kind="pick_place", seed=21001, steps=[{"pick": {"left": 1, "right": 2}}, {"pick": {"left": 3}}])
    assert gr.verdict(p) == "seed 21001: 2 pick-and-place primitives (1 with both grippers), worst stretch at rest 1.080x"


def test_source_record_reads_the_run(tmp_path, monkeypatch):
    run = tmp_path / "runs" / "20261203-000000-B-gate-fold"
    run.mkdir(parents=True)
    (run / "episodes.jsonl").write_text("\n".join(json.dumps(_rec(seed=s)) for s in (20000, 20004)) + "\n")
    monkeypatch.setattr(gr, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(gr.sweep, "_raw_root", lambda: None)
    assert gr.source_record("20261203-000000-B-gate-fold", 20004)["seed"] == 20004
    assert gr.source_record("20261203-000000-B-gate-fold", 20001) is None


def test_refuses_seeds_outside_gate_b():
    with pytest.raises(SystemExit):
        gr.main(["--source-run", "x", "--seed", "1000", "--clip-name", "c", "--what", "w", "--no-record"])
