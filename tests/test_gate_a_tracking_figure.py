"""figures/gate_a_tracking.py: the time axis is simulated time (stepsPerTick x timestep per recorded tick)."""

from __future__ import annotations

import json

import numpy as np

from figures import gate_a_tracking as F


def _package(tmp_path, n: int, steps_per_tick: int = 8, timestep: float = 0.002):
    robots = {"robots": [{"id": "left", "joints": ["left/_simulo_floating_base", "left_shoulder_pan", "left_gripper"],
                          "actuatorJoints": ["left_shoulder_pan", "left_gripper"], "actuators": ["a", "g"],
                          "qposRange": [0, 9], "ctrlRange": [0, 2]}]}
    rows = np.arange(n, dtype=float)
    trace = {"tickHz": 60, "stepsPerTick": steps_per_tick, "timestep": timestep,
             "qpos": [[0.0] * 7 + [0.1 * k, 0.0] for k in rows], "ctrl": [[0.0, 0.5] for _ in rows]}
    (tmp_path / "ctrl_trace.json").write_text(json.dumps(trace))
    (tmp_path / "robots.json").write_text(json.dumps(robots))
    return tmp_path


def test_time_axis_is_simulated_time_not_ticks_over_tick_hz(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(F, "GROUPS", (("shoulder", ("shoulder_pan",), "#000"), ("gripper", ("gripper",), "#111")))
    n = 1193  # the registered run's ticks: 1193 x 8 x 2 ms = 19.088 s of simulation (its recorder's sim_time_s)
    t, err = F.errors(_package(tmp_path, n))
    assert np.allclose(np.diff(t), 0.016)
    assert abs(t[-1] - 19.088) < 1e-9  # row k is the state after tick k
    assert abs(t[-1] - n / 60) > 0.7  # not ticks / tickHz (19.883 s), which stretched every event by 4.2%
    assert np.allclose(err["left"]["shoulder"], 0.1 * np.arange(n)) and np.allclose(err["left"]["gripper"], 0.5)
