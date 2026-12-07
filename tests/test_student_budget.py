"""The data budget's arithmetic (training/student/budget.py): the episode costs it uses are the registry's, and the
projection is linear in the plan. No simulation runs here."""

from __future__ import annotations

import json
import math
from pathlib import Path

from training.student import budget as B

REGISTRY = Path(__file__).resolve().parents[1] / "experiments" / "registry.jsonl"


def line(run_id: str) -> dict:
    hits = [json.loads(x) for x in REGISTRY.read_text().splitlines() if x.strip() and json.loads(x)["run_id"] == run_id
            and (json.loads(x).get("metrics") or {}).get("episodes")]
    assert len(hits) == 1, run_id
    return hits[0]


def test_the_floating_costs_are_the_registrys_confirmation_runs():
    a, b, c = (line(r)["metrics"] for r in ("20261206-085810-D-expert-confirm", "20261206-095549-D-expert-confirm",
                                             "20261206-111501-D-expert-confirm"))
    assert all(m["processes"] == 10 for m in (a, b, c))
    for m in (a, b):  # the line passes through both runs
        assert math.isclose(B.episode_s("floating", m["steps_mean"], 0, 0), m["wall_per_episode_s_mean"], rel_tol=1e-3)
    assert abs(B.episode_s("floating", c["steps_mean"], 0, 0) / c["wall_per_episode_s_mean"] - 1) < 0.03
    assert math.isclose(B.COSTS["expert_steps"], c["steps_mean"])


def test_the_full_arm_step_cost_is_the_executor_exercises():
    m = line("20261207-031634-D-executor-exercise")["metrics"]
    assert m["processes"] == 10 and m["executed_steps"] == 48
    # the study's 228 s per step against the run's per-episode wall: the assumed per-episode part leaves it within 15%
    assert abs(B.episode_s("full_arm", m["steps_mean"], 0, 0) / m["wall_per_episode_s_mean"] - 1) < 0.15


def test_the_projection_is_linear_in_the_plan():
    p = B.PLANS["strict"]
    one = B.project(2.0, 1.0, 0.1, p)
    two = B.project(2.0, 1.0, 0.1, {k: 2 * v for k, v in p.items()})
    assert math.isclose(two["total_h"], 2 * one["total_h"])
    assert one["total_h"] > one["without_gates_h"] and set(one["hours"]) == {
        "expert_floating", "dagger_floating", "validation_floating", "ablations_floating", "gate_S2_full_arm", "training"}
    assert B.project(4.0, 1.0, 0.1, p)["total_h"] > one["total_h"]  # observations cost time
