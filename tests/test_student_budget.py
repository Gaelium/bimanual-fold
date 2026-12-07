"""The data budget's arithmetic (training/student/budget.py): the episode costs it uses are the registry's, and the
projection is linear in the plan. No simulation runs here."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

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


def test_the_online_pool_is_sized_by_the_measured_peak_never_above_ten():
    assert B.online_processes(3931.0) == int(B.MEMORY_PLAN_MB // 3931.0) == 3
    assert B.online_processes(500.0) == 10 and B.online_processes(20000.0) == 1


def test_the_layouts_differ_only_in_the_collection_process_count():
    inp = {"obs_s": 0.9, "cam_build_s": 2.3, "train_step_s": 0.2, "peak_mb": 4500.0}
    p = B.PLANS["strict"]
    lay = B.layouts(inp, p)
    # the split layout's physics and render processes share the machine's 10: 9 physics, 1 render at these costs
    assert lay["online"]["processes"] == B.online_processes(4500.0) and lay["split"]["processes"] == 9
    assert lay["split"]["render_processes"] == 1 and lay["split"]["total_processes"] == 10
    on = B.project(inp["obs_s"], inp["cam_build_s"], inp["train_step_s"], p, processes=lay["online"]["processes"])
    assert math.isclose(lay["online"]["total_h"], on["total_h"])
    assert lay["split"]["total_h"] < lay["online"]["total_h"]
    assert math.isclose(lay["split"]["hours"]["training"], lay["online"]["hours"]["training"])  # training is on MPS


def test_the_full_arm_step_that_fits_the_budget_is_where_the_plan_meets_it():
    inp = {"obs_s": 0.9, "cam_build_s": 2.3, "train_step_s": 0.2}
    p = {"expert_floating": 1000, "dagger_floating": 300, "validation_floating": 150, "ablations_floating": 200,
         "gate_S2_full_arm": 1000, "training_steps": 200000}  # a fixed plan that does not fit at today's cost
    x = B.full_arm_step_to_fit(inp, p, processes=10, budget_h=48.0)
    assert x is not None and 0 < x < B.COSTS["full_arm_step_s"]
    at = B.project(inp["obs_s"], inp["cam_build_s"], inp["train_step_s"], p, {**B.COSTS, "full_arm_step_s": x})
    assert math.isclose(at["total_h"], 48.0, rel_tol=1e-9)
    # nothing fits when the episodes besides the gate already take the budget
    assert B.full_arm_step_to_fit(inp, p, processes=10, budget_h=1.0) is None


@pytest.mark.parametrize("obs_s", [0.0, 0.9, 5.0, 30.0, 120.0])
@pytest.mark.parametrize("peak_mb", [500.0, 3181.6, 20000.0])
def test_every_layout_runs_at_most_ten_processes_in_all(obs_s, peak_mb):
    """The machine's rule (never more than 10 processes at once) holds for every layout's physics and render
    processes together, and the split layout's render processes keep up with its physics processes."""
    inp = {"obs_s": obs_s, "cam_build_s": 2.3, "train_step_s": 0.2, "peak_mb": peak_mb}
    for plan in B.PLANS.values():
        for name, lay in B.layouts(inp, plan).items():
            assert 1 <= lay["total_processes"] <= B.MAX_PROCESSES == 10, (name, lay["total_processes"])
        sp = B.layouts(inp, plan)["split"]
        assert sp["processes"] + sp["render_processes"] == sp["total_processes"]
        assert all(sp["render_processes"] >= n for n in sp["render_needed"].values())
        assert sp["render_needed"] == B.render_needed(sp["processes"], inp)


def test_the_observation_measurement_holds_no_more_renderers_than_an_episode_peak_allows():
    """Each render process holds about 4 GB: the measurement's pool is capped as collection's is."""
    from training.student.rollout import MAX_RENDER_PROCESSES

    with pytest.raises(ValueError):
        B.measure_observations("no-such-run", list(range(7000, 7020)), MAX_RENDER_PROCESSES + 1)


def test_the_plan_reads_the_measured_episode_peak():
    m = {"result": {"observation": {"1": {"observation_s_mean": 0.87, "camera_build_s": {"mean": 2.3}, "maxrss_mb": 4000.0},
                                    "3": {"observation_s_mean": 0.93, "camera_build_s": {"mean": 2.4}, "maxrss_mb": 4200.0}},
                    "training": {"policy2": {"median_s": 0.21}, "policy1": {"median_s": 0.19}},
                    "episode": {"maxrss_mb": 3181.6, "wall_s": 106.0, "steps_taken": 3}}}
    inp = B.measured_inputs(m)
    assert inp["peak_mb"] == 3181.6 and inp["peak_source"] == "measured episode" and inp["obs_s"] == 0.93
    assert B.measured_inputs(m, 5000.0)["peak_mb"] == 5000.0
    del m["result"]["episode"]
    assert B.measured_inputs(m)["peak_source"].startswith("render only")
