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
        "expert_floating", "dagger_floating", "validation_floating", "ablations_floating", "gate_S2_full_arm",
        "gate_S1_simulo", "gate_T2_simulo", "training"}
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


# ---------------------------------------------------------------------------------------------------------------------
# Gate D's evaluations in the plans (review round 2: the strict plans had no S1 or T2 line)
# ---------------------------------------------------------------------------------------------------------------------

def test_every_plan_has_a_line_for_each_of_gate_ds_evaluations():
    """Spec 8: "Gate D: S1, S2 and S3 from section 1, with T2 reported"; "Ship whichever scores higher on S2 and report
    both". Every plan carries S2 for both policies and S1 and T2 for the shipped one (S3 reads those episodes); the
    strict plans count them in the total, and `without_gates_h` is the total less exactly those three lines."""
    inp = {"obs_s": 0.9, "cam_build_s": 2.3, "train_step_s": 0.2}
    assert set(B.GATE_D) == {"S1", "S2", "T2"}
    for name, plan in B.PLANS.items():
        assert plan[B.GATE_D["S2"]] == 2 * 500 and plan[B.GATE_D["S1"]] == 50 and plan[B.GATE_D["T2"]] == 50, name
        r = B.project(inp["obs_s"], inp["cam_build_s"], inp["train_step_s"], plan)
        gates = sum(r["hours"][k] for k in B.GATE_D.values())
        assert all(r["hours"][k] > 0 for k in B.GATE_D.values()), name
        assert math.isclose(r["gates_h"], gates) and math.isclose(r["without_gates_h"], r["total_h"] - gates), name
    for name in ("strict", "strict_min"):  # the strict reading counts them: dropping them lowers the total
        plan = B.PLANS[name]
        less = {**plan, B.GATE_D["S1"]: 0, B.GATE_D["T2"]: 0}
        assert (B.project(0.9, 2.3, 0.2, plan)["total_h"] > B.project(0.9, 2.3, 0.2, less)["total_h"]), name


def test_s1_and_t2_cost_a_native_full_arm_episode_times_simulos_factor():
    """S1 and T2 run in Simulo's worker: the native full-arm episode times `simulo_over_native` (a stand-in), S1 at
    the expert's Tier-1 steps, T2 at `t2_steps` (the 12-step limit: crumpled starts need flattening steps)."""
    c = B.COSTS
    r = B.project(0.9, 2.3, 0.2, B.PLANS["strict"], processes=9)
    f = c["simulo_over_native"]
    assert math.isclose(r["episode_s"]["simulo_full_arm_5_steps"], f * B.episode_s("full_arm", c["expert_steps"], 0.9, 2.3))
    assert math.isclose(r["episode_s"]["simulo_full_arm_t2_steps"], f * B.episode_s("full_arm", c["t2_steps"], 0.9, 2.3))
    assert c["t2_steps"] == 12.0 and f > 1.0
    assert math.isclose(r["hours"]["gate_S1_simulo"], 50 * r["episode_s"]["simulo_full_arm_5_steps"] / 9 / 3600)
    assert math.isclose(r["hours"]["gate_T2_simulo"], 50 * r["episode_s"]["simulo_full_arm_t2_steps"] / 9 / 3600)
    low = {**c, **B.LOWEST_STAND_IN}  # the lowest stand-in: native's cost, T2 at the expert's steps
    rl = B.project(0.9, 2.3, 0.2, B.PLANS["strict"], low, processes=9)
    assert math.isclose(rl["hours"]["gate_S1_simulo"], rl["hours"]["gate_T2_simulo"])
    assert math.isclose(rl["hours"]["gate_S1_simulo"], 50 * rl["episode_s"]["full_arm_5_steps"] / 9 / 3600)
    assert rl["total_h"] < r["total_h"]


def test_simulos_factor_is_the_larger_of_the_registrys_s1_sized_parity_batches():
    """The stand-in's factor: flex-run's batch wall over native's, 50 episodes on 10 processes each, on the training
    cloth (Gate B's parity runs); the larger of the two."""
    ratios = []
    for rid in ("20261206-194202-B-flex-parity-friction", "20261206-205100-B-gate-parity-friction"):
        hits = [json.loads(x) for x in REGISTRY.read_text().splitlines() if x.strip() and json.loads(x)["run_id"] == rid]
        assert len(hits) == 1, rid
        t = hits[0]["metrics"]["timing"]
        assert t["processes"] == 10 and t["native_episodes"] == t["simulo_episodes"] == 50 and t["timing_valid"] is True
        assert not hits[0]["dirty"]
        ratios.append(t["simulo_wall_s"] / t["native_wall_s"])
    assert math.isclose(B.COSTS["simulo_over_native"], max(ratios))


def test_the_full_arm_step_that_fits_counts_s1_and_t2():
    """The step cost at which a plan is exactly the budget, with S1 and T2 in it (both scale with the full-arm step):
    lower than the same plan's without them."""
    inp = {"obs_s": 0.9, "cam_build_s": 2.3, "train_step_s": 0.2}
    p = B.PLANS["strict_min"]
    x = B.full_arm_step_to_fit(inp, p, processes=9)
    at = B.project(inp["obs_s"], inp["cam_build_s"], inp["train_step_s"], p, {**B.COSTS, "full_arm_step_s": x}, 9)
    assert math.isclose(at["total_h"], 48.0, rel_tol=1e-9)
    without = B.full_arm_step_to_fit(inp, {**p, B.GATE_D["S1"]: 0, B.GATE_D["T2"]: 0}, processes=9)
    assert x < without


def test_the_excluded_hours_are_what_the_strict_plans_leave_out():
    """The other policy's S1 and T2, and section 10's verification (S1 and S2 again, for the shipped policy)."""
    inp = {"obs_s": 0.9, "cam_build_s": 2.3, "train_step_s": 0.2}
    r = B.project(0.9, 2.3, 0.2, B.PLANS["strict"], processes=9)
    ex = B.excluded_hours(inp, 9)
    assert math.isclose(ex["other_policy_S1_T2_h"], r["hours"]["gate_S1_simulo"] + r["hours"]["gate_T2_simulo"])
    assert math.isclose(ex["section10_verification_S1_S2_h"],
                        r["hours"]["gate_S1_simulo"] + r["hours"]["gate_S2_full_arm"] / 2)
