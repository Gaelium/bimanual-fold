"""Decision 043's Phase D stretch flag, exclusion and 1% stop (training/student/stretch_rule.py), case by case against
the decision's text: the reading is `gate_b.rest_worst` at Gate B's three rest points, flagged at or over 1.3x; flagged,
unstable and non-finite episodes never enter a training set; the stop fires when more than 1% (and at least 2) of the
episodes are flagged or unstable, per run (a chunked run: over the run so far) and cumulatively, and nowhere else."""

from __future__ import annotations

import json
import math

import pytest

from training.cloth import gate_b
from training.cloth import sweep
from training.student import stretch_rule as R


def rec(start=1.10, steps=(1.12, 1.15, 1.18), final=1.16, seed=1000, **kw) -> dict:
    """A runner record with Gate B's rest fields (expert v1's and the full-arm executor's layout)."""
    st = [{"step": f"s{i}", "ok": True, "rest_stretch": v} for i, v in enumerate(steps)]
    r = {"seed": seed, "ok": True, "finite": True, "exploded": False, "warnings": {}, "error": None,
         "rest_stretch": start, "steps": st, "final_rest_stretch": final}
    r.update(kw)
    return r


# ---------------------------------------------------------------------------------------------------------------------
# 1-2. The reading and the flag
# ---------------------------------------------------------------------------------------------------------------------

def test_the_rule_reads_gate_b_itself():
    assert R.STRETCH_BAR is gate_b.GATE_B_STRETCH_AT_REST and R.STRETCH_BAR == 1.3
    assert R.CLOTH == sweep.TRAINING_CLOTH == "emp256_m0.5_2k_mu_mem256"


def test_a_clean_episode_is_not_flagged_and_enters_training():
    v = R.classify(rec())
    assert v.rest_worst == gate_b.rest_worst(rec()) == 1.18
    assert not v.flagged and not v.unstable and v.clean and not v.excluded and v.first_point is None


@pytest.mark.parametrize("where,expect_point", [("start", "rest_stretch"), ("step1", "steps[1].rest_stretch"),
                                                ("final", "final_rest_stretch")])
def test_flagged_at_or_over_1_3_at_each_rest_point(where, expect_point):
    kw = {"start": 1.30} if where == "start" else {"final": 1.30} if where == "final" else {"steps": (1.1, 1.30, 1.2)}
    v = R.classify(rec(**kw))
    assert v.flagged and v.excluded and not v.clean
    assert v.first_point == expect_point and v.rest_worst == 1.30


def test_just_under_the_bar_is_not_flagged():
    assert not R.classify(rec(final=1.2999999)).flagged


def test_the_first_point_is_the_first_reading_at_or_over_the_bar():
    v = R.classify(rec(steps=(1.31, 1.40, 1.2), final=1.35))
    assert v.first_point == "steps[0].rest_stretch" and v.rest_worst == 1.40


def test_peak_stretch_during_motion_is_not_the_reading():
    """Gate B bars stretch at rest only; peak_stretch (during motion) never flags."""
    assert not R.classify(rec(peak_stretch=2.5)).flagged


def test_edges_at_or_over_the_bar_are_recorded_when_the_runner_gives_them():
    v = R.classify(rec(final=1.31), edges_at_or_over=1)
    assert v.edges_at_or_over == 1 and v.to_dict()["edges_at_or_over"] == 1
    assert R.classify(rec(final=1.31)).edges_at_or_over is None


def test_the_runners_edge_counts_at_the_flagged_readings_reach_the_verdict():
    """The episode loop records the executor's count at each rest point (`rest_edges_at_or_over`, per step, and
    `final_rest_edges_at_or_over`); the verdict takes the most at any reading at or over the bar (review round 3). A
    count at a reading under the bar is not the flagged reading's; an explicit count wins."""
    r = rec(steps=(1.1, 1.31, 1.2), final=1.32)
    r["rest_edges_at_or_over"] = 0
    for st, n in zip(r["steps"], (4, 1, 6)):
        st["rest_edges_at_or_over"] = n
    r["final_rest_edges_at_or_over"] = 2
    v = R.classify(r)
    assert v.edges_at_or_over == 2 and v.ask_again == ["flagged with 2 edges at or over 1.3x"]
    assert R.classify(r, edges_at_or_over=1).edges_at_or_over == 1
    clean = rec()
    clean["final_rest_edges_at_or_over"] = 0
    assert R.classify(clean).edges_at_or_over is None  # not flagged: no flagged reading to count at
    bad = rec(final=1.31, final_rest_edges_at_or_over="two")
    assert R.classify(bad).edges_at_or_over is None  # a count that is not an int is not read


# ---------------------------------------------------------------------------------------------------------------------
# 4. Unstable episodes and non-finite readings (added 7 Dec 2026)
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kw,reason", [
    ({"ok": False}, "ok"), ({"finite": False}, "finite"), ({"exploded": True}, "exploded"),
    ({"error": "RuntimeError: boom"}, "error"), ({"warnings": {"mjWARN_CNSTRFULL": 3}}, "warning"),
])
def test_unstable_for_a_reason_other_than_stretch(kw, reason):
    v = R.classify(rec(**kw))
    assert v.unstable and any(reason in u for u in v.unstable)
    assert not v.flagged  # the flag is the stretch reading only
    assert v.excluded and not v.clean


def test_a_zero_warning_count_is_not_a_warning():
    assert R.classify(rec(warnings={"mjWARN_CNSTRFULL": 0})).clean


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), None])
def test_a_missing_or_non_finite_start_reading_excludes(bad):
    r = rec(start=bad)
    assert math.isnan(gate_b.rest_worst({"rest_stretch": bad}))  # the flag alone would let it through
    v = R.classify(r)
    assert v.unstable and v.excluded and not v.flagged


def test_a_missing_start_field_is_a_runner_error():
    r = rec()
    del r["rest_stretch"]
    v = R.classify(r)
    assert v.excluded and any("rest_stretch" in u for u in v.unstable)


@pytest.mark.parametrize("bad", [float("nan"), None, "1.1"])
def test_a_step_that_ran_needs_a_finite_reading(bad):
    r = rec()
    r["steps"][1]["rest_stretch"] = bad
    v = R.classify(r)
    assert v.excluded and any("steps[1]" in u for u in v.unstable)


def test_a_step_that_did_not_end_has_no_reading_and_is_not_a_missing_one():
    """A step whose ok is False has no reading (the episode is unstable for ok False, not for a missing reading)."""
    r = rec(ok=False, final=float("nan"))
    r["steps"][2] = {"step": "s2", "ok": False}
    v = R.classify(r)
    assert v.unstable == ("ok is False",)


def test_steps_that_never_ran_are_not_readings():
    """An episode that ended early (fewer steps) is read over the steps it has."""
    assert R.classify(rec(steps=(1.1,))).clean


def test_final_reading_needed_only_when_the_episode_is_ok():
    r = rec(final=float("nan"))
    assert any("final_rest_stretch" in u for u in R.classify(r).unstable)
    r2 = rec(ok=False, final=float("nan"))
    assert R.classify(r2).unstable == ("ok is False",)


def test_an_infeasible_ending_keeps_ok_and_is_read_as_any_episode():
    """Decision 045: an episode that ends on an infeasible plan keeps ok True; that is not instability."""
    r = rec(steps=(1.12,), infeasible={"reason": "ik"}, failure="ik_infeasible")
    assert R.classify(r).clean


def test_a_record_without_the_fields_is_a_runner_error_never_trained_on():
    crash = {"seed": 1000, "error": "ValueError: x", "ok": False, "finite": False, "metric": {"success": False}, "steps": []}
    v = R.classify(crash)
    assert v.excluded and not v.clean
    assert R.classify({}).excluded
    with pytest.raises(TypeError):
        R.classify("not a record")  # type: ignore[arg-type]


@pytest.mark.parametrize("where", ["start", "step1", "final"])
def test_a_reading_gate_b_cannot_read_is_never_trained_on(where):
    """A reading of a type gate_b's own reading skips (a numpy float32 over the bar, say) is neither flagged by it nor
    may it pass as clean: the rule's finite check is gate_b's, so the episode is left out as missing a reading."""
    import numpy as np

    bad = np.float32(1.45)
    kw = {"start": bad} if where == "start" else {"final": bad} if where == "final" else {"steps": (1.1, bad, 1.2)}
    v = R.classify(rec(**kw))
    assert v.excluded and not v.flagged and any("missing or non-finite" in u for u in v.unstable), v
    assert R.classify(rec(start=np.float64(1.31))).flagged  # numpy's float64 is a float: gate_b reads it


@pytest.mark.parametrize("steps", [None, "x", [None], ["s0"], [{"ok": True, "rest_stretch": 1.1}, 7]])
def test_malformed_steps_are_a_runner_error_not_a_crash(steps):
    r = rec()
    r["steps"] = steps
    v = R.classify(r)
    assert v.excluded and any("runner error" in u for u in v.unstable), v


def test_flagged_and_unstable_together_are_both_reported_and_one_excluded_episode():
    v = R.classify(rec(final=1.4, exploded=True))
    assert v.flagged and v.unstable and v.excluded
    c = R.Counts().add(v)
    assert (c.episodes, c.flagged, c.unstable, c.excluded) == (1, 1, 1, 1)


def test_ask_again_reasons_are_reported_not_stops():
    """What would reverse it: a flagged episode with more than one edge at or over 1.3x, or any unstable episode."""
    assert R.classify(rec(final=1.31), edges_at_or_over=2).ask_again
    assert not R.classify(rec(final=1.31), edges_at_or_over=1).ask_again
    assert R.classify(rec(exploded=True)).ask_again
    assert not R.classify(rec()).ask_again


# ---------------------------------------------------------------------------------------------------------------------
# 5. The 1% stop: denominators, the minimum of two, chunks
# ---------------------------------------------------------------------------------------------------------------------

def counts(n: int, flagged: int = 0, unstable: int = 0) -> R.Counts:
    c = R.Counts()
    for i in range(n):
        if i < flagged:
            c.add(R.classify(rec(seed=1000 + i, final=1.31)))
        elif i < flagged + unstable:
            c.add(R.classify(rec(seed=1000 + i, ok=False, final=float("nan"))))
        else:
            c.add(R.classify(rec(seed=1000 + i)))
    return c


@pytest.mark.parametrize("n,k,stop", [(50, 1, False), (150, 2, True), (200, 2, False), (200, 3, True), (100, 1, False),
                                      (100, 2, True), (1000, 10, False), (1000, 11, True), (1, 1, False), (2, 2, True)])
def test_decision_043s_examples_and_edges(n, k, stop):
    assert R.over_the_stop(counts(n, k)) is stop


def test_flagged_and_unstable_count_together_in_the_stop():
    assert R.over_the_stop(counts(100, 1, 1))  # 2 of 100
    assert not R.over_the_stop(counts(200, 1, 1))  # 2 of 200 is not more than 1%


def test_counts_keep_the_two_kinds_apart_and_name_the_seeds():
    c = counts(10, 1, 2)
    d = c.to_dict()
    assert (d["episodes"], d["flagged"], d["unstable"], d["excluded"]) == (10, 1, 2, 3)
    assert d["flagged_seeds"] == [1000] and d["unstable_seeds"] == [1001, 1002]
    assert R.Counts.from_dict(d).to_dict() == d


def test_a_run_alone_stops_even_when_the_cumulative_count_does_not():
    chk = R.check(counts(100, 2), run_before=R.Counts(), cumulative_before=counts(5000, 0))
    assert chk.stop and chk.on == ["run"]


def test_the_cumulative_count_stops_small_runs_that_add_up():
    a, b = counts(150, 1), counts(100, 1)
    chk = R.check(b, run_before=R.Counts(), cumulative_before=a)
    assert not chk.stop  # run 1/100, cumulative 2/250
    chk2 = R.check(counts(40, 1), run_before=R.Counts(), cumulative_before=a + b)
    assert chk2.stop and chk2.on == ["cumulative"]  # 3 of 290


def test_a_chunk_is_read_over_the_run_so_far_not_alone():
    """Decision 043 item 5, chunks: a chunk of 2 in 100 does not stop a run of 2 in 400; its own counts are a report."""
    chk = R.check(counts(100, 2), run_before=counts(300, 0), cumulative_before=counts(300, 0))
    assert not chk.stop
    assert chk.chunk.excluded == 2 and chk.run_so_far.episodes == 400 and chk.cumulative.episodes == 400


def test_a_later_chunk_can_stop_the_run_so_far():
    chk = R.check(counts(50, 2), run_before=counts(50, 0), cumulative_before=counts(50, 0))
    assert chk.stop and set(chk.on) == {"run", "cumulative"}


# ---------------------------------------------------------------------------------------------------------------------
# The ledger: counted runs, the cumulative count from the registry, chunks of a logical run, and "stop" means stop
# ---------------------------------------------------------------------------------------------------------------------

def line(run_id: str, kind: str, chunk: R.Counts, logical: str | None = None, cloth: str = R.CLOTH,
         stop: bool = False) -> dict:
    return {"run_id": run_id, "metrics": {R.METRICS_KEY: {"rule": "decision 043", "cloth": cloth, "kind": kind,
                                                          "logical_run": logical or run_id, "chunk": chunk.to_dict(),
                                                          "stop": stop}}}


def write(tmp_path, lines) -> object:
    p = tmp_path / "registry.jsonl"
    p.write_text("".join(json.dumps(x) + "\n" for x in lines))
    return p


def test_the_ledger_sums_counted_lines_on_this_cloth_only(tmp_path):
    reg = write(tmp_path, [
        {"run_id": "old-expert-run", "metrics": {"episodes": 200}},  # before the rule: not counted
        line("a", "expert", counts(100, 1)),
        line("b", "dagger", counts(50, 0)),
        line("c", "expert", counts(70, 3), cloth="emp256_m0.5_2k"),  # another cloth
    ])
    led = R.Ledger.read(reg)
    assert led.cumulative.episodes == 150 and led.cumulative.excluded == 1
    assert led.run_so_far("a").episodes == 100 and led.run_so_far("new").episodes == 0


def test_the_ledger_joins_the_chunks_of_a_logical_run(tmp_path):
    reg = write(tmp_path, [line("c1", "expert", counts(100, 1), logical="run-x"),
                           line("c2", "expert", counts(100, 0), logical="run-x")])
    led = R.Ledger.read(reg)
    assert led.run_so_far("run-x").episodes == 200 and led.run_so_far("run-x").excluded == 1


def test_evaluation_episodes_are_outside_the_rule():
    with pytest.raises(ValueError):
        R.RuleRun(kind="evaluation", logical_run="x")
    assert R.COUNTED_KINDS == ("expert", "dagger")


def test_the_ledger_refuses_an_evaluation_line_and_a_duplicate(tmp_path):
    with pytest.raises(ValueError):
        R.Ledger.read(write(tmp_path, [line("e", "evaluation", counts(5))]))
    with pytest.raises(ValueError):
        R.Ledger.read(write(tmp_path, [line("a", "expert", counts(5)), line("a", "expert", counts(5))]))


def test_a_recorded_stop_refuses_every_new_run_until_connor_answers(tmp_path):
    reg = write(tmp_path, [line("a", "expert", counts(100, 2), stop=True)])
    led = R.Ledger.read(reg)
    assert led.stopped_by == ["a"]
    with pytest.raises(R.StopAndAsk):
        led.may_start()
    led.may_start(answered_by="decision 0NN (Connor's answer)")  # an explicit, recorded answer lifts it


def test_rule_run_end_to_end(tmp_path):
    """A logical run in two chunks: each chunk's block carries the chunk's, the run-so-far and the cumulative counts,
    and the second chunk's check stops."""
    reg = write(tmp_path, [line("earlier", "expert", counts(100, 0))])
    run = R.RuleRun(kind="dagger", logical_run="dagger-round-1")
    for i in range(60):
        run.add(rec(seed=2000 + i, final=1.31 if i == 7 else 1.2))
    b1 = run.end_chunk(R.Ledger.read(reg), chunk_run_id="dagger-round-1-c1")
    assert not b1["stop"] and b1["chunk"]["excluded"] == 1 and b1["cumulative"]["episodes"] == 160
    reg.write_text(reg.read_text() + json.dumps({"run_id": "dagger-round-1-c1", "metrics": {R.METRICS_KEY: b1}}) + "\n")
    for i in range(20):
        run.add(rec(seed=3000 + i, exploded=(i == 3)))
    b2 = run.end_chunk(R.Ledger.read(reg), chunk_run_id="dagger-round-1-c2")
    assert b2["chunk"] == {**b2["chunk"], "episodes": 20, "excluded": 1}
    assert b2["run_so_far"]["episodes"] == 80 and b2["run_so_far"]["excluded"] == 2
    assert b2["stop"] and b2["on"] == ["run", "cumulative"]  # 2 of 80 in the run, 2 of 180 cumulatively
