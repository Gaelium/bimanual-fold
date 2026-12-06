"""The recorded Gate B reading stays as recorded (training/cloth/gate_b.py; decisions 029 and 037).

Connor's 5 Dec 2026 layering ruling (decision 037) reads the training cloth's Gate B; the 3 Dec reading (decision 029)
stays for the runs it read. Re-scoring run 20261203-164950-B-gate-score's inputs with the default reading gives every
reading and verdict that run recorded. From the recorded fixture (tools/gate_b_rescore_fixture.py) always; from the raw
runs where ../bimanual-fold-raw/ holds them (this Mac), with the throughput run as well.

What a re-score decides is not compared: at today's robot-sim lock the source runs (recorded at robot-sim 6ff624c) do
not stand behind a gate, so a re-score fails closed (`source_provenance`), as it should.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools import gate_b_rescore_fixture as fx
from training.cloth import gate_b as gb
from training.cloth import scripted_fold as sf
from training.cloth import sweep

REPO = Path(__file__).resolve().parents[1]
# Fields the score line gained in PR #17's later review rounds, after run 20261203-164950-B-gate-score was recorded:
# the re-score has them, the recorded line does not.
ADDED_AFTER = {"/episode_set", "/episodes_of_no_gate_b_kind"} | {
    f"/by_kind/{k}/{f}" for k in ("fold", "pick_place", "drop")
    for f in ("fell_count", "runner_stops_read_as_explosions", "runner_stops_read_as_explosions_count")}


def _recorded() -> dict:
    lines = [json.loads(x) for x in (REPO / "experiments" / "registry.jsonl").read_text().splitlines() if x.strip()]
    (line,) = [d for d in lines if d["run_id"] == fx.SCORE_RUN]
    return line


def _diff(new, old, path="") -> list[str]:
    """Every path where the re-score and the recorded metrics differ: values, or keys only one side has."""
    if isinstance(new, dict) and isinstance(old, dict):
        out = []
        for k in sorted(set(new) | set(old)):
            p = f"{path}/{k}"
            if k not in old:
                out.append(f"only re-score: {p}")
            elif k not in new:
                out.append(f"only recorded: {p}")
            else:
                out += _diff(new[k], old[k], p)
        return out
    return [] if new == old else [f"differs: {path}"]


def _json(x):
    return json.loads(json.dumps(x, default=float))


def test_fixture_rescores_to_the_recorded_readings_and_verdicts():
    """The 2,000 recorded episodes (fixture) under the default reading give run 20261203-164950-B-gate-score's every
    recorded reading and check. The throughput reading is the raw test's (it needs the throughput run's records)."""
    line = _recorded()
    assert line["config"]["source_runs"] == list(fx.SOURCE_RUNS) and line["config"]["candidate"] == gb.GATE_CONFIG
    data = fx.load()
    assert data["source_runs"] == list(fx.SOURCE_RUNS) and len(data["records"]) == 2000
    cfg0, _ = sweep.candidate(gb.GATE_CONFIG)
    bounds, check_s = gb.table_bounds(cfg0), cfg0.timestep * sf.STRETCH_EVERY
    assert list(bounds) == data["table_bounds_m"] == line["config"]["table_bounds_m"]
    assert check_s == data["check_interval_s"] == line["config"]["check_interval_s"]
    s = gb.readings(data["records"], fx.CountedLogs(data["off_table_counts"]), bounds, check_s)
    s["episode_set"] = gb.episode_set(data["records"], *gb.GATE_B_SEEDS)
    rec = dict(line["metrics"])
    rec.pop("throughput")
    rec["checks"] = {k: v for k, v in rec["checks"].items() if k != "throughput_measured_at_least_500_per_hour"}
    diffs = _diff(_json(s), rec)
    assert diffs == [f"only re-score: {p}" for p in sorted(ADDED_AFTER)], diffs
    # the verdicts: stability and layering pass under the 3 Dec reading, over exactly Gate B's 2,000 seeds
    assert s["checks"] == {"stability_no_numerical_failure": True, "layering_mean_below_1pct_each_fold": True}
    assert s["episode_set"]["complete"]
    assert gb.score_gate({**s, "source_runs": {"ok": True}}, False) == "B-stability,B-layering"


def test_rescore_from_the_recorded_fixture_needs_the_3_dec_reading():
    """The same inputs under Connor's 5 Dec reading are a different reading (its own check and bars), so a re-score of
    the recorded runs never silently changes under the new ruling: the default is the 3 Dec reading."""
    data = fx.load()
    cfg0, _ = sweep.candidate(gb.GATE_CONFIG)
    logs = fx.CountedLogs(data["off_table_counts"])
    a = gb.readings(data["records"], logs, gb.table_bounds(cfg0), cfg0.timestep * sf.STRETCH_EVERY)
    b = gb.readings(data["records"], logs, gb.table_bounds(cfg0), cfg0.timestep * sf.STRETCH_EVERY, gb.READING_3DEC)
    assert _json(a) == _json(b) and "reading" not in a
    c = gb.readings(data["records"], logs, gb.table_bounds(cfg0), cfg0.timestep * sf.STRETCH_EVERY, gb.READING_5DEC)
    assert "layering_mean_below_1pct_each_fold" not in c["checks"] and c["checks"]["layering_mean_below_bar_each_fold"]
    assert c["layering_bars"] == {"left_side": 0.01, "right_side": 0.01, "hem_up": 0.02}
    # stability reads the same under both
    assert c["stable"] == a["stable"] == 2000 and c["off_table"] == a["off_table"]
    for f in gb.FOLDS:
        for k in ("measured", "mean", "mean_ci95", "episodes_at_or_over_1pct"):
            assert c["by_kind"]["fold"]["layering_per_fold"][f][k] == a["by_kind"]["fold"]["layering_per_fold"][f][k]


RAW = sweep._raw_root()
HAVE_RAW = RAW is not None and all((RAW / "runs" / r / "episodes.jsonl").exists()
                                   for r in (*fx.SOURCE_RUNS, fx.THROUGHPUT_RUN))


@pytest.mark.skipif(not HAVE_RAW, reason="the raw Gate B runs of 3 Dec are not under ../bimanual-fold-raw/runs/")
def test_raw_runs_rescore_to_the_recorded_readings_and_the_fixture_is_theirs():
    """`score_summary` on the raw runs (records, trajectory logs and the throughput run) gives the recorded line's every
    reading and check, throughput included; the fixture holds exactly the raw runs' reading inputs."""
    line = _recorded()
    s, rs, bounds, check_s = gb.score_summary(list(fx.SOURCE_RUNS), fx.THROUGHPUT_RUN)
    diffs = _diff(_json(s), line["metrics"])
    assert diffs == [f"only re-score: {p}" for p in sorted(ADDED_AFTER | {"/throughput/episode_set"})], diffs
    assert s["checks"] == {"stability_no_numerical_failure": True, "layering_mean_below_1pct_each_fold": True,
                           "throughput_measured_at_least_500_per_hour": False}
    pair = s["throughput"]["paired_with_fold_run"]
    assert pair["differ"] == pair["only_first"] == pair["only_second"] == 0
    # with sources that stand behind a gate it decides what the recorded line decided
    assert gb.score_gate({**s, "source_runs": {"ok": True}}, False) == line["gate"] == "B-stability,B-layering,B-throughput"
    # at today's robot-sim lock the 3 Dec runs fail closed: a re-score decides nothing
    lock = json.loads((REPO / "robot_sim.lock.json").read_text())["commit"]
    prov = gb.source_provenance([*fx.SOURCE_RUNS, fx.THROUGHPUT_RUN], lock, REPO / "experiments" / "registry.jsonl")
    if lock[:7] != "6ff624c":
        assert not prov["ok"] and f"source run {fx.SOURCE_RUNS[0]} at robot-sim 6ff624c, not {lock[:7]}" in prov["problems"]
    assert _json(fx.build(RAW / "runs")) == fx.load()
