"""Gate B on the training cloth (training/cloth/gate_b.py `--cloth`; Connor's 5 Dec 2026 decision, decision 037):
the cloth option, Connor's layering ruling, chunked runs and their score, and the depth and figure scripts' options."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from training.cloth import gate_b as gb
from training.cloth import gate_b_depth as gd
from training.cloth import scripted_fold as sf
from training.cloth import sweep
from training.cloth.scene import SceneConfig, with_overrides

REPO = Path(__file__).resolve().parents[1]
FR = gb.FRICTION_CLOTH
FAST = sf.FoldScript(start_settle=0.05, approach_height=0.02, descend_speed=0.4, close_time=0.05, carry_speed=2.0,
                     release_time=0.03, rise_time=0.03, settle_time=0.05, final_settle=0.05)
CFG = with_overrides(SceneConfig(), timestep=0.01)
BOUNDS = (-0.5, 0.5, -0.4, 0.4)
CHECK_S = 0.005 * sf.STRETCH_EVERY


@pytest.fixture
def fast_candidate(monkeypatch):
    """gate_b with the fast base scene and script in place of any cloth (as tests/test_gate_b.py's fixture)."""
    monkeypatch.setattr(gb.sweep, "candidate", lambda name: (CFG, FAST))
    monkeypatch.setattr(gb.sweep, "candidate_mesh", lambda name: None)
    monkeypatch.setitem(gb.DROP, "fall_settle_s", 0.1)
    monkeypatch.setitem(gb.DROP, "hold_s", 0.05)
    monkeypatch.setitem(gb.DROP, "lift_speed_m_s", 2.0)


class SerialPool:
    """In-process stand-in for `gb._pool` (the spawned workers would not see the tests' monkeypatches). It runs the
    tasks in reverse order, so a result that depended on the order would show."""

    def __init__(self, processes: int) -> None:
        self.processes = processes

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        return False

    def imap_unordered(self, fn, tasks, chunksize=1):
        return (fn(t) for t in reversed(list(tasks)))


# ---------------------------------------------------------------------------
# The cloth
# ---------------------------------------------------------------------------

def test_training_cloth_is_decision_037_s_and_differs_from_the_gate_b_cloth_only_in_contacts_and_arena():
    """emp256_m0.5_2k_mu_mem256 (Connor, 5 Dec 2026): emp256_m0.5_2k with cloth-cloth contacts at condim 3 (mu 0.404
    acts), elliptic cones (already in it) and a 256 MB arena; the same script and garment mesh, the solver's cap 100."""
    assert FR == "emp256_m0.5_2k_mu_mem256" and gb.CLOTHS == (gb.GATE_CONFIG, FR)
    assert getattr(sweep, "TRAINING_CLOTH", FR) == FR  # decision 037's constant, where the friction-cloth PR has merged
    a, b = sweep.candidate_record(gb.GATE_CONFIG), sweep.candidate_record(FR)
    diff = {k for k in a["scene"] if a["scene"][k] != b["scene"][k]}
    assert diff == {"cloth_condim", "memory_mb"}
    assert (a["scene"]["cloth_condim"], b["scene"]["cloth_condim"]) == (1, 3)
    assert (a["scene"]["memory_mb"], b["scene"]["memory_mb"]) == (64, 256)
    assert b["scene"]["cone"] == "elliptic" and b["scene"]["friction_cloth"] == 0.404 and b["scene"]["iterations"] == 100
    assert a["script"] == b["script"] and a["garment_mesh"] == b["garment_mesh"]


def test_training_cloth_scene_takes_the_same_material_draw():
    """The material sampler and its ranges are unchanged: the same seed draws the same material on either cloth."""
    for seed in (20000, 21003, 21777):
        ca, sa, ma = gb.gate_scene(seed)
        cb, sb, mb = gb.gate_scene(seed, FR)
        assert ma == mb == gb.sample_material(seed) and sa == sb
        assert with_overrides(ca, cloth_condim=3, memory_mb=256) == cb


def test_reading_per_cloth():
    assert gb.CLOTH_READING == {gb.GATE_CONFIG: gb.READING_3DEC, FR: gb.READING_5DEC}
    assert gb.LAYERING_BARS[gb.READING_3DEC] == {f: 0.01 for f in gb.FOLDS}
    assert gb.LAYERING_BARS[gb.READING_5DEC] == {"left_side": 0.01, "right_side": 0.01, "hem_up": 0.02}
    with pytest.raises(ValueError):
        gb.readings([], {}, BOUNDS, CHECK_S, "4 Dec")


# ---------------------------------------------------------------------------
# Connor's 5 Dec layering ruling
# ---------------------------------------------------------------------------

def _ep(seed, kind="fold", lay=(0.001, 0.002, 0.005), rest=1.05, warnings=None, cpu=150.0):
    return {"seed": seed, "kind": kind, "ok": True, "finite": True, "exploded": False, "warnings": warnings or {},
            "error": None, "n_vertices": 4, "metric": {"success": True, "vertices_off_table": 0}, "rest_stretch": 1.01,
            "final_rest_stretch": rest, "rtf": 0.1, "task_wall_s": 190.0, "task_cpu_s": cpu, "sim_time_s": 11.7,
            "peak_stretch": 1.5, "max_speed_m_s": 1.0, "solver_iter_max": 100, "ncon_max": 9000, "grasp_log": [],
            "steps": [{"ok": True, "layering": {"fraction": v}, "rest_stretch": rest} for v in lay]}


def test_5_dec_reading_bars_each_fold_on_the_mean():
    """"< 1% after each side fold, as written. After the hem fold, a 2% mean" (read as a mean under 2%): the hem fold
    may average 1.5% and pass, which the 3 Dec reading fails; the side folds keep 1%; each bar is strict."""
    def read(lay, reading=gb.READING_5DEC, n=20):
        return gb.readings([_ep(s, lay=lay) for s in range(20000, 20000 + n)], {}, BOUNDS, CHECK_S, reading)

    ok = read((0.003, 0.004, 0.015))
    assert ok["checks"] == {"stability_no_numerical_failure": True, "layering_mean_below_bar_each_fold": True}
    assert not read((0.003, 0.004, 0.015), gb.READING_3DEC)["checks"]["layering_mean_below_1pct_each_fold"]
    assert not read((0.003, 0.004, 0.02))["checks"]["layering_mean_below_bar_each_fold"]  # 2% is not under 2%
    assert not read((0.003, 0.01, 0.005))["checks"]["layering_mean_below_bar_each_fold"]  # a side fold at 1%
    assert not read((0.01, 0.004, 0.005))["checks"]["layering_mean_below_bar_each_fold"]
    assert read((0.0099, 0.0099, 0.0199))["checks"]["layering_mean_below_bar_each_fold"]
    hem = ok["by_kind"]["fold"]["layering_per_fold"]["hem_up"]
    assert hem["bar"] == 0.02 and hem["episodes_at_or_over_1pct"] == 20 and hem["episodes_at_or_over_bar"] == 0
    assert hem["median"] == pytest.approx(0.015) and hem["max"] == pytest.approx(0.015)
    assert ok["reading"] == gb.READING_5DEC and ok["layering_bars"]["hem_up"] == 0.02
    # the mean decides; per episode is reported
    mixed = [_ep(s, lay=(0.002, 0.002, 0.03 if s < 20005 else 0.01)) for s in range(20000, 20020)]
    m = gb.readings(mixed, {}, BOUNDS, CHECK_S, gb.READING_5DEC)
    h = m["by_kind"]["fold"]["layering_per_fold"]["hem_up"]
    assert h["mean"] == pytest.approx((5 * 0.03 + 15 * 0.01) / 20) and h["episodes_at_or_over_bar"] == 5
    assert m["checks"]["layering_mean_below_bar_each_fold"] and m["by_kind"]["fold"]["layering_episodes_at_or_over_1pct_any_fold"] == 20
    # a fold that did not run to its end leaves a hole: the check needs every fold episode measured
    hole = [_ep(s) for s in range(20000, 20019)] + [{**_ep(20019), "steps": _ep(20019)["steps"][:2]}]
    assert not gb.readings(hole, {}, BOUNDS, CHECK_S, gb.READING_5DEC)["checks"]["layering_mean_below_bar_each_fold"]


def test_5_dec_reading_reports_warnings_by_type_and_cpu_time():
    """Any MuJoCo warning fails stability, as before; on the training cloth the readings also count the episodes with
    each warning type (an mjWARN_CNSTRFULL arena overflow makes an episode invalid, as in the fold-rate study) and the
    CPU time per episode."""
    rs = [_ep(20000, cpu=100.0), _ep(20001, warnings={gb.CNSTRFULL: 3}, cpu=200.0),
          _ep(21500, kind="drop", warnings={"mjWARN_BADQACC": 1, gb.CNSTRFULL: 1})]
    out = gb.readings(rs, {}, BOUNDS, CHECK_S, gb.READING_5DEC)
    f, d = out["by_kind"]["fold"], out["by_kind"]["drop"]
    assert f["numerical_failures"] == 1 and f["numerical_seeds"] == [20001] and d["numerical_failures"] == 1
    assert f["episodes_with_warning_by_type"] == {gb.CNSTRFULL: 1} and f["cnstrfull_episodes"] == 1
    assert d["episodes_with_warning_by_type"] == {"mjWARN_BADQACC": 1, gb.CNSTRFULL: 1}
    assert out["cnstrfull_episodes"] == 2 and not out["checks"]["stability_no_numerical_failure"]
    assert f["task_cpu_s_mean"] == pytest.approx(150.0) and f["task_cpu_s_sum"] == pytest.approx(300.0)
    assert f["episodes_timed"] == 2 and f["task_wall_s_mean"] == pytest.approx(190.0)
    # the 3 Dec reading's output has none of these (it stays as recorded)
    old = gb.readings(rs, {}, BOUNDS, CHECK_S)
    assert "episodes_with_warning_by_type" not in old["by_kind"]["fold"] and "cnstrfull_episodes" not in old


def test_summarize_on_the_training_cloth_has_no_throughput_check():
    """Decision 036's amendment 1 replaced the 500 per hour bar with the data budget: a training-cloth run's summary
    checks stability and the 5 Dec layering bars, and reports CPU time; the default reading is as it was."""
    rs = [_ep(s, lay=(0.003, 0.004, 0.015)) for s in range(20000, 20010)]
    new = gb.summarize(rs, wall_s=3600.0 * 10 / 190, processes=10, reading=gb.READING_5DEC)
    assert new["checks"] == {"stability_all_stable": True, "layering_mean_below_bar_each_fold": True}
    assert new["reading"] == gb.READING_5DEC and new["by_kind"]["fold"]["task_cpu_s_mean"] == pytest.approx(150.0)
    assert new["episodes_per_hour_measured"] == pytest.approx(190.0)
    old = gb.summarize(rs, wall_s=3600.0 * 10 / 190, processes=10)
    assert old["checks"] == {"stability_all_stable": True, "layering_mean_below_1pct_each_fold": False,
                             "throughput_measured_at_least_500_per_hour": False}
    assert "reading" not in old and "task_cpu_s_mean" not in old["by_kind"]["fold"]


# ---------------------------------------------------------------------------
# Chunks
# ---------------------------------------------------------------------------

TIMING = ("task_wall_s", "task_cpu_s", "pid", "wall_s", "rtf", "build_s")


def _episodes(out: Path) -> dict[int, dict]:
    rs = [json.loads(x) for x in (out / "episodes.jsonl").read_text().splitlines() if x.strip()]
    return {int(r["seed"]): {k: v for k, v in r.items() if k not in TIMING} for r in rs}


def _traj(out: Path, seed: int) -> tuple[list[str], np.ndarray]:
    with np.load(out / "traj" / f"{seed}.npz") as z:
        return [str(p) for p in z["phases"]], z["positions"].copy()


def test_a_chunked_run_gives_the_same_episodes_as_an_unchunked_one(fast_candidate, monkeypatch, tmp_path):
    """Seeds 20998-21001 (two folds, two pick-and-place) in one run, and in two chunks: every record (but its timing)
    and every trajectory log is identical, so `score` over chunks reads what one run would have given."""
    monkeypatch.setattr(gb, "_pool", SerialPool)
    seeds = [20998, 20999, 21000, 21001]
    whole, _ = gb.run(seeds, 2, tmp_path / "whole", cloth=FR)
    a, _ = gb.run(seeds[:1], 2, tmp_path / "a", cloth=FR)
    b, _ = gb.run(seeds[1:], 2, tmp_path / "b", cloth=FR)
    one = _episodes(tmp_path / "whole")
    two = {**_episodes(tmp_path / "a"), **_episodes(tmp_path / "b")}
    assert sorted(one) == sorted(two) == seeds
    assert one == two
    for s in seeds:
        p1, x1 = _traj(tmp_path / "whole", s)
        p2, x2 = _traj(tmp_path / ("a" if s == seeds[0] else "b"), s)
        assert p1 == p2 and np.array_equal(x1, x2)
    assert {r["config"] for r in whole} == {FR} and {r["kind"] for r in whole} == {"fold", "pick_place"}
    assert all(r["error"] is None and r["task_cpu_s"] > 0 for r in whole + a + b)


def test_the_default_cloth_s_tasks_are_unchanged(monkeypatch, tmp_path):
    """The default cloth's task tuples are (seed, trajectory dir), as the recorded runs had them; the training cloth's
    name it. `_task` reads both."""
    seen = []

    class Spy(SerialPool):
        def imap_unordered(self, fn, tasks, chunksize=1):
            seen.extend(tasks)
            return iter([])

    monkeypatch.setattr(gb, "_pool", Spy)
    gb.run([20000], 1, tmp_path / "x")
    gb.run([20000], 1, tmp_path / "y", cloth=FR)
    assert seen == [(20000, str(tmp_path / "x" / "traj")), (20000, str(tmp_path / "y" / "traj"), FR)]
    with pytest.raises(ValueError):
        gb.run([20000], 1, tmp_path / "z", cloth="emp256")


def test_seed_ranges_are_chunks_inside_their_stage():
    assert gb.parse_seed_range("20000:20100", "fold") == (20000, 20100)
    assert gb.parse_seed_range("21400:21600", "stress") == (21400, 21600)  # a chunk may span the two stress kinds
    assert gb.parse_seed_range("20900:21000", "fold") == (20900, 21000)
    for text, stage in (("19990:20010", "fold"), ("20990:21010", "fold"), ("21000:21100", "fold"),
                        ("20100:20100", "fold"), ("20100:20000", "fold"), ("20000-20100", "fold"), ("x:y", "stress"),
                        ("21900:22001", "stress")):
        with pytest.raises(ValueError):
            gb.parse_seed_range(text, stage)


def _cli(tmp_path, monkeypatch, dirty=False):
    """gate_b's main in a temporary repo with a ticking clock (each run its own run_id), an in-process pool and the
    fast scene; returns a reader of the registry's lines."""
    import datetime as dt

    import tools.robot_sim as trs

    (tmp_path / "experiments").mkdir(exist_ok=True)
    (tmp_path / "experiments" / "registry.jsonl").touch()
    fields = {"bimanual_fold_commit": "a" * 40, "robot_sim_commit": "b" * 40, "robot_sim_matches_lock": True,
              "dirty": dirty}
    monkeypatch.setattr(gb, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(gb.sweep, "_raw_root", lambda: None)
    monkeypatch.setattr(gb.sweep, "power_state", lambda: "AC Power; 100%; charged")
    monkeypatch.setattr(trs, "run_record_fields", lambda root: dict(fields))
    monkeypatch.setattr(gb, "_pool", SerialPool)
    t = [dt.datetime(2026, 12, 6, 1, 0, 0)]

    class Clock(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            t[0] += dt.timedelta(seconds=1)
            return t[0]

    monkeypatch.setattr(gb.dt, "datetime", Clock)
    return lambda: [json.loads(x) for x in (tmp_path / "experiments" / "registry.jsonl").read_text().splitlines() if x]


def test_chunk_runs_record_their_chunk_and_decide_nothing(fast_candidate, monkeypatch, tmp_path):
    """A chunk is its own run and registry line, gate None, on a clean tree too; its protocol names the cloth, its
    reading, the chunk and the stage. Bad ranges, `--seeds` with `--seed-range`, and the throughput stage on the
    training cloth are refused before anything runs."""
    lines = _cli(tmp_path, monkeypatch)
    assert gb.main(["fold", "--cloth", FR, "--seed-range", "20000:20002", "--processes", "2"]) == 0
    assert gb.main(["stress", "--cloth", FR, "--seed-range", "21499:21501", "--processes", "2"]) == 0
    f, s = lines()
    assert f["run_id"].endswith("-B-gate-fold") and s["run_id"].endswith("-B-gate-stress")
    assert f["gate"] is None and s["gate"] is None and not f["dirty"]
    assert f["seeds"] == {"range": [20000, 20002]} and s["seeds"] == {"range": [21499, 21501]}
    c = f["config"]
    assert c["candidate"] == FR and c["candidate_record"] == json.loads(json.dumps(sweep.candidate_record(FR), default=float))
    assert c["chunk"] == [20000, 20002] and c["stage_seeds"] == [20000, 21000] and c["reading"] == gb.READING_5DEC
    assert c["layering_bars"] == {"left_side": 0.01, "right_side": 0.01, "hem_up": 0.02} and c["processes"] == 2
    assert "chunk 20000-20001 of the fold stage" in f["notes"] and "decides nothing alone" in f["notes"]
    assert "--cloth emp256_m0.5_2k_mu_mem256" in f["notes"]
    assert set(f["metrics"]["checks"]) == {"stability_all_stable", "layering_mean_below_bar_each_fold"}
    assert f["power"] == {"start": "AC Power; 100%; charged", "end": "AC Power; 100%; charged"}
    assert {r["kind"] for r in _episodes(tmp_path / "runs" / s["run_id"]).values()} == {"pick_place", "drop"}
    # a whole stage on the training cloth decides nothing either: `score` does (its layering reading is the score's)
    assert gb.main(["fold", "--cloth", FR, "--seed-range", "20000:20001", "--processes", "1"]) == 0
    assert lines()[-1]["gate"] is None
    n = len(lines())
    for argv in (["fold", "--cloth", FR, "--seed-range", "20999:21001"],
                 ["stress", "--cloth", FR, "--seed-range", "20000:20010"],
                 ["fold", "--cloth", FR, "--seed-range", "20000:20010", "--seeds", "3"],
                 ["throughput", "--cloth", FR], ["fold", "--cloth", "emp256"],
                 ["fold", "--cloth", FR, "--processes", "11"]):
        with pytest.raises(SystemExit):
            gb.main(argv)
    assert len(lines()) == n


def test_a_default_cloth_chunk_decides_nothing_and_keeps_its_protocol(fast_candidate, monkeypatch, tmp_path):
    """On the default cloth a chunk decides nothing too; without a chunk the line is as the recorded runs' (smoke)."""
    lines = _cli(tmp_path, monkeypatch)
    assert gb.main(["fold", "--seed-range", "20000:20001", "--processes", "1"]) == 0
    assert gb.main(["fold", "--seeds", "1", "--processes", "1"]) == 0
    chunk, smoke = lines()
    assert chunk["gate"] is None and chunk["config"]["chunk"] == [20000, 20001] and chunk["config"]["candidate"] == gb.GATE_CONFIG
    assert "chunk" not in smoke["config"] and "reading" not in smoke["config"]
    assert smoke["notes"].endswith("1 seeds on 1 processes; partial (smoke), decides nothing.")
    want = json.loads(json.dumps(gb.protocol_record("fold", [20000], 1), default=float))
    assert smoke["config"] == {**want, "mujoco": smoke["config"]["mujoco"]}
    assert "throughput_measured_at_least_500_per_hour" in smoke["metrics"]["checks"]


# ---------------------------------------------------------------------------
# Score over chunks
# ---------------------------------------------------------------------------

def _gate_run(root, run_id, recs, wall_s=600.0, processes=10):
    d = root / "runs" / run_id
    (d / "traj").mkdir(parents=True)
    (d / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (d / "summary.json").write_text(json.dumps({"summary": {"processes": processes}, "wall_s": wall_s,
                                                "power": {"start": "AC Power; 100%; charged", "end": "AC Power; 99%; charging"}}))
    return d


def _register(root, *run_ids, cloth=FR, **over):
    cand = json.loads(json.dumps(sweep.candidate_record(cloth), default=float))
    with (root / "experiments" / "registry.jsonl").open("a") as f:
        for rid in run_ids:
            line = {"run_id": rid, "kind": "eval", "phase": "B", "gate": None, "bimanual_fold_commit": "c" * 40,
                    "robot_sim_commit": "b" * 40, "robot_sim_matches_lock": True, "dirty": False,
                    "config": {"candidate": cloth, "candidate_record": cand}}
            f.write(json.dumps({**line, **over}) + "\n")


def _gate_eps(lo, hi, hem=0.015):
    return [_ep(s, kind=gb.episode_kind(s), lay=(0.003, 0.004, hem)) for s in range(lo, hi)]


CHUNKS = {"F1": (20000, 20500), "F2": (20500, 21000), "S1": (21000, 21300), "S2": (21300, 22000)}


def _chunks(tmp_path, monkeypatch, hem=0.015):
    import tools.robot_sim as trs

    (tmp_path / "experiments").mkdir()
    reg = tmp_path / "experiments" / "registry.jsonl"
    reg.write_text("")
    for rid, (lo, hi) in CHUNKS.items():
        _gate_run(tmp_path, rid, _gate_eps(lo, hi, hem), wall_s=3600.0 * (hi - lo) / 190)
    monkeypatch.setattr(gb, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(gb.sweep, "_raw_root", lambda: None)
    monkeypatch.setattr(trs, "run_record_fields", lambda root: {"bimanual_fold_commit": "a" * 40, "robot_sim_commit": "b" * 40,
                                                                "robot_sim_matches_lock": True, "dirty": False})
    return reg, lambda: json.loads(reg.read_text().splitlines()[-1])


def test_score_over_chunks_decides_when_they_cover_gate_b_s_seeds_exactly_once(tmp_path, monkeypatch):
    """`score --cloth` reads every chunk under Connor's 5 Dec reading and decides stability and layering only when the
    chunks cover seeds 20000-21999 exactly once, each registered clean at the reading's robot-sim commit as the
    training cloth; it reports every chunk's speed."""
    reg, last = _chunks(tmp_path, monkeypatch)
    _register(tmp_path, *CHUNKS)
    assert gb.main(["score", "--cloth", FR, *CHUNKS]) == 0
    line = last()
    m = line["metrics"]
    assert line["gate"] == "B-stability,B-layering" and line["seeds"] == {"range": [20000, 22000]}
    assert m["reading"] == gb.READING_5DEC and m["checks"] == {"stability_no_numerical_failure": True,
                                                                "layering_mean_below_bar_each_fold": True}
    assert m["by_kind"]["fold"]["layering_per_fold"]["hem_up"]["mean"] == pytest.approx(0.015)  # passes at 2%, not at 1%
    assert line["config"]["candidate"] == FR and line["config"]["layering_bar"]["hem_up"] == 0.02
    assert [c["run"] for c in m["chunks"]] == list(CHUNKS) and m["chunks"][0]["seeds"] == [20000, 20500]
    assert m["chunks"][0]["episodes_per_hour_measured"] == pytest.approx(190.0) and m["chunks"][0]["processes"] == 10
    assert m["chunks"][3]["kinds"] == {"drop": 500, "pick_place": 200} and m["chunks"][0]["task_cpu_s_mean"] == 150.0
    assert "training cloth" in line["notes"] and "decides B-stability,B-layering" in line["notes"]
    # a chunk missing: no gate
    assert gb.main(["score", "--cloth", FR, "F1", "F2", "S1"]) == 0
    assert last()["gate"] is None and last()["metrics"]["episode_set"]["missing"] == 700
    # a seed in two chunks: refused before anything is written
    _gate_run(tmp_path, "S2b", _gate_eps(21250, 22000))
    _register(tmp_path, "S2b")
    n = len(reg.read_text().splitlines())
    with pytest.raises(ValueError, match="two runs"):
        gb.main(["score", "--cloth", FR, "F1", "F2", "S1", "S2b"])
    assert len(reg.read_text().splitlines()) == n
    # the hem fold at a 2% mean fails the 5 Dec bar
    _gate_run(tmp_path, "F2hot", _gate_eps(20500, 21000, hem=0.025))
    _register(tmp_path, "F2hot")
    assert gb.main(["score", "--cloth", FR, "F1", "F2hot", "S1", "S2"]) == 0
    assert last()["gate"] == "B-stability,B-layering" and not last()["metrics"]["checks"]["layering_mean_below_bar_each_fold"]
    with pytest.raises(SystemExit):  # no throughput run on the training cloth
        gb.main(["score", "--cloth", FR, *CHUNKS, "--throughput", "F1"])


def test_score_over_chunks_decides_nothing_from_another_cloth_or_an_unclean_chunk(tmp_path, monkeypatch):
    reg, last = _chunks(tmp_path, monkeypatch)
    _register(tmp_path, "F1", "F2", "S1")
    _register(tmp_path, "S2", cloth=gb.GATE_CONFIG)  # a chunk recorded as the Gate B cloth
    assert gb.main(["score", "--cloth", FR, *CHUNKS]) == 0
    assert last()["gate"] is None and f"source run S2 not candidate {FR}" in last()["notes"]
    reg.write_text("")
    _register(tmp_path, "F1", "F2", "S1")
    _register(tmp_path, "S2", dirty=True)
    assert gb.main(["score", "--cloth", FR, *CHUNKS]) == 0
    assert last()["gate"] is None and "source run S2 dirty" in last()["notes"]
    reg.write_text("")
    _register(tmp_path, *CHUNKS)
    # read as the default cloth, the training cloth's chunks are another candidate: nothing decided
    assert gb.main(["score", *CHUNKS]) == 0
    assert last()["gate"] is None and f"not candidate {gb.GATE_CONFIG}" in last()["notes"]


def test_source_provenance_reads_the_cloth(tmp_path):
    (tmp_path / "experiments").mkdir()
    reg = tmp_path / "experiments" / "registry.jsonl"
    reg.write_text("")
    _register(tmp_path, "A")
    _register(tmp_path, "B", cloth=gb.GATE_CONFIG)
    assert gb.source_provenance(["A"], "b" * 40, reg, FR)["ok"]
    assert gb.source_provenance(["B"], "b" * 40, reg)["ok"]
    assert gb.source_provenance(["A"], "b" * 40, reg)["problems"] == [f"source run A not candidate {gb.GATE_CONFIG} as this reading reads it"]
    assert gb.source_provenance(["B"], "b" * 40, reg, FR)["problems"] == [f"source run B not candidate {FR} as this reading reads it"]


# ---------------------------------------------------------------------------
# Depth render and figure
# ---------------------------------------------------------------------------

def test_depth_on_the_training_cloth_decides_nothing():
    """Amendment 3 (decision 036): the depth render left Gate B, so a training-cloth depth run decides nothing even
    over the protocol's 50 shirts on a clean tree; the default cloth's rule is as it was."""
    recs = [{"seed": s, "error": None} for s in range(20000, 20050)]
    assert gd.depth_gate(recs, False, True) == "B-layering-depth"
    assert gd.depth_gate(recs, False, True, gb.GATE_CONFIG) == "B-layering-depth"
    assert gd.depth_gate(recs, False, True, FR) is None


def test_depth_run_on_the_training_cloth_reports_heights_without_a_gate(tmp_path, monkeypatch):
    """The depth runner with `--cloth`: renders with the training cloth's scene, checks the source run as that cloth,
    records no gate, writes its own still and says what it reports. The render is stubbed."""
    import tools.robot_sim as trs

    src = tmp_path / "runs" / "SRC"
    (src / "traj").mkdir(parents=True)
    (src / "episodes.jsonl").write_text("".join(json.dumps({"seed": s, "kind": "fold", "metric": {"success": True}}) + "\n"
                                                for s in range(20000, 20050)))
    for s in range(20000, 20050):
        np.savez(src / "traj" / f"{s}.npz", phases=np.array(["start_settle"]), positions=np.zeros((1, 3, 3), np.float32))
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "registry.jsonl").write_text("")
    _register(tmp_path, "SRC")
    (tmp_path / "media" / "clips").mkdir(parents=True)
    (tmp_path / "media" / "manifest.csv").write_text("")
    E = np.zeros((40, 60), np.uint8)
    E[10:30, 10:50] = 2
    E[15:25, 20:40] = 4
    h = 0.003 * E.astype(float)
    inner = np.ones_like(E, bool)
    clothes = []

    def stub(seed, traj, pose, mode, K, keep=False, cloth=gb.GATE_CONFIG):
        clothes.append(cloth)
        r = {"seed": seed, "error": None, "calibration": {"z1_m": 0.002, "pitch_m": 0.0025, "offset_m": 0.0005},
             "start_D_equals_E_on_E2": 1.0, "interior": {"pixels": 400, "equal": 400, "within_1": 400},
             "cloth": {"pixels": 400, "equal": 400, "within_1": 400},
             "confusion_E_D": np.zeros((gd.MAX_LAYERS + 1,) * 2, int).tolist(), "target_core": {"E_mode": 4},
             "excess_hist_mm": {"counts": np.zeros((gd.MAX_LAYERS + 1, len(gd.EXCESS_EDGES_MM) + 1), int).tolist()},
             "order": gd.order_score(h, E, inner), "height_hist_mm": gd.height_histogram(h, E, inner)}
        if keep:
            r["_arrays"] = {"depth": (0.94 - h).astype(np.float32), "E": E, "D": E, "interior": inner}
        return r

    monkeypatch.setattr(gd, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(gd, "episode_depth", stub)
    monkeypatch.setattr(gd.sweep, "_raw_root", lambda: None)
    monkeypatch.setattr(gd.sweep, "power_state", lambda: "AC Power; 100%; charged")
    monkeypatch.setattr(trs, "run_record_fields", lambda root: {"bimanual_fold_commit": "a" * 40, "robot_sim_commit": "b" * 40,
                                                                "robot_sim_matches_lock": True, "dirty": False})
    assert gd.main(["--source-run", "SRC", "--cloth", FR]) == 0
    line = json.loads((tmp_path / "experiments" / "registry.jsonl").read_text().splitlines()[-1])
    assert set(clothes) == {FR} and len(clothes) == 50
    assert line["gate"] is None and line["config"]["candidate"] == FR and line["metrics"]["source_run_provenance"]["ok"]
    assert line["media"] == ["media/clips/gate-b-friction-depth-layers.png"]
    assert (tmp_path / "media" / "clips" / "gate-b-friction-depth-layers.png").exists()
    assert not (tmp_path / "media" / "clips" / "gate-b-depth-layers.png").exists()
    assert "no gate" in line["notes"] and "amendment 3" in line["metrics"]["reading"]
    assert line["metrics"]["order"]["per_E"]["4"]["height_mm"]["median"] is not None
    assert "gate-b-friction-depth-layers.png" in (tmp_path / "media" / "manifest.csv").read_text()


def _fig():
    spec = importlib.util.spec_from_file_location("gate_b_fig", REPO / "figures" / "gate_b.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_figure_reads_chunks_and_draws_the_5_dec_bars(tmp_path, monkeypatch):
    fig = _fig()
    assert fig.layering_bars(None) is None and fig.layering_bars({"layering_bars": {f: 0.01 for f in gb.FOLDS}}) is None
    assert fig.layering_bars({"layering_bars": gb.LAYERING_BARS[gb.READING_5DEC]}) == {"left_side": 0.01, "right_side": 0.01,
                                                                                      "hem_up": 0.02}
    for rid, (lo, hi) in {"F1": (20000, 20010), "F2": (20010, 20020), "S1": (21000, 21005), "S2": (21500, 21505)}.items():
        _gate_run(tmp_path, rid, _gate_eps(lo, hi))
    score = tmp_path / "runs" / "SC"
    score.mkdir(parents=True)
    (score / "summary.json").write_text(json.dumps({"summary": {"layering_bars": gb.LAYERING_BARS[gb.READING_5DEC],
                                                                "by_kind": {"drop": {"stable": 5, "fell_stopped_by_runner": []}}}}))
    monkeypatch.setattr(fig, "REPO_ROOT", tmp_path)
    assert fig.main(["--fold", "F1", "F2", "--stress", "S1", "S2", "--score", "SC", "--out", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "gate-b.png").stat().st_size > 10000
