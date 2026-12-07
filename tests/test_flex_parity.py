"""Gate B parity harness (training/eval/flex_parity.py; Connor's amendment 4; decision 040)."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tools import robot_sim
from training.cloth import sweep
from training.eval import flex_parity as fp
from training.eval import heldout_sampler as hs

REPO_ROOT = Path(__file__).resolve().parents[1]
HELDOUT = json.loads((REPO_ROOT / "experiments" / "heldout_seeds.json").read_text())
GATE_SEEDS = [int(s) for s in HELDOUT["sets"]["gateB_parity"]["seeds"]]
MESH_2K = sweep.candidate_mesh(fp.CANDIDATE)
BUNDLE_FILES = ("flex-scene.json", "floating.xml", "cloth.xml", "garment.json")


@pytest.fixture(scope="module")
def flex_scene_file(robot_sim_dir, tmp_path_factory) -> Path:
    """robot-sim's flex_scene.py exactly as the pinned commit has it (read from the checkout's git, never edited)."""
    lock = robot_sim.load_lock()
    if not robot_sim.has_commit(robot_sim_dir, lock["commit"]):
        pytest.skip(f"robot-sim checkout lacks the pinned commit {lock['commit']}")
    d = tmp_path_factory.mktemp("rs") / "scripts" / "bimanual-flex"
    d.mkdir(parents=True)
    p = d / "flex_scene.py"
    p.write_bytes(robot_sim.show_file(robot_sim_dir, lock["commit"], fp.FLEX_SCENE_REL))
    return p


@pytest.fixture(scope="module")
def fsm(flex_scene_file):
    return fp.load_flex_scene(flex_scene_file)


def _flex_scene_cli(flex_scene_file: Path, cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(flex_scene_file), *args], cwd=str(cwd), capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": str(REPO_ROOT)})


@pytest.mark.parametrize("seed", [1000, 1001])
def test_bundle_path_is_byte_identical_for_training_seeds(seed: int, flex_scene_file: Path, fsm, tmp_path: Path) -> None:
    """The gate path (the evaluation sampler's construction + flex_scene's own writer) writes exactly the bundle
    `flex_scene.py bundle --seed N` writes, for training seeds 1000 and 1001 (the label `kind` is flex_scene's), on
    decision 040's cloth, named on both sides (from robot-sim 7ef1a21 on, flex_scene.py's own default is the training
    cloth; PR #31's post-approval review)."""
    (tmp_path / "cli").mkdir()
    r = _flex_scene_cli(flex_scene_file, tmp_path / "cli", "bundle", "--seed", str(seed), "--out", "b",
                        "--candidate", fp.CANDIDATE)
    assert r.returncode == 0, r.stderr
    mesh = hs._garment_for_seed(seed, MESH_2K)
    fp.write_seed_bundle(fsm, tmp_path / "mine", mesh, fp.training_bundle_kind(seed),
                         fp.bundle_command(seed, "b", fp.CANDIDATE), fp.CANDIDATE)
    for f in BUNDLE_FILES:
        assert (tmp_path / "mine" / f).read_bytes() == (tmp_path / "cli" / "b" / f).read_bytes(), f
    assert fp.bundle_candidate(tmp_path / "mine") == fp.CANDIDATE  # decision 040's cloth (PR #31's review)


def test_gate_bundle_function_matches_flex_scene_bundle(flex_scene_file: Path, fsm, tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    """write_heldout_bundle itself (the function the gate stage calls), with its set check widened to training seed
    1000 in this test only: the scene, cloth and garment files are byte-identical to `flex_scene.py bundle --seed 1000`
    and the manifest differs only in its labels (`kind` and `source.command`)."""
    (tmp_path / "cli").mkdir()
    r = _flex_scene_cli(flex_scene_file, tmp_path / "cli", "bundle", "--seed", "1000", "--out", "b",
                        "--candidate", fp.CANDIDATE)
    assert r.returncode == 0, r.stderr
    monkeypatch.setattr(hs, "heldout_seed", lambda name, seed: int(seed))
    fp.write_heldout_bundle(fsm, "gateB_parity", 1000, tmp_path / "gate", fp.CANDIDATE)
    for f in BUNDLE_FILES[1:]:
        assert (tmp_path / "gate" / f).read_bytes() == (tmp_path / "cli" / "b" / f).read_bytes(), f
    a = json.loads((tmp_path / "gate" / "flex-scene.json").read_text())
    b = json.loads((tmp_path / "cli" / "b" / "flex-scene.json").read_text())
    assert a["kind"] == fp.heldout_bundle_kind("gateB_parity", 1000) and b["kind"] == fp.training_bundle_kind(1000)
    assert a["source"]["candidate"] == b["source"]["candidate"] == fp.CANDIDATE  # decision 040's cloth (PR #31's review)
    for m in (a, b):
        m.pop("kind")
        m["source"].pop("command")
    assert a == b


def test_flex_scene_bundle_still_refuses_gate_seeds(flex_scene_file: Path, tmp_path: Path) -> None:
    r = _flex_scene_cli(flex_scene_file, tmp_path, "bundle", "--seed", str(GATE_SEEDS[0]), "--out", "b",
                        "--candidate", fp.CANDIDATE)
    assert r.returncode != 0 and "ReservedSeedError" in r.stderr
    assert not (tmp_path / "b").exists()


@pytest.mark.parametrize("seed", [1000, 2_000_000_000 if 2_000_000_000 not in GATE_SEEDS else 2_000_000_001,
                                  int(HELDOUT["sets"]["S1"]["seeds"][0])])
def test_heldout_bundle_refuses_other_seeds(seed: int, fsm, tmp_path: Path) -> None:
    with pytest.raises(hs.HeldOutSeedError):
        fp.write_heldout_bundle(fsm, "gateB_parity", seed, tmp_path / "b", fp.CANDIDATE)
    assert not (tmp_path / "b").exists()


def test_bundle_kinds() -> None:
    k = fp.heldout_bundle_kind("gateB_parity", GATE_SEEDS[0])
    assert k["seed"] == GATE_SEEDS[0] and k["heldOutSet"] == "gateB_parity" and k["material"] == "decision 026 nominal"
    assert fp.training_bundle_kind(1000) == {"name": "seed 1000", "garment": "randomize.sample_garment (decision 027), tucks included",
                                             "pose": "the seed's Tier-1 start (decision 020)", "material": "decision 026 nominal",
                                             "seed": 1000}
    assert fp.bundle_command(1000, "x/y") == "flex_scene.py bundle --seed 1000 --out x/y"


def test_stage_seeds() -> None:
    assert fp.stage_seeds("training") == list(range(1000, 1050))
    assert fp.stage_seeds("gate") == GATE_SEEDS
    with pytest.raises(ValueError):
        fp.stage_seeds("S1")


@pytest.mark.parametrize("n", [0, 11, -1])
def test_process_cap(n: int) -> None:
    with pytest.raises(ValueError):
        fp.check_processes(n)


def test_flex_run_jobs_use_the_native_actions(tmp_path: Path) -> None:
    jobs = fp.flex_run_jobs({1001: tmp_path / "b1001", 1000: tmp_path / "b1000"}, tmp_path / "native", tmp_path / "jobs.jsonl")
    lines = [json.loads(x) for x in (tmp_path / "jobs.jsonl").read_text().splitlines()]
    assert lines == jobs
    assert [j["seed"] for j in lines] == [1000, 1001] and all(type(j["seed"]) is int for j in lines)
    assert lines[0] == {"id": "s1000", "seed": 1000, "bundle": str(tmp_path / "b1000"), "mode": "floating",
                        "actions": str(tmp_path / "native" / "1000" / "actions.json")}


def test_closes_group_by_step() -> None:
    closes = [{"gripper": "left", "held": [5, 2]}, {"gripper": "right", "held": [9]},
              {"gripper": "right", "held": [1]}, {"gripper": "left", "held": [3]}, {"gripper": "left", "held": [7, 8]}]
    held = [{"left": 2, "right": 1}, {"right": 1, "left": 1}, {"left": 2}]
    assert fp.closes_by_step(closes, held) == [{"left": [2, 5], "right": [9]}, {"right": [1], "left": [3]}, {"left": [7, 8]}]
    assert fp.closes_by_step([], [{}]) == [{}]


def test_simulo_boundaries_and_distances(tmp_path: Path) -> None:
    n = 4
    a = np.arange(12, dtype="<f4").reshape(n, 3) / 100

    def frame(t, ph, x):
        return {"t": t, "phase": ph, "positions": base64.b64encode(np.ascontiguousarray(x, dtype="<f4").tobytes()).decode()}

    doc = {"format": "simulo-flex-trajectory/1", "nVertices": n, "triangles": [0, 1, 2],
           "frames": [frame(0, "start", a), frame(0.5, "boundary:start_settle", a + 0.001), frame(0.6, "arms", a)]}
    (tmp_path / "t.json").write_text(json.dumps(doc))
    b = fp.simulo_boundaries(tmp_path / "t.json", n)
    assert list(b) == ["start_settle"]
    np.testing.assert_allclose(b["start_settle"], a.astype(np.float64) + np.float32(0.001), rtol=0, atol=1e-7)
    d = fp.vertex_distances_mm(np.zeros((n, 3)), np.array([[0.001, 0, 0], [0, 0.002, 0], [0, 0, 0], [0, 0, 0.004]]))
    assert d["max_mm"] == pytest.approx(4.0) and d["mean_mm"] == pytest.approx(1.75)
    with pytest.raises(ValueError):
        fp.simulo_boundaries(tmp_path / "t.json", n + 1)


def _row(seed: int, ns: bool, ss: bool) -> dict:
    o = lambda s: {"success": s, "ok": True, "iou": 0.75 if s else 0.6, "iou_ok": s, "area_ok": True, "on_table_ok": True,  # noqa: E731
                   "steps_ok": True, "area_ratio": 0.25, "layering": 0.005}
    return {"seed": seed, "native": o(ns), "simulo": o(ss), "agree": ns == ss, "final_distance": {"max_mm": 50.0, "mean_mm": 5.0},
            "boundary_distance": {}, "held_equal": [True, True, ns == ss], "held_ids_equal": [True, ns == ss, ns == ss],
            "first_grasp_split": None if ns == ss else "right_side", "native_rescore_matches_record": True,
            "grasp_tool_final_identical": True, "tuck": None, "actions_max_abs_diff": 0.0}


def _rows(n_native: int, n_simulo: int, both: int, n: int = 50) -> list[dict]:
    rows = []
    for i in range(n):
        ns = i < n_native
        ss = (i < both) or (n_native <= i < n_native + n_simulo - both)
        rows.append(_row(i, ns, ss))
    return rows


def test_summary_gate_bar_and_kickoff_stop() -> None:
    s = fp.summarize(_rows(10, 10, 5))  # 5 + 5 discordant: 40 agree
    assert (s["native_successes"], s["simulo_successes"], s["agree"]) == (10, 10, 40)
    assert s["parity_pass"] is False and s["kickoff_stop"] is False
    s = fp.summarize(_rows(10, 10, 8))  # 4 discordant: 46 agree
    assert s["agree"] == 46 and s["parity_pass"] is True
    s = fp.summarize(_rows(10, 8, 5))  # 5 + 3 discordant: 42 agree
    assert s["agree"] == 42 and s["parity_pass"] is False
    s = fp.summarize(_rows(13, 8, 8))  # 45 agree, but 10 points apart (26% vs 16%): not a stop
    assert s["agree"] == 45 and s["parity_pass"] is True and s["success_difference_points"] == pytest.approx(10.0)
    assert s["kickoff_stop"] is False
    s = fp.summarize(_rows(14, 8, 8))  # 12 points apart: stop and ask
    assert s["kickoff_stop"] is True and s["native_only_successes"] == 6 and s["simulo_only_successes"] == 0
    s = fp.summarize(_rows(10, 10, 10, n=49))  # not 50 episodes: never a pass
    assert s["agree"] == 49 and s["parity_pass"] is False


def test_chance_agreement_and_kappa() -> None:
    # 8 and 10 successes of 50, 46 agree: chance 0.16 * 0.2 + 0.84 * 0.8 = 0.704
    assert fp.chance_agreement(8, 10, 50) == pytest.approx(0.704)
    assert fp.cohen_kappa(46, 8, 10, 50) == pytest.approx((0.92 - 0.704) / (1 - 0.704))
    assert fp.cohen_kappa(50, 0, 0, 50) is None  # one outcome only: undefined
    assert fp.chance_agreement(0, 0, 0) is None and fp.cohen_kappa(0, 0, 0, 0) is None
    s = fp.summarize(_rows(10, 10, 8))
    assert s["both_succeed"] == 8 and s["cohen_kappa"] == pytest.approx(fp.cohen_kappa(46, 10, 10, 50))
    assert s["actions_not_replayed_exactly"] == 0


def test_actions_max_abs_diff() -> None:
    nat = [{"name": "left_side", "grippers": {"left": {"pick": [0.1, 0.2], "yaw": 1.0, "place": [0.0, 0.1], "pickVertex": 5},
                                              "right": {"pick": [0.3, 0.2], "yaw": -1.0, "place": [0.0, 0.2], "pickVertex": 9}}}]
    exe = [{"left": {"pick": [0.1, 0.2], "yaw": 1.0, "place": [0.0, 0.1], "pickVertex": 5},
            "right": {"pick": [0.3, 0.2], "yaw": -1.0, "place": [0.0, 0.2]}}]
    assert fp.actions_max_abs_diff(nat, exe) == 0.0
    exe[0]["right"] = {**exe[0]["right"], "yaw": -1.0 + 1e-9}
    assert fp.actions_max_abs_diff(nat, exe) == pytest.approx(1e-9)
    assert fp.actions_max_abs_diff(nat, [{"left": exe[0]["left"]}]) is None
    assert fp.actions_max_abs_diff(nat, []) is None


def test_gate_runs_once(tmp_path: Path) -> None:
    reg = tmp_path / "registry.jsonl"
    reg.write_text(json.dumps({"run_id": "20261205-100000-B-flex-parity"}) + "\n")
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "20261205-110000-B-flex-parity").mkdir()
    assert fp.earlier_gate_runs(reg, [runs, tmp_path / "missing"]) == []
    assert fp.gate_rerun_check([], None) is None
    with pytest.raises(SystemExit):
        fp.gate_rerun_check([], "a crash")  # nothing to re-run
    (runs / "20261205-120000-B-gate-parity").mkdir()  # a crashed gate run leaves only its folder
    reg.write_text(reg.read_text() + json.dumps({"run_id": "20261205-130000-B-gate-parity"}) + "\n")
    earlier = fp.earlier_gate_runs(reg, [runs])
    assert earlier == ["20261205-120000-B-gate-parity", "20261205-130000-B-gate-parity"]
    for reason in (None, "", "  "):
        with pytest.raises(SystemExit):
            fp.gate_rerun_check(earlier, reason)
    assert fp.gate_rerun_check(earlier, " memguard killed flex-run ") == {"earlier_runs": earlier,
                                                                          "reason": "memguard killed flex-run"}


def test_exact_binomial() -> None:
    assert fp.exact_binomial_two_sided(0, 5) == pytest.approx(0.0625)
    assert fp.exact_binomial_two_sided(3, 6) == pytest.approx(1.0)
    assert fp.exact_binomial_two_sided(0, 0) == 1.0


def test_decides_only_the_clean_exact_gate_run() -> None:
    clean = {"dirty": False, "robot_sim_matches_lock": True}
    rows = [_row(s, True, True) for s in GATE_SEEDS]
    assert fp.decides("gate", clean, rows, GATE_SEEDS)[0] == "B-parity"
    assert fp.decides("training", clean, rows, GATE_SEEDS)[0] is None
    assert fp.decides("gate", {**clean, "dirty": True}, rows, GATE_SEEDS)[0] is None
    assert fp.decides("gate", {**clean, "robot_sim_matches_lock": False}, rows, GATE_SEEDS)[0] is None
    assert fp.decides("gate", clean, rows[:-1], GATE_SEEDS)[0] is None
    broken = [dict(r) for r in rows]
    broken[3]["simulo"] = None
    assert fp.decides("gate", clean, broken, GATE_SEEDS)[0] is None


DECISION_040_RUNS = ("20261205-123038-B-flex-parity", "20261205-130047-B-gate-parity", "20261205-133051-B-parity-bench-simulo",
                     "20261205-133729-B-parity-bench-simulo", "20261205-134449-B-parity-bench-native",
                     "20261205-134925-B-parity-bench-native")


def test_lock_pins_flex_in_simulo() -> None:
    """Decision 038's flex in Simulo is robot-sim feat/bimanual-fold at de51b86 (PR #60); every line of this item names it.

    The lock moved to 7ef1a21 with the training cloth's parity (decision 044; tests/test_flex_parity_friction.py pins
    it), so this test now reads decision 040's six registry lines instead of the lock."""
    lines = {}
    for ln in (REPO_ROOT / "experiments" / "registry.jsonl").read_text().splitlines():
        if ln.strip():
            obj = json.loads(ln)
            lines[obj["run_id"]] = obj
    for rid in DECISION_040_RUNS:
        assert lines[rid]["robot_sim_commit"].startswith("de51b86"), rid
