"""Gate B parity on the training cloth emp256_m0.5_2k_mu_mem256 (training/eval/flex_parity.py; decisions 037, 040, 044).

Connor, 5 Dec 2026 (decision 037): "Gate B's parity result must come from this cloth. Reusing the gateB_parity seeds is
fine; nothing is tuned on them." The harness chooses and records its cloth (`--candidate`; the default and the old
cloth's recorded run unchanged), runs the gate set once per cloth, and records flex-run's memory and whether a timed run
spanned a system sleep. robot-sim's flex_scene.py writes both cloths from feat/bimanual-fold 7ef1a21 (PR #63).
"""

from __future__ import annotations

import datetime as dt
import inspect
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from tools import robot_sim
from training.cloth import sweep
from training.cloth.scene import with_overrides
from training.eval import flex_parity as fp
from training.eval import heldout_sampler as hs

REPO_ROOT = Path(__file__).resolve().parents[1]
OLD = "emp256_m0.5_2k"  # decision 040's cloth: its gate run 20261205-130047-B-gate-parity
NEW = "emp256_m0.5_2k_mu_mem256"  # the training cloth (Connor, 5 Dec 2026; decision 037)
OLD_GATE_RUN = "20261205-130047-B-gate-parity"
NEW_GATE_RUN = "20261206-205100-B-gate-parity-friction"  # decision 044's gate run on the training cloth
BUNDLE_FILES = ("flex-scene.json", "floating.xml", "cloth.xml", "garment.json")
PIN = "7ef1a21334836155eccddeb66efc4d37414c1b27"  # feat/bimanual-fold: PR #62 (E-STOP) and PR #63 (friction cloth)


# ---------------------------------------------------------------------------
# The cloth is chosen and recorded; the default is decision 040's
# ---------------------------------------------------------------------------

def test_candidates_and_the_unchanged_default() -> None:
    assert fp.CANDIDATE == OLD  # the default: decision 040's cloth, as before
    assert fp.TRAINING_CLOTH == NEW == sweep.TRAINING_CLOTH
    assert set(fp.CANDIDATES) == {OLD, NEW}
    for c in fp.CANDIDATES:
        assert fp.check_candidate(c) == c and c in sweep.CANDIDATES
    for bad in ("emp256_m0.5_2k_mu", "emp256_m0.5_2k_mu_mem256_it200", ""):
        with pytest.raises(ValueError):
            fp.check_candidate(bad)


@pytest.mark.parametrize("argv", [["run", "--stage", "gate"], ["run", "--stage", "training"],
                                  ["bundle-one", "--flex-scene", "f", "--stage", "gate", "--seed", "1", "--out", "o"],
                                  ["native-one", "--flex-scene", "f", "--bundle", "b", "--out", "o"]])
def test_cli_default_is_decision_040s_cloth(argv: list[str]) -> None:
    p = fp.build_parser()
    assert p.parse_args(argv).candidate == OLD
    assert p.parse_args([*argv, "--candidate", NEW]).candidate == NEW
    with pytest.raises(SystemExit):
        p.parse_args([*argv, "--candidate", "emp256_m0.5_2k_mu"])


def test_run_ids_name_the_cloth() -> None:
    assert fp.run_id_suffix("gate", OLD) == "-B-gate-parity"  # decision 040's form, unchanged
    assert fp.run_id_suffix("training", OLD) == "-B-flex-parity"
    assert fp.run_id_suffix("gate", NEW) == "-B-gate-parity-friction"
    assert fp.run_id_suffix("training", NEW) == "-B-flex-parity-friction"
    assert fp.bench_run_suffix("simulo", OLD) == "-B-parity-bench-simulo"
    assert fp.bench_run_suffix("native", NEW) == "-B-parity-bench-native-friction"
    for rid in ("20261205-130047-B-gate-parity", "20261206-140000-B-gate-parity-friction"):
        assert fp.is_gate_run_id(rid)
    for rid in ("20261205-123038-B-flex-parity", "20261206-140000-B-flex-parity-friction", "x-B-gate-parity-bench"):
        assert not fp.is_gate_run_id(rid)


# ---------------------------------------------------------------------------
# Once per cloth: Connor's permission to reuse gateB_parity for the training cloth
# ---------------------------------------------------------------------------

def _line(run_id: str, candidate: str | None) -> str:
    cfg = {"stage": "gate"} if candidate is None else {"stage": "gate", "candidate_name": candidate}
    return json.dumps({"run_id": run_id, "config": cfg}) + "\n"


def test_gate_runs_once_per_cloth(tmp_path: Path) -> None:
    reg = tmp_path / "registry.jsonl"
    runs = tmp_path / "runs"
    runs.mkdir()
    reg.write_text(_line(OLD_GATE_RUN, OLD) + json.dumps({"run_id": "20261205-123038-B-flex-parity"}) + "\n")
    assert fp.earlier_gate_runs(reg, [runs], OLD) == [OLD_GATE_RUN]
    assert fp.earlier_gate_runs(reg, [runs], NEW) == []  # the old cloth's run does not spend the new cloth's
    assert fp.gate_rerun_check(fp.earlier_gate_runs(reg, [runs], NEW), None) is None
    with pytest.raises(SystemExit):
        fp.gate_rerun_check(fp.earlier_gate_runs(reg, [runs], OLD), None)  # the old cloth still runs once
    # a crashed gate run on the new cloth leaves its folder, whose first file names the cloth
    d = fp.start_run_dir(runs, "20261206-140000-B-gate-parity-friction", "gate", NEW)
    assert json.loads((d / "run.json").read_text()) == {"run_id": "20261206-140000-B-gate-parity-friction",
                                                        "stage": "gate", "candidate": NEW}
    assert fp.earlier_gate_runs(reg, [runs], NEW) == ["20261206-140000-B-gate-parity-friction"]
    assert fp.earlier_gate_runs(reg, [runs], OLD) == [OLD_GATE_RUN]
    for reason in (None, "", "  "):
        with pytest.raises(SystemExit):
            fp.gate_rerun_check(fp.earlier_gate_runs(reg, [runs], NEW), reason)  # a second run on the same cloth
    assert fp.gate_rerun_check(fp.earlier_gate_runs(reg, [runs], NEW), "memguard killed flex-run")["reason"] == \
        "memguard killed flex-run"
    with pytest.raises(FileExistsError):
        fp.start_run_dir(runs, "20261206-140000-B-gate-parity-friction", "gate", NEW)


def test_a_gate_run_of_unknown_cloth_counts_for_every_cloth(tmp_path: Path) -> None:
    """A folder or line that does not say its cloth could be either: it blocks both (conservative)."""
    reg = tmp_path / "registry.jsonl"
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "20261206-100000-B-gate-parity").mkdir()  # no run.json, no summary.json
    reg.write_text(_line("20261206-110000-B-gate-parity", None)
                   + json.dumps({"run_id": "20261206-120000-B-gate-parity-friction", "config": "configs/x.json"}) + "\n")
    want = ["20261206-100000-B-gate-parity", "20261206-110000-B-gate-parity", "20261206-120000-B-gate-parity-friction"]
    assert fp.earlier_gate_runs(reg, [runs], OLD) == want
    assert fp.earlier_gate_runs(reg, [runs], NEW) == want


def test_a_finished_run_folder_names_its_cloth_in_its_summary(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    (runs / OLD_GATE_RUN).mkdir(parents=True)  # decision 040's run folder: summary.json, no run.json
    (runs / OLD_GATE_RUN / "summary.json").write_text(json.dumps({"config": {"candidate_name": OLD}}))
    assert fp.earlier_gate_runs(tmp_path / "none.jsonl", [runs], OLD) == [OLD_GATE_RUN]
    assert fp.earlier_gate_runs(tmp_path / "none.jsonl", [runs], NEW) == []


def test_the_old_cloth_keeps_its_one_gate_run() -> None:
    """In this repo's registry the old cloth has exactly decision 040's run, and the new cloth exactly decision 044's:
    both cloths' one gate run is spent (pinned by id since PR #31's post-approval review)."""
    reg = REPO_ROOT / "experiments" / "registry.jsonl"
    old = fp.earlier_gate_runs(reg, [], OLD)
    assert old == [OLD_GATE_RUN]
    with pytest.raises(SystemExit):
        fp.gate_rerun_check(old, None)
    new = fp.earlier_gate_runs(reg, [], NEW)
    assert new == [NEW_GATE_RUN]
    with pytest.raises(SystemExit):
        fp.gate_rerun_check(new, None)


# ---------------------------------------------------------------------------
# Bundles carry their cloth
# ---------------------------------------------------------------------------

def _manifest(d: Path, candidate: str) -> Path:
    d.mkdir(parents=True)
    (d / "flex-scene.json").write_text(json.dumps({"format": "simulo-flex-scene/1", "source": {"candidate": candidate}}))
    return d


def test_bundle_candidate_check(tmp_path: Path) -> None:
    a, b = _manifest(tmp_path / "a", NEW), _manifest(tmp_path / "b", OLD)
    assert fp.bundle_candidate(a) == NEW and fp.bundle_candidate(b) == OLD
    fp.check_bundles({1: a}, NEW)
    with pytest.raises(SystemExit):
        fp.check_bundles({1: a, 2: b}, NEW)


# ---------------------------------------------------------------------------
# Every bundle writer names its cloth (PR #31's post-approval review, 7 Dec 2026)
# ---------------------------------------------------------------------------

class _FlexSceneStub:
    """robot-sim 7ef1a21's flex_scene.py as the bundle writers see it: it writes both cloths, and its own default
    (CANDIDATE) is the training cloth, while this harness's default is decision 040's cloth."""

    CANDIDATE = NEW
    CANDIDATES = (NEW, OLD)

    def __init__(self) -> None:
        self.written: list[str | None] = []

    def write_bundle(self, out, mesh, cfg, script, kind, command, candidate=None) -> dict:
        self.written.append(candidate)
        return {}

    def main(self, argv: list[str]) -> None:  # `bundle --seed N --out DIR [--candidate C]`
        c = argv[argv.index("--candidate") + 1] if "--candidate" in argv else self.CANDIDATE
        out = Path(argv[argv.index("--out") + 1])
        out.mkdir(parents=True)
        (out / "flex-scene.json").write_text(json.dumps({"source": {"candidate": c}}))
        self.written.append(c)


@pytest.mark.parametrize("writer", ["write_seed_bundle", "write_heldout_bundle", "write_training_bundle"])
def test_bundle_writers_have_no_default_cloth(writer: str) -> None:
    """With `candidate` omitted the writers fell back to flex_scene.py's CANDIDATE: from robot-sim 7ef1a21 on that is
    the training cloth, so decision 040's tests (written for the old cloth) silently wrote the new one."""
    assert inspect.signature(getattr(fp, writer)).parameters["candidate"].default is inspect.Parameter.empty


def test_bundle_writers_write_the_cloth_named_never_flex_scenes_default(tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    stub = _FlexSceneStub()
    monkeypatch.setattr(hs, "heldout_seed", lambda name, seed: int(seed))  # training seed 1000, never a gate seed
    with pytest.raises(TypeError):
        fp.write_seed_bundle(stub, tmp_path / "a", None, {}, "x")
    with pytest.raises(TypeError):
        fp.write_heldout_bundle(stub, "gateB_parity", 1000, tmp_path / "b")
    with pytest.raises(TypeError):
        fp.write_training_bundle(stub, 1000, tmp_path / "c")
    assert stub.written == []
    for c in (OLD, NEW):
        fp.write_seed_bundle(stub, tmp_path / "a", None, {}, "x", c)
        fp.write_heldout_bundle(stub, "gateB_parity", 1000, tmp_path / "b", c)
        assert fp.write_training_bundle(stub, 1000, tmp_path / f"c-{c}", c)["source"]["candidate"] == c
    assert stub.written == [OLD, OLD, OLD, NEW, NEW, NEW]
    for bad in (None, "emp256_m0.5_2k_mu"):
        with pytest.raises(ValueError):
            fp.write_seed_bundle(stub, tmp_path / "d", None, {}, "x", bad)
    # a flex_scene.py that does not write the cloth named (robot-sim de51b86's wrote only emp256_m0.5_2k)
    de51b86 = types.SimpleNamespace(CANDIDATE=OLD, write_bundle=stub.write_bundle)
    with pytest.raises(RuntimeError):
        fp.write_seed_bundle(de51b86, tmp_path / "e", None, {}, "x", NEW)
    assert stub.written == [OLD, OLD, OLD, NEW, NEW, NEW]


# ---------------------------------------------------------------------------
# flex-run's memory and system sleep, recorded with each timed run
# ---------------------------------------------------------------------------

PS = """\
  100     1  50000
  200   100  70000
  201   200 360000
  202   200 355000
  203   201   1000
  300     1 999999
  bad line
"""


def test_process_tree_rss() -> None:
    assert fp.process_tree_rss(PS, 200) == {200: 70000, 201: 360000, 202: 355000, 203: 1000}
    assert fp.process_tree_rss(PS, 999) == {}


def test_rss_sampler_summary() -> None:
    s = fp.RssSampler(200)
    s.sample(PS)
    s.sample(PS.replace("360000", "380000").replace("355000", "300000"))
    m = s.summary()
    assert m["samples"] == 2 and m["processes_seen"] == 4
    assert m["parent_peak_mib"] == pytest.approx(70000 / 1024)
    assert m["child_peak_mib"]["max"] == pytest.approx(380000 / 1024)
    assert m["child_peak_mib"]["min"] == pytest.approx(1000 / 1024)
    assert m["peak_total_mib"] == pytest.approx((70000 + 360000 + 355000 + 1000) / 1024)  # the first sample's total
    assert fp.RssSampler(1).summary()["samples"] == 0


def test_arena_summary() -> None:
    mib = 1024 * 1024
    rows = [{"native_record": {"warnings": {}}, "simulo": {"success": True},
             "simulo_record": {"warnings": {}, "arena": {"bytes": 256 * mib, "peakBytes": 60 * mib}}},
            {"native_record": {"warnings": {"mjWARN_CNSTRFULL": 3}}, "simulo": {"success": False},
             "simulo_record": {"warnings": {"mjWARN_CNSTRFULL": 1}, "arena": {"bytes": 256 * mib, "peakBytes": 70 * mib}}},
            {"native_record": {"warnings": {}}, "simulo": None, "simulo_record": None}]
    a = fp.arena_summary(rows)
    assert a["cnstrfull_episodes"] == {"native": 1, "simulo": 1}
    assert a["simulo_arena_mib"] == 256 and a["simulo_arena_peak_use_mib"] == {"min": 60, "max": 70}
    assert fp.arena_summary([])["simulo_arena_peak_use_mib"] is None


PMSET = """\
2026-12-06 09:37:19 -0500 Assertions          \tPID 37865(Google Chrome) Created NoDisplaySleepAssertion "Video Wake Lock"
2026-12-06 12:25:00 -0500 Sleep               \tEntering Sleep state due to 'Software Sleep pid=1':Using AC (Charge:80%) 3000 secs
2026-12-06 12:25:02 -0500 Wake Requests       \t[*process=dasd request=SleepService deltaSecs=904 wakeAt=2026-12-06 12:40:00]
2026-12-06 12:40:00 -0500 DarkWake            \tDarkWake from Deep Idle [CDNP] : due to rtc Using AC (Charge:80%) 2 secs
2026-12-06 13:15:00 -0500 Wake                \tWake from Deep Idle [CDNVA] : due to lid Using AC (Charge:80%)
2026-12-06 13:16:00 -0500 Notification        \tDisplay is turned on
"""


def test_system_sleeps() -> None:
    t = dt.datetime
    assert fp.system_sleeps(t(2026, 12, 6, 12, 0), t(2026, 12, 6, 12, 30), PMSET) == ["2026-12-06 12:25:00 Sleep"]
    assert fp.system_sleeps(t(2026, 12, 6, 12, 0), t(2026, 12, 6, 14, 0), PMSET) == [
        "2026-12-06 12:25:00 Sleep", "2026-12-06 12:40:00 DarkWake", "2026-12-06 13:15:00 Wake"]
    assert fp.system_sleeps(t(2026, 12, 6, 13, 16), t(2026, 12, 6, 14, 0), PMSET) == []
    assert fp.system_sleeps(t(2026, 12, 6, 9, 0), t(2026, 12, 6, 10, 0), PMSET) == []  # assertions are not sleeps


# ---------------------------------------------------------------------------
# The pin and robot-sim's flex_scene.py at it
# ---------------------------------------------------------------------------

def test_lock_pins_the_friction_cloth_in_simulo() -> None:
    """robot-sim feat/bimanual-fold 7ef1a21: the first commit with the friction cloth in Simulo's flex path (PR #63)
    and the single-arm E-STOP fix (PR #62)."""
    assert robot_sim.load_lock()["commit"] == PIN


@pytest.fixture(scope="module")
def flex_scene_file(robot_sim_dir, tmp_path_factory) -> Path:
    lock = robot_sim.load_lock()
    if not robot_sim.has_commit(robot_sim_dir, lock["commit"]):
        pytest.skip(f"robot-sim checkout lacks the pinned commit {lock['commit']}")
    d = tmp_path_factory.mktemp("rs") / "scripts" / "bimanual-flex"
    d.mkdir(parents=True)
    p = d / "flex_scene.py"
    p.write_bytes(robot_sim.show_file(robot_sim_dir, lock["commit"], fp.FLEX_SCENE_REL))
    return p


def _cli(flex_scene_file: Path, cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(flex_scene_file), *args], cwd=str(cwd), capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": str(REPO_ROOT)})


def test_load_flex_scene_takes_either_cloth_and_refuses_others(flex_scene_file: Path) -> None:
    for c in (OLD, NEW):
        assert c in fp.flex_scene_candidates(fp.load_flex_scene(flex_scene_file, c))
    with pytest.raises(RuntimeError):
        fp.load_flex_scene(flex_scene_file, "emp256_m0.5_2k_mu")


@pytest.mark.parametrize("candidate,condim,memory_mb", [(OLD, 1, 64), (NEW, 3, 256)])
def test_bundles_of_each_cloth_are_flex_scenes_own(candidate: str, condim: int, memory_mb: int, flex_scene_file: Path,
                                                    tmp_path: Path) -> None:
    """For training seed 1000, the harness's three bundle paths write what `flex_scene.py bundle --candidate C --seed
    1000` writes: write_seed_bundle and write_training_bundle byte for byte, write_heldout_bundle (its set check widened
    to seed 1000 in this test only) up to its labels. Each manifest names its cloth."""
    fsm = fp.load_flex_scene(flex_scene_file, candidate)
    (tmp_path / "cli").mkdir()
    r = _cli(flex_scene_file, tmp_path / "cli", "bundle", "--seed", "1000", "--out", "b", "--candidate", candidate)
    assert r.returncode == 0, r.stderr
    cli = tmp_path / "cli" / "b"
    mesh = hs._garment_for_seed(1000, sweep.candidate_mesh(candidate))
    fp.write_seed_bundle(fsm, tmp_path / "mine", mesh, fp.training_bundle_kind(1000),
                         fp.bundle_command(1000, "b", candidate), candidate)
    for f in BUNDLE_FILES:
        assert (tmp_path / "mine" / f).read_bytes() == (cli / f).read_bytes(), f
    m = json.loads((cli / "flex-scene.json").read_text())
    assert m["source"]["candidate"] == candidate and fp.bundle_candidate(cli) == candidate
    assert m["scene"]["cloth_condim"] == condim and m["scene"]["memory_mb"] == memory_mb
    assert m["sceneHash"] == sweep.candidate(candidate)[0].hash()
    # the training stage's writer: flex_scene.py's own `bundle` command with the cloth named
    t = fp.write_training_bundle(fsm, 1000, tmp_path / "train", candidate)
    assert t["source"]["candidate"] == candidate
    for f in BUNDLE_FILES[1:]:
        assert (tmp_path / "train" / f).read_bytes() == (cli / f).read_bytes(), f


@pytest.mark.parametrize("candidate", [OLD, NEW])
def test_gate_bundle_of_each_cloth(candidate: str, flex_scene_file: Path, tmp_path: Path,
                                   monkeypatch: pytest.MonkeyPatch) -> None:
    fsm = fp.load_flex_scene(flex_scene_file, candidate)
    (tmp_path / "cli").mkdir()
    r = _cli(flex_scene_file, tmp_path / "cli", "bundle", "--seed", "1000", "--out", "b", "--candidate", candidate)
    assert r.returncode == 0, r.stderr
    monkeypatch.setattr(hs, "heldout_seed", lambda name, seed: int(seed))
    fp.write_heldout_bundle(fsm, "gateB_parity", 1000, tmp_path / "gate", candidate)
    for f in BUNDLE_FILES[1:]:
        assert (tmp_path / "gate" / f).read_bytes() == (tmp_path / "cli" / "b" / f).read_bytes(), f
    a = json.loads((tmp_path / "gate" / "flex-scene.json").read_text())
    assert a["source"]["candidate"] == candidate and a["kind"] == fp.heldout_bundle_kind("gateB_parity", 1000)
    assert a["source"]["command"].endswith(f"--candidate {candidate}")


def test_flex_scene_cannot_carry_gate_b_material_draw(flex_scene_file: Path, tmp_path: Path) -> None:
    """Why parity stays on nominal material at 7ef1a21 (decision 040's reason, unchanged by PR #63): flex_scene.py
    writes only a candidate's exact scene, so a scene with another material (Gate B's per-seed draw) is refused."""
    fsm = fp.load_flex_scene(flex_scene_file, NEW)
    cfg, script = sweep.candidate(NEW)
    drawn = with_overrides(cfg, areal_density=cfg.areal_density * 1.2)
    mesh = hs._garment_for_seed(1000, sweep.candidate_mesh(NEW))
    with pytest.raises(SystemExit):
        fsm.write_bundle(tmp_path / "b", mesh, drawn, script, fp.training_bundle_kind(1000), "x", NEW)
    assert not (tmp_path / "b").exists()
