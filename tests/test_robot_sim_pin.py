"""robot_sim.lock.json and tools/robot_sim.py (decision 004)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from tools import robot_sim

GIT = ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false"]


def _repo(path: Path, files: dict[str, str]) -> str:
    path.mkdir(parents=True)
    subprocess.run([*GIT, "init", "-q", str(path)], check=True)
    for name, text in files.items():
        (path / name).write_text(text)
    subprocess.run([*GIT, "-C", str(path), "add", "-A"], check=True)
    subprocess.run([*GIT, "-C", str(path), "commit", "-q", "-m", "init"], check=True)
    return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()


def test_lock_file_schema() -> None:
    lock = robot_sim.load_lock()
    assert set(lock) == {"repo", "branch", "commit"}
    assert lock["repo"] == "Gaelium/robot-sim"
    assert lock["branch"] == "feat/bimanual-fold"
    assert len(lock["commit"]) == 40


def test_bad_lock_is_rejected(tmp_path: Path) -> None:
    p = tmp_path / "robot_sim.lock.json"
    p.write_text(json.dumps({"repo": "x", "branch": "y", "commit": "abc"}))
    with pytest.raises(robot_sim.RobotSimError):
        robot_sim.load_lock(p)


def test_env_var_wins_and_status_reports_match(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rs_head = _repo(tmp_path / "somewhere" / "rs", {"package.json": "{}"})
    bf = tmp_path / "bf"
    bf_head = _repo(bf, {"robot_sim.lock.json": json.dumps({"repo": "a/b", "branch": "c", "commit": rs_head})})
    monkeypatch.setenv(robot_sim.ENV_VAR, str(tmp_path / "somewhere" / "rs"))
    assert robot_sim.candidate_dirs(bf) == [(tmp_path / "somewhere" / "rs").resolve()]
    st = robot_sim.status(bf)
    assert st["matches_lock"] is True and st["robot_sim_dirty"] is False and st["lock_commit_present"] is True
    assert robot_sim.check(bf)["robot_sim_head"] == rs_head
    rec = robot_sim.run_record_fields(bf)
    assert rec == {"bimanual_fold_commit": bf_head, "robot_sim_commit": rs_head, "robot_sim_matches_lock": True, "dirty": False}
    # A tracked edit in either tree marks the run dirty; check() refuses it.
    (tmp_path / "somewhere" / "rs" / "package.json").write_text('{"x": 1}')
    assert robot_sim.run_record_fields(bf)["dirty"] is True
    with pytest.raises(robot_sim.RobotSimError):
        robot_sim.check(bf)


def test_default_is_sibling_robot_sim_bf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(robot_sim.ENV_VAR, raising=False)
    _repo(tmp_path / "robot-sim-bf", {"package.json": "{}"})
    bf = tmp_path / "bf"
    _repo(bf, {"README.md": "x"})
    assert robot_sim.candidate_dirs(bf)[0] == (tmp_path / "robot-sim-bf").resolve()
    assert robot_sim.find_robot_sim(bf) == (tmp_path / "robot-sim-bf").resolve()


def test_worktree_falls_back_to_main_checkout_sibling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(robot_sim.ENV_VAR, raising=False)
    _repo(tmp_path / "robot-sim-bf", {"package.json": "{}"})
    main = tmp_path / "bf"
    _repo(main, {"README.md": "x"})
    wt = tmp_path / "elsewhere" / "wt"
    subprocess.run([*GIT, "-C", str(main), "worktree", "add", "-q", "-b", "t", str(wt)], check=True)
    assert robot_sim.find_robot_sim(wt) == (tmp_path / "robot-sim-bf").resolve()


def test_missing_checkout_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(robot_sim.ENV_VAR, str(tmp_path / "nope"))
    with pytest.raises(robot_sim.RobotSimError):
        robot_sim.find_robot_sim(tmp_path)


def test_real_checkout_has_the_pinned_commit(robot_sim_dir) -> None:
    lock = robot_sim.load_lock()
    assert robot_sim.has_commit(robot_sim_dir, lock["commit"])


def test_pinned_commit_ships_the_arm_model_sources(robot_sim_dir) -> None:
    """The pin may move along feat/bimanual-fold, but the arm models stay built from robot-sim's stock files: every
    source file of tools.build_arm_models is byte-identical at the pinned commit and at SOURCE_COMMIT, an ancestor."""
    from tools import build_arm_models as bam

    lock = robot_sim.load_lock()
    assert robot_sim.is_ancestor(robot_sim_dir, bam.SOURCE_COMMIT, lock["commit"])
    for f in bam.SOURCE_FILES:
        rel = f"{bam.SOURCE_DIR}/{f}"
        assert robot_sim.show_file(robot_sim_dir, lock["commit"], rel) == robot_sim.show_file(robot_sim_dir, bam.SOURCE_COMMIT, rel), rel
