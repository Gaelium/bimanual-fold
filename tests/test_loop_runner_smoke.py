"""Opt-in smoke of the real Node fleet runner (real/loop/node/fleet.loop.ts) with two of robot-sim's mock bridges
(review round 4 of PR #36, suggestion 4): its `feedback` op answers `fresh: false` for an arm whose bridge was killed,
and the loop's own check (`readback_problem`) refuses that read. Decision 046's option 12 relies on that flag; before
this test only the gate runs exercised it.

Runs only with ROBOT_SIM_DIR set to a robot-sim checkout at bimanual-fold's lock pin with `pnpm install` done, and
robot-sim's bridge Python ($ROBOT_SIM_PYTHON, else that checkout's training venv). It starts three processes (the
runner and two mock bridges; mock driver only, loopback ports >= 5300), so run it under the heavy lock."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from real.loop import bridges as B
from real.loop import gate as G
from real.loop import loop as L


def _runner_or_skip() -> tuple[Path, str]:
    rs = os.environ.get("ROBOT_SIM_DIR")
    if not rs or not (Path(rs) / "node_modules" / ".bin" / "vitest").exists():
        pytest.skip("opt-in: set ROBOT_SIM_DIR to a robot-sim checkout at the lock pin with node_modules")
    rs_dir = Path(rs)
    from tools.robot_sim import head_commit, load_lock
    from tools.robot_sim import REPO_ROOT

    lock = load_lock(REPO_ROOT / "robot_sim.lock.json")["commit"]
    if head_commit(rs_dir) != lock:
        pytest.skip(f"ROBOT_SIM_DIR is not at the lock's commit {lock[:7]}")
    py = os.environ.get("ROBOT_SIM_PYTHON") or str(rs_dir / "training" / ".venv" / "bin" / "python")
    if not Path(py).exists():
        pytest.skip("robot-sim's bridge Python is not on this machine: set ROBOT_SIM_PYTHON")
    return rs_dir, py


def test_the_runners_feedback_answers_not_fresh_for_an_arm_whose_bridge_was_killed(tmp_path):
    from real.loop.fleet import FleetLink

    rs_dir, py = _runner_or_skip()
    bridges: dict = {}
    fleet = None
    try:
        G.start_bridges(lambda a: B.start_bridge(a, rs_dir, py, tmp_path), bridges)
        fleet = FleetLink(rs_dir, tmp_path / "fleet.log")
        fleet.request("setup", arms=G.arm_setup(bridges))
        fleet.request("connect", timeout_s=30.0)
        fb = fleet.request("feedback", timeout_s=15.0)
        for a in B.ARMS:
            assert fb["arms"][a]["fresh"] is True and fb["arms"][a]["error"] is None, fb["arms"][a]
            assert L.readback_problem(fb, a) is None
        bridges["left"].proc.kill()  # SIGKILL: the bridge's socket closes with no goodbye
        bridges["left"].proc.wait(5)
        time.sleep(0.5)
        fb = fleet.request("feedback", timeout_s=15.0)
        left = fb["arms"]["left"]
        assert left["fresh"] is False, left
        assert L.readback_problem(fb, "left") is not None
    finally:
        if fleet is not None:
            fleet.close()
        for b in bridges.values():
            b.stop()
