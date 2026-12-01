"""Shared fixtures. Tests that need the sibling robot-sim checkout skip when it is absent."""

from __future__ import annotations

from pathlib import Path

import pytest

from tools import robot_sim


@pytest.fixture(scope="session")
def robot_sim_dir() -> Path:
    try:
        return robot_sim.find_robot_sim()
    except robot_sim.RobotSimError as e:
        pytest.skip(f"robot-sim checkout not available: {e}")
