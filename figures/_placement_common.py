"""Shared helpers for the placement-study figures (decision 007): run lookup and the chart palette."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "docs" / "studies" / "placement"
# Reference categorical slots (dataviz skill palette, light mode): blue, orange, aqua; text inks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#d9d9d9"


def placement() -> dict:
    return json.loads((REPO_ROOT / "models" / "rig" / "placement.json").read_text())


def run_dir(run_id: str | None = None) -> Path:
    """runs/<run_id>/ of the placement study (default: the run named in models/rig/placement.json)."""
    rid = run_id or placement()["run_id"]
    if not rid:
        raise SystemExit("placement.json has no run_id (unrecorded run); pass --run")
    d = REPO_ROOT / "runs" / rid
    if not d.exists():
        raise SystemExit(f"{d} not found: re-run python -m training.studies.placement.study to regenerate the raw logs")
    return d
