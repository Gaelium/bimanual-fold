"""Shared helpers for the placement-study figures (decision 007): run lookup and the chart palette."""

from __future__ import annotations

import json
from pathlib import Path

from tools.robot_sim import _main_checkout_root

REPO_ROOT = Path(__file__).resolve().parents[1]
# ../bimanual-fold-raw/ next to the MAIN checkout, also from a git worktree (as training/garment/mesh_study.RAW_ROOT).
RAW_ROOT = (_main_checkout_root(REPO_ROOT) or REPO_ROOT).parent / "bimanual-fold-raw"
OUT_DIR = REPO_ROOT / "docs" / "studies" / "placement"
# Reference categorical slots (dataviz skill palette, light mode): blue, orange, aqua; text inks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#d9d9d9"


def placement() -> dict:
    return json.loads((REPO_ROOT / "models" / "rig" / "placement.json").read_text())


def run_dir(run_id: str | None = None) -> Path:
    """runs/<run_id>/ of the placement study (default: the run named in models/rig/placement.json): the checkout's
    runs/ first, then ../bimanual-fold-raw/runs/, where the raw logs live outside the repo."""
    rid = run_id or placement()["run_id"]
    if not rid:
        raise SystemExit("placement.json has no run_id (unrecorded run); pass --run")
    tried = [REPO_ROOT / "runs" / rid, RAW_ROOT / "runs" / rid]
    for d in tried:
        if d.exists():
            return d
    raise SystemExit(f"run {rid} not found in {' or '.join(str(d) for d in tried)}: re-run "
                     "python -m training.studies.placement.study to regenerate the raw logs")
