"""The flex study's grid table (figures/flex_feasibility.py, decision 028): numbers a reader compares across runs."""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _fig():
    spec = importlib.util.spec_from_file_location("flex_feasibility_fig", REPO / "figures" / "flex_feasibility.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _episode(seed: int, success: bool, wall: float, ok: bool = True, rest: float = 1.01, tuck: bool = False) -> dict:
    return {"seed": seed, "tuck": tuck, "ok": ok, "finite": True, "exploded": not ok, "warnings": {}, "error": None,
            "metric": {"success": success, "iou": 0.8 if success else 0.5}, "rest_stretch": rest, "peak_stretch": 2 * rest,
            "steps": [{"layering": {"fraction": 0.1}, "rest_stretch": rest}], "final_rest_stretch": rest,
            "rtf": 0.25, "task_wall_s": wall}


def _row(table: str, name: str) -> list[str]:
    line = next(l for l in table.splitlines() if l.startswith(f"| `{name}` |"))
    return [c.strip() for c in line.strip("|").split("|")]


def test_grid_table_estimates_episodes_per_hour_at_each_runs_process_count():
    """The grid mixes runs on 14 processes (before the crash) and on 10 (after it). An estimate at one fixed count
    overstates the 10-process runs by 40%; each candidate's estimate must use its own run's count."""
    fig = _fig()
    grid = {"base": [_episode(s, True, 36.0) for s in range(4)], "implicit": [_episode(s, True, 36.0) for s in range(4)]}
    table = fig.grid_table(grid, ["base", "implicit"], {"base": "`A`", "implicit": "`B`"}, {"base": 10, "implicit": 14})
    assert _row(table, "base")[-1] == "1,000"
    assert _row(table, "implicit")[-1] == "1,400"
    assert _row(table, "base")[1] == "`A` (10)"


def test_run_processes_reads_the_registry():
    fig = _fig()
    assert fig.run_processes("20261202-123958-B-flex-full") == 14
    assert fig.run_processes("20261202-145554-B-flex-grid") == 10


def test_grid_table_pairs_seeds_and_ignores_unfinished_episodes():
    """+ / − count seeds where the candidate folds and base does not, and the reverse; an exploded episode's stretch
    never reaches the table (it was not measured at rest)."""
    fig = _fig()
    base = [_episode(s, s < 3, 36.0) for s in range(4)]  # folds seeds 0, 1, 2
    cand = [_episode(0, False, 36.0), _episode(1, True, 36.0), _episode(2, True, 36.0), _episode(3, True, 36.0),
            _episode(4, False, 1.0, ok=False, rest=1e9)]
    table = fig.grid_table({"base": base, "cand": cand}, ["base", "cand"], {}, {"base": 10, "cand": 10})
    row = _row(table, "cand")
    assert row[4].startswith("+1 / −1")
    assert "1e+09" not in table and "1.0e+09" not in table
    assert row[9] == "0 / 1 / 0 / 0"
