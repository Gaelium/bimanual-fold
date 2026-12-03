"""Shared plumbing of the Gate A runs: run ids, the raw folder, robot-sim's checkout and Python, commands, records."""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from tools import robot_sim

REPO_ROOT = Path(__file__).resolve().parents[3]
REGISTRY = REPO_ROOT / "experiments" / "registry.jsonl"
MANIFEST = REPO_ROOT / "media" / "manifest.csv"
CLIPS = REPO_ROOT / "media" / "clips"
ROBOT_SIM_PYTHON_ENV = "ROBOT_SIM_PYTHON"


def run_id(now: dt.datetime, slug: str) -> str:
    """experiments/README.md: YYYYMMDD-HHMMSS-<phase>-<slug>; every Gate A run is phase A."""
    return now.strftime("%Y%m%d-%H%M%S") + f"-A-{slug}"


def raw_root(repo_root: Path = REPO_ROOT) -> Path:
    """../bimanual-fold-raw beside the main checkout (a worktree writes where the main checkout's runs live)."""
    main_root = robot_sim._main_checkout_root(repo_root) or repo_root
    return main_root.parent / "bimanual-fold-raw"


def raw_rel(run: str, *parts: str) -> str:
    """A raw output path as the records spell it: relative to the repo root."""
    return "/".join(("..", "bimanual-fold-raw", "runs", run, *parts))


def config_hash(conf: dict) -> str:
    return hashlib.sha256(json.dumps(conf, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def robot_sim_python(rs: Path, repo_root: Path = REPO_ROOT) -> Path:
    """The Python with robot-sim's training requirements: $ROBOT_SIM_PYTHON, else the checkout's own
    training/.venv, else the reference checkout's (../robot-sim-bf/training/.venv beside the main checkout)."""
    env = os.environ.get(ROBOT_SIM_PYTHON_ENV)
    if env:
        return Path(env)
    for base in (rs, (robot_sim._main_checkout_root(repo_root) or repo_root).parent / robot_sim.DEFAULT_SIBLING):
        p = base / "training" / ".venv" / "bin" / "python"
        if p.exists():
            return p
    raise FileNotFoundError(f"no robot-sim training Python found; set {ROBOT_SIM_PYTHON_ENV}")


@dataclass
class Ran:
    """One command a run made: what, where, exit code, wall time and its log (stdout and stderr together)."""

    argv: list[str]
    cwd: str
    returncode: int
    wall_s: float
    log: Path
    text: str

    def record(self, rel_log: str, subs: dict[str, str]) -> dict:
        """The command for the records, with machine paths replaced by the names in `subs` (no absolute paths)."""
        return {"argv": [scrub(a, subs) for a in self.argv], "cwd": scrub(self.cwd, subs), "exit": self.returncode,
                "wall_s": round(self.wall_s, 1), "log": rel_log}


def scrub(text: str, subs: dict[str, str]) -> str:
    """Replace each absolute path in `subs` (longest first) by its placeholder, e.g. {rs_dir: "<robot-sim>"}."""
    for k in sorted(subs, key=len, reverse=True):
        text = text.replace(k, subs[k])
    return text


def run_logged(argv: list[str], cwd: Path, log: Path, env: dict | None = None, timeout_s: float = 3600) -> Ran:
    """Run a command, write its combined output to `log`, and return it (never raises on a non-zero exit)."""
    log.parent.mkdir(parents=True, exist_ok=True)
    full_env = {**os.environ, "NO_COLOR": "1", "FORCE_COLOR": "0", **(env or {})}  # plain text for the parsers
    t0 = time.perf_counter()
    with log.open("w") as fh:
        p = subprocess.run(argv, cwd=cwd, env=full_env, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout_s)
    wall = time.perf_counter() - t0
    return Ran(list(argv), str(cwd), p.returncode, wall, log, log.read_text(errors="replace"))


def recheck_clean(rec: dict, repo_root: Path = REPO_ROOT) -> dict:
    """The run's commit fields after its commands ran: `dirty` is true if either tree was dirty at the start or is now,
    or if either HEAD moved, so a test that writes a tracked file cannot leave a run marked clean. Call it before the
    run writes its own clips or records into the repo."""
    after = robot_sim.run_record_fields(repo_root)
    moved = any(after[k] != rec[k] for k in ("bimanual_fold_commit", "robot_sim_commit"))
    return {**rec, "dirty": bool(rec["dirty"] or after["dirty"] or moved)}


def tool_versions(rs: Path) -> dict:
    """Node and pnpm versions used by a run (both are on PATH)."""
    out = {}
    for name, argv in (("node", ["node", "--version"]), ("pnpm", ["pnpm", "--version"])):
        try:
            out[name] = subprocess.run(argv, cwd=rs, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError) as e:
            out[name] = f"unavailable: {e}"
    return out


def append_registry(line: dict, registry: Path = REGISTRY) -> None:
    with registry.open("a") as fh:
        fh.write(json.dumps(line, separators=(",", ":"), default=float) + "\n")


def append_manifest(rows: list[list[str]], manifest: Path = MANIFEST) -> None:
    with manifest.open("a", newline="") as fh:
        csv.writer(fh).writerows(rows)


def registry_line(*, run: str, now: dt.datetime, gate: str | None, rec: dict, conf: dict, wall_s: float, metrics: dict,
                  logs: list[str], media: list[str], notes: str, kind: str = "bench") -> dict:
    """One experiments/registry.jsonl line (schema in experiments/README.md); seeds are none (deterministic)."""
    return {"run_id": run, "date": now.isoformat(timespec="seconds"), "kind": kind, "phase": "A", "gate": gate, **rec,
            "config_hash": config_hash(conf), "config": conf, "seeds": [], "wall_time_s": round(wall_s, 1),
            "metrics": metrics, "logs": logs, "media": media, "notes": notes}
