"""Locate the robot-sim checkout and check it against the pin in robot_sim.lock.json.

Every result in this repo records the robot-sim commit it used (spec section 3,
"Pinning"). This module is the one place that finds the checkout and reads its
commit, so run records (experiments/registry.jsonl) and model builders agree.

Lookup order for the checkout:
1. The ROBOT_SIM_DIR environment variable, if set (and nothing else).
2. ../robot-sim-bf relative to this repo's root.
3. ../robot-sim-bf relative to the main checkout's root, when this repo is a
   git worktree (so worktrees under another folder still find the sibling).

Command line:
    python -m tools.robot_sim            # print the status as JSON
    python -m tools.robot_sim --check    # exit 1 unless HEAD == pinned commit and clean
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = REPO_ROOT / "robot_sim.lock.json"
ENV_VAR = "ROBOT_SIM_DIR"
DEFAULT_SIBLING = "robot-sim-bf"
LOCK_KEYS = ("repo", "branch", "commit")


class RobotSimError(RuntimeError):
    """The robot-sim checkout is missing or does not match the pin."""


def _git(cwd: Path, *args: str) -> str:
    out = subprocess.run(
        ["git", "-C", str(cwd), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return out.stdout.strip()


def _git_bytes(cwd: Path, *args: str) -> bytes:
    out = subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True)
    return out.stdout


def load_lock(path: Path = LOCK_PATH) -> dict[str, str]:
    """Read and validate the pin file."""
    data = json.loads(path.read_text())
    missing = [k for k in LOCK_KEYS if not isinstance(data.get(k), str) or not data[k]]
    if missing:
        raise RobotSimError(f"{path.name} is missing {missing}")
    commit = data["commit"]
    if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
        raise RobotSimError(f"{path.name} commit must be a full 40-hex SHA, got {commit!r}")
    return data


def _main_checkout_root(repo_root: Path) -> Path | None:
    """Root of the main checkout when repo_root is a linked worktree, else None."""
    try:
        common = Path(_git(repo_root, "rev-parse", "--path-format=absolute", "--git-common-dir"))
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    main_root = common.parent
    return None if main_root.resolve() == repo_root.resolve() else main_root


def candidate_dirs(repo_root: Path = REPO_ROOT) -> list[Path]:
    """Directories searched for the robot-sim checkout, in order."""
    env = os.environ.get(ENV_VAR)
    if env:
        return [Path(env).expanduser().resolve()]
    out = [(repo_root.parent / DEFAULT_SIBLING).resolve()]
    main_root = _main_checkout_root(repo_root)
    if main_root is not None:
        out.append((main_root.parent / DEFAULT_SIBLING).resolve())
    return out


def find_robot_sim(repo_root: Path = REPO_ROOT) -> Path:
    """Return the robot-sim checkout directory or raise RobotSimError."""
    tried = candidate_dirs(repo_root)
    for d in tried:
        if (d / ".git").exists() and (d / "package.json").is_file():
            return d
    raise RobotSimError(
        f"robot-sim checkout not found (tried {[str(p) for p in tried]}); set {ENV_VAR}"
    )


def head_commit(path: Path) -> str:
    return _git(path, "rev-parse", "HEAD")


def is_dirty(path: Path) -> bool:
    """True if the work tree has tracked or untracked changes (ignored files excluded)."""
    return bool(_git(path, "status", "--porcelain"))


def has_commit(path: Path, sha: str) -> bool:
    try:
        _git(path, "cat-file", "-e", f"{sha}^{{commit}}")
        return True
    except subprocess.CalledProcessError:
        return False


def show_file(path: Path, commit: str, rel: str) -> bytes:
    """Bytes of `rel` at `commit` in the robot-sim checkout (independent of what is checked out)."""
    return _git_bytes(path, "show", f"{commit}:{rel}")


def list_dir(path: Path, commit: str, rel: str) -> list[str]:
    """Names of the entries directly in directory `rel` at `commit` (independent of what is checked out)."""
    out = _git(path, "ls-tree", "--name-only", f"{commit}:{rel}")
    return out.splitlines() if out else []


def is_ancestor(path: Path, ancestor: str, descendant: str) -> bool:
    """True if commit `ancestor` is `descendant` or one of its ancestors."""
    r = subprocess.run(["git", "-C", str(path), "merge-base", "--is-ancestor", ancestor, descendant], capture_output=True)
    if r.returncode not in (0, 1):
        raise RobotSimError(f"git merge-base --is-ancestor {ancestor} {descendant} failed: {r.stderr.decode().strip()}")
    return r.returncode == 0


def status(repo_root: Path = REPO_ROOT) -> dict[str, object]:
    """Pin, checkout location, HEAD and whether they agree."""
    lock = load_lock(repo_root / "robot_sim.lock.json")
    rs = find_robot_sim(repo_root)
    head = head_commit(rs)
    return {
        "lock": lock,
        "robot_sim_dir": str(rs),
        "robot_sim_head": head,
        "robot_sim_dirty": is_dirty(rs),
        "matches_lock": head == lock["commit"],
        "lock_commit_present": has_commit(rs, lock["commit"]),
    }


def check(repo_root: Path = REPO_ROOT) -> dict[str, object]:
    """Status, raising RobotSimError unless HEAD is the pinned commit and the tree is clean."""
    st = status(repo_root)
    if not st["matches_lock"]:
        raise RobotSimError(
            f"robot-sim HEAD {st['robot_sim_head']} != pinned {st['lock']['commit']}"  # type: ignore[index]
        )
    if st["robot_sim_dirty"]:
        raise RobotSimError(f"robot-sim checkout {st['robot_sim_dir']} has uncommitted changes")
    return st


def run_record_fields(repo_root: Path = REPO_ROOT) -> dict[str, object]:
    """The commit fields every experiments/registry.jsonl line carries.

    `dirty` is true if either tree has uncommitted changes; such runs never
    decide a gate (experiments/README.md). `robot_sim_commit` is the checkout's
    actual HEAD, which may differ from the pin; `robot_sim_matches_lock` says so.
    """
    rs = find_robot_sim(repo_root)
    lock = load_lock(repo_root / "robot_sim.lock.json")
    rs_head = head_commit(rs)
    bf_dirty = is_dirty(repo_root)
    rs_dirty = is_dirty(rs)
    return {
        "bimanual_fold_commit": head_commit(repo_root),
        "robot_sim_commit": rs_head,
        "robot_sim_matches_lock": rs_head == lock["commit"],
        "dirty": bf_dirty or rs_dirty,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="fail unless HEAD == pin and clean")
    args = ap.parse_args(argv)
    try:
        st = check() if args.check else status()
    except RobotSimError as e:
        print(f"robot-sim: {e}", file=sys.stderr)
        return 1
    print(json.dumps(st, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
