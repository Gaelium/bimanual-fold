"""Run robot-sim's own servo-profile parser on our profile files.

`parseRobotServoProfile` (robot-sim packages/robot-sim-bridge/src/realrobot/
profileDefaults.ts) validates a profile and silently drops unknown keys. This
exports the bridge package's src/ at the pinned commit (robot_sim.lock.json,
`git archive`, so the checkout's working tree and HEAD do not matter), bundles
the parser with the esbuild already installed in the robot-sim checkout's
node_modules, runs it under node, and reports for each profile whether it parsed
and which keys the parser dropped.

Usage:
    python -m tools.validate_profiles_ts [profile.json ...]   # default: models/profiles/*.json
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from tools import robot_sim

REPO_ROOT = Path(__file__).resolve().parents[1]
PARSER_TS = "packages/robot-sim-bridge/src/realrobot/profileDefaults.ts"
EXPORT_DIR = "packages/robot-sim-bridge/src"  # the parser's imports stay inside it

_RUNNER = """
import { readFileSync } from 'node:fs'
import { parseRobotServoProfile } from './profileDefaults.mjs'
const out = {}
for (const f of process.argv.slice(2)) {
  out[f] = parseRobotServoProfile(JSON.parse(readFileSync(f, 'utf8')))
}
process.stdout.write(JSON.stringify(out))
"""


class ToolchainMissing(RuntimeError):
    pass


def _esbuild(rs: Path) -> Path:
    hits = sorted((rs / "node_modules" / ".pnpm").glob("esbuild@*/node_modules/esbuild/bin/esbuild"))
    if not hits:
        raise ToolchainMissing(f"no esbuild under {rs}/node_modules (run pnpm install there)")
    return hits[-1]


def parse_with_robot_sim(paths: list[Path], commit: str | None = None) -> dict[str, dict]:
    """{path: ParseResult} from robot-sim's parser at `commit` (default: the pinned commit)."""
    node = shutil.which("node")
    if node is None:
        raise ToolchainMissing("node not on PATH")
    rs = robot_sim.find_robot_sim(REPO_ROOT)
    commit = commit or robot_sim.load_lock()["commit"]
    if not robot_sim.has_commit(rs, commit):
        raise robot_sim.RobotSimError(f"robot-sim checkout {rs} lacks commit {commit}")
    esb = _esbuild(rs)
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        src = t / "src"
        archive = subprocess.run(
            ["git", "-C", str(rs), "archive", "--format=tar", commit, EXPORT_DIR],
            check=True, capture_output=True,
        ).stdout
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(src, filter="data")
        subprocess.run(
            [str(esb), str(src / PARSER_TS), "--bundle", "--format=esm", "--platform=node",
             f"--outfile={t / 'profileDefaults.mjs'}", "--log-level=error"],
            check=True,
        )
        (t / "run.mjs").write_text(_RUNNER)
        out = subprocess.run(
            [node, str(t / "run.mjs"), *[str(p.resolve()) for p in paths]],
            check=True, capture_output=True, text=True,
        )
    raw = json.loads(out.stdout)
    return {str(Path(k)): v for k, v in raw.items()}


def dropped_keys(original, parsed, path: str = "") -> list[str]:
    """Keys present in `original` but missing from `parsed` (recursively)."""
    out: list[str] = []
    if isinstance(original, dict) and isinstance(parsed, dict):
        for k, v in original.items():
            p = f"{path}.{k}" if path else k
            if k not in parsed:
                out.append(p)
            else:
                out += dropped_keys(v, parsed[k], p)
    elif isinstance(original, list) and isinstance(parsed, list):
        for i, (a, b) in enumerate(zip(original, parsed)):
            out += dropped_keys(a, b, f"{path}[{i}]")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate profiles with robot-sim's parser.")
    ap.add_argument("paths", nargs="*", type=Path)
    args = ap.parse_args(argv)
    paths = args.paths or sorted((REPO_ROOT / "models" / "profiles").glob("*.profile.json"))
    res = parse_with_robot_sim(paths)
    bad = 0
    for p in paths:
        r = res[str(p.resolve())]
        if not r["ok"]:
            print(f"{p}: REJECTED: {r['error']}")
            bad += 1
            continue
        dropped = dropped_keys(json.loads(p.read_text()), r["profile"])
        print(f"{p}: ok; dropped keys: {dropped or 'none'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
