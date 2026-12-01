# 004 — Python environment and the robot-sim pin

- **Date:** 2026-12-01
- **Phase:** A (setup for every later phase)
- **Status:** Accepted
- **Made in Connor's place:** yes. The spec requires pinned versions and the robot-sim commit behind every result (section 3) but not the mechanism.
- **Commits / runs:** PR `models/arms`

## Context

Every result must record the robot-sim commit it used (spec section 3, "Pinning"; decision 001 puts it in each registry line). The repo rules require pinned versions and no new dependency without a stated reason. robot-sim is a PRIVATE repo and bimanual-fold is PUBLIC, so no robot-sim source may be vendored here. The `lerobot_alohamini` conda environment has MuJoCo 3.8.1, which is the wrong engine for the 1e-6 identity gate. The project venv (`.venv`, Python 3.12.13) has MuJoCo 3.7.0, the version Simulo's WASM build and robot-sim's Python use.

## Options

- **Environment.**
  1. `requirements.txt` with pins.
  2. `pyproject.toml` with exact pins plus pytest config (chosen).
  3. A lock tool (uv, poetry). This is a new tool and dependency, and exact pins already give the same reproducibility here.
- **robot-sim pin.**
  1. A git submodule. A private submodule in a public repo exposes its URL, breaks clones for anyone without access, and adds churn on every bump.
  2. Vendoring robot-sim code. Not allowed: robot-sim is private.
  3. A lock file plus a helper that finds the local checkout and reads its commit (chosen).

## Decision

**`pyproject.toml`**
- Python `==3.12.*`, with each runtime dependency pinned with `==` to the version installed in `.venv` on 2026-12-01 and given a one-line reason:
  - `mujoco` 3.7.0, `numpy` 2.5.5, `scipy` 1.18.1, `torch` 2.15.0, `onnx` 1.23.2, `onnxruntime` 1.32.0;
  - `opencv-python` 5.1.0.95, `build123d` 0.13.0, `matplotlib` 3.11.2, `PyYAML` 6.0.4;
  - `pytest` 9.2.0 as the `dev` extra.
- Nothing was installed for this item.
- pytest runs `tests/` and `experiments/` with the repo root on `sys.path`.
- `tests/test_python_env.py` fails if an installed version drifts from its pin or a pin loses its reason comment.
- Later items add pins the same way when they need them. Known needs: `gymnasium` for robot-sim's native runner, and `websockets` and `pyserial` for the real-robot side (gaps map, 2026-12-01).

**`robot_sim.lock.json`**
- `{"repo": "Gaelium/robot-sim", "branch": "feat/bimanual-fold", "commit": "<full SHA>"}`.
- It starts at `00447662c1b2d98ee7542d2d81cb7e0516638b07`, which is `feat/bimanual-fold` (equal to `main`) when this work started.
- The pin moves in a PR whenever this repo starts depending on a newer robot-sim commit. The tests run again in that PR.

**`tools/robot_sim.py`**
- Lookup order for the checkout: the `ROBOT_SIM_DIR` environment variable if set; otherwise `../robot-sim-bf` relative to the repo root; when the repo is a git worktree, also `../robot-sim-bf` relative to the main checkout.
- `status()` and `python -m tools.robot_sim` report the pin, the checkout's HEAD, whether they match and whether either tree is dirty. `check()` (`--check`) fails unless HEAD equals the pin and the tree is clean.
- `run_record_fields()` returns the fields every registry line carries: `bimanual_fold_commit`, `robot_sim_commit` (the checkout's actual HEAD), `robot_sim_matches_lock` and `dirty`.
- `dirty` means tracked changes or untracked, non-ignored files in either tree. A dirty run never decides a gate (decision 001).
- `show_file()` reads a file at a given commit with `git show`. This is how `tools/build_arm_models.py` reads robot-sim's bundled arm at a fixed commit, whatever the checkout has checked out.

**Tests that need the robot-sim checkout** skip with a reason when it is absent, so a clone without robot-sim still runs the rest. These are the source-equality check of the generated models, the bridge-cap citation, the fixture kv check and robot-sim's own TypeScript profile parser (run through the esbuild and node in that checkout).

## What would reverse it

- robot-sim becomes public or publishes packages. Depend on a tagged release instead of a local checkout.
- Installing from the exact pins fails on a fresh machine. Add a lock tool, with a reason, in a new decision.
