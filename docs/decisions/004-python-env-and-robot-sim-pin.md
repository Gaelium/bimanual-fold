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

## Evidence

Checked on 2026-12-01.

**Installed versions.** `.venv/bin/python -m pip list` gives:
- Python 3.12.13;
- `mujoco` 3.7.0, `numpy` 2.5.5, `scipy` 1.18.1, `torch` 2.15.0, `onnx` 1.23.2, `onnxruntime` 1.32.0;
- `opencv-python` 5.1.0.95, `build123d` 0.13.0, `matplotlib` 3.11.2, `PyYAML` 6.0.4, `pytest` 9.2.0.

`tests/test_python_env.py` checks every pin against `importlib.metadata`, and that each pin has a reason comment and Python is 3.12. It passes.

**MuJoCo version.**
- `.venv` has MuJoCo 3.7.0.
- The `lerobot_alohamini` conda environment, which `.venv` was created from (`.venv/pyvenv.cfg`), has MuJoCo 3.8.1.
- robot-sim pins `mujoco==3.7.0` for its native runner (`training/pyproject.toml:25` at `00447662`). Its comment says the WASM package `@mujoco/mujoco` 3.6.1 wraps upstream MuJoCo 3.7.0 (`:10-12`), and `package.json:20` pins that package to 3.6.1.
- So 3.7.0 is the engine both sides of the identity gate run, and the conda environment's 3.8.1 is not.

**Repository visibility.** `gh repo view` reports `Gaelium/robot-sim` as PRIVATE and `Gaelium/bimanual-fold` as PUBLIC.

**Lookup and skip behaviour**, confirmed by `tests/test_robot_sim_pin.py`:
- `ROBOT_SIM_DIR` wins over the default when set, and `status()` reports HEAD, the pin match and the dirty flag (`test_env_var_wins_and_status_reports_match`).
- The default is `../robot-sim-bf` (`test_default_is_sibling_robot_sim_bf`). A worktree falls back to the main checkout's sibling (`test_worktree_falls_back_to_main_checkout_sibling`).
- A missing checkout raises a named error (`test_missing_checkout_raises`), and a malformed lock is rejected (`test_bad_lock_is_rejected`).
- With `ROBOT_SIM_DIR=/nonexistent`, `pytest` gives 56 passed and 6 skipped, each skip naming the missing checkout. With the checkout present, 62 pass.

**Dirty default checkout.** The default checkout `../robot-sim-bf` is at the pinned commit. It has two untracked baseline logs (`e2e.log.tmp`, `summary2.log.tmp`) from an earlier baseline run, so `python -m tools.robot_sim` reports it dirty. The study runs in this PR therefore set `ROBOT_SIM_DIR` to the main robot-sim clone, which is clean at the same commit. That clone has no `node_modules`, so the TypeScript-parser test skips there and runs against `../robot-sim-bf`.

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

**Tests that need the robot-sim checkout** skip with a reason when it is absent, so a clone without robot-sim still runs the rest. These are:
- the source-equality check of the generated models;
- the phantom camera's CoM and inertia check, which reads the bundled URDF;
- the pinned-commit check, the bridge-cap citation and the fixture kv check;
- robot-sim's own TypeScript profile parser. `tools/validate_profiles_ts.py` exports the bridge's `src/` at the pinned commit with `git archive`, so the checkout's HEAD and working tree do not matter, and bundles it with the esbuild and node in that checkout.

## What would reverse it

- robot-sim becomes public or publishes packages. Depend on a tagged release instead of a local checkout.
- Installing from the exact pins fails on a fresh machine. Add a lock tool, with a reason, in a new decision.
