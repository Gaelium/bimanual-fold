# robot-sim baseline and frozen numbers

The reference every robot-sim PR on `feat/bimanual-fold` is compared against ([decision 019](decisions/019-robot-sim-working-conventions.md)). Pass and fail counts must not get worse than the baseline, and every frozen number below must print the same value. Single-robot behaviour does not change (spec section 3).

- **Baseline commit:** robot-sim `main` at `00447662c1b2d98ee7542d2d81cb7e0516638b07` (28 Nov 2026), the commit the spec's repo facts come from. `feat/bimanual-fold` was created from it.
- **Measured:** 2026-12-01, on the M5 Pro, in a clean worktree at that commit. Heavy runs went one at a time under a machine-wide lock.
- **Integration branch now:** `feat/bimanual-fold` at `5d13e11eab6663218c45fb180a4b4ed400ab4a40` (after PR #49).

## Baseline at `0044766`

| Suite | Command (from the robot-sim root) | Result |
| --- | --- | --- |
| Typecheck | `pnpm typecheck` | clean |
| Lint | `pnpm lint` | clean |
| Unit and integration (Vitest) | `pnpm test:run` | **109 files, 1631 passed, 6 expected-fail (`it.fails`), 0 skipped**, 860 s. The GPU cloth tests (Dawn) ran. |
| Worker | `pnpm test:worker` | 2 files, 8 passed |
| Training (Python) | `PYTHONPATH=. training/.venv/bin/python -m pytest training/tests` | 31 passed |
| Bridge (Python) | `python -m pytest bridge/tests` in `packages/robot-sim-bridge/` | 51 passed, **1 failed (pre-existing)**: `test_pairing.py::test_a_refused_origin_is_named_on_the_console` |
| e2e (Playwright, all projects) | `VITE_E2E_BYPASS_AUTH=1 pnpm test:e2e` | 55 tests: **42 passed, 7 failed (pre-existing), 6 skipped**, 14.6 min. chromium project: 19 passed. cloth-gpu project: 23 passed, 7 failed, 6 skipped. |

`VITE_E2E_BYPASS_AUTH=1` (with the gitignored `.env.local` that holds the public Clerk publishable key) is required. A first e2e run without it, overlapping other heavy work, failed 21 tests, including every chromium spec. **It is invalid and is not the baseline.** No baseline log shows an examples-flow "strict mode" failure: robot-sim PR #37, which fixed the SO-100 example-card locator, is already an ancestor of `0044766`.

### Pre-existing e2e failures (cloth-gpu project, all seven)

| Spec | Assertion | Bar | Measured |
| --- | --- | --- | --- |
| `cloth-perf.spec.ts:84` M2 self-contact perf budget | `effective` | ≤ 15 | 61.0 |
| `cloth-perf.spec.ts:129` M3 animated-body perf budget | `wallMsPerSubstep` | ≤ 14 | 52.0 |
| `cloth-perf.spec.ts:160` M4 napkin fold-scene perf budget | `gpuMsPerStepBase` | ≤ 20 | 36.5 |
| `cloth-perf.spec.ts:226` M5 shirt-scene perf budget | `gpuMsPerStepCeiling` | ≤ 80 | 113.8 |
| `cloth-fold.spec.ts:45` M4 scripted double fold | sim/wall time ratio | ≥ 0.5 | 0.347 |
| `cloth-shirt.spec.ts:68` M5 S2 weld-aided lift-hold | `maxGrasped` | > 0 | 0 |
| `cloth-shirt.spec.ts:197` M5 S3 shirt MOVE demo | `task.success` | true | false |

The perf budgets depend on machine load; run e2e only under the lock with nothing else heavy. The Playwright videos of these failures show only the projects dashboard or a blank harness page, so they are not footage for the video.

## Frozen numbers (must not change)

| What | Value | Where (robot-sim paths) |
| --- | --- | --- |
| T1 identity tolerance (native replay vs WASM) | `IDENTITY_TOLERANCE_RAD = 1e-6` | `training/runner/replay.py:27` |
| S4 gate 1, ONNX Runtime Web vs Python | prints `[S4 gate 1] measured max \|ort-web − python-ort\| = 4.768e-7` | `src/physics/policyGates.mujoco.test.ts` |
| S4 gate 2, per-seed final end-effector difference | prints `5.45e-4, 5.52e-4, 6.35e-4, 9.81e-4, 5.31e-4, 1.99e-3, 3.15e-4, 1.08e-2, 6.74e-4, 1.22e-3; worst seed 7; first-hold-tick mismatches 7/10` | `src/physics/policyGates.mujoco.test.ts` |
| AM-ARM200 e2e golden run | 9 bodies, 8 joints, 7 actuators; max \|joint\| after settle 0.0709 rad; base drift 0.000004 m | `e2e/physics-am-arm-load.spec.ts` (log output) |
| Bridge torque cap | 0.6 of the servo maximum, applied on connect | `packages/robot-sim-bridge/bridge/drivers/base.py:96`, `drivers/feetech.py:45` |
| Bridge dead-man | 700 ms after the last write (checked every tick, so it trips 700–850 ms after) | `packages/robot-sim-bridge/bridge/server.py:123`, `bridge/__main__.py:133` |
| Mirror slew limits | `maxVelocityRadS 2.0`, `rampMaxDeltaRad 0.15` (`DEFAULT_MOTION`) | `packages/robot-sim-bridge/src/realrobot/profileDefaults.ts:45-47` |
| Every `*.mujoco.test.ts` expectation, tolerance and fixture | unchanged | `src/**`, `training/tests/fixtures/reach-v1`, `training/rl/artifacts/reach-v1` |
| Bundled arm model | unchanged | `public/models/am-arm200/*` |

Frozen by the bimanual work itself (new tests; these do not replace anything above):

| What | Value | Where |
| --- | --- | --- |
| Single-arm composed-dump digest (single-robot recipe) | SHA-256 `9d5bcca78a64ee244ade6f8494f03c62791dfabb0ffad9876b1c92446ff995c8`, measured at `0044766` before any change | `src/physics/multiRobotPipeline.mujoco.test.ts` (PR #46) |
| Composition envelope (each arm in a scene vs the arm alone) | 1e-12 rad qpos, 1e-10 rad/s qvel | same file |
| Single-robot training package bytes | zip digests with DOS date/time zeroed, stock AM-ARM200 example and headless shirt-move package; measured at `5072e12`, committed in `0d29688` before any generator change | `src/export/training/generateTrainingPackage.stock.mujoco.test.ts` (PR #48) |

## After each merged PR

| After | Merge commit | `pnpm test:run` | chromium e2e | Other suites |
| --- | --- | --- | --- | --- |
| Baseline | `0044766` | 109 files, 1631 passed, 6 expected-fail, 0 skipped | 19 passed | worker 8; training 31; bridge 51 + 1 pre-existing failure |
| [#46](https://github.com/Gaelium/robot-sim/pull/46) multi-robot loader | `5072e12` | 113 files, 1678 passed, 6 expected-fail, 0 skipped (+47 new tests) | 20 passed (+1 new spec) | same |
| [#48](https://github.com/Gaelium/robot-sim/pull/48) multi-robot project | `6fe7e85` | 123 files, 1747 passed, 6 expected-fail, 0 skipped (+69) | 20 passed | worker 8; training 31 and bridge 51 + 1 pre-existing failure in the first round (`fa378d5`), not re-run after review (no Python change) |
| [#49](https://github.com/Gaelium/robot-sim/pull/49) multi-robot UI | `5d13e11` | 137 files, 1816 passed, 6 expected-fail, 0 skipped (+69) | 21 passed (+1 new spec) | worker 8; training 31; bridge 51 + 1 pre-existing failure |

In every run the S4 gates printed the baseline values and the AM-ARM golden run printed the baseline numbers. Each PR added tests only in new files; no existing test, fixture, tolerance or bundled model file was edited. The cloth-gpu Playwright project has not been re-run since the baseline, because no cloth code changed. The counts are from each PR's own description, at its head commit.

## MuJoCo version

robot-sim pins the npm package `@mujoco/mujoco` **3.6.1** (`package.json` override and dependency, `pnpm-lock.yaml`), but the engine inside it reports **`mj_versionString() = "3.7.0"`** (`mj_version() = 3007000`). This was measured under Node on 2026-12-02 from the installed package. bimanual-fold's Python pins `mujoco` 3.7.0 ([decision 004](decisions/004-python-env-and-robot-sim-pin.md)). So spec section 6's "Simulo's WASM package wraps MuJoCo 3.7.0" holds for the engine, which settles the version question raised on 2026-12-01. Whether WASM and native give bit-identical results is a separate question and is still UNVERIFIED in general. The only two-arm measurement so far is one scratch native replay at 3.098e-8 rad ([decision 009](decisions/009-multi-robot-composition.md)).

## Pre-existing robot-sim issues found by the bimanual work (not fixed; for Connor)

All of these are single-robot behaviour, so they were left unchanged. The new multi-robot path avoids each one.

1. **Repositioned fixed-base robots are pinned at the inverse pose.** `MuJoCoEngine.setWeldRelpose` writes the requested pose, but a weld's relpose is the inverse. A single AM-ARM with `applyFixedBase(true, [0.3, 0, 0])` ends at x = −0.3000 after 2,000 steps. Harmless at the origin (PR #46, issue 2).
2. **The single path's runtime weld is anchored at the world origin**, so a repositioned fixed-base robot would be held through a lever arm even with issue 1 fixed (PR #46, issue 6).
3. **A failed `loadModel` poisons `MuJoCoEngine`:** the next load throws "instance already deleted" (PR #46, issue 3).
4. **The trajectory start command includes the free base**, so actuator 3 starts at the base quaternion's w = 1. Frozen fixtures and the cloth lockstep depend on it (PR #46, issue 1).
5. `applyHomePose` assumes actuator i drives movable joint i (PR #46, issue 4).
6. `training/tests/fixtures/reach-v1/scene.xml` predates the current AM-ARM jaw collision geoms; its signature still matches (PR #46, issue 5).
7. **Cloud persistence drops per-robot config for every robot**: sensor, actuator and servo profile; controller kind, ONNX and target; camera overrides. See [decision 016](decisions/016-cloud-persistence-and-fork-remap.md) (PR #48, issue 1).
8. The server-side fork copies controllers with the source robot ids (PR #48, issue 2).
9. **A single-robot save renames the robot to `world`** (MuJoCo's body 0 name) (PR #48, issue 3).
10. `ProjectManager.tsx` (not mounted anywhere) imports a `.robot-sim.zip` with only the project name and environment (PR #48, issue 4).
11. A failed single-robot load, or a worker restart, followed by an autosave writes `robots: []` (PR #48, issue 5).
12. `URDFImporter` replaces whatever is loaded and appends to the stored project outside the repository (PR #48, issue 6).
13. `ExampleLoader` inserts meshes in fetch-completion order, so the zip entry order of a fresh example can vary between sessions (PR #48, issue 7).
14. The composed `scene.xml` dump carries a yawed base quaternion only to about 1.78e-8 (PR #48, issue 8).
15. The scene's robot-id pattern allows `:` and a leading `.`, which the training export refuses (PR #48, issue 9).
16. Headless Chromium's software WebGL draws two AM-ARM200s at about 1.5 s per frame (PR #49, issue 1).
17. A single robot moved off the origin gets its policy target in world coordinates (PR #49, issue 2).
18. `ProfileEditorModal` seeds a profile from the first robot's descriptor (PR #49, issue 3).
19. The bridge test `test_pairing.py::test_a_refused_origin_is_named_on_the_console` fails at the baseline.

## How to check a PR against this ledger

Run each command in the first table from the PR's worktree, with heavy commands under the lock. Then confirm:
- every count is at least the baseline (plus the PR's own new tests);
- the S4 lines and the AM-ARM golden numbers print exactly as above;
- `git diff --diff-filter=M --name-only 0044766..HEAD` lists no test, fixture or `public/models/am-arm200/*` file;
- the GPU cloth tests ran (0 skipped).
