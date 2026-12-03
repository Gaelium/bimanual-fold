# robot-sim baseline and frozen numbers

The reference every robot-sim PR on `feat/bimanual-fold` is compared against ([decision 019](decisions/019-robot-sim-working-conventions.md)). Pass and fail counts must not get worse than the baseline, and every frozen number below must print the same value. Single-robot behaviour does not change (spec section 3).

- **Baseline commit:** robot-sim `main` at `00447662c1b2d98ee7542d2d81cb7e0516638b07` (28 Nov 2026), the commit the spec's repo facts come from. `feat/bimanual-fold` was created from it.
- **Measured:** 2026-12-01, on the M5 Pro, in a clean worktree at that commit. Heavy runs went one at a time under a machine-wide lock.
- **Integration branch now:** `feat/bimanual-fold` at `6b328d6138a533a87f761349c425353544545a0e` (after PR #50).
- **Where Connor reviews the branch:** the draft PR [#47](https://github.com/Gaelium/robot-sim/pull/47) (`feat/bimanual-fold` → `main`), which keeps the running summary that spec section 3 asks for.
- **GitHub Actions on that PR (Q4):** Connor, 2 Dec 2026: "The CI in github is broken for now, just ignore it" ([decision 020](decisions/020-connor-answers-gate-a.md)). robot-sim's Actions results are not a check for any item, nothing waits on them, and pushes to `feat/bimanual-fold` go ahead. The local runs recorded in this ledger are the check.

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

| Spec | Assertion | Bar | Measured | At the pin `4d71bb4` (run `20261203-020805-A-existing-tests-cloth-gpu`) |
| --- | --- | --- | --- | --- |
| `cloth-perf.spec.ts:84` M2 self-contact perf budget | `effective` | ≤ 15 | 61.0 | 56.1 |
| `cloth-perf.spec.ts:129` M3 animated-body perf budget | `wallMsPerSubstep` | ≤ 14 | 52.0 | 52.4 |
| `cloth-perf.spec.ts:160` M4 napkin fold-scene perf budget | `gpuMsPerStepBase` | ≤ 20 | 36.5 | 34.3 |
| `cloth-perf.spec.ts:226` M5 shirt-scene perf budget | `gpuMsPerStepCeiling` | ≤ 80 | 113.8 | 123.4 |
| `cloth-fold.spec.ts:45` M4 scripted double fold | sim/wall time ratio | ≥ 0.5 | 0.347 | 0.364 |
| `cloth-shirt.spec.ts:68` M5 S2 weld-aided lift-hold | `maxGrasped` | > 0 | 0 | 0 |
| `cloth-shirt.spec.ts:197` M5 S3 shirt MOVE demo | `task.success` | true | false | false |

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
| [#49](https://github.com/Gaelium/robot-sim/pull/49) multi-robot UI | `5d13e11` | 137 files, 1816 passed, 6 expected-fail, 0 skipped (+69), at `89addd7`; the head `47dbf1b` changed only `e2e/two-arm-app.spec.ts` | 21 passed (+1 new spec) | worker 8; training 31; bridge 51 + 1 pre-existing failure |
| [#50](https://github.com/Gaelium/robot-sim/pull/50) fork remap for two or more robots only | `6b328d6` | 139 files, 1828 passed, 6 expected-fail, 0 skipped (+12 new tests in 2 new files: 6 one-robot, 1 zero-robot, 5 with two or three robots), 855 s, at the head `2a88b12`. Tests first in `d724180`: 7 failed, 5 passed on the unfixed code | not re-run (no UI, worker or e2e code changed) | worker, training and bridge not re-run (no worker, Python or bridge code changed). Touched folders (`src/store src/storage src/pages`): 22 files, 318 passed. Mutation check: guard `>= 1` fails exactly the 6 one-robot tests (all new), `>= 3` exactly 6 two-robot tests (4 new, 2 from #48) |
| [#51](https://github.com/Gaelium/robot-sim/pull/51) native multi-robot replay | `bace638` | 142 files, 1840 passed, 6 expected-fail, 0 skipped (+12 new tests in 3 new files), 860 s, at `50d1a7c` (the head `fce38b4` adds only a pytest) | not run (no worker, UI or browser code changed) | worker 8; training 50 (31 + 19 new); bridge not run (untouched); reach-v1 still replays at 1.625e-7 rad |
| [#52](https://github.com/Gaelium/robot-sim/pull/52) kinematics twin and parity gate | `c73d807` | 147 files, 1878 passed, 6 expected-fail, 0 skipped (+50 new tests in 8 new files), 861 s, at the head `95f9974` | not run | worker, training and bridge not run (none of their folders touched) |
| [#53](https://github.com/Gaelium/robot-sim/pull/53) plan-trajectory, run-plan, Gate A e2e | `96c3535` | 154 files, 1936 passed, 6 expected-fail, 0 skipped, 874 s, at the head `e87163b` | chromium subset (`bimanual-plan` 2, `physics-two-arm-load`, `two-arm-app`, `sim-lifecycle`, `examples-flow`): 15 passed, 0 failed, 0 skipped | worker 8, training 50, bridge 51 + 1 pre-existing failure in round 1; not re-run after review (no worker-route, Python or bridge runtime change) |
| [#54](https://github.com/Gaelium/robot-sim/pull/54) rig manifest loader and the "Bimanual T-shirt fold" example | `4d71bb4` | 170 files, 2013 passed, 6 expected-fail, 0 skipped (+77 new tests: 16 new files, and one test appended to `src/bridge/SimClient.scene.test.ts`, a file #46 added), 884 s, at the head `484e33e` (the merge's tree) | chromium subset (`bimanual-rig-example`, `examples-flow` 3, `two-arm-app`): 5 passed | not stated in the PR |
| Gate A, registered at the pin | `4d71bb4` | 170 files, 2013 passed, 6 expected-fail, 0 skipped, 886 s | chromium project, every spec: 24 passed, 0 failed, 0 skipped (baseline 19; +5 from the new specs), 7 workers. cloth-gpu project (run `20261203-020805-A-existing-tests-cloth-gpu`, 7 workers, alone): 23 passed, 6 skipped, 7 failed, the baseline's 7 | worker 8; training 50 (Vitest at its default of 14 workers; later runs cap it at 8); bridge not re-run (its Python is byte-identical to the baseline); S4 gates and the AM-ARM200 golden run print the frozen values; 48 files changed since `0044766` other than additions, none a test, fixture or protected file; run `20261203-011919-A-existing-tests` (this repo's registry) |

In every run the S4 gates printed the baseline values, and in every run that included it the AM-ARM golden e2e printed the baseline numbers (#50 did not re-run e2e). Each PR added tests only in new files; no existing test, fixture, tolerance or bundled model file was edited. Re-checked on 2026-12-02 over `0044766..5d13e11` and again over `0044766..6b328d6` with `git diff --diff-filter=a --name-status`: both times 33 files modified, none deleted or renamed, and none of them a test, fixture or bundled model file (#50 modified only `projectStore.ts` and `HybridProjectRepository.ts`, which earlier PRs had already modified). Re-checked on 2026-12-03 over `0044766..4d71bb4` by the registered run `20261203-011919-A-existing-tests`: 48 files modified, none deleted or renamed, none of them a test, fixture, artifact or protected file. Since `6b328d6` one test file was edited: #54 appended one test to `src/bridge/SimClient.scene.test.ts`, which #46 had added; nothing in it was removed or changed. No PR re-ran the cloth-gpu Playwright project, on the reasoning that no cloth code changed. That reasoning did not hold: its specs open the app and drive it through `src/dev/testHooks.ts`, `src/dev/lockstepHooks.ts`, the worker and the project store, which the branch modified. Run `20261203-020805-A-existing-tests-cloth-gpu` re-ran it at `4d71bb4`: 23 passed, 6 skipped, and 7 failed, the baseline's seven at similar values (table above). The counts are from each PR's own description, at its head commit unless the row names another commit.

## MuJoCo version

robot-sim pins the npm package `@mujoco/mujoco` **3.6.1** (`package.json` override and dependency, `pnpm-lock.yaml`). The engine inside it **identifies as 3.7.0**: `mj_versionString() = "3.7.0"`, `mj_version() = 3007000`, measured under Node on 2026-12-02 from the installed package and re-measured by this ledger's reviewer. robot-sim recorded the same reading as finding T1-F3 (`T1-NOTES.md` at `0044766`) and pins native `mujoco==3.7.0` because of it. bimanual-fold's Python pins `mujoco` 3.7.0 too ([decision 004](decisions/004-python-env-and-robot-sim-pin.md)).

**Whether this WASM build is the released 3.7.0 source, and so matches the 3.7.0 wheel, is UNVERIFIED.** The evidence points against it being the release:
- The package's own README (its "Versioning" section) says npm versions follow MuJoCo release versions. An npm 3.6.1 that reports 3.7.0 breaks that rule.
- The npm registry lists `@mujoco/mujoco` 3.6.1 as published on 2026-03-20 (`npm view @mujoco/mujoco time`, read 2026-12-02). MuJoCo 3.7.0 was released on 2026-04-14 ([3.7.0 changelog](https://mujoco.readthedocs.io/en/3.7.0/_sources/changelog.rst.txt)), and npm 3.7.0 was published the same day. So the 3.6.1 build predates the 3.7.0 release. A likely explanation, UNVERIFIED, is a development build whose version string had already been raised to 3.7.0.

robot-sim's single-arm identity proof (T1, `T1-NOTES.md` at `0044766`) measured this WASM engine against native 3.7.0 at max |Δqpos| 1.625e-7 rad over 748 ticks: inside the 1e-6 gate, not bit-identical. robot-sim attributes the gap to WASM-against-native floating-point arithmetic, so it does not decide the source question either way.

So spec section 6's "Simulo's WASM package wraps MuJoCo 3.7.0" holds only for the version the engine reports. The version question raised on 2026-12-01 ([decision 006](decisions/006-ik-and-collision-algorithm.md)) is narrowed, not settled. npm also has a `@mujoco/mujoco` 3.7.0, but moving robot-sim to it would change the engine under every frozen number, so it was not tried. **Connor (Q6, 2 Dec 2026): "keep it"**: robot-sim stays on npm 3.6.1 ([decision 020](decisions/020-connor-answers-gate-a.md)). Whether the build is the released 3.7.0 source stays UNVERIFIED, but it is no longer a question for Connor. The only two-arm WASM-against-native measurement so far is one scratch native replay at 3.098e-8 rad ([decision 009](decisions/009-multi-robot-composition.md)).

## Pre-existing robot-sim issues found by the bimanual work (in robot-sim at `0044766`; not fixed; Connor: leave them)

**Connor (Q5, 2 Dec 2026): "its fine"**, read as: leave them ([decision 020](decisions/020-connor-answers-gate-a.md)). They stay unfixed. For issues 7 and 17 he also answered the cloud question (Q2): "ignore the cloud path for now".

Each of these was already in robot-sim at `0044766`. None was fixed: fixing 1–5, 7–13, 15 or 17 would change single-robot behaviour; 6 is a frozen fixture that may not be edited; 14 is the speed of headless software WebGL on the bundled meshes, which are frozen; 16 is an unrelated bridge test. The last column says what each one means for a project with two or more robots on `feat/bimanual-fold`: **avoided** when the multi-robot path does not run the faulty code, **also affected** when it does.

| # | Issue (where it was found) | Multi-robot projects |
| --- | --- | --- |
| 1 | **Repositioned fixed-base robots are pinned at the inverse pose.** `MuJoCoEngine.setWeldRelpose` writes the requested pose, but a weld's relpose is the inverse. A single AM-ARM with `applyFixedBase(true, [0.3, 0, 0])` ends at x = −0.3000 after 2,000 steps. Harmless at the origin (PR #46, issue 2). | Avoided: a scene compiles its base poses and welds into the XML ([011](decisions/011-base-pose-and-weld-compiled-in.md)). |
| 2 | **The single path's runtime weld is anchored at the world origin**, so a repositioned fixed-base robot would be held through a lever arm even with issue 1 fixed (PR #46, issue 6). | Avoided: each scene weld is anchored at its robot's base ([011](decisions/011-base-pose-and-weld-compiled-in.md)). |
| 3 | **A failed `loadModel` poisons `MuJoCoEngine`:** the next load throws "instance already deleted" (PR #46, issue 3). | Avoided: a failed composition makes a fresh engine ([009](decisions/009-multi-robot-composition.md)). |
| 4 | **The trajectory start command includes the free base**, so actuator 3 starts at the base quaternion's w = 1. Frozen fixtures and the cloth lockstep depend on it (PR #46, issue 1). | Avoided: scene trajectory start commands are mapped by name ([012](decisions/012-robot-addressing-in-worker.md)). |
| 5 | `applyHomePose` assumes actuator i drives movable joint i (PR #46, issue 4). | Avoided: scene homes are mapped by name ([012](decisions/012-robot-addressing-in-worker.md)). |
| 6 | `training/tests/fixtures/reach-v1/scene.xml` predates the current AM-ARM jaw collision geoms; its signature still matches (PR #46, issue 5). | Not applicable: a frozen single-robot test fixture. |
| 7 | **Cloud persistence drops per-robot config for every robot**: sensor, actuator and servo profile; controller kind, ONNX and target; camera overrides (PR #48, issue 1). | **Also affected:** in a cloud save or cloud share, each arm of a two-arm project loses its actuator config and servo profile. Two-arm rigs stay local ([016](decisions/016-cloud-persistence-and-fork-remap.md)). Answered: Connor (Q2) said to ignore the cloud path for now ([decision 020](decisions/020-connor-answers-gate-a.md)). |
| 8 | The server-side fork (`worker/index.ts` `forkPublicProject`) copies controllers with the source robot ids (PR #48, issue 2). | **Also affected:** a server-side fork of a two-arm public project keeps the source robot ids. Only the client-side fork and copy remap them, and only for two or more robots ([016](decisions/016-cloud-persistence-and-fork-remap.md)). By the multi-robot save rule in 016, the first save of such a fork would likely drop the other arm's controller (read from the code, not run: UNVERIFIED). |
| 9 | **A single-robot save renames the robot to `world`** (MuJoCo's body 0 name) (PR #48, issue 3). | Avoided: a scene save keeps the stored robot names ([014](decisions/014-multi-robot-project-persistence.md)). |
| 10 | `ProjectManager.tsx` imports a `.robot-sim.zip` with only the project name and environment, dropping robots and controllers (PR #48, issue 4). | **Also affected**, but unreachable today: the component is not mounted, and no UI path imports a zip. The serializer itself round-trips every robot ([014](decisions/014-multi-robot-project-persistence.md)). |
| 11 | A failed single-robot load, or a worker restart, followed by an autosave writes `robots: []` (PR #48, issue 5). | Avoided: while the stored project has two or more robots and none was removed, a save with nothing loaded keeps the stored robots ([014](decisions/014-multi-robot-project-persistence.md)). |
| 12 | `URDFImporter` replaces whatever is loaded and appends to the stored project outside the repository; the next save stores only the imported robot (PR #48, issue 6). | **Also affected:** importing a URDF into a two-arm project replaces the scene, and the next save stores only the imported robot. |
| 13 | `ExampleLoader` inserts meshes in fetch-completion order, so the zip entry order of a fresh example can vary between sessions; entry bytes do not (PR #48, issue 7). | **Also affected:** any example, including the planned two-arm example. |
| 14 | Headless Chromium's software WebGL draws AM-ARM200 meshes slowly: about 1.5 s per frame for two arms, about half that for one (PR #49, issue 1). | **Also affected**, twice as much: the two-arm app e2e asks for the GPU ([018](decisions/018-renderer-and-inspector-per-robot.md)). |
| 15 | A single robot moved off the origin gets its policy target in world coordinates (PR #49, issue 2). | Avoided: a policy in a scene takes its target in its robot's base frame ([013](decisions/013-controller-and-policy-addressing.md)). |
| 16 | The bridge test `test_pairing.py::test_a_refused_origin_is_named_on_the_console` fails at the baseline. | Not applicable: a bridge test. |
| 17 | **Cloud controller ids collide** (PR #50, uncommitted probe in workerd on the local D1 simulator). `controllers.id` is a global primary key. A one-robot cloud fork of a project whose code controller row id equals its robot id fails its first editor save with 500 (`UNIQUE constraint failed: controllers.id`), and because the worker's delete runs outside a transaction the fork's controller row is lost. Two fresh projects whose editor has no target robot both save id `'default'`; the second save gets the same 500. | Fork case: the remap, which the probe showed avoids the collision for a one-robot fork, now runs only for two or more robots (PR #50); a two-robot cloud fork was not probed (UNVERIFIED). The `'default'` case was not checked for a two-arm project (UNVERIFIED). Left for Connor with the cloud question ([016](decisions/016-cloud-persistence-and-fork-remap.md)). Answered: Q2, option (a) stays ([decision 020](decisions/020-connor-answers-gate-a.md)). |

## Known limitations of `feat/bimanual-fold` (not in robot-sim at `0044766`)

These come from code the bimanual work added, or show only in a scene, which the bimanual work added. They belong to the review of the branch (draft PR #47), not to the baseline. PR #48 called L1 and L2 "pre-existing" only relative to itself; both are in code that PR #46 or #48 added.

| # | Limitation | Where it comes from |
| --- | --- | --- |
| L1 | The composed `scene.xml` dump carries a yawed base quaternion only to about 1.78e-8: recompiling it puts a base yawed 0.3 rad at w = 0.9887710958 instead of 0.9887710779. The live model matches the requested pose to 1e-12, and positions round-trip exactly. Consistent with the scratch native replay's 3.1e-8 (PR #48, issue 8; [014](decisions/014-multi-robot-project-persistence.md)). | `dumpComposedScene`, added by PR #46 (`6dd3bef`), which writes the composed scene through MuJoCo's `mj_saveLastXML`. |
| L2 | The scene's robot-id pattern allows `:` and a leading `.`, which the training export refuses. Such a scene loads, but its training export is refused with a clear error. No current id source produces either (PR #48, issue 9; [010](decisions/010-multi-robot-names-and-ids.md)). | `ROBOT_ID_PATTERN` in `multiRobot.ts` (PR #46, `6dd3bef`) against `FILE_SAFE_ID` in `generateTrainingPackage.ts` (PR #48, `2f72a73`). Both are new on the branch. |
| L3 | `ProfileEditorModal` seeds a profile from the primary robot's descriptor, so another arm's profile cannot be edited from it yet. Per-arm profile editing waits for Phase E2 (PR #49, issue 3). | The modal's code is as at `0044766`, where a project has one robot and the seed is right. It goes wrong only in a scene. |

The branch's other open items (no browser test that saves and reopens a two-robot project, the in-process stand-in worker in Gate A's round trip, native readers of the multi-robot package not wired) are in the [2026-12-02 journal](journal/2026-12-02.md)'s "Not verified" list.

## How to check a PR against this ledger

Run each command in the first table from the PR's worktree, with heavy commands under the lock. Then confirm:
- every count is at least the baseline (plus the PR's own new tests);
- the S4 lines and the AM-ARM golden numbers print exactly as above;
- `git diff --diff-filter=a --name-status 0044766..HEAD` (every change except an addition: modified, deleted, renamed, type-changed) lists no test, fixture or `public/models/am-arm200/*` file. `src/dev/testHooks.ts` and `src/types/test-hooks.ts` are app-side hooks that the e2e specs call, not tests; the branch only adds lines to them;
- the GPU cloth tests ran (0 skipped).
