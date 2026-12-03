# 022 — Native multi-robot replay and ctrl-trace-v2

- **Date:** 2026-12-02 (robot-sim PR #51, merged 2026-12-02 14:22 UTC); recorded 2026-12-03
- **Phase:** A (spec 5, Gate A bullet 2: "native replay matches WASM within the existing T1 identity tolerance")
- **Status:** Accepted on robot-sim `feat/bimanual-fold`
- **Made in Connor's place:** yes
- **Commits / runs:** robot-sim [PR #51](https://github.com/Gaelium/robot-sim/pull/51) (`bf/native-multi-robot`), merge `bace6381cac0517ed26a7d308c38c90421c3abd6`, head `fce38b4` (commits `ad669b6`, `4ef57df`, `8abb9ad`, `50d1a7c`, `fce38b4`). Registered at the pin `4d71bb4`: `20261203-010739-A-native-replay-rig` (the rig arms), `20261203-010946-A-roundtrip` (the exported package re-imported by the native runner).

## Context

robot-sim's native runner (`training/runner`, T1) replays a single-robot `ctrl-trace-v1` from `mj_resetData` and must match the WASM run within `IDENTITY_TOLERANCE_RAD = 1e-6` (frozen; [ledger](../robot-sim-baseline.md)). A composed scene of two robots ([decision 009](009-multi-robot-composition.md)) had no recorder, no package reader and no replay path. Gate A asks for the same tolerance on a scripted two-arm motion.

## Options

1. **What a trace carries before tick 0.**
   - (a) `ctrl-trace-v1` unchanged, replayed from `mj_resetData`. Measured to miss: 5.07e-5 rad at tick 1 on the two-arm fixture, because the scene file keeps about six digits and a yawed base's rounded `qpos0` changes the arm's self-contacts at tick 0 (16 contacts against 20); and 1.753 rad when a robot's home differs from `qpos0` (a park pose is written at run time).
   - (b) v1 plus the start `qpos`. Leaves `qvel`, warm start, `eq_active` and the applied forces to chance.
   - (c) `ctrl-trace-v2`: the engine's full integration state before tick 0 (time, qpos, qvel, act, qacc_warmstart, ctrl, qfrc_applied, xfrc_applied, eq_active, mocap), every field required, plus the scene signature and each robot's ranges. **Chosen.**
2. **How to read that state in WASM.** The binding's `mj_getState` did not write into a JS typed array (a probe returned zeros), so the loader gained an additive getter, `MuJoCoEngine.getIntegrationState`.
3. **The scene's constants.** Patching `scene.xml` from `robots.json`'s full-precision base poses would bring the stock fixture from 3.796e-7 to 5.345e-8 rad; keeping `scene.xml` as the model, as T1 does, was chosen.
4. **Who records.** A browser recording, or a Node twin of the worker's scene loop (`composeRobots`, the worker's settle steps, `stepRobotTrajectoryTick`; the substitution T1 made for reach-v1). The Node twin was chosen: `pnpm headless rigid-multi --out <dir> [--scene file.json]`. `--scene` reads a `robot-sim-rigid-multi/1` description (URDF, meshes, profile, base pose, trajectory per robot), so this repo records its rig arms with no rig content in robot-sim. The package goes through the browser export's own `generateTrainingPackage`, without visual meshes.
5. **Fixed bases in the runner.** `activate_all_fixed_bases` activates each fixed robot's weld from `robots.json` and refuses a fixed robot whose weld is missing; `check_robots` checks every robot's actuators, ranges, base pose (1e-5, the dump's precision) and weld against the compiled scene. The v1 code path is textually unchanged.

## Evidence

- **Stock fixture** (`training/tests/fixtures/two-arm-v1`, committed; the recorder reproduces it byte for byte): two stock AM-ARM200s at yawed bases away from the origin, both moving, 642 ticks: max |Δqpos| **3.796e-7 rad** at tick 354 (2.6× margin). The residual is the dump's six-digit weld pose: native and WASM running the same dumped scene agree to 2.202e-10 rad. reach-v1 still replays at 1.625e-7 rad (T1's number).
- **The rig arms at the pin** (run `20261203-010739-A-native-replay-rig`, Gate A row 2): this repo's arm models and profiles at `rig.json`'s base poses, home = park, the first two-arm motion's hem fold in the air (both arms at once, 1,193 ticks): max |Δqpos| **1.702e-7 rad** at tick 635 (left 1.245e-7, right 1.702e-7). The committed stock fixture replays at the same 3.796e-7 rad in the same run.
- **Scratch finding kept from the PR** (not a gate): starting the rig arms from q = 0, with the elbow at its stop in deep self-contact, missed by 4.818e-3 rad, and WASM replaying its own exported scene missed by the same amount; so the six-digit export, amplified by contact, not the native engine. Hence the rig's motions start from park.
- **What the recorder's scene lacks** (robot-sim PR #54, "Not verified"; measured in run `20261203-010739-A-native-replay-rig`): `rigid-multi` composes without scene options, so the rig arms run with MuJoCo's default pyramidal cone and none of the rig's contact excludes ([decision 021](021-rig-and-task-package.md)). Without those excludes the wrist saturates, as the camera study and PR #54's control run found. In the run's recorded trace the wrist roll lags its command by up to 5.297 rad (left) and 3.440 rad (right), the wrist yaw by up to 0.375 rad, the gripper by up to 0.714 rad, while the shoulder pan, shoulder lift and elbow follow within 0.060 rad. The identity holds in that contact-rich scene, but the motion replayed is not the rig's contact model.
- Tests (PR #51, against `6b328d6`): `pnpm test:run` 142 files, 1840 passed, 6 expected-fail, 0 skipped (+3 files, +12 tests); training pytest 50 passed (+19); the S4 gates print their ledger values.

## Decision

Native replay of N robots uses `ctrl-trace-v2`, which starts from the recorder's full integration state, with `scene.xml` as the model and the T1 tolerance unchanged. The recorder is the Node twin of the worker's scene loop, and any URDF robots can be recorded through a JSON scene description, so the rig stays in this repo.

## What would reverse it

- A recorder that carries scene options (cone, excludes, cameras): needed before Phase B relies on native replay of the rig, because the replayed scene is not the rig's contact model today.
- A contact-rich motion that misses 1e-6 because of the six-digit dump (as from q = 0): then the export needs full precision, which changes `scene.xml`'s format.
- A browser recording of a two-arm trace that disagrees with the Node twin.
