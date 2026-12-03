# 025 — Loading this repo's rig package in Simulo, and the "Bimanual T-shirt fold" example

- **Date:** 2026-12-02 (robot-sim PR #54, merged 2026-12-03 05:53 UTC); recorded 2026-12-03
- **Phase:** A (spec 5.3: "The `robot-sim` branch loads them and adds a 'Bimanual T-shirt fold' example with park poses")
- **Status:** Accepted on robot-sim `feat/bimanual-fold`
- **Made in Connor's place:** yes, except that rig examples are stored in this browser, which follows Connor's answer that rigs stay local ([decision 020](020-connor-answers-gate-a.md), Q2)
- **Commits / runs:** robot-sim [PR #54](https://github.com/Gaelium/robot-sim/pull/54) (`bf/bimanual-rig-example`), merge `4d71bb4a39a6d15b0f9ec7729772b7f3c8df3136` (the pin; its tree is the head `484e33e`'s), commits `73811c1`, `411d11c`, `2b6cf8c`, `99b5b09`, `3a147fe`, `d92d8c5`, `7b27f3f`, `98d3a56`, `c3a48e9`, `f221568`, `484e33e`. Vendored rig pinned to this repo's `34e52c2` (PR #14, [decision 021](021-rig-and-task-package.md)). Registered at the pin: `20261203-011104-A-e2e-bimanual-rig-example` (the example's e2e, with screenshots).

## Context

The rig lives in this repo (`models/rig/rig.json`, decision 021); robot-sim takes only general capabilities (spec 3). Simulo could compose URDF robots at base poses ([decisions 009](009-multi-robot-composition.md)–[012](012-robot-addressing-in-worker.md)) but had no way to carry the rig's contact model (elliptic cone, the 74 excludes) or its cameras' intrinsics, and no example opened a rig. The WASM control in PR #54 shows why the contact model matters: without the excludes the wrists saturate, the bases rest on the work surface and the arms end 0.175 / 0.281 rad off park after 3 s.

## Options

**How the example gets this repo's files.**
1. **Vendor a pinned copy under `public/examples/bimanual-tshirt-fold/` with a pin file** (rig.json, both URDFs, both servo profiles, each arm's NOTICE and Apache-2.0 LICENSE, this repo's MIT LICENSE); meshes served from robot-sim's own byte-identical files. **Chosen.**
2. Vendor everything including meshes: +83.2 MB of STL in a repo without Git LFS, 41.6 MB of it a second copy of files robot-sim already ships.
3. Fetch from GitHub at run time: breaks offline and whenever this repo moves.
4. A submodule or a build-time copy from a sibling checkout: robot-sim would need this repo checked out, and Vite still needs the files under `public/`.

**Other choices.**
- **Scene options** (`cone`, `contactExcludes`, `cameras` with OpenCV intrinsics) are a project field, compiled by `composeRobots` into `<option cone>`, `<contact><exclude>` and world `<camera>` elements; not part of `EnvironmentConfig`, which presets replace after load. Without options the XML is unchanged.
- **Names that differ in Simulo's composed model.** MuJoCo's URDF import fuses `<side>_camera` into `<side>_Fixed_Jaw`, and each static box is its own body `_simulo_prim_<id>`, so the manifest's 74 exclude pairs become 68 (pairs written for the fused body, repeats dropped; the `world`–base pairs also written for each of the 5 world boxes).
- **Rig examples are their own list** (`RIG_EXAMPLES`), so the single-robot catalog and its tests are untouched; the hold controller addresses arms by `obs.robotIds` and takes its park poses from the manifest's keyframe.
- **Rig examples are created in this browser's storage, also when signed in** (decision 020: rigs stay local; the cloud keeps neither scene options nor per-arm configs).
- **The ZED Mini renders at 320 × 180** by default with its prior pinhole model scaled to that size; a dev-only `captureCamera` test hook reads RGB and metric depth.
- **Not changed:** simulated camera images still contain the viewport's overlays (grid lines, a magenta mark, IMU arrows), because removing them changes every single-robot camera image. This needs Connor's OK before Phase D consumes ZED depth.

## Evidence

- Vendored folder 116 KB; all 18 meshes the two URDFs reference are byte-identical (SHA-256) to robot-sim's 9 stock meshes, checked by `rigVendor.test.ts` against `PIN.json`.
- WASM gate (`src/examples/bimanualRig.mujoco.test.ts`): 14 actuators, bases at the rig poses, `nexclude` 68, no contact at park; park holds 3 s under `park_poses.json`'s criterion (final |q − park| 1.073e-3 / 1.487e-3 rad; this repo's model: 0.96e-3 / 1.57e-3); with the jaw pressed on the work surface a yawed arm matches the unyawed one to 1.0e-14 rad under the elliptic cone against 6.3e-4 rad under pyramidal (this repo measured 8.9e-16 and 1.6e-4 on its own model).
- e2e at the pin (`20261203-011104-A-e2e-bimanual-rig-example`): 1 of 1 passed; both bases rendered at `rig.json`'s poses ((−0.3593, −0.0550) and (+0.3608, −0.0550) m), park held to 1.487e-3 rad after 3 s and 1.502e-3 rad under the example's controller, and both ZED Mini cameras read 0.94000 m of depth at the principal point (stills `media/clips/simulo-rig-example-viewport.png`, `media/clips/simulo-rig-example-zed-left-rgb.png`).
- robot-sim `pnpm test:run` at `484e33e` (tree of the pin): 170 files, 2013 passed, 6 expected-fail, 0 skipped (+16 files, +77 tests on `96c3535`); no existing test, expectation or frozen number edited.

## Decision

Simulo loads a rig manifest of this repo's format into one composed scene with its contact model and cameras as project scene options, and ships one example that vendors this repo's rig at a pinned commit, with meshes served from robot-sim's identical stock files.

## What would reverse it

- A change to `models/rig/` here: the vendored copy stays at `34e52c2` until `scripts/vendor-bimanual-rig.mjs` is re-run for a new commit (Phase C's jaws, a new camera platform).
- Meshes that are not byte-identical to robot-sim's stock files (new jaws): the vendoring script refuses them, so the example would need its own mesh files.
- Native replay of the rig: robot-sim's recorder composes without scene options ([decision 022](022-native-multi-robot-replay.md)); before Phase B relies on it, the recorder or `robots.json` must carry them.
- Connor's OK to strip overlays from simulated camera images.
