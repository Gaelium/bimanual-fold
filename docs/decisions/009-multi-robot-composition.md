# 009 — Compose several robots into one MuJoCo model with MJCF `<attach>`

- **Date:** 2026-12-01 (robot-sim PR #46, merged 2026-12-02 01:20 UTC); recorded 2026-12-02
- **Phase:** A (spec 5.2)
- **Status:** Accepted on robot-sim `feat/bimanual-fold`. Connor merges that branch into `main`; the agent never does.
- **Made in Connor's place:** yes. Spec 5.2 says the worker "composes every robot in `project.robots` into one MuJoCo model with unique name prefixes" but not how.
- **Commits / runs:** robot-sim [PR #46](https://github.com/Gaelium/robot-sim/pull/46) (`bf/multi-robot-loader`), merge commit `5072e12640da06cf0b497885c2b25a37446d0974`. No registry run: the evidence is robot-sim test output from the files named below. robot-sim is private, so its links open only for its collaborators.

## Context

Simulo loaded only `robots[0]` of a project (spec section 5). Spec 5.2 asks for one MuJoCo model holding every robot. Gate A asks that single-robot behaviour and every frozen number stay unchanged, and that native replay of a two-arm motion match WASM within the T1 identity tolerance (`IDENTITY_TOLERANCE_RAD = 1e-6`). Spec section 6 relies on one MJCF serving the browser and native training.

## Options

1. **String-merge the per-robot compiled dumps** (`mj_saveLastXML` of each robot, concatenated). Simple for URDF robots. For MJCF robots it would have to re-implement MuJoCo's merging of defaults, assets and per-file compiler settings.
2. **A scene file that attaches each robot with MJCF `<attach>`** (a `<model>` asset per robot, attached inside a `<frame>` at its base pose, empty prefix). MuJoCo does the merging.
3. **`mjs_attach` through the JS MjSpec bindings.** The same mechanism as option 2, driven from code instead of XML.

## Evidence

- **`<attach>` works in robot-sim's WASM build.** A Node spike composed two AM-ARM200 URDFs (nq 28, nu 14, neq 2, nsensor 6) and two `so_arm100` MJCF robots (nu 12, with default classes and keyframes). MuJoCo carried actuators, sensors, equalities, defaults and assets of each attached tree, and kept each child's own `<compiler angle>`. robot-sim's npm package is `@mujoco/mujoco` 3.6.1, but the engine inside it reports `mj_versionString() = "3.7.0"` (`mj_version() = 3007000`), measured under Node on 2026-12-02 (see the 2026-12-02 journal).
- **The composed dump is flat MJCF** (no `<attach>`), so a native runner loads it as an ordinary model.
- **Each robot first goes through the existing single-robot recipe on its own**, in its own virtual-file-system folder (`/working/robots/<index>/`), so two robots with equal mesh basenames cannot overwrite each other's files.
- **Scene environment.** The scene file adds the ground (`_simulo_ground`, a box whose top is at z = 0, as on the URDF path) and the primitives (`_simulo_prim_<id>`) once, after every robot, so each robot's index ranges stay contiguous. It compiles in `timestep` and `gravity`, but not `iterations`, which the single URDF path never applies, so an arm's dynamics match the single path.
- **Dump caveat.** `mj_saveLastXML` writes each attached robot's main default as an unnamed nested `<default>`, which the parser refuses. Empty ones (every URDF robot) are dropped, and non-empty ones get a class name. Limitation: an MJCF robot whose top-level `<default>` sets attributes outside any class loses them in the dump. The live model is not affected, and the rig arms are URDF.
- **A failed composition replaces the engine.** In the existing code, a failed `loadModel` leaves `MuJoCoEngine` holding deleted handles. The single path keeps that behaviour; the new path disposes what it can and makes a fresh engine.
- **Per-arm dynamics match the arm loaded alone** (`src/physics/multiRobotPipeline.mujoco.test.ts`, real WASM under Node, 600 ticks × 8 steps). A new frozen envelope of 1e-12 rad in qpos and 1e-10 in qvel is used, six orders of magnitude below the T1 tolerance.
  - Arm at the origin, other arm 1.5 m away: scripted trajectories are bit-identical to the arm alone; direct per-tick control differs by at most 3.331e-16 rad.
  - Both arms at rig poses (0, ±0.35, 0): see [decision 011](011-base-pose-and-weld-compiled-in.md).
- **Single robot unchanged.** The single-robot recipe still yields the `training/tests/fixtures/reach-v1` model signature, and its dump's SHA-256 equals `9d5bcca78a64ee244ade6f8494f03c62791dfabb0ffad9876b1c92446ff995c8`, measured at `0044766` before any change.
- **Native replay (UNVERIFIED as a gate).** The composed two-arm dump, arms at y = ±0.35, 300 ticks of sinusoidal control, native MuJoCo 3.7.0 against WASM: max |Δqpos| 3.098e-8 rad (arm joints 4.772e-9). This was one scratch measurement, not a repo test and not a registry run. The native replay gate belongs to a later Phase A item.
- **Cost.** About 20–90 ms per composition of two AM-ARMs under Node. Not measured in a browser.

## Decision

Robots are composed by a scene file that attaches each robot with MJCF `<attach>` and an empty prefix, after each robot has been prepared by the unchanged single-robot recipe in its own folder (option 2). MuJoCo does the merging, MJCF robots keep their classes and compiler settings, and the dump that native code reads is flat MJCF. One robot never enters this path: it keeps today's `load-model` message, names, folder layout and compile inputs. The robot's own names are kept, which is why the prefix is empty; see [decision 010](010-multi-robot-names-and-ids.md).

## What would reverse it

- A MuJoCo upgrade that changes `<attach>` semantics, or a failure of the composed dump to replay natively within `1e-6` rad once the native replay gate exists.
- An MJCF robot that needs top-level default attributes outside a class (the dump limitation). The rig arms are URDF, so this does not apply today.
