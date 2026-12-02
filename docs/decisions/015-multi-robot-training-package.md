# 015 — Multi-robot training package format; ROS 2 export refuses several robots

- **Date:** 2026-12-01 (robot-sim PR #48); recorded 2026-12-02
- **Phase:** A (spec 5.2; consumed by the task package of spec 5.3 and the native runner)
- **Status:** Accepted on robot-sim `feat/bimanual-fold`
- **Made in Connor's place:** yes
- **Commits / runs:** robot-sim [PR #48](https://github.com/Gaelium/robot-sim/pull/48), merge `6fe7e8591e719fc3ee17a782ecb5ab7f8f96d0a7`. The single-robot byte-identity digests were committed in `0d29688` before any generator change. Tests: `src/export/training/generateTrainingPackage.multiRobot.test.ts`, `generateTrainingPackage.stock.mujoco.test.ts`, `src/export/ros2/__tests__/multiRobot.test.ts`. No registry run.

## Context

The training package (from robot-sim's T1 work) is how a Simulo project reaches native training and replay. It holds one `profile.json`, one mesh folder and one model. Spec 5.2 asks that it round-trip two robots, and the native side (S2, Gate A's native replay) must be able to find each arm's controls, joints and sensors in the composed model.

## Options

1. **One package per robot.** This loses the composed scene, which is what native replay has to reproduce.
2. **One package with the composed scene and a per-robot manifest.** Each robot gets its own profile and mesh folder.
3. **Keep format 1 and put a second robot's files beside the first's.** Equal mesh basenames collide, and a reader expecting one robot silently sees only one.

## Evidence and choices

- **Layout (option 2), only when the export has two or more robots:**
  - `scene.xml`, the composed scene the worker dumps, and `scene.signature.json`;
  - `robots.json`, format `robot-sim-robots/1`: per robot, the id, name, base pose, `fixedBase`, injected names (prefix, free joint, weld), and the **ctrl, qpos, qvel and sensordata index ranges** with actuator, joint and sensor names. A `conventions` block, repeated in the README, says every range is half-open `[start, end)` and `baseQuaternion` is MuJoCo `[w, x, y, z]`. Pose and `fixedBase` are what `scene.xml` compiles ([decisions 011](011-base-pose-and-weld-compiled-in.md) and [014](014-multi-robot-project-persistence.md));
  - `profiles/<id>.json` and `meshes/<id>/<basename>`, so two robots' same-named meshes no longer collide;
  - `task.yaml` declares `format: robot-sim-task/2` with a `robots:` block, so a reader expecting one `profile.json` sees a different format instead of a missing file.
- **Input checks.** At least two robots; unique, file-safe ids; each slice owned by its robot; each slice's ctrl range naming exactly the scene's actuators; qpos and qvel ranges inside the scene; and a sensordata range that is a range (the model signature has no sensordata size to bound it by). Seven refusals are tested.
- **One robot is byte-identical.** fflate stamps every zip header with the wall clock, so the gate zeroes the 4 DOS date/time bytes in every local and central header and hashes the rest (entry names and order, compressed bytes, CRCs, sizes, offsets). Inputs: the stock AM-ARM200 example and the headless shirt-move package. The digests were measured with the unchanged generator at `5072e12` and committed in `0d29688` before any generator change. A third test shows the normalisation hides only the clock.
- **ROS 2.** The ROS 2 package is built around one `urdf/robot.urdf`, one controller node and one launch file. Supporting N robots would need namespaced descriptions and several state publishers. The bimanual stack runs through the bridge, not ROS 2 (spec section 9). So two or more robots get a typed refusal (`code=multi-robot-unsupported;robots=<n>`). One robot gives the same files as before.
- **Native readers are not wired yet.** `training/runner/package_io.activate_fixed_base` in robot-sim looks for an unprefixed `_simulo_fixed_base`, while scene welds are `<id>/_simulo_fixed_base` and already compiled active. robot-sim's `cloth-headless` reads only `profile.json`. Reading format 2 natively belongs to the headless two-arm recorder and native-replay item.

## Decision

A multi-robot export is one package holding the composed `scene.xml` and a `robots.json` manifest of per-robot index ranges, with `profiles/<id>.json`, `meshes/<id>/` and `task.yaml` format 2 (option 2). A single-robot export is byte-for-byte what it was, proven against digests measured before the change. The ROS 2 exporter refuses two or more robots with a typed error. This repo's task package (spec 5.3) and the native runner read `robots.json` to find each arm.

## What would reverse it

- The native-runner item choosing another manifest shape. The format has not shipped, so it can still change.
- A need for multi-robot ROS 2 packages.
