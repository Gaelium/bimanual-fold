# 012 — Addressing robots by id in the worker and the simulation store

- **Date:** 2026-12-01 (robot-sim PR #46); recorded 2026-12-02
- **Phase:** A (spec 5.2)
- **Status:** Accepted on robot-sim `feat/bimanual-fold`. The refusal of controllers and policies in a scene was a stopgap, replaced by [decision 013](013-controller-and-policy-addressing.md).
- **Made in Connor's place:** yes. Spec 5.2 says stores and the worker "address robots by id" without fixing the message format.
- **Commits / runs:** robot-sim [PR #46](https://github.com/Gaelium/robot-sim/pull/46), merge `5072e12640da06cf0b497885c2b25a37446d0974`. Tests: `src/physics/multiRobotPipeline.mujoco.test.ts`, `packages/mujoco-web-loader/src/physics/multiRobot.test.ts`, `src/bridge/SimClient.scene.test.ts`, `src/store/simulationStore.scene.test.ts`, `e2e/physics-two-arm-load.spec.ts`. No registry run.

## Context

Once two arms are one model ([decision 009](009-multi-robot-composition.md)), every command needs to say which arm it is for, and indices into the whole model's controls are easy to get wrong. One robot must keep its exact messages.

## Options

For `set-control`:
1. **A new message type** for robot-addressed control.
2. **Reuse the existing `modelId` field**, which the single path ignores today: a robot id means robot-local indices, the scene id means whole-scene indices, and anything else is an error.
3. **Whole-scene indices only**, with callers computing offsets.

## Evidence

- `modelId` already exists on the message and the single path ignores it, so single-robot messages stay byte-identical with option 2. SimClient adds robot ids only when they are given.
- **No silent fallback.** With option 2 a mistyped id is an error, so it cannot drive robot 0. An out-of-range index is also an error.
- **Per-robot index maps.** Each robot gets a `RobotSlice` (body, joint, qpos, qvel, ctrl, sensor and sensordata ranges, geom ids and names, root body, free-joint and weld names, compiled pose). Slices are computed by offset and then **checked name by name** against the robot compiled on its own. Actuators are mapped to joints by name. A robot's own view (`describeRobotSlice`) keeps whole-model ids for bodies, joints, geoms and cameras (what `SimState` reports) and robot-local ids for actuators (what `set-control(robotId, …)` takes).
- **Homes by name.** URDF robots use their `homeQpos`, with each servo target sent to the actuator that drives that joint, found by name. MJCF robots: keyframes are removed from the scene copy, and each robot's keyframe 0 is applied to its own joints and actuators by name, at load and at reset.
- **Trajectories per robot.** `trajectory-run` and `trajectory-stop` take an optional `robotId`, and per-robot runners run at the same time. A recompose (pose, fixed-base or environment change) ends running scene trajectories silently, as the single path's `reset` does; posting `trajectory-done` would report a completion that did not happen.
- **Failed scene changes.** The worker keeps its scene only when a change is refused before anything compiles (`code=unknown-robot`); the store then undoes the optimistic pose. Any other failure drops the scene and replaces the engine; the store clears the scene as `removeRobot` does. A SimClient test pins the error-text shape the store reads.
- **e2e, real worker in Chromium** (`physics-two-arm-load`):
  - `set-control('arm-right', {2: 0.8})` moves only the right elbow, and an out-of-range index is refused;
  - `set-control('bimanual', {9: 0.2})`, using the scene id and scene index 9, moves the right elbow (0.7745 → 0.1782 rad) while the left arm holds;
  - both arms track their own two-pose trajectories at once;
  - `trajectory-stop('arm-right')` stops only the right arm's trajectory.
- **Pre-existing single-path behaviour, kept** (listed in [`docs/robot-sim-baseline.md`](../robot-sim-baseline.md)):
  - the trajectory start command takes the first `nu` values of qpos, which begin with the 7-wide free joint, so actuator 3 starts at the base quaternion's w = 1. Frozen fixtures and the cloth lockstep depend on it.
  - `applyHomePose` assumes actuator i drives movable joint i.

  The scene path maps by name instead.
- Actuator counts in the new code use `model.nu` only. A named root body that is missing from a robot's bodies is a `layout-mismatch` error rather than a fallback to the first body.

## Decision

The worker and stores address robots by id (option 2): `set-control` reads `modelId` as a robot id (robot-local indices) or the scene id (scene indices) and refuses anything else; pose, fixed-base and trajectory messages take an optional robot id; homes and trajectory start commands are mapped by name. Every new branch is guarded by "a scene is loaded", so one robot runs exactly the old code. Controllers and policies were refused in scenes until [decision 013](013-controller-and-policy-addressing.md) made them robot-addressed.

## What would reverse it

- A UI that waits for `trajectory-done` on scene trajectories. A recompose would then have to post an event.
- An inspector that makes invalid poses reachable, which would make the store's two failure paths matter more and might call for restoring the old scene in the worker.
