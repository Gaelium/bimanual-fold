# 013 — One controller per scene with per-robot observations; policies by robot id

- **Date:** 2026-12-02 (robot-sim PR #49, merged 2026-12-02 05:46 UTC); recorded 2026-12-02
- **Phase:** A (spec 5.2; groundwork for the Phase D executor and policies)
- **Status:** Accepted on robot-sim `feat/bimanual-fold`. Supersedes the refusal of controllers and policies in scenes ([decision 012](012-robot-addressing-in-worker.md)).
- **Made in Connor's place:** yes. Spec 5.2 says the controller API and `PolicyRunner` "address robots by id" but not the shape of the API.
- **Commits / runs:** robot-sim [PR #49](https://github.com/Gaelium/robot-sim/pull/49) (`bf/multi-robot-ui`), merge `5d13e11eab6663218c45fb180a4b4ed400ab4a40` (commits `89addd7`, `47dbf1b`). Tests: `src/physics/sceneController.mujoco.test.ts`, `src/physics/sceneController.test.ts`, `ControllerRunner.scene.test.ts`, `e2e/two-arm-app.spec.ts`. No registry run.

## Context

A bimanual step (spec section 8) commands both arms together, so both arms must be controllable in the same physics step. The worker has one deploy slot, shared by code controllers and policies, and the editor holds one code controller ([decision 014](014-multi-robot-project-persistence.md)). Today a controller's `step()` is a pure function from an observation to controls.

## Options

1. **One controller per robot**, deployed separately.
2. **Injected setter functions** (`setControl(id, values)`) that `step()` calls.
3. **One controller per scene** whose observation carries `robots[id]` and whose `step()` may return `{ robots: { <id>: values } }`, alongside today's flat form.

## Evidence

- Option 1 needs as many deploy slots as robots and cannot coordinate two arms within one step. Option 2 makes `step()` impure. Option 3 keeps today's contract: the flat form still works, and the whole output is checked before anything is written.
- **A robot's slice reads like that robot loaded alone.** Its free base comes first in `qpos`, its sensors carry their own names without the `<id>/` prefix, and its actuators are numbered from 0. Measured: the same controller source drives each arm in the scene and the arm alone within **3.331e-16 rad** in qpos and **1.821e-14 rad/s** in qvel over 600 ticks, gated at the 1e-12 / 1e-10 envelope of [decision 009](009-multi-robot-composition.md).
- **Strict routing.** An unknown robot id, or more values than a robot has actuators, writes nothing, unloads the controller and logs the error. Fewer values set the first actuators, as on the flat path. A robot left out keeps its controls. Values are clamped to each actuator's range, as on the single path.
- **Policies by robot id.** `run-policy` picks the robot by `request.modelId`, and an unknown id or the scene id gets a typed error. The observation is that robot's actuated joints, found by actuator joint name, and the outputs go to its control slots only.
- **The policy target is converted into the robot's compiled base frame.** robot-sim's reach-v1 policy was trained with the arm at the origin, so its target is relative to the base. In the rig the arms sit at (0, ±0.35, 0), and a world-frame target would send an arm 0.35 m off. Measured: the policy on `arm-right` at (0, −0.35, 0), given the native seed-0 target plus the base offset, matches the arm alone at the origin within **2.914e-16 rad** and ends **3.44 mm** from its target. The left arm stays within 2.365e-16 rad of an untouched arm.
- **One robot unchanged.** `ControllerRunner.step` is unchanged and still refuses `{ robots }` (pinned by a test). A single robot keeps a world-frame policy target, even when it is moved off the origin (pre-existing, kept).
- **e2e, real worker in Chromium:** a `{ robots: { 'arm-right': … } }` controller moves only the right elbow; an unknown id stops the controller with the store's error; a policy on an unknown robot is refused; the reach policy on `arm-left` gets within 2 cm of its target while the right elbow holds.

## Decision

A scene has one controller (option 3). Its observation keeps today's flat fields and adds `robotIds` and `robots[id]`, which reads like that robot loaded alone. Its `step()` may return `{ robots: { <id>: values } }`, routed strictly to each robot's own actuators. Policies are deployed on one robot by id, with the target in that robot's base frame. The Phase D executor and step-level policies (spec section 8) can use the same addressing for the two arms of a bimanual step.

## What would reverse it

- Per-robot controller records in the editor, which would make option 1 natural.
- A policy contract that declares its own target frame, for example in its ONNX metadata.
