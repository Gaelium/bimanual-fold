# 017 — Actuator forces from an engine getter, sent only while a scene is loaded

- **Date:** 2026-12-02 (robot-sim PR #49); recorded 2026-12-02
- **Phase:** A (spec 5.2 "sensors"; used by S3, Gate C and the Phase C grasp check)
- **Status:** Accepted on robot-sim `feat/bimanual-fold`
- **Made in Connor's place:** yes
- **Commits / runs:** robot-sim [PR #49](https://github.com/Gaelium/robot-sim/pull/49), merge `5d13e11eab6663218c45fb180a4b4ed400ab4a40`. Tests: `packages/mujoco-web-loader/src/physics/MuJoCoEngine.actuatorForces.test.ts`, `multiRobot.slices.test.ts`, `src/physics/sceneController.mujoco.test.ts`. No registry run.

## Context

Gate S3 requires servo torque ≤ 60% of stall in every sim evaluation episode, and Gate C and spec C5 bound the wrist and gripper load. [Decision 003](003-arm-mass-and-actuator-priors.md) measures load as |actuator force| / datasheet stall, and counts a sample at the force clamp as a violation. The Phase C grasp check also reads the gripper's load. Simulo had no per-robot actuator force in its state or in the controller observation.

## Options

1. **Inject an `actuatorfrc` sensor per actuator** into every robot.
2. **An engine getter** for MuJoCo's `data.actuator_force`, sliced per robot, plus an optional `SimState.actuatorForces` field.

## Evidence

- Option 1 changes every composed robot's sensor and sensordata layout, the dumped scene and the training package's `robots.json` ranges ([decision 015](015-multi-robot-training-package.md)). The injection code is also shared with the single-robot path, so it would change single-robot models.
- Option 2 changes no model. `MuJoCoEngine.getActuatorForces()` is additive. `SimState.actuatorForces` is sent **only while a scene is loaded**, so single-robot state messages stay byte-identical. The optional field was added to all three copies of `src/types/simulation.ts` (app, loader package, bridge package) in the same commit, as robot-sim's rules require.
- **Measured** on robot-sim's bundled AM-ARM200 model (not the rig model): `getActuatorForces()` equals the position-servo law computed from the compiled gains, biases and force ranges for all 14 actuators of the two-arm scene, worst difference **7.105e-15**, with forces up to 40 N·m and saturating.
- Native MuJoCo reads the same quantity, `data.actuator_force`, directly, so native and Simulo evaluations of S3 can use one definition.
- Forces reach controllers as `obs.robots[id].actuatorForces` ([decision 013](013-controller-and-policy-addressing.md)) and the inspector's Telemetry panel as a per-actuator "Actuators" section.

## Decision

Actuator forces come from an engine getter (option 2), sliced per robot, and are sent in `SimState` only while a scene is loaded. S3 and Gate C compute load from this value in Simulo, and from `data.actuator_force` natively, per decision 003.

## What would reverse it

A native consumer that needs forces inside `sensordata`, for example a logged sensor stream that must carry them. Native MuJoCo can read `data.actuator_force` directly, so none is known.
