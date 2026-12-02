# 010 — Names, injected-name prefixes and robot ids in a multi-robot scene

- **Date:** 2026-12-01 (robot-sim PRs #46 and #48); recorded 2026-12-02
- **Phase:** A (spec 5.2)
- **Status:** Accepted on robot-sim `feat/bimanual-fold`
- **Made in Connor's place:** yes. Spec 5.2 asks for "unique name prefixes" without saying which names get them.
- **Commits / runs:** robot-sim [PR #46](https://github.com/Gaelium/robot-sim/pull/46), merge `5072e12640da06cf0b497885c2b25a37446d0974` (names, collisions, id rules); [PR #48](https://github.com/Gaelium/robot-sim/pull/48), merge `6fe7e8591e719fc3ee17a782ecb5ab7f8f96d0a7` (scene id = project id, file-safe ids in the training package). No registry run.

## Context

Composing robots into one model ([decision 009](009-multi-robot-composition.md)) needs every MuJoCo name to be unique. Simulo injects its own elements into each robot it loads: the free base and fixed-base weld (`_simulo_*`), and, for URDF robots, IMU and lidar sensors (`imu_*`, `lidar_*`). Two robots therefore always share these injected names, even when their own names differ.

## Options

1. **Prefix every name of every robot with `<robotId>/`.** Always unique. But it renames every joint, actuator and sensor that profiles, controllers and policies refer to, so code written for one arm would not run on that arm in a scene.
2. **Keep each robot's own names; prefix only injected names, and refuse real collisions.** The robot's own names stay exactly as in its file.
3. **Prefix only names that collide.** Names would then depend on which other robots are in the scene.

## Evidence

- The rig arms already have distinct names: the right arm is a renamed `right_*` copy of the left ([decision 002](002-right-arm-model.md)), so their own names never collide.
- Profiles and controllers refer to a robot's own joint names. With option 2 a controller written for one arm runs per arm unchanged ([decision 013](013-controller-and-policy-addressing.md)).
- Injected names get the prefix `<robotId>/` **only in scenes of two or more robots**, so one robot keeps its exact names. For MJCF robots only `_simulo_*` is prefixed, because their own `imu_site` must be kept.
- Collisions are checked per element kind (body, joint, geom, site, camera, actuator, sensor, equality, tendon, mesh, material, texture, light, default class) and against the scene's own names, before anything is compiled together. A collision is refused with a typed error, `{code: 'name-collision', collision: {kind, name, owners}}`. A robot-sim test checks this by name, and the `physics-two-arm-load` e2e checks that a refused composition is followed by a working load.
- **Robot ids** become name prefixes, so they must match `[A-Za-z0-9_.:-]+`. Duplicate ids are refused, and so is a robot id equal to the scene id (`invalid-robot-id`), because `set-control` checks the scene id first and such a robot could never be addressed.
- **Scene id = project id** (PR #48). Robot ids are the project's robot ids: UUIDs from examples, forks and copies, and `robot-<timestamp>` from the URDF importer. Both pass the id pattern.
- **Known mismatch, not fixed.** The training package accepts only file-safe ids, `^[A-Za-z0-9_-][A-Za-z0-9_.-]*$`, which refuses `:` and a leading `.` that the scene accepts. Such a scene loads, but its training export is refused with a clear error. No current id source produces such ids (PR #48, issue 9). Both patterns are new on `feat/bimanual-fold` (the scene's in PR #46, the package's in PR #48), so this is a limitation of the branch, not of robot-sim at `0044766` ([`robot-sim-baseline.md`](../robot-sim-baseline.md), L2).

## Decision

A robot's own names are never changed. Simulo's injected names get the prefix `<robotId>/` only in scenes of two or more robots. Any name defined twice is refused, with a typed error that names the kind, the name and both owners, before anything is compiled together (option 2). Robot ids follow the pattern above and must differ from each other and from the scene id, which is the project id. Consequences for this repo: two unrenamed copies of one URDF cannot share a scene, which is one more reason the right arm is a renamed copy (decision 002); and controller observations show each robot's sensors under its own unprefixed names.

## What would reverse it

- A rig that has to load the same robot file twice without renaming it, for example two copies of a third-party MJCF. That would argue for option 1 or 3.
- An id source that produces `:` or a leading `.`. The two id rules would then have to be made the same.
