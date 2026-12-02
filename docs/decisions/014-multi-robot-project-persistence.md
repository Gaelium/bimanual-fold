# 014 — Opening, saving and sharing projects with several robots

- **Date:** 2026-12-01 (robot-sim PR #48, merged 2026-12-02 03:42 UTC); recorded 2026-12-02
- **Phase:** A (spec 5.2: "Save, reload, `.robot-sim.zip` and the training package round-trip two robots")
- **Status:** Accepted on robot-sim `feat/bimanual-fold`
- **Made in Connor's place:** yes
- **Commits / runs:** robot-sim [PR #48](https://github.com/Gaelium/robot-sim/pull/48) (`bf/multi-robot-project`), merge `6fe7e8591e719fc3ee17a782ecb5ab7f8f96d0a7` (commits `0d29688`, `2f72a73`, `fa378d5`, `2f550f2`). Gate A building block: `src/store/projectRobots.mujoco.test.ts`. No registry run.

## Context

Before PR #48, **saving a two-robot project silently dropped every robot but the first**: the app opened and saved only `robots[0]`. The training package is covered in [decision 015](015-multi-robot-training-package.md), and cloud storage in [decision 016](016-cloud-persistence-and-fork-remap.md).

## Options and choices

1. **Where loading and saving live.** One helper module (`src/store/projectRobots.ts`) with three call sites (project store, share page, exporters), rather than separate code in each. The single-robot load call and save rebuild were moved into it verbatim, and tests pin their arguments.
2. **Scene id.** The scene id is the project id; robot ids are the project's robot ids ([decision 010](010-multi-robot-names-and-ids.md)).
3. **Where the other robots' names and servo profiles live between open and save.**
   - (a) Re-read the stored project on every save. Rejected: on a cloud autosave this re-downloads every mesh.
   - (b) Keep them in memory from open (`robotRecords`). Chosen.
   - (c) Give the real-robot store one profile per robot. That is the Phase E2 design; until then the real-robot store keeps owning the first robot's working profile, which calibration updates.
4. **A rig whose scene was lost must not be saved away (two or more robots only).**
   - A two-robot project can end up with nothing loaded in three ways besides a removal: the scene is refused at open (for example two robots define the same name); the worker drops it after a failed pose or fixed-base change; or the worker restarts. In each case the next autosave wrote `robots: []`, deleting both arms with their configs and profiles.
   - (a) Set a flag in every place that can lose the scene. (b) Arm a guard while the stored project has two or more robots, disarmed only by an explicit removal, which a new `robotRemovals` counter detects. Chosen: (b), because it does not depend on listing every way a scene can be lost.
   - One robot keeps today's behaviour: a failed load or a worker restart followed by a save still writes `[]`. Tests pin it.
5. **Controllers.** The editor holds one code controller and one policy controller. In a multi-robot project, controllers the editor does not hold are kept on save for every robot, and the editor's policy is saved back to the robot it came from. One robot saves as before (`policy-<targetRobotId>`, pinned).
6. **Slices stay true to what is compiled.** When the worker confirms a pose or fixed-base change, the store updates that robot's `RobotSlice` (the new pose, and `fixedBase = weldName !== null && fixedBase`). Otherwise the exported `robots.json` contradicted the `scene.xml` next to it after the most common edit, moving an arm. The alternative, building the manifest pose from the live view, would have left a stale slice for later consumers such as native replay.

## Evidence

- **Gate A building block** (real WASM under Node). Two AM-ARM200s, the second renamed `left_`→`right_` in memory, have distinct base poses (translated and yawed), sensor configs (the right arm with a 6-ray lidar), actuator configs (distinct homes and kp) and servo profiles. They go through `openProject` → the helper → `loadScene` → the real SimClient → the worker's scene branches run in-process → IndexedDB (fake-indexeddb). After the first open, after save and reopen, and after `.robot-sim.zip` export and import into a new project, the same scripted 14-DoF control sequence (300 ticks × 8 steps; both arms travel more than 0.3 rad) gives **bit-identical full qpos and qvel trajectories** and the same composed-scene dump SHA.
- After the right arm is moved and unpinned through the store, `robots.json` matches the live compiled model (to 1e-12), the package's recompiled `scene.xml` (to 1e-6, the dump's precision: a yawed base quaternion round-trips only to 1.78e-8) and what the save stores. Before the slice fix, this case failed exactly as the reviewer's probe did.
- `.robot-sim.zip` already round-tripped N robots. New tests pin it, including base poses as exact doubles, same-named meshes with different bytes, and per-robot controllers.
- Test-before-fix counts: the first round's new tests ran 22 failed / 12 passed against the old sources; the review fixes ran 13 failed / 26 passed against the previous head.

## Decision

Projects with two or more robots open as one scene whose id is the project id, and save every robot by id, through one helper shared by the project store, the share page and the exporters. Other robots' names and profiles are kept from open. A guard keeps the stored robots when a multi-robot scene is lost, unless the user removed them. Other robots' controllers are kept. Slices are updated whenever the worker confirms a change. One robot runs today's exact code path; tests pin its arguments and its save record.

## What would reverse it

- Phase E2 giving each robot its own real-robot state. `servoProfileOf` is the one place to change.
- The editor gaining per-robot removal, which would need a per-robot guard.
- The worker returning slices with its scene-change answers (a protocol change), which would make the store's mirror unnecessary.
