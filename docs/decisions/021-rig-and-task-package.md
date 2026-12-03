# 021 — Rig model package (rig.json + rig.xml), contact settings for yawed bases, the Tier-1 task package, and the first two-arm motion

- **Date:** 2026-12-02
- **Phase:** A (spec 5.3, "Rig and example"; spec 10's milestone "first two-arm motion")
- **Status:** Accepted. Priors stay priors: the camera intrinsics (until the hardware phase), the work surface's size and thickness (UNVERIFIED), the camera platform (a placeholder until Phase C designs the stand), and the stock jaws (until Phase C).
- **Made in Connor's place:** yes. The manifest format, the contact settings, the static base, the work surface, the placeholder geometry, the task package's form and the scripted motion are the agent's. The zone, the target size and Gate A's grasp reading are Connor's ([decision 020](020-connor-answers-gate-a.md)).
- **Commits / runs:** PR #14 (`models/rig`); code at `01321d5`, review round 1 at `3119ab5` (the cone test with the jaw on the table, the clamp check, the manifest's robot-sim field credits and `simulo.robot_instance_mapping`), review round 2 at `307b50c` (each dwell labelled by the segment it follows, arm-table contacts in the clip verdict, T2 out of the Tier-1 package) (`tools/rig_model.py`, `tools/build_rig.py`, `training/task_package.py`, `training/studies/two_arm_motion/`), tests `tests/test_rig_model.py`, `tests/test_task_package.py`, `tests/test_two_arm_motion.py`; generated files `models/rig/rig.json`, `models/rig/rig.xml`, `models/task/tier1_fold.json`; run `20261202-204552-A-two-arm-motion` (tag `run/20261202-204552-A-two-arm-motion`); clips `media/clips/first-two-arm-motion-{zed-left,persp}.mp4`.

## Context

Spec 5.3: "The rig model (both arms, grippers, camera platform, work surface) and the task package live in `bimanual-fold/models/`. The `robot-sim` branch loads them and adds a 'Bimanual T-shirt fold' example with park poses." Every input already existed as a study output: the base poses ([decision 007](007-arm-placement.md), `models/rig/placement.json`), the camera pose, its prior intrinsics and the platform's reserved volume, and the park poses ([decision 008](008-camera-placement-and-park-poses.md)). There was no single model that put them together, and no task package. Spec 10 asks for the milestone "first two-arm motion".

[Decision 011](011-base-pose-and-weld-compiled-in.md) left two contact settings open for this item. Under MuJoCo's default contacts, two placements that differ only in yaw do not reproduce each other (1.5e-3 rad at a 0.6 rad yaw), for two reasons: the pyramidal friction cone turns with the arm's self-contacts, and whether the base box generates contacts with the ground it rests on depends on round-off. Decision 008 found that the park poses do not hold with MuJoCo's default contacts between an arm's own boxes (0.22 rad left, 0.30 rad right after 3 s), because the URDF's bounding boxes of the wrist overlap at every pose.

## Options and decisions

### 1. Form: a manifest plus a native MJCF built from it (chosen)

1. **A native MJCF only.** Simple, but robot-sim composes its scenes from URDFs, profiles and base poses (`packages/mujoco-web-loader/src/physics/multiRobot.ts` at robot-sim `96c3535`), not from an MJCF, so the example would describe the rig a second time.
2. **A manifest that borrows robot-sim's file-format names, and `rig.xml` composed from the manifest by one function (chosen).** `models/rig/rig.json` (`format: bimanual-fold-rig/1`, schema in `models/rig/README.md`) carries `robots[]` with `id`, `urdf`, `meshDir`, `servoProfile`, `basePosition`, `baseQuaternion`, `fixedBase` and `namePrefix`. Those names come from robot-sim's files, not from its in-app types (robot-sim `96c3535`):
   - `basePosition`, `baseQuaternion` and `fixedBase` are the keys of the exported training package's `robots.json` (format `robot-sim-robots/1`: `src/export/training/generateTrainingPackage.ts` lines 270–280, read by `training/runner/package_io.py` lines 226–231);
   - `urdf` and `meshDir` as file paths follow the `robot-sim-rigid-multi/1` recording file (`training/cloth-headless/src/rigidMulti.ts` lines 255–301), which however names the pose `position` / `quaternion` and the profile path `profile`;
   - robot-sim's `RobotInstance` (`src/types/project.ts` lines 31–73) is different: `urdf` is the raw XML, the meshes are an `assets` map, the pose is `position` / `quaternion`, and `servoProfile` and `actuatorConfig` are parsed objects. It has no `basePosition`, `baseQuaternion`, `meshDir` or `namePrefix`. The manifest's `namePrefix` (`left_`, which the URDF's names already carry) is not `robots.json`'s either (`<robot id>/` on the names Simulo's loader injects).

   So `RobotInstance` cannot read `rig.json` as it is. The manifest lists the mapping field by field in `simulo.robot_instance_mapping`, and `models/rig/README.md` ("Mapping onto robot-sim") repeats it for the robot-sim loader item. `staticObjects[]` are box primitives with `ScenePrimitive`'s fields (`size` as half-extents), `cameras[]` with pose and OpenCV intrinsics, `keyframes[]`, `physics`, `contacts` and the source commits and file hashes. `tools.rig_model.compose(manifest)` builds the native scene, and `python -m tools.build_rig` writes both files (`--check` in the tests). A test rebuilds the model from `rig.json` alone and compares it with `rig.xml` field by field. The manifest's `simulo` section lists what the composer at `96c3535` cannot take yet: `robots[]` without the mapping, the cone, contact excludes and camera intrinsics. The robot-sim loader item (spec 5.3) adds those. No robot-sim file changes in this item.
3. **An MJCF include tree** (arms as separate files). Rejected: MuJoCo's include cannot prefix names or place a body at a pose, so it would duplicate the arm models.

`MjSpec.to_xml` prints six significant digits. The base quaternions and the keyframe are therefore rewritten at 12 digits (`rig_model.to_xml`), so `rig.xml`'s base yaw and park pose equal their sources to 1e-11 rather than 3e-7 and 5e-6 rad. `MjSpec.attach` also leaves two nameless empty `<default/>` classes, which MuJoCo's own parser refuses ("empty class name"). They are dropped.

### 2. Contact settings for yawed bases (decision 011's open items)

- **Friction cone: elliptic (chosen) or pyramidal (MuJoCo's default).** Elliptic is isotropic about the contact normal, so a contact's response does not depend on the arm's yaw. A pyramidal cone's facets follow each contact's tangent frame, which MuJoCo builds from the contact normal in world coordinates (decision 011), so for a table contact (normal +z) they stay fixed in the world while the arm turns. Decision 011 measured a yawed arm against the same arm at the origin: at most 5.3e-15 with an elliptic cone and 1.7e-3 rad with a pyramidal one. This rig's own test (below) repeats it with the fixed jaw pressed on the work surface. Decision 028's cloth scene already uses elliptic cones, so the rig and the cloth agree. The cost is a slightly more expensive solver step; the 29.7 s motion below simulates in 0.7 s.
- **An arm's own bodies: every pair excluded (chosen), parent-child pairs included.** Simulo turns every mesh into its axis-aligned bounding box. The wrist's boxes overlap at every pose (decision 008: Moving_Jaw–wrist_yaw 19.5 mm deep at the left park). With a static base, MuJoCo's parent-child filter does not cover the base and the shoulder either: their boxes overlap by 42 to 98 mm at the park poses (7 contacts at park in the first build, which excluded only the non-adjacent pairs, and the park then drifted by 1.99 rad in 3 s). Such contacts are collider artefacts, not physics. Self-collision is the planner's job, on the CAD meshes (decision 006). With all 36 pairs per arm excluded, park has no contact, and after 3 s under the servos the pose is within 1.75e-3 rad with every force at most 0.038 of its range.
- **The base on the table: the base box rests exactly on the table top (z = 0), and each base is excluded from the world (chosen).** Natively the base is static, so no base-table contact can arise. In robot-sim's composed scene, where a fixed base is a free joint held by a weld (decision 011), the exclude removes the base-table contacts whose presence depends on round-off. The alternative, raising the base 1 mm (decision 011's 4.2e-15), would put the model's base where the real one is not.
- **What still collides:** each arm with the other arm, the work surface, the platform placeholder and the ZED Mini body.

Tests (`tests/test_rig_model.py`), two of them, because only contact exercises the cone:

- **Contact-free** (the excludes and the static base): the left arm alone at its 160.8° yaw follows the same 1.5 s joint trajectory as an unyawed copy at the origin to 2.2e-16 rad. In the full rig it differs from the arm alone by 5.2e-9 rad, because the Newton solver (tolerance 1e-8) solves both arms' frictionloss rows together. This test has no contact (it asserts none), so it passes under either cone: it does not test the cone.
- **The jaw on the table** (the cone): the left arm presses its fixed jaw onto the work surface, carried with the arm so that the table sits where the rig puts it relative to that arm (322 of 750 steps in contact, the fixed jaw only, at most 2.6 mm deep and 30 N). Yawed against the origin: 8.9e-16 rad with the elliptic cone, 1.6e-4 rad with the pyramidal one. The test asserts below 1e-12 under the manifest's cone and above 1e-6 under the pyramidal one, so it fails if the manifest's cone goes back to pyramidal (checked: with `physics.cone` set to pyramidal the contact-free test still passes and this one fails). In the full rig the same motion stays within 1.6e-7 rad of the arm alone (asserted below 1e-6).

### 3. The base: static in `rig.xml`

robot-sim composes a fixed base as a free joint plus an active weld (decision 011). `rig.xml` gives the base no joint, which is exact and has no weld compliance. Both hold the base at the same pose. They were not compared in simulation here, because robot-sim cannot load `rig.json` yet (see "not verified").

### 4. Work surface and placeholders

- **Work surface:** a box with its top at z = 0 (the plane the bases stand on), 30 mm thick as in decision 028's table, covering the 1:1 template's printed area (`training.studies.placement.drawing`): x −0.471 … 0.474 m, y −0.366 … 0.880 m, rounded outward to the millimetre. That is the smallest surface the template needs. It holds the whole Tier-1 sweep (the zone hull reaches −0.416 … 0.411 m and −0.336 … 0.332 m) and both bases. The real table's size and thickness are UNVERIFIED (decision 008). The task package uses this rectangle for "no vertex hangs off the table" (section 5), which is stricter than a larger real table would be. The hardware-phase refit replaces it with the measured table.
- **Camera platform placeholder:** decision 008's reserved post and boom at full size, colliding. The clamp is the part of its `camera_and_clamp` box behind the camera body (camera z from −0.0955 to −0.0305 m, world z 0.9705 to 1.0355 m), so nothing sits in front of the lenses. A 1 mm visual-only plate marks the footprint. Every one of them is named `platform_placeholder_*` and coloured grey.
- **ZED Mini:** a static body (124.5 × 30.5 × 26.5 mm, 62.9 g, datasheet values cited in `camera.json`) whose front face lies in the plane of the optical centres. Where the optical centres sit inside the real body is UNVERIFIED (the drawing shows 1.72 mm of lens protrusion).
- **Cameras `zed_left` and `zed_right`** at the optical centres, with the HD2K prior intrinsics (fx = fy = 1492 px, centred principal point, 2 µm pixels; `camera.json`). The OpenCV-to-MuJoCo conversion has one trap. MuJoCo's `principalpixel` is an offset from the image centre whose sign is opposite to the image shift in both axes. With the naive sign, shifting cx by +60 px and cy by −40 px moved a rendered marker 60 px left and 40 px down, not right and up. The test renders markers with the principal point centred and shifted by (+60, −40) px and finds them within 0.3 px of the OpenCV projection (measured 0.02–0.11 px in both cases). A half-pixel slip of the image centre (w/2 for (w − 1)/2) puts them 0.41–0.64 px off, so the test catches it. Decision 008's renders used a centred principal point, so they are unaffected.

### 5. The task package: generated, not written

`models/task/tier1_fold.json` (schema in `models/task/README.md`) holds the start distribution, the keypoints, the three-step fold and the success metric's parameters. `python -m training.task_package` generates it from the code and files that define each value, and `--check` runs in the tests. The sources are:

- `training/garment/tier1.py`: ±2 cm and ±7.5° (decision 020);
- `placement.json`: the nominal pose (yaw 0.796°) and youth XS;
- `size_priors.json`: ×0.9–1.1;
- `garment_randomization.json`: decision 027's proportion, wrinkle and tuck priors, with the file's hash;
- `flat_shirt`: the keypoints and the fold plan;
- `training/eval/fold_metric.py`: IoU ≥ 0.70, ≤ 40% of the flat footprint, ≤ 12 steps, 1 mm raster, 10 mm below-table tolerance;
- `rig.json`: the table bounds.

The held-out seeds are referenced by set name and file hash only; the loader reads a set from `experiments/heldout_seeds.json` when a gate run asks for it. The sets are the Tier-1 ones: S1, S2, validation and benchmark. T2 is left out (review round 2), because Gate T2 starts from Tier 2's crumpled drop, which this start distribution does not describe. The loader returns seed lists only. `sample_tier1_start` refuses reserved seeds (decision 001), so a held-out start comes from the evaluation runner's own sampler, which the first gate or validation run adds.

The alternative was a hand-written file checked against the code by a test. Rejected: two copies of every number, one of which can go stale. The loader's `tier1_config()` carries the placement study's nominal yaw of 0.796°, where `Tier1Config()`'s default is 0. Code that draws starts for the rig uses the package's config. Decision 028's floating-gripper scene keeps its own frame, where yaw 0 is its nominal.

### 6. The first two-arm motion

**Choice of motion.** Decision 020 reads Gate A's hem fold as both arms at once, so the milestone is that fold's arm motion without cloth. Both arms start at park. The left arm takes the hem strip's bottom-left corner and the right arm the bottom-right (`flat_shirt.fold_plan`'s `hem_up`, the placement study's `hem2`, at the nominal start). Each lays its corner on the collar line, and both return to park. The shirt is a visual-only 1 mm plate, with red discs at the picks and green discs at the places.

**Grasps.** Decision 020's `from_above` families (top-down, and pinches tilted 75, 60 and 45° down) at the placement study's heights, on its 15° yaw grid. The camera study found `hem2` never clear as a straight joint-space path (0 of 375 starts; up to 94.4 mm of box overlap). In this item's scratch probes, top-down picks at the hem corners could not rise 2 cm either: the IK reaches the wrist_flex limit. So:

- a grasp is a candidate only when the IK solves it with the table, arm-arm and CAD self-collision checks passing and the other arm parked;
- and only when the TCP can rise 5 cm straight up from it, by warm-started IK every 5 mm with no joint jumping more than 0.15 rad.

The carry is Cartesian: lift 5 cm, a straight line to an apex at 10 cm midway (orientation slerped), down to 5 cm above the place, then down to the place.

**Selection (deterministic).** Per arm, every (pick, place) pair whose carry solves is ranked by joint travel, and the first 40 are kept. Left × right pairs are then ranked by their smallest arm-arm distance along the carry (25 samples), largest first. The first pair whose whole motion passes the check is the plan. The motion is park → above the pick (a joint-space line), down, close, carry, open, up, and back to park (a joint-space line).

**The check.** Both arms run on one normalized path parameter, and waypoints are taken at the union of both arms' knots, so the checked segments are exactly the commanded path. Each segment is sampled with decision 006's sweep bound (no geom moves more than 10 mm between samples). At every sample: arm-arm ≥ 10 mm and arm-table ≥ 5 mm (decision 006), both arms free of CAD self-collision, and every arm box ≥ 30 mm from the platform and ZED boxes (decision 008). The check leaves out `camera.json`'s `footprint_column` (the stand's 300 × 300 mm column over its table footprint) on purpose: decision 008 put that footprint 0.640 m from each pan axis, beyond the arms' guaranteed reach radius of 0.6064 m plus the 30 mm margin, so no arm box can come within 30 mm of it at any joint angles.

**Timing.** Minimum-jerk on each segment, with T set so that no joint exceeds 1.0 rad/s, half the mirror's 2.0 rad/s slew cap (robot-sim bridge `docs/profiles-and-calibration.md`). The gripper closes 0 → 0.8 rad, below the 0.835 rad where the stock jaws' boxes meet. Holds of 0.3 s follow the close and the open.

**Run** `20261202-204552-A-two-arm-motion` (clean tree at `01321d5`; robot-sim checkout at `6b328d6`, not the pin, though the motion uses no robot-sim code):

- **Candidates.** Left: 26 liftable picks and 14 liftable places, giving 348 carries. Right: 28 and 14, giving 377 carries. 1,600 pairs screened; the first pair passed (screen 110.7 mm).
- **Grasps.** Left: pick tilt 60° at ψ 0°, place tilt 45° at ψ 75°. Right: pick tilt 60° at ψ −135°, place tilt 45° at ψ 135°. Both grippers close to 0.8 rad.
- **Check.** PASS over 2,008 samples:
  - arm-arm ≥ 40.0 mm (on the way from park);
  - arm-table ≥ 5.18 mm;
  - platform ≥ 100 mm (a lower bound: the check measures from bounding spheres beyond 100 mm);
  - no self-collision.
- **Simulation** on `rig.xml`'s servos (2 ms step, 29.7 s):
  - peak commanded speed 1.000 rad/s;
  - joint tracking error at most 0.072 rad (RMS 0.021 left, 0.017 right);
  - TCP error at most 25.1 / 26.3 mm (RMS 12.4 / 11.5 mm), measured at the 30 fps frames, not at every 2 ms step (the joint errors are per step);
  - final error 1.4e-3 / 1.5e-3 rad;
  - actuator force at most 0.445 / 0.452 of its range (0.27 of stall);
  - no arm-arm and no arm-platform contact.
- **The finding: both fixed jaws touch the table, and in a gate episode that would fail S3.** `left_Fixed_Jaw` and `right_Fixed_Jaw` touch the work surface: 2,709 step-contacts, at most 0.126 mm deep and 4.23 N. The run's per-stage counts (`motion.json`) are "hold" 327, the carry 523, the open 1,771 and the retreat from the place 88. At the run's code, `stage_at` labelled both 0.3 s dwells "hold", the one after the close and the one after the open. Review round 2 split the counts by dwell and by where each contact lies (nearer that arm's pick or its place target), on a re-simulation of the run's plan that reproduces every registered number (scratch, not a registered run):
  - **At the places, 2,600 step-contacts, both jaws.** Left 1,089: carry 145, open 750, hold after the open 150, retreat 44. Right 1,511: carry 296, open 1,021, hold after the open 150, retreat 44.
  - **At the picks, 109, the left jaw only:** 27 in the hold after the close and 82 early in the carry. The right fixed jaw never touches the table at its pick.
  - So the 327 "hold" step-contacts are 27 after the close and 300 after the open.

  Spec 1's S3 reads "no arm–table contact except the lower fingertip during a scoop". These grasps are `from_above` pinches (tilt 60° pick, tilt 45° place), not scoops, so the contact is not allowed. The plan kept decision 006's 5 mm table margin precisely to prevent it, and the simulated servos use the margin up:
  - **Sag.** The position servos sag under gravity. Held at the grasp poses with the table removed, the TCP sits 5.2–5.4 mm below its command at the picks and 7.9–8.3 mm below at the places (shoulder lift −0.010 to −0.015 rad, elbow −0.009 to −0.010 rad). This fits the split above: at the picks the sag only just exceeds the plan's smallest table clearance of 5.18 mm, and only the left jaw touches, briefly; at the places it is 7.9–8.3 mm, well past it, and both jaws rest on the table through the open.
  - **Tracking.** While moving, the TCP is up to 25.1 / 26.3 mm from its command (at the 30 fps frames), so a 5 mm margin does not bound where the jaw goes near the table either.

  This is a safety-margin problem that Phase D's executor must solve before any gate run, and S3 on the held-out episodes is what shows it solved. The options include a larger table margin for `from_above` grasps, a gravity feed-forward on the commands, and slower approaches near the table with the TCP error checked before the jaw descends. This milestone is not a gate episode, and the clip stands as the first two-arm motion; it does not show a safe grasp. This motion's sag comes from the actuator priors (decision 003); the real servos' sag is UNVERIFIED, and the hardware-phase refit, which replaces the priors, re-runs S3.
- **Wall time.** Plan 62.7 s, simulation 0.7 s, render 35.6 s; one process, peak RSS 1.7 GB, under the heavy-job lock.

## Evidence

- `tests/test_rig_model.py` (17 tests):
  - `rig.xml` compiles in MuJoCo 3.7.0;
  - `build_rig --check`;
  - base poses equal `placement.json` (yaw to 1e-8°), and the park keyframe equals `park_poses.json` (1e-12 rad);
  - no contact at park and a 1 s hold;
  - exact box distances at park: arm-arm and arm-platform > 30 mm, every moving arm box > 5 mm above the table;
  - the exclude list;
  - static objects against `camera.json` and the template;
  - the cameras' pose and focal length;
  - marker renders under `MUJOCO_GL=cgl` with centred and shifted principal points;
  - the manifest round trip;
  - the files the manifest names exist and their hashes match;
  - the CAD visuals leave the physics bit for bit unchanged;
  - the two yaw tests (contact-free, and the jaw on the table under both cones);
  - `build_rig` refuses a `camera_and_clamp` box whose axes are not the camera's (the clamp is built in camera axes).
- `tests/test_task_package.py` (10 tests, including the Tier-1 held-out sets) and `tests/test_two_arm_motion.py` (9 tests, including the motion check rejecting both arms sent to one point, each dwell's label and the clip verdict's arm-table count).
- Run `20261202-204552-A-two-arm-motion`: `../bimanual-fold-raw/runs/20261202-204552-A-two-arm-motion/motion.json` (plan, stages, metrics, per-joint tracking) and `trajectory.npz`.
- The sag figures above come from a scratch probe on the run's plan (the grasp poses held 3 s with the table removed), not from a registered run. A reviewer reproduced them and replayed `trajectory.npz` to name the contacts. At the 30 fps frames, against the work surface: `left_Fixed_Jaw` in 71 of the 890 frames (71 contact points) and `right_Fixed_Jaw` in 65 frames (87 contact points); review round 2 repeated the replay on `rig.xml` (byte-identical to the run's) and got the same counts. The split of the 2,709 step-contacts by side and dwell (above) comes from review round 2's re-simulation of the run's plan: plan check, duration, peak speed, tracking, TCP error and every contact count equal the registry line's.
- The registered clip captions (`media/manifest.csv`, the run's rows) give "0 arm-arm / 0 arm-platform contacts" and leave out the 2,709 arm-table step-contacts. The rows are append-only, so they stay; since review round 2 the captions' verdict (`run.verdict_text`) gives the arm-table count too, from the motion's next run on.
- After the run, review round 1 changed `rig.json`'s provenance text only (`sources.composer`, and the `simulo` section's `robot_instance_mapping` and wording). `rig.xml`, which the run simulated, is byte-identical to the run's (sha256 `47212435…`, the registry line's `rig_xml_sha256`), and the static objects, cameras, keyframe, physics and contacts in `rig.json` are unchanged. So the run stands; the registry line's `rig_json_sha256` (`ac5352b6…`) names the file at `01321d5`.

## What would reverse it

- **robot-sim's rig loader cannot express an exclude or the elliptic cone.** Then the manifest's contact section changes, for instance to contype and conaffinity bits per arm, and `rig.xml` follows, so that native and Simulo keep the same contacts.
- **Phase C's gripper.** It replaces the jaws and re-runs the motion check. The park poses come from decision 008's study, which Phase C re-runs anyway.
- **The measured table** (hardware phase). It replaces the work surface and the metric's table bounds through the refit.
- **The real servos' sag** (hardware phase). The refit replaces the actuator priors, and S3 is judged on the refitted model. Whatever the real sag, the executor's table clearance has to cover sag plus tracking error, or S3 fails.
- **A stand design** (Phase C). It replaces the platform placeholder inside the same reserved volume.
