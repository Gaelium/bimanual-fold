# Full-arm executor: expert v1 on the rig-cloth arms, training cloth

Phase D, spec 8's executor: "The executor turns a step into IK trajectories with collision checks, runs them, releases, parks the arms and re-observes." Spec 6: floating grippers for fast data generation, "full arms for every gate". This item builds that executor in native MuJoCo on the training cloth `emp256_m0.5_2k_mu_mem256` (decision 037) with both arms of `models/rig-cloth` (decision 031's cloth gripper), and runs expert v1 through it, unchanged, on training seeds. **No gate is claimed**: spec 8's ≥ 90% gate, Gate C's rows, the sensor comparison, the student and the data budget are out of scope.

Code: `training/executor/` (`scene.py` the full-arm cloth scene, `jaw.py` the jaw volume, `grasp.py` the attachment grasp on the arm jaws, `motion.py` grasp poses, IK paths, timing and collision checks, `episode.py` the episode loop, servo loads and diagnostics, `run.py` the runs, the audit and the clips); `training/cloth/scene.py` gains one optional hook (`spec_edit`, default off, so every earlier scene is unchanged); tests `tests/test_executor_jaw.py`, `tests/test_executor_motion.py`, `tests/test_executor_scene.py`; figure `figures/executor_full_arm.py`. Decision [045](../decisions/045-full-arm-executor.md) records the choices. Expert v1's planner (`training/expert/planner.py`, `primitive.py`) is not touched: it runs as frozen at `ea36b97` (decision 042).

## In brief

RESULTS_IN_BRIEF

## 1. Protocol (written before the recorded runs)

This section was committed before any recorded executor run; the results are in later sections. Development runs on seeds 1000–1001 and a coarse 300-vertex garment were used to build the executor and are kept off the registry.

### 1.1 Seeds

- **Seeds 1000–1049** (50, training range), the seeds expert v1 was developed on. Expert v1's floating-gripper runs on them are the paired baseline: `20261206-065817-D-expert-dev` (grasp noise off, 50/50) and `20261206-082625-D-expert-dev` (grasp noise on). Same seed, same garment, tuck, wrinkles, Tier-1 start and grasp-noise draws (`sf.seeded_garment`, `sf.episode_rng`, `sf.sample_noise` in the same order as `training.expert.run`), so each pair differs only in the executor.
- **Never used:** Gate B's 20000–21999, expert v1's confirmation seeds 7000–7199, seeds ≥ 2.0e9 and every held-out set. `run.py` refuses them before anything runs (`training.expert.run.check_seeds`).

### 1.2 What runs

- **Scene:** decision 028's flex scene for the training cloth, built exactly as the floating runs build it, plus the two rig-cloth arms at the rig's base poses with decision 003's position servos (section 2). Nominal material.
- **Planner:** `PlannerConfig()` at `ea36b97` (the floating runs' config, checked field by field against their registry lines). The planner's two files are recorded by git blob id in every run's config: `primitive.py` is `ea36b97`'s blob, and `planner.py` differs from `ea36b97`'s only in the module docstring paragraph PR #30 added (`git diff ea36b97 HEAD -- training/expert/planner.py`).
- **Executor:** section 3. Each step is planned and checked before anything moves; an infeasible step (no IK path, or a collision) is reported to the planner through `step_infeasible(action, report)` if the planner has one. v1 has none, so the episode ends there with the failure `ik_infeasible` or `collision` (decision 045).
- **Runs** (each registered, ≤ 10 processes, under the heavy lock):
  1. smoke: seed 1000, grasp noise off, 1 process;
  2. v1, grasp noise off, seeds 1000–1049, paired with `20261206-065817-D-expert-dev`;
  3. v1, grasp noise on, seeds 1000–1049, paired with `20261206-082625-D-expert-dev`;
  4. **audit** (no physics): every step v1 took in the two floating runs, planned arm by arm by the executor's grasp-pose search and IK paths, to say which parts of v1's steps the arms can do;
  5. **executor exercise** (unscored, clearly not v1): on each seed 1000–1049, grasp noise off, once the cloth has settled, expert v1's own hem-fold grasps (`Planner.plan_fold` for `hem_up` on the cloth as it lies, v1's code: each arm its own hem corner, the closing axis toward the cloth's centroid), each carried 8 cm along its grasp yaw toward the centroid instead of across the hem line, with v1's lift rule on that distance (`episode.exercise_action`); an arm whose part the executor cannot plan waits at park. One step, run once through the full-arm executor, so that the attachment grasp, the carry, the release, the park, the servo loads, the contacts and the timing are measured on the training cloth even though v1's own steps are out of reach (a smoke run on seed 1000 found v1's first step infeasible for both arms). It is not an expert and claims nothing about folding;
  6. two clips (section 5).

### 1.3 What is reported

For runs 2 and 3: successes (spec 1's metric) with the 95% Wilson interval; failure reasons (one per failed episode, first match): `ik_infeasible`, `collision` (from the plan check), `sim_error` (NaN, a MuJoCo warning or a crash), `step_limit` (12 steps without "done"), `miss` or `slip` (a step with a grasp that caught nothing or slipped), `unfinished_fold`; steps executed; layering after each fold under Connor's 5 Dec ruling (< 1% after each side fold, a 2% mean after the hem fold, on the mean as decision 029 measures it) when a fold is executed; wall time per episode; episodes per hour on 10 processes; peak memory per process (maxrss); the paired comparison with the floating run (both, floating only, full-arm only, neither). For every executed control step: each servo's torque as a fraction of its stall (decision 003's 9.316 N·m for the STS3095 shoulder and elbow joints, 2.942 N·m for the STS3215 wrist joints and the gripper, the gripper's torque is the slide force times decision 031's 12.5 mm pinion radius, plus the closed jaw's grip preload), per joint the maximum and the episodes whose maximum reaches 0.60 of stall (spec S3's margin); arm–arm, arm–table (outside decision 006's fingertip allowance) and arm–platform contact steps; joint-limit hits; the largest number of cloth vertices inside an arm's colliders (the arms do not collide with the cloth, decision 045).

### 1.4 What is not claimed

The ≥ 90% gate (spec 8), any Gate C row (decision 031's sim grasps, the servo-load row over Tier-1 episodes), the sensor comparison and spec 7's check-and-retry (a stub interface with a TODO, `GraspCheckHook`), the data budget (decision 036), the student. The planner is not tuned.

## 2. The full-arm cloth scene (`training/executor/scene.py`)

| Part | What it is | Source |
| --- | --- | --- |
| Cloth, table, solver | `build_scene` for `sweep.TRAINING_CLOTH`, byte for byte the floating runs' scene: 5 ms step, implicitfast, CG, 256 MB arena, the cloth's table (z = 0, x ±0.5 m, y ±0.4 m) | decisions 028, 037 (a test compares the two scenes) |
| Arms | both arms of `models/rig-cloth/rig.json` at the rig's base poses (left (−0.359, −0.055) m at 160.8°, right (0.361, −0.055) m at −134.2°), built by `tools.rig_model.arm_spec` with Simulo's box colliders | decisions 007, 021, 031 |
| Joint servos | position actuators from `models/profiles/am-arm200-{left,right}-cloth.profile.json`: kp 100 / 120 / 120 on the STS3095 shoulder pan, shoulder lift and elbow, 90 / 80 / 80 on the STS3215 wrist flex, wrist yaw and wrist roll; damping ratio 1; armature 0.1; friction loss 0.1; force range ±0.6 × stall (±5.59 N·m, ±1.765 N·m) | decision 003 (priors), decision 017 (force accessor) |
| Jaw servo | the cloth gripper's slide: kp 1679.3 N/m (the grip flexure), ±141.2 N (the torque cap over the 12.5 mm pinion) | decision 031 |
| Fingertip flexures | each finger's tip geoms on a sprung slide along the approach axis: lower 1365 N/m with 4.5 mm travel, upper 1479 N/m with 3.5 mm; damping 4√(k·m), tip mass 2 g; the rigid finger geoms they replace stop colliding | decision 031's C2 press model |
| Camera platform, ZED body | the rig manifest's placeholder boxes, colliding with the arms | decision 008 |
| Contacts | arms: contype 8, conaffinity 9 (table, platform, each other); cloth spheres 2/1, flex 0/2, patches 4/4: no arm–cloth contact | decision 045 (option 1) |
| Attachment slots | the cloth scene's slots re-targeted from the floating gripper's mocap body to each arm's `Fixed_Jaw`; the floating gripper bodies stay in the model, transparent, never moved | spec 6, decision 045 |

The rig's work surface is not added: the cloth's own table is the surface (the same z = 0 plane), which keeps spec 1's off-table test identical to the paired floating runs. The arms run at the cloth's 5 ms step and solver, not the rig manifest's 2 ms (changing the step would change the training cloth).

**The jaw volume** (`training/executor/jaw.py`), measured from decision 031's CAD export (`hardware/gripper/checks._plane_facets` on the STLs) in the jaw frame F: between the lower finger's grip face (x_F = −10 mm) and the upper pad (x_F = −10 mm + the opening, 48 mm open), |y_F| ≤ 12 mm, z_F from 84.5 to 104 mm (the fingertip plane). Tests on synthetic cloth: one layer under the tips is caught; of two layers (vertices 1.5 and 4 mm up), both when the tips are on the table and only the upper one when the tips are 3 mm up; at a fold edge only the vertices between the fingers; nothing when the jaw is above the cloth; a tilted pinch (90° down to 50°) with the tip on the table catches the bottom layer.

## 3. The executor (`training/executor/motion.py`, `episode.py`)

A step (spec 8's primitive, `training.expert.primitive.Action`) becomes, for each acting arm:

1. **Grasp pose.** The step's pick, yaw and mode (pinch). The jaw's grasp point (`GRASP_POINT_F` = (−3, 0, 104) mm in F: the floating TCP's x on the fingertip plane) over the pick; the jaw's lowest point (decision 031's IK point) at the script's grasp tip height. Tilt 90° (top-down) first, then decision 031's pick pitches 85° down to 50°: the first two whose pre-grasp (4 cm up) solves and whose descent follows on one IK branch above the table.
2. **Place pose.** The step does not name the jaw's yaw at the place, so the jaw may arrive turned: yaw offsets 0, ±30° … 180°, each at the steepest tilt that solves, the first two.
3. **Carry.** Decision 028's half-ellipse with the step's lift, warm-started IK every 5 mm, no joint moving more than 0.15 rad between points (decision 021's path rule), the jaw's rotation slerped from pick to place; if no single IK branch follows, through an apex rotation at the arc's top (yaw offsets × tilts 75° to 15°, at most 8); if still none, a joint-space carry: back up the descent, straight joint-space moves through an apex configuration to a configuration 4 cm above the place (the jaw may not dip more than 5 mm below the lower end of each move), straight down to the place.
4. **Release and rise**, then **park**: straight joint-space lines from park to the pre-grasp and back (decision 008's park poses), both arms at once if clear, else one after the other.
5. **Timing.** Minimum-jerk on each segment, no arm joint above 1.0 rad/s, T ≥ 0.5 s on joint-space lines (decision 021: half the 2.0 rad/s slew cap of decision 003's profile); Cartesian segments keep the floating executor's times and are slowed to the cap. The jaw ramps at the gripper servo's no-load speed on the pinion: 0.222 s per 60° (models/servos.json, decision 003) × 12.5 mm = 59 mm/s, 0.81 s from open to pads touching (decision 031). Before the close and the release the executor waits until the acting arms have arrived (every joint under 0.02 rad/s, 0.05–0.5 s).
6. **Collision check before anything runs** (decision 006's `CollisionChecker` on decision 031's arms with the jaw at the segment's opening): arm–arm ≥ 10 mm and arm–table ≥ 5 mm along every segment, the fingertip geoms allowed 3 mm into the table (decision 006's allowance, spec C2).
7. **Run it** in MuJoCo with the cloth: servo commands every 5 ms step from the segments; the attachment grasp closes at the start of the jaw's close (the vertices in the jaw volume at the jaw's simulated pose and opening, the episode's miss and slip draws), gathers over the close, may slip during the carry, detaches at the start of the release. Both arms park, the cloth settles for the floating executor's settle time, and the planner re-observes (reads the vertices).
8. **Infeasible steps.** An arm with no grasp pose or IK path, or a segment that collides in every ordering, makes the step infeasible; nothing of it runs, and the report (reason, arm, stage or segment) goes to the planner's optional `step_infeasible(action, report)`. v1 has none, so its episode stops there, failed (decision 045's rule).

Spec 7's grasp check is a stub (`GraspCheckHook`, accepts every grasp, TODO); nothing here uses a grasp check.

RESULTS_BODY
