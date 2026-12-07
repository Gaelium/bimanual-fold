# Full-arm executor: expert v1 on the rig-cloth arms, training cloth

Phase D, spec 8's executor: "The executor turns a step into IK trajectories with collision checks, runs them, releases, parks the arms and re-observes." Spec 6: floating grippers for fast data generation, "full arms for every gate". This item builds that executor in native MuJoCo on the training cloth `emp256_m0.5_2k_mu_mem256` (decision 037) with both arms of `models/rig-cloth` (decision 031's cloth gripper), and runs expert v1 through it, unchanged, on training seeds. **No gate is claimed**: spec 8's ≥ 90% gate, Gate C's rows, the sensor comparison, the student and the data budget are out of scope.

Code: `training/executor/` (`scene.py` the full-arm cloth scene, `jaw.py` the jaw volume, `grasp.py` the attachment grasp on the arm jaws, `motion.py` grasp poses, IK paths, timing and collision checks, `episode.py` the episode loop, servo loads and diagnostics, `run.py` the runs, the audit and the clips); `training/cloth/scene.py` gains one optional hook (`spec_edit`, default off, so every earlier scene is unchanged); tests `tests/test_executor_jaw.py`, `tests/test_executor_motion.py`, `tests/test_executor_scene.py`, `tests/test_executor_run.py` (the seed guard, the servo summary and the run config; added in review round 2); figure `figures/executor_full_arm.py`. Decision [045](../decisions/045-full-arm-executor.md) records the choices. Expert v1's planner (`training/expert/planner.py`, `primitive.py`) is not touched: it runs as frozen at `ea36b97` (decision 042).

## In brief

- **Expert v1 cannot run on the arms: 0/50 with grasp noise off and 0/50 with it on** (95% Wilson 0–7.1% each). Its floating runs score 50/50 and 35/50 on the same seeds. Every episode stops before its first step moves, because that step has no IK path: v1 has no `step_infeasible` hook, so decision 045's rule ends the episode. In all 50, decision 028's arm assignment (which v1 keeps) sends the right arm to the left hem corner, 0.51–0.66 m from its base, at or past the arm's 0.517 m reach. In 38 the left arm's own sleeve part fails as well, mostly at the band place.
- **Most of v1's steps are out of reach** (audit of all 425 steps v1 took in its floating runs). The executor can plan 88 of 833 arm parts; 6 steps have every arm planned, and 0 of the 100 first steps. By part: far hem corners 0/247, sleeves 64/258, hem corners 20/224. The hem corners fail at v1's grasp yaw: every one of 36 probed becomes reachable with the yaw turned.
- **Where the arms can reach, the executor works.** The exercise used v1's hem grasps carried 8 cm inward (unscored, not v1). A step was planned on 48 of 50 seeds, and all 48 ran:
  - every one of 80 grasps caught cloth;
  - no explosion (largest vertex speed 3.9 m/s);
  - no arm–arm contact, no joint-limit hit, and no arm geom on the table except the fingertips;
  - the fingertips were on the table in 10,690 control steps, both fingers in all 48 episodes, all of them around the grasp (descend, close, the carry's start). Under S3's literal reading each of these steps is an arm–table contact (below);
  - layering after the step 0.27% on the mean;
  - largest servo torque 0.34 of stall (wrist flex), no episode at 0.60, and no servo ever at its force cap or past its stop (0 failed steps on every joint).

  A full-arm step simulates 14.2 s (the approach from park and the return to park are about 10 s of it). It took 228 s of wall time on 10 processes; peak memory per process was 1.09 GB on the mean and 1.25 GB at most.
- **A bug found and fixed:** decision 031's fingertip flexure model, made for a 1 ms step, chattered at the cloth's 5 ms step and threw the cloth about (5 of 48 exploded steps in the first exercise run). Armature on the tip slides fixes it (decision 045, option 9; section 4.4).
- **Open item: no self-collision check.** Neither the pre-run check nor the scene looks at one arm against itself (section 6). Decision 006 requires that check before anything is reported against S3; it must be added before any S3 or gate report uses this executor.
- **Open question for Connor: the fingertips on the table during a pinch.** The pre-run check lets both fingers go 3 mm into the table on every segment of a pinch. Decision 006 allows only the lower fingertip during a scoop, as spec S3 does, and says a top-down fingertip rule needs Connor's decision. The first two versions of this study called the executor's rule "decision 006's allowance"; it is not (section 3, item 6). The numbers for his decision are in section 6. His answer is needed before any S3 or gate report, with the self-collision check.
- **What follows:** decision 042's full-arm reversal condition is met. The next step is a full-arm planner version, developed through this executor. The planner is not changed here, and no gate is claimed.

## 1. Protocol (written before the recorded runs)

This section was committed before any recorded executor run; the results are in later sections. Development runs on seeds 1000–1001 and a coarse 300-vertex garment were used to build the executor and are kept off the registry.

### 1.1 Seeds

- **Seeds 1000–1049** (50, training range), the seeds expert v1 was developed on. Expert v1's floating-gripper runs on them are the paired baseline: `20261206-065817-D-expert-dev` (grasp noise off, 50/50) and `20261206-082625-D-expert-dev` (grasp noise on). Same seed, same garment, tuck, wrinkles, Tier-1 start and grasp-noise draws (`sf.seeded_garment`, `sf.episode_rng`, `sf.sample_noise` in the same order as `training.expert.run`), so each pair differs only in the executor.
- **Never used:** Gate B's 20000–21999, expert v1's confirmation seeds 7000–7199, seeds ≥ 2.0e9 and every held-out set. `run.py`'s `check_seeds` refuses all of them before anything runs (`tests/test_executor_run.py`).
  - *Correction after review (round 2).* When the runs were recorded, the guard was `training.expert.run.check_seeds`. It refuses Gate B's seeds and everything outside the training range, but not 7000–7199, so this line's first version overstated it. The 7000–7199 refusal (`V1_CONFIRMATION_RANGE`) and its tests were added after review. Every recorded run used seeds 1000–1049 only: each registry line's seeds and each raw `episodes.jsonl` show it.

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

*Corrections after review (round 3).*
- "Outside decision 006's fingertip allowance" above misnames the rule. The executor's allowance covers both fingers on every segment of a pinch, and decision 006 allows only the lower fingertip during a scoop (section 3, item 6). The contacts are reported as non-finger and fingertip contacts, the fingertip ones split by finger and segment.
- `step_limit` was never assigned. The planner ends a 12-step episode with done("step limit"), so `done` is set, and the classifier required it to be unset. The classifier now goes by 12 steps or that label, with a test. No recorded run reached a step, so none changes.

### 1.4 What is not claimed

The ≥ 90% gate (spec 8), any Gate C row (decision 031's sim grasps, the servo-load row over Tier-1 episodes), the sensor comparison and spec 7's check-and-retry (a stub interface with a TODO, `GraspCheckHook`), the data budget (decision 036), the student. The planner is not tuned.

## 2. The full-arm cloth scene (`training/executor/scene.py`)

| Part | What it is | Source |
| --- | --- | --- |
| Cloth, table, solver | `build_scene` for `sweep.TRAINING_CLOTH`, byte for byte the floating runs' scene: 5 ms step, implicitfast, CG, 256 MB arena, the cloth's table (z = 0, x ±0.5 m, y ±0.4 m) | decisions 028, 037 (a test compares the two scenes) |
| Arms | both arms of `models/rig-cloth/rig.json` at the rig's base poses (left (−0.359, −0.055) m at 160.8°, right (0.361, −0.055) m at −134.2°), built by `tools.rig_model.arm_spec` with Simulo's box colliders | decisions 007, 021, 031 |
| Joint servos | position actuators from `models/profiles/am-arm200-{left,right}-cloth.profile.json`: kp 100 / 120 / 120 on the STS3095 shoulder pan, shoulder lift and elbow, 90 / 80 / 80 on the STS3215 wrist flex, wrist yaw and wrist roll; damping ratio 1; armature 0.1; friction loss 0.1; force range ±0.6 × stall (±5.59 N·m, ±1.765 N·m) | decision 003 (priors), decision 017 (force accessor) |
| Jaw servo | the cloth gripper's slide: kp 1679.3 N/m (the grip flexure), ±141.2 N (the torque cap over the 12.5 mm pinion) | decision 031 |
| Fingertip flexures | each finger's tip geoms on a sprung slide along the approach axis: lower 1365 N/m with 4.5 mm travel, upper 1479 N/m with 3.5 mm; tip mass 2 g plus armature so that ω·dt = 0.5 at the 5 ms step (effective 0.137 kg and 0.148 kg), damping 4√(k·m_eff); the rigid finger geoms they replace stop colliding | decision 031's C2 press model; the armature is decision 045's option 9 (section 4.4) |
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
5. **Timing.** Minimum-jerk on each segment, no arm joint above 1.0 rad/s, T ≥ 0.5 s on joint-space lines (decision 021: half the mirror's 2.0 rad/s slew cap, which decision 021 cites from robot-sim's bridge `docs/profiles-and-calibration.md`); Cartesian segments keep the floating executor's times and are slowed to the cap. The jaw ramps at the gripper servo's no-load speed on the pinion: 0.222 s per 60° (models/servos.json, decision 003) × 12.5 mm = 59 mm/s, 0.81 s from open to pads touching (decision 031). Before the close and the release the executor waits until the acting arms have arrived (every joint under 0.02 rad/s, 0.05–0.5 s).
6. **Collision check before anything runs** (decision 006's `CollisionChecker` on decision 031's arms with the jaw at the segment's opening): arm–arm ≥ 10 mm and arm–table ≥ 5 mm along every segment. Decision 031's `FINGER_GEOMS` may go 3 mm into the table (decision 006's `ALLOWED_TABLE_MIN`) on every segment of a pinch, from the approach to the park. Those are both fingers' tip geoms: the lower finger's `lower_wedge_grip` and `lower_wedge_outer`, and the upper finger's `upper_tip`, `upper_tip_block` and `upper_post`.
   - **This is not decision 006's allowance (open question for Connor).** *Correction after review (round 3):* the first two versions called it "decision 006's allowance, spec C2".
     - Decision 006 allows table contact for "only the lower fingertip during a scoop, S3". It says that relaxing the margin for top-down fingertips "would contradict S3 (no table contact except the scoop fingertip), so it needs a new record", and that "the top-down fingertip rule needs Connor's decision".
     - Decision 021 read a pinch's table contact as not allowed under S3.
     - This executor allows both fingers, on any segment, during pinches (it refuses scoops).
     - What supports a pinch with the tip on the table: decision 031's design (C2: a tip pressed 3 mm below the table stalls no servo; the jaw volume reaches a flat layer with the tip on the table) and Connor's 4 Dec amendment ("with the fingertip on the table" for a tilted pinch in Gate C's sim-grasp check). That amendment adds a Gate C check. It does not amend S3.
     - Under S3's literal reading, every fingertip–table contact in section 4.3 is an arm–table contact. Section 6 gives the numbers for the decision.
   - **Not checked: one arm against itself.** This is an open item (section 6).
   - **Left out: the camera platform's post, boom and clamp and the ZED body.** Decision 021's check kept every arm box ≥ 30 mm from them. Here they are out of reach at any joint angles. The camera study's envelope method (decision 006's lever bound) on decision 031's cloth arm, jaw open and closed, gives these bounds:
     - height ≤ 0.752 m; the ZED body's bottom is at 0.94 m, the clamp's at 0.97 m and the boom's at 1.04 m;
     - radius from the pan axis ≤ 0.661 m; the post's nearest point is 0.706 m (left) and 0.707 m (right) from the pan axes;
     - so every box clears the 30 mm margin with room to spare: the post by 15.1 and 15.8 mm, the others by ≥ 158 mm.
   - `motion.platform_clearance` computes this; `test_the_platform_and_zed_boxes_are_beyond_both_arms_guaranteed_envelope_plus_30_mm` holds it under test, so a longer jaw or a moved post fails it. The scene still counts arm–platform contact steps at runtime (0 in every run).
7. **Run it** in MuJoCo with the cloth: servo commands every 5 ms step from the segments; the attachment grasp closes at the start of the jaw's close (the vertices in the jaw volume at the jaw's simulated pose and opening, the episode's miss and slip draws), gathers over the close, may slip during the carry, detaches at the start of the release. Both arms park, the cloth settles for the floating executor's settle time, and the planner re-observes (reads the vertices).
8. **Infeasible steps.** An arm with no grasp pose or IK path, or a segment that collides in every ordering, makes the step infeasible. Nothing of it runs, and the report (reason, arm, stage or segment) goes to the planner's optional `step_infeasible(action, report)` (decision 045's rule, `episode.replan_infeasible`). The answer is used: None stops the episode on the report; a done action ends it as the planner's done; any other action is planned in the step's place and runs if feasible, at most 3 answers per step. v1 has none, so its episode stops there, failed. *Correction after review (round 3):* until then the loop raised `NotImplementedError` on any answer, although the records said the answer was used. No recorded run had a planner with the hook.

Spec 7's grasp check is a stub (`GraspCheckHook`, accepts every grasp, TODO); nothing here uses a grasp check.

## 4. Results

Every recorded run was on AC power (100%, charged, `pmset -g batt` at start and end, in each registry line; "finishing charge" at the end of `20261207-031634-D-executor-exercise`), under the heavy lock with memguard's limits, and is tagged `run/<run_id>`. Every run was on a clean tree except `20261207-024227-D-executor-exercise` (review round 3), which took its commit fields with an uncommitted edit to this study in the tree; its code was `8bec86f`'s, and it was re-run clean (section 4.3). The sim runs and the audit used 10 processes; the smoke run and the renders used 1. No system sleep fell inside any run (`pmset -g log`). The registry lines pin robot-sim at the lock's commit: `de51b86` for the runs before review round 3 and `7ef1a21` for its re-runs, after the rebase onto main (PR #31 moved the pin). `robot_sim_matches_lock` is false because the local robot-sim checkout is at another commit, as in v1's floating runs. No robot-sim code runs here.

### 4.1 Expert v1 through the full-arm executor

| | grasp noise off | grasp noise on |
| --- | --- | --- |
| run | `20261206-235704-D-executor-v1` | `20261207-000049-D-executor-v1` |
| success (spec 1) | **0/50**, 95% Wilson 0–7.1% | **0/50**, 95% Wilson 0–7.1% |
| failure reasons | `ik_infeasible` 50 | `ik_infeasible` 50 |
| steps executed | 0 (every episode stopped before step 1 moved) | 0 |
| paired floating run | `20261206-065817-D-expert-dev`: 50/50 | `20261206-082625-D-expert-dev`: 35/50 |
| pairs (both / floating only / full-arm only / neither) | 0 / 50 / 0 / 0 | 0 / 35 / 0 / 15 |
| wall per episode (10 processes) | 33.0 s mean, 47.5 s max | 34.0 s mean, 49.1 s max |
| episodes per hour (10 processes) | 1,007 | 991 |
| peak memory per process (maxrss) | 1,034 MB max, 945 MB mean | 1,043 MB max, 971 MB mean |

Every episode failed the same way: v1's first step (`left_side`: the left arm folds its own sleeve back into the band, the right arm lifts the left hem corner) has no IK path. In all 50 the right arm cannot pick the left hem corner; in 38 the left arm's sleeve part fails as well (at the place 27, the rise 6, the pick 4, the carry 1). The two runs give the same 50 reports: grasp noise enters only when a grasp closes, and nothing closed. So the failure reasons a step could have produced (miss, slip, collision, unfinished fold, step limit) are not measured, nor the layering after a fold (no fold ran; the settled start state's layering is 0.05% mean, 0.7% max), nor any servo load under a step (the arms only held park: largest 0.018 of stall). The wall time and throughput above are the start and final settles (0.5 s simulated each), v1's planner and the executor's planning (9.1 s and 9.4 s mean per episode for the executor's grasp-pose search, IK paths and collision checks, which end in the infeasible report); they are not what a full episode costs. A smoke run on seed 1000 before them (`20261206-235559-D-executor-smoke`) gave the same failure.

### 4.2 Which parts of v1's steps the arms can do (audit, no physics)

`20261207-000438-D-executor-audit`: every step v1 took in the two floating runs (425 steps, 833 arm parts), planned arm by arm by the executor's grasp-pose search and IK paths on the step as v1 issued it. Distances are from the arm's base in the table plane.

| v1's step, arm, role | planned | stage reported (pick or place: no pose there; else the last rise or table failure of the carry search, else carry) | pick from base (median, range) | place from base (median) |
| --- | --- | --- | --- | --- |
| side fold, the other arm, far hem corner | **0/247** | pick 247 | 0.59 m (0.51–0.66) | 0.41–0.42 m |
| side fold, own arm, sleeve | 64/258 | place 119, pick 35, rise 21, carry 19 | 0.26–0.28 m | 0.49–0.50 m |
| hem fold, own hem corner | 20/224 | pick 168, carry 22, rise 14 | 0.33–0.34 m | 0.41–0.42 m |
| corrections (`correct_*`) | 4/104 | pick 86, rise 9, place 4, carry 1 | 0.25–0.54 m | 0.27–0.46 m |
| **all** | **88/833** (10.6%) | | | |

- **Steps:** 6 of 425 have every acting arm planned; **0 of the 100 first steps**.
- **The far hem corner is out of reach.** Decision 028's arm assignment, which v1 keeps (decision 042), sends the other arm across the table to the far hem corner in each side fold. That corner lies 0.51–0.66 m from the arm's base, at or past decision 007's stretched reach (0.517 m, from the shoulder-lift joint). This alone makes every one of v1's episodes infeasible.
- **The sleeve's place is at the edge of reach:** v1 folds the sleeve back into the band, a place about 0.49 m from the arm's own base.
- **The hem corners fail at the pick, at v1's yaw.** Their picks are near the top-down ring (median 0.33 m) but v1's grasp yaw points the jaw's closing axis at the cloth's centroid. A development probe (not registered) on seeds 1000–1019 of the noise-off floating run: all 36 hem-corner parts that fail at the pick at v1's yaw have a feasible pick with the yaw turned (34 at 180°, 17–18 at each of ±45° and ±90°).
- **Carries:** of the 88 planned parts, 21 follow the slerped rotation, 32 need an apex rotation and 35 the joint-space carry.

Figure: `docs/studies/executor-full-arm/feasibility.png` (`python figures/executor_full_arm.py --audit 20261207-000438-D-executor-audit --exercise 20261207-031634-D-executor-exercise`): (a) the parts by step and role, (b) pick and place distance from the base, (c) the exercise's servo loads.

![Feasibility of v1's steps on the arms, and the exercise's servo loads](executor-full-arm/feasibility.png)

### 4.3 The executor exercise (unscored, not v1)

`20261207-031634-D-executor-exercise`: seeds 1000–1049, grasp noise off, one step per seed: v1's hem-fold grasps on the settled cloth, each carried 8 cm inward along its grasp yaw (section 1.2). It is not v1, it folds nothing, and it is not scored; it measures the executor where the arms can reach.

*Runs.* Review round 3 re-ran the exercise to split the fingertip–table contacts by finger, segment and geom. The physics and the step are unchanged. Every outcome of `20261207-005153-D-executor-exercise` is reproduced in every episode: the steps, the held vertices, the layering, the jaw at the close, the contact counts, the servo loads, the speeds and the stretch. `20261207-024227-D-executor-exercise` was the first such re-run. An uncommitted edit to this study was in the tree when it started, so it is recorded dirty and was run again on a clean tree as `20261207-031634-D-executor-exercise`, which gives the same outcomes. `20261207-005153-D-executor-exercise` itself superseded `20261207-001158-D-executor-exercise` (section 4.4).

| | |
| --- | --- |
| arms with a plan | both 32, right only 13, left only 3, none 2 (left pick and right pick; left rise and right pick) |
| steps run | 48 of 48 planned, every one to the end (park and settle); 0 MuJoCo warnings, 0 NaN |
| grasps | 80 closes, every one caught cloth: 3 vertices in 71, 4–7 in 9; 0 missed, 0 slipped (noise off) |
| jaw at close | fingertip 1.1–2.3 mm into the table (median 1.8 mm, the C2 press); grasp point 3.9 mm (median) from the commanded pick in the plane, 4.0 mm at most |
| arrive wait before close and release | 0.074 s mean, 0.115 s max (cap 0.5 s) |
| plans (80 arm parts) | pick tilt 90° in 77, 85° in 3; place tilt 90° in 65, 70–85° in 15; place yaw offset 0° in 60, 30° in 20; carry slerped in 78, through an apex in 2 |
| segments (mean, max) | approach from park 5.18 s (6.05), descend 0.39 s, close 0.81 s, carry 1.02 s (1.21), release 0.81 s, rise 0.39 s, park 4.84 s (5.71) over the 47 steps whose arms parked together. On seed 1008 the two arms parked one after the other, right first: 2.99 s and 5.32 s, 8.31 s in all. In the plan check, the both-at-once park came within the 10 mm arm–arm margin (8.1 mm), and so did left first (9.5 mm) |
| contacts | arm–arm 0, arm–platform 0, arm–table by a non-finger geom 0 steps; joint-limit hits 0. **Fingertips on the table: 10,690 of the 146,034 control steps**, in all 48 episodes (the press at every grasp; the finger set is the plan check's, section 3 item 6). Lower finger 10,381 steps, upper finger 9,913. By segment: close 7,783, carry 1,861 (it starts from the grasp pose), the wait for the arms to arrive before the close 842, descend 204; none in the approach, release, rise, park or settles. Under S3's literal reading each of these steps is an arm–table contact (section 6) |
| cloth vertices inside arm colliders | in 48 episodes; largest count per check 12 (median over episodes), 27 at most (the arms do not collide with the cloth, decision 045 option 1) |
| cloth | largest vertex speed 1.35 m/s (median), 3.94 m/s at most (spec 1's explosion speed 20 m/s); peak stretch 1.20 (median), 3.74 at most (seed 1043), 3 episodes over 1.5 |
| layering after the step | 0.27% mean, 0.00% median, 4.6% at most (seed 1043); 2 episodes at ≥ 1%, 1 at ≥ 2% (the 5 Dec ruling is for folds; this is a diagnostic) |
| servo loads, largest torque at any of 146,034 control steps / stall (left, right) | shoulder pan 0.109, 0.102; shoulder lift 0.281, 0.265; elbow 0.198, 0.196; wrist flex 0.344, 0.342; wrist yaw 0.244, 0.065; wrist roll 0.293, 0.233; gripper 0.037, 0.037. **No episode reaches 0.60 on any joint, and no joint is ever at its force cap or past its stop: 0 failed steps on every joint** (decisions 003, 017, 031's stall priors). The wrist and gripper servos' force cap is 0.59993 of stall, so their torque can never read 0.60; for them the failed-step count (at the cap, over 0.60, past the stop) is the test |
| wall time (10 processes) | 255 s per episode mean, 535 s max; 228 s per step for 14.2 s simulated (0.062 simulated seconds per wall second per process, against 0.075 in the floating run `20261206-065817-D-expert-dev`); 132 one-step episodes per hour. The same exercise measured 251 s, 525 s, 224 s and 135 per hour in `20261207-005153-D-executor-exercise`: identical runs differ by a few percent in wall time |
| peak memory per process | 1,252 MB max, 1,085 MB mean (1,263 and 1,089 in `20261207-005153-D-executor-exercise`) |

What it says: where the arm can reach, the executor's pieces work on the training cloth. The jaw arrives within 4 mm of the pick and presses the table as decision 031's C2 press does. The jaw volume catches cloth on every grasp. No arm geom but the fingertips touches the table, and the fingertips touch it only around the grasp: none in the approach, the release, the rise or the park. That fingertip contact is what spec S3, as written, does not allow (section 6). The servos stay under 0.35 of stall. A full-arm step costs more simulated time than a floating one (the approach from park and the return to park are about 10 s of the 14.2 s), so a three-fold episode on the arms will be several times the floating episode's 11.8 s. That is an estimate, not a measurement. Seed 1043's step (two arms, 5 and 3 vertices held) left a 3.7× peak stretch and 4.6% layering: one bad step out of 48, not investigated further here.

### 4.4 A bug found by the exercise: the fingertip flexures at 5 ms

The first exercise run (`20261207-001158-D-executor-exercise`, superseded) had 5 of 48 steps past spec 1's 20 m/s explosion speed (22–34 m/s), peak stretch up to 14× and high layering after the step. Cause: decision 031's C2 press model, which this scene uses for the fingertip flexures, runs at 1 ms; its 2 g tip on the blade spring has ω·dt = 0.83–0.86 there and 4.1–4.3 at the cloth's 5 ms step. A tip pressed on the table chattered between its travel stop and the table (in a press of one jaw 2 mm into the table, up to 3.4 mm change in deflection from one step to the next), the shared CG solve sat at its 100-iteration cap and the cloth was thrown about. Fix (decision 045, option 9): armature on each tip slide so that ω·dt = 0.5, twice-critical damping on that mass; stiffness, travel and the static press unchanged. On seed 1008, run alone through the same step: largest vertex speed 15.5 → 1.26 m/s, peak stretch 4.74 → 1.21, layering after the step 10.3% → 0.10%. A test pins ω·dt and the press (0.18 mm step to step). The fix does not touch v1's runs (no arm moved in them; seed 1000 re-run after the fix gives the same infeasibility report, while the settled cloth differs in the last digits because the arms share the cloth's CG solve). The superseded run's clips were dropped; the exercise and its clip were re-run (`20261207-005153-D-executor-exercise`, `20261207-011458-D-executor-render`). The two exercise runs share config hash `12ff9ef99e` although the flexure model changed between them: the run config did not carry the scene's flexure parameters. The commits tell them apart (`e19c3ef` and `ef8f98f`). Since review round 2, the `sim` and `render` configs carry them (`scene`: `FLEX_OMEGA_DT` and each tip's stiffness, damping, mass, armature and travel), so the hash tracks the scene; a test checks that the hash changes with the flexure model.

## 5. Clips

- `media/clips/executor-exercise-seed1000-front.mp4` and `-threequarter.mp4` (with `-final.png` stills): the exercise on seed 1000 with both arms in view. Render `20261207-011458-D-executor-render` re-simulates the exercise run's episode (`20261207-005153-D-executor-exercise`; review round 3's re-run reproduces it): the same step, both arms, [3, 3] vertices held. It stands in for "a full-arm success": v1 has none on the arms.
- `media/clips/executor-v1-typical-failure-seed1000-front.mp4` and `-threequarter.mp4` (with stills): v1's typical failure on seed 1000 (render `20261207-003653-D-executor-render`). The arms stay at park through the start settle, and the episode ends because step 1 is infeasible (the left arm's place, the right arm's pick). It was rendered before the flexure fix; no arm moves in it, and seed 1000's report is unchanged after the fix.
- Raw frames: `../bimanual-fold-raw/runs/<render run>/frames/`. Every file has a row in `media/manifest.csv`.

## 6. What this means and what is next

- **Expert v1 cannot be run on the arms as it stands.** Decision 042's reversal condition ("If the arms cannot reach the band places, the lift arcs or the waiting-arm park without collision, the sequence, the lift or the arm assignment changes for the full-arm expert") is met: the arm assignment (each side fold's far hem corner) is infeasible in every episode, the band place is at the edge of reach, and the hem grasps fail at v1's yaw. The full-arm expert needs a new planner version (each arm on its own half, places inside reach, a yaw the wrist can reach), developed through this executor on training seeds and confirmed on fresh ones, as decision 042's protocol does. Not done here: the item does not tune the planner.
- **The executor runs.** On v1's hem grasps carried inward, a step was planned on 48 of 50 seeds and all 48 ran. Every grasp caught cloth, no arm geom but the fingertips touched the table, and no servo went above 0.35 of stall (section 4.3). The arms and jaws are ready for a planner whose steps they can reach.
- **Open question for Connor: may the fingertips touch the table during a pinch?**
  - The executor's pre-run check lets decision 031's `FINGER_GEOMS` go 3 mm into the table on every segment of a pinch, from the approach to the park. These are both fingers' tip geoms: the lower finger's `lower_wedge_grip` and `lower_wedge_outer`, and the upper finger's `upper_tip`, `upper_tip_block` and `upper_post`.
  - Spec S3 allows "no arm–table contact except the lower fingertip during a scoop". Decision 006 allows the same, and says a top-down fingertip rule "needs Connor's decision" and a new record. Decision 021 read a pinch's table contact as not allowed under S3. Connor's 4 Dec amendment ("with the fingertip on the table" for a tilted pinch in Gate C's sim-grasp check) adds a Gate C check; it does not amend S3.
  - What the exercise did (`20261207-031634-D-executor-exercise`, 48 steps, 80 grasps; 77 pinch picks top-down, 3 at 85°):
    - Fingertips on the table in 10,690 of 146,034 control steps, in all 48 episodes. Lower finger 10,381 steps, upper finger 9,913: at a top-down pick the upper tip shares the tip plane.
    - By segment: the close 7,783 (73%), the carry 1,861 (17%, from the grasp pose until the tips lift), the wait for the arms to arrive before the close 842 (8%), the descend 204 (2%). None in the approach, the release, the rise, the park or the settles.
    - By geom (geom-steps, both arms summed): `lower_wedge_outer` 16,350, `lower_wedge_grip` 16,346, `upper_tip` 14,747. `upper_tip_block` and `upper_post` never touched the table.
    - Largest normal force at one contact point: 2.9 N on the lower finger, 4.8 N on the upper. A box on the table can make up to four contact points, so a finger's total can be higher. Decision 031's C2 press put at most 4.35 N in all on the upper finger.
    - The jaw closed with the fingertip 1.1–2.3 mm into the table (the flexures give).
    - In the plan, the fingertips came within 5 mm of the table only in the descend, the close and the carry (all 48 steps; 0.02–0.04 mm above it, the tip planned on the table). The approach, release, rise and park stayed 10–17 mm up. The rule allows more than the plans used.
  - Under S3's literal reading, every one of the 10,690 steps is an arm–table contact, and all 48 exercise episodes would fail S3.
  - Decision 045 (option 6) lists the choices as this item sees them; none is made here.
- **Open item: self-collision of one arm.** Decision 006: "The executor, or B3, must add a per-arm self-collision check before anything is reported against S3."
  - The executor's pre-run check covers arm–arm and arm–table only.
  - The scene excludes every pair of bodies within one arm (the rig manifest's contact excludes, and the sprung tips against their own arm), so a self-collision is neither prevented nor seen at runtime.
  - No self-collision checker exists for the cloth arm. Decision 031 notes that the placement study's checker loads the stock meshes.
  - Nothing in this study is an S3 result. The check must be added to the pre-run check, and counted at runtime, before any S3 or gate report uses this executor.
- **Not measured:** spec 8's ≥ 90% gate, any Gate C row, spec 7's check-and-retry (a stub), v1's miss, slip, collision and layering rates on the arms (no step ran), the cost of a full episode on the arms, self-collision (above). **The scoop:** the brief asked for one "only if the planner asks", but the executor refuses every scoop (decision 045, option 3; v1 never asks for one). A planner that asks for a scoop would raise there. A planner's `step_infeasible` answer has tests with a stub planner but no real planner yet.
