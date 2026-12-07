# 045 — Full-arm executor: spec 8's step on the rig-cloth arms in the training cloth scene (attachment grasps in decision 031's jaw volume, a grasp-pose search on the planner's pick and place, servo-timed IK paths checked for collisions before they run, an infeasible step reported to the planner); expert v1 cannot run through it

- **Date:** 2026-12-07
- **Phase:** D (spec 8, Action and executor; spec 6, full arms)
- **Status:** Accepted for this item (made in Connor's place). No gate is claimed: spec 8's ≥ 90% gate, Gate C's rows, the sensor comparison and the data budget are not measured here.
- **Made in Connor's place:** yes, every choice below. Not decided here: decision 031's six questions, spec 7's check-and-retry (a stub interface, not claimed), any change to expert v1 (decision 042, frozen at `ea36b97`), the student, the data budget (decision 036).
- **Commits / runs:** branch `training/executor`. Study: [executor-full-arm.md](../studies/executor-full-arm.md) (protocol committed at `fda66ef` before any recorded run). Runs: `20261206-235559-D-executor-smoke`, `20261206-235704-D-executor-v1` (grasp noise off), `20261207-000049-D-executor-v1` (grasp noise on), `20261207-000438-D-executor-audit`, `20261207-001158-D-executor-exercise` (superseded: the flexure chatter of option 9), `20261207-005153-D-executor-exercise` (the exercise), `20261207-003653-D-executor-render` (v1's failure clip), `20261207-011458-D-executor-render` (the exercise clip). `20261207-003258-D-executor-render` (the superseded exercise's clip) was made and its clips dropped. Review round 2 (no run re-done, no recorded number changed): the seed guard now refuses expert v1's confirmation seeds, the run configs carry the flexure model, the platform clearance is under test, and the missing self-collision check is recorded as an open item (option 6).

## Context

Spec 8: "The executor turns a step into IK trajectories with collision checks, runs them, releases, parks the arms and re-observes. The gripper check-and-retry from Phase C lives here." Spec 6: "Grasping by attachment. On close, vertices inside the real jaw volume (from Phase C) attach to the jaw; geometry decides which layers are caught; release detaches", and two modes, "floating grippers ... for fast data generation; full arms for every gate". Expert v1 (decision 042) was built and confirmed with floating grippers; decision 042 names full-arm execution as what would reverse its sequence, lift or arm assignment. This item is the full-arm executor and the first run of v1 through it, on training seeds, unchanged.

## Options and choices

**1. How the arms meet the cloth.**
1. Arm colliders collide with the cloth's vertex spheres and flex (spec 6's flex option lists "two-way arm coupling"). Cost: the jaw's approach pushes cloth aside before the grasp, so which vertices are caught depends on an arm–cloth contact model nothing has validated (Gate B's parity and fold runs have no arms), and the paired floating runs (whose jaws never touch the cloth, decision 028's `contype 0`) would differ in a second way.
2. **The arms never collide with the cloth (chosen);** the cloth meets them only through the attachment, as the floating jaws do. The arms collide with the table, the camera platform and the ZED body, and with each other. Risk: an arm link may pass through cloth; the episode counts the cloth vertices inside arm colliders every 20 steps and reports the largest count.

**2. The grasp (spec 6).** On close, the vertices inside decision 031's closed-jaw region as measured from the CAD export (`hardware/gripper/checks._plane_facets` on the jaw STLs: between the lower finger's grip face and the upper pad, 12 mm either side of the jaw's mid-plane, z_F from 84.5 to 104 mm in the jaw frame, at the jaw's current opening) attach to the arm's `Fixed_Jaw` body; the stock jaw's volume is not used. Geometry decides the layers: a vertex is caught only if it is inside that region when the jaw starts to close. As the jaw closes the anchors are drawn linearly to the lower grip face (the floating executor's gathering, decision 028). Release detaches. The same miss and slip randomization as expert v1 (`draw_grasp`, three uniforms per close from the episode's stream). Tested on synthetic cases: one layer, two layers, a fold edge, empty, and the tilted pinch at 90–50°. How it differs from the box decision 031's tilted-pinch check used (`hardware/gripper/sim_checks.jaw_volume_f`, training.cloth.grasp's stock box over this jaw's opening):
- x and y are the same: the grip face across the 48 mm opening, ±12 mm.
- In z, that box ran from 10 mm behind the fingertip plane to 1 mm past it (z_F 94–105 mm). This one runs from the upper finger's lowest facing edge to the fingertip plane (z_F 84.5–104 mm). It is 19.5 mm deep instead of 11 mm, and nothing past the tips is caught.
- So a top-down jaw with its tips on the table reaches 19.5 mm up, not 10 mm. A tilted jaw reaches farther back between the fingers. Cloth beyond the tips, which no face pinches, is not caught.

**3. The grasp pose.**
1. The planner's pose only: pinch from above (tilt 90°) at the step's yaw, at the pick and at the place. On v1's steps this is infeasible almost everywhere: the wrist_flex planning limit (1.461 rad) keeps the jaw from pointing straight down more than a few centimetres above the table outside decision 007's top-down ring.
2. **The planner's pick, yaw and mode, the executor's tilt and approach (chosen).** At the pick: the step's yaw, tilt 90° then decision 031's pick pitches 85° to 50° in 5° steps, the first two whose pre-grasp has an IK solution and whose descent follows on one IK branch above the table. At the place: the step does not name the jaw's yaw there (spec 8's primitive names the grasp yaw), so the jaw may arrive turned: yaw offsets 0, ±30° … 180°, each at the steepest feasible tilt, at most 2 place poses. In the air: the jaw's rotation is slerped from pick to place; if no single IK branch follows it, through an apex rotation at the arc's top from a grid of yaw offsets and tilts 75° to 15°, at most 8 tried; if still none, a joint-space carry (back up the descent, straight joint-space moves through an apex configuration to 4 cm above the place, the jaw never more than 5 mm below the lower end of a move, straight down to the place). The grasp point (`GRASP_POINT_F`, the floating TCP's x on the fingertip plane) goes over the pick, the jaw's lowest point (decision 031's IK point) at the script's tip height. The scoop is refused (v1 never asks for it; the attachment grasp models a pinch).
3. Change the planner (yaw, lift, arm assignment). Not allowed in this item: any change makes a new recorded version.

**4. Timing (spec 8's servo speed limits).** Arm joints: minimum-jerk with no joint above 1.0 rad/s, half the mirror's 2.0 rad/s slew cap (decision 021, which cites robot-sim's bridge `docs/profiles-and-calibration.md` for the cap), and T ≥ 0.5 s on joint-space lines (decision 021). The Cartesian segments keep the floating executor's times (decision 028's descend speed, carry rule, rise time) and are stretched until no joint exceeds the cap. The jaw: a ramp at the gripper servo's no-load speed on the pinion, 0.222 s per 60° (models/servos.json, decision 003) × 12.5 mm (decision 031) = 59 mm/s, 0.81 s from open to pads touching (decision 031's recommendation to the executor). Before the close and before the release the executor waits until the acting arms have arrived (every joint under 0.02 rad/s, at least 0.05 s, at most 0.5 s): the position servos lag their commands on a fast segment, and the grasp would otherwise close above the cloth.

**5. The servo models.** Decision 003's position servos from the rig-cloth profiles (kp 100/120/120 on the STS3095 shoulder pan, shoulder lift and elbow, 90/80/80 on the STS3215 wrist joints, damping ratio 1, armature 0.1, friction loss 0.1, force range 0.6 × stall), the gripper slide at decision 031's grip flexure (1679.3 N/m, ±141.2 N), and decision 031's C2 z-flexures as sprung tip slides (lower 1365 N/m, 4.5 mm travel; upper 1479 N/m, 3.5 mm; option 9). The scene runs at the cloth's 5 ms step and solver (decision 037), not the rig's 2 ms. The closed jaw's preload (the 4 mm overtravel command on the grip flexure) enters the servo-load monitor as the gripper's offset, ramped with the close and the release, as decision 031's C2 press counts it. All gains and caps are decision 003's and 031's priors, not measured on these servos.

**6. Collision checks.** Every segment of both arms is checked before anything runs, with decision 006's `CollisionChecker` on decision 031's arms (`compose_cloth_rig`, the jaw at the segment's opening): arm–arm ≥ 10 mm and arm–table ≥ 5 mm. The exception is decision 031's `FINGER_GEOMS`, which may go 3 mm into the table (decision 006's `ALLOWED_TABLE_MIN`) on every segment of a pinch, from the approach to the park. These are both fingers' tip geoms: the lower finger's `lower_wedge_grip` and `lower_wedge_outer`, and the upper finger's `upper_tip`, `upper_tip_block` and `upper_post`. The approach and the park try both arms at once, then one after the other (left first, then right first). The scene's runtime contact count uses the same finger set (review round 3: it used to count `upper_post` as a non-finger geom).
- **The pinch's fingertip allowance departs from decision 006 and spec S3 (open question for Connor).** *Correction (review round 3):* the first two versions of this record called it "decision 006's allowance, spec C2". It is not.
  - Spec S3: "no arm–table contact except the lower fingertip during a scoop".
  - Decision 006 allows table contact for "only the lower fingertip during a scoop, S3". It says that relaxing the margin for top-down fingertips "would contradict S3 (no table contact except the scoop fingertip), so it needs a new record", and that "the top-down fingertip rule needs Connor's decision".
  - Decision 021 read a pinch's table contact as not allowed under S3.
  - This executor allows both fingers on the table, on any segment, during pinches; it refuses scoops.
  - What supports pinching with the tip on the table: decision 031's design (C2's give: a tip pressed 3 mm below the table stalls no servo; the jaw volume reaches a flat layer with the tip on the table) and Connor's 4 Dec amendment ("with the fingertip on the table" for a tilted pinch in Gate C's sim-grasp check). That amendment adds a Gate C check. It does not amend S3.
  - **Under S3's literal reading, the exercise's fingertip–table contacts would count as arm–table contacts.** The numbers for the decision are under Evidence.
  - The choices, as this item sees them; none is made here:
    - (a) allow both fingertips on the table during a pinch, up to C2's 3 mm, as the executor does now;
    - (b) allow it only around the grasp (the descend, the close and the carry's lift-off), and have the plan check enforce that by segment;
    - (c) keep S3 as written. Then a pinch keeps its tips ≥ 5 mm up, and decision 006's consequence applies: it cannot pick a flat single layer. That holds for decision 031's jaw too, whose volume starts at the tip plane (option 2).
  - Connor's answer is needed before any S3 or gate report uses this executor, with the self-collision item below.
- **Left out: the camera platform's post, boom and clamp and the ZED body.** Decision 021 kept every arm box ≥ 30 mm from them. Here they cannot be reached at any joint angles. The camera study's envelope method (decision 006's lever bound, `training.studies.camera.platform.arm_envelope`) on decision 031's cloth arm, jaw open and closed, gives a height bound of 0.752 m and a radius bound from the pan axis of 0.661 m. The ZED body's bottom is at 0.94 m, the clamp's at 0.97 m and the boom's at 1.04 m. The post's nearest point is 0.706 m (left) and 0.707 m (right) from the pan axes. Every box clears the 30 mm margin with room to spare: the post by 15.1 and 15.8 mm, the rest by ≥ 158 mm. `motion.platform_clearance` computes this and a test holds it. The scene still counts arm–platform contact steps at runtime (0 in every run).
- **Not checked: one arm against itself (open item).** Decision 006 says: "The executor, or B3, must add a per-arm self-collision check before anything is reported against S3." This executor has none:
  - the pre-run check covers arm–arm and arm–table only;
  - the scene excludes every pair of bodies within one arm (the rig manifest's 28 pairs per arm, and the sprung tips against their own arm), so a self-collision is neither prevented nor seen at runtime;
  - no self-collision checker exists for the cloth arm (decision 031: the placement study's checker loads the stock meshes).

  Nothing reported here is an S3 result. **The check must be added to the pre-run check, and counted at runtime, before any S3 or gate report uses this executor.**

**7. An infeasible step (the rule).** A step is infeasible if an acting arm has no grasp pose or IK path (`ik`, with the arm and the stage: pick, place, carry, rise, table) or a segment collides in every ordering (`collision`, with the segment and the kind). The executor runs nothing of it and reports it to the planner through the narrowest hook: an optional method `step_infeasible(action, report)` (`episode.replan_infeasible`). The planner's answer is used:
- `None` stops the episode on the report, failed as `ik_infeasible` or `collision`;
- a done action ends the episode as the planner's done (spec 1's metric scores it);
- any other action is planned in the infeasible step's place and runs as that step if it is feasible. Planning it counts no step.
- At most 3 answers are planned for one step (`MAX_REPLANS`, an executor choice). If the third is still infeasible, the episode stops on its report (`replans_exhausted`), so a planner that keeps answering with infeasible steps cannot hang an episode. Every report goes into the episode's `infeasible_reports`.

Expert v1 has no hook (and is not changed to get one), so its episode ends at its first infeasible step. *Correction (review round 3):* the first two versions of this record said the hook's answer "is the next step", but the episode loop raised `NotImplementedError` on any answer. The loop now plans and runs the answer as above, with tests (a stub planner and executor through `run_full_arm_episode`, and the bound). No recorded run changes: v1 has no hook. Other options were to run the feasible arm alone (a different step than the planner chose, so a different planner) or to retry with other choices of the executor's own (the grasp-pose search above already does that before declaring the step infeasible).

**8. Park and re-observe.** After the release and the rise, both arms go to decision 008's park poses (models/rig/park_poses.json) and the cloth settles for the floating executor's settle time before the planner reads it. A waiting arm stays at park through the step.

**9. The fingertip flexures at the cloth's 5 ms step.** Decision 031's C2 press model runs at 1 ms, where its 2 g tip on the blade spring has ω·dt = 0.83–0.86. At the cloth's 5 ms step it is 4.1–4.3: an explicit spring at that ratio is not resolved, and a tip pressed on the table chattered between its travel stop and the table (in a test press of one jaw 2 mm into the table, the deflection changed by up to 3.4 mm from one 5 ms step to the next; 0.18 mm with option 4), the shared CG solve sat at its 100-iteration cap and the cloth was thrown about.
1. Keep the 2 g tip. Measured: the first exercise run (`20261207-001158-D-executor-exercise`) had 5 of 48 steps past spec 1's 20 m/s explosion speed (22–34 m/s) and peak stretch up to 14×; on seed 1008, run alone, the step's largest vertex speed was 15.5 m/s and the layering after it 10.3%.
2. Run the arms at a smaller step. The cloth and the arms share one step; changing it changes the training cloth (decision 037).
3. Drop the flexures (rigid tips). Loses decision 031's C2 compliance, which the 3 mm table allowance and the press loads rest on.
4. **Armature on each tip slide so that its effective mass gives ω·dt = 0.5 (chosen),** twice-critical damping on that mass (a 16 Hz tip). Stiffness, travel and the static press are unchanged; only the tip's dynamics are slower. On seed 1008 the same step then had a largest vertex speed of 1.26 m/s, peak stretch 1.21 and layering 0.10%. A test (`test_the_sprung_tips_are_resolved_at_the_cloths_step_and_do_not_chatter_on_the_table`) checks ω·dt and that a jaw pressed 2 mm into the table holds its deflection. Expert v1's two runs never moved an arm (every episode stopped before its first step), so they do not depend on this: seed 1000 re-run after the change gives the same infeasibility report.

## Evidence

Study [executor-full-arm.md](../studies/executor-full-arm.md), section 4; figure `docs/studies/executor-full-arm/feasibility.png`.

- **Expert v1 through the executor** (`20261206-235704-D-executor-v1` noise off, `20261207-000049-D-executor-v1` noise on, seeds 1000–1049):
  - **0/50 and 0/50** (95% Wilson 0–7.1%), against v1's floating runs on the same seeds: 50/50 (`20261206-065817-D-expert-dev`) and 35/50 (`20261206-082625-D-expert-dev`).
  - Every episode failed as `ik_infeasible` at step 1 (`left_side`), before anything moved. In all 50 the right arm cannot pick the left hem corner. In 38 the left arm's sleeve part fails as well: place 27, rise 6, pick 4, carry 1.
  - The two runs' 50 reports are identical: grasp noise enters only at a close.
  - The runs took 33–34 s per episode on 10 processes (the start settle and planning only), with peak memory up to 1.04 GB per process.
- **Audit of every step v1 took in its floating runs** (`20261207-000438-D-executor-audit`, 425 steps, 833 arm parts):
  - 88 parts planned (10.6%); 6 steps with every arm planned; 0 of the 100 first steps.
  - Far hem corners in the side folds: 0/247, at 0.51–0.66 m from the arm's base, at or past decision 007's 0.517 m.
  - Sleeves: 64/258, failing mostly at the band place, about 0.49 m out.
  - Hem corners in the hem fold: 20/224, failing mostly at the pick at v1's yaw. A development probe on seeds 1000–1019 found all 36 of those picks feasible with the yaw turned, 34 of them at 180°.
  - Of the 88 planned parts, the carry needed the apex rotation for 32 and the joint-space carry for 35.
- **Exercise** (`20261207-005153-D-executor-exercise`; v1's hem grasps carried 8 cm inward, unscored):
  - A step was planned on 48 of 50 seeds, and all 48 ran to the end.
  - 80 grasps, all of which caught cloth (3–7 vertices); 0 missed, 0 slipped (noise off).
  - The jaw closed 1.1–2.3 mm into the table, within 4.0 mm of the pick.
  - Contacts: arm–arm 0, arm–table outside the fingertip allowance 0, arm–platform 0; joint-limit hits 0.
  - Cloth: largest vertex speed 3.94 m/s; layering after the step (decision 029's measure) 0.27% on the mean, 4.6% at most (seed 1043).
  - Servo loads, the largest at any of 146,034 control steps: 0.344 of stall (wrist flex). No episode reached 0.60 on any joint. No joint was ever at its force cap or past its stop: 0 failed steps on every joint. The wrist and gripper caps are 0.59993 of stall, so for those joints the failed-step count is the test, not the 0.60 count.
  - Cost: 14.2 s simulated and 224 s wall per step on 10 processes; peak memory 1.09 GB per process on the mean, 1.26 GB at most.
- **Option 9:**
  - The superseded exercise run (`20261207-001158-D-executor-exercise`) had 5 exploded steps.
  - On seed 1008, the same step before and after the change: largest vertex speed 15.5 → 1.26 m/s; layering after it 10.3% → 0.10%.
  - In a press test, the tip's deflection changed by 3.4 mm → 0.18 mm between steps.

## Decision

Options 1.2, 2, 3.2, 4, 5, 6, 7, 8 and 9.4 as written above make the full-arm executor (`training/executor/`). The executor and its scene are what spec 8's later full-arm runs use; the floating executor stays for data generation (spec 6). **Before any S3 or gate report uses it, the per-arm self-collision check (option 6's open item) must be added.**

Expert v1 is **not** a full-arm expert. Decision 042's reversal condition is met: "If the arms cannot reach the band places, the lift arcs or the waiting-arm park without collision, the sequence, the lift or the arm assignment changes for the full-arm expert". Every episode's first step has no IK path, because decision 028's arm assignment sends an arm across the table. This decision does not change the planner. The full-arm expert is a new planner version: each arm works on its own half, every place is inside reach, and every grasp yaw is one the wrist reaches. It is developed through this executor on seeds 1000–1049 and confirmed on fresh training seeds, as decision 042's protocol does. That is a separate item.

## What would reverse it

- **Arm–cloth contact (option 1).** Reversed by an arm–cloth contact model with evidence (a Simulo parity or a real-cloth test), or if the pass-through counts (at most 27 vertices in one check in the exercise) are found to change outcomes.
- **The grasp-pose search (option 3).**
  - If the full-arm planner names the jaw's yaw at the place, or allows a 180° turn of a pinch's yaw, the place-yaw search and the yaw handling change with it.
  - If a pick needs a scoop, the scoop is modelled.
- **The collision check (option 6).**
  - The per-arm self-collision check is an open item, not a choice. It is added before any S3 or gate report. If it finds self-collisions on planned paths, the grasp-pose search treats them as it treats a table collision.
  - The platform boxes come back into the check if the jaw grows, the stand moves, or the stand's real boxes replace the placeholders. `test_the_platform_and_zed_boxes_are_beyond_both_arms_guaranteed_envelope_plus_30_mm` then fails.
- **The infeasible rule (option 7).** If a planner needs more than 3 answers to find a feasible step, `MAX_REPLANS` is raised under a new record. If running the feasible arm alone is shown to fold better than re-planning, that becomes an option for a planner to ask for. It is never the executor's own choice.
- **Servo priors (option 5).** Decision 003's and 031's gains, caps and stall torques are priors. The hardware phase's servo identification and the bench press replace them, and the servo loads are re-measured.
- **The flexure armature (option 9).** If the training cloth's step changes, or a measured blade response says the 16 Hz tip matters, the armature is recomputed from FLEX_OMEGA_DT or replaced by a model that is resolved at the step.
- **Throughput.** A full-arm step costs 14.2 s simulated and 224 s wall on 10 processes. If full-arm episodes do not fit the data budget (decision 036), the approach and the park are shortened (a park nearer the cloth, or no park between steps when the camera view is clear) under a new decision.
