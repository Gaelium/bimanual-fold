# Experiments, defined before they run

Frozen at setup (2026-12-01) together with `experiments/heldout_seeds.json` and [decision 001](../decisions/001-scaffolding-conventions.md). Metrics, seed sets, randomization ranges, the depth pipeline and bars are frozen once set (spec section 3). The one planned change is the hardware-phase refit, which gets its own decision record and re-runs every sim gate. Adding a new experiment is allowed.

## Metrics

- **Tier-1 success (sim)**, per spec section 1. The folded cloth footprint, projected onto the table in the shirt's **starting frame**, must:
  1. match the target rectangle (one third of the flat width by one half of the flat length, placed per the three-step fold) with IoU ≥ 0.70;
  2. cover ≤ 40% of the flat footprint;
  3. leave no vertex beyond the table edge;
  4. finish within 12 steps.
  The exact rasterization (cell size, target-rectangle placement) and whether success also needs a "done" output within 12 steps are written in code in Phase B/D and frozen with a decision record before the expert is tuned.
- **Real success:** the same footprint test computed from the final ZED Mini observation, plus a top-down photo. Every verdict is checked by the independent verifier.
- **Safety (S3), every sim evaluation episode:** no arm–arm contact; no arm–table contact except the lower fingertip during a scoop; servo torque ≤ 60% of stall; no joint-limit hits. Reported as the count of violating episodes, by type.

## Statistics

- Rates are given with 95% Wilson intervals.
- Paired differences (same seeds) use a 95% paired-bootstrap percentile interval: 10,000 resamples, RNG seed 0.

## Gate experiments

| ID | What | Seeds | Bar |
| --- | --- | --- | --- |
| S1 | Shipped policy, full arms, Simulo, full randomization | `S1` (50) | ≥ 80% |
| S2 | Shipped policy, full arms, headless native | `S2` (500) | ≥ 80%; \|S2 − S1\| ≤ 10 points |
| S3 | Safety over every sim evaluation episode (S1, S2, T2, validation, ablations, gate studies) | — | zero violations |
| T2 | Crumpled start (drop 20–30 cm), Simulo | `T2` (50) | reported; stretch ≥ 50% |
| Expert bound | Privileged expert, full arms, native. Tuned only on training-range seeds; checked on `validation`, and every check is logged in the registry | `validation` (500) | ≥ 90% before any student training |
| R1 | Shipped policy, real arms, calibration shirt (hardware phase) | 10 trials drawn from the Tier-1 start distribution | ≥ 7/10 and no e-stop caused by the system |
| R2 | Shipped policy, real arms, unseen second shirt of similar size (hardware phase) | 10 trials | reported |

## Gate C: cloth gripper ([decision 031](../decisions/031-cloth-gripper.md)) — status: pending

Written 4 Dec 2026, before any cloth run with the new jaws. Spec section 7's bars; the tilted-pinch check is Connor's 4 Dec amendment (SPEC Amendments). Model: `models/rig-cloth/rig.json` (both arms with the cloth gripper, the variant profiles' servos), the training cloth Gate B selects (Connor's 4 Dec answer: flex `emp256_m0.5_2k`), full arms. Seeds: training range only: `0`–`499` for the 500 grasps, `500` upward (one per grasp, in the set's order) for the tilted-pinch set, and the expert's own training-range seeds for the episodes; no held-out set is used and nothing is tuned on these seeds once this protocol is frozen.

| Check | Protocol | Bar |
| --- | --- | --- |
| Sim grasps | 500 grasps, one per seed: a Tier-1 start (`training.garment.tier1`, the seed's draw), then one target drawn uniformly from three classes: edges (hem, sleeve hems, side seams), corners (hem corners, sleeve tips) and folds (the folded edge after a scripted side fold). The arm approaches at the pick's pitch (the Tier-1 pitches measured in run `20261204-165917-C-gripper-sim-checks`, steepest feasible first), puts the lower fingertip on the table, closes to the closing command and lifts 10 cm. Capture: the targeted vertex is held (within 1 cm of the jaw) after the lift and after a 2 s hold. | ≥ 95% capture |
| Top layer only | The subset whose target lies over two layers (folds, and edges lying on the other panel) with the grasp aimed at the top layer: success when the lifted vertices include the targeted top-layer vertex and none of the layer under it. | ≥ 85% |
| Tilted pinch (added 4 Dec; its set redefined in review round 4 of PR #21) | Its own grasps, not drawn from the 500, stratified by pitch so that every pick pitch the Tier-1 fold needs is exercised. **Poses:** (a) the 272 pick poses of run `20261204-165917-C-gripper-sim-checks`'s pitch study (each fold pick by its side's arm and the hem centre by either, the other arm parked, at the nominal start and the zone's 16 corners; `sim_checks.pitch_study`, deterministic): 90° 204, 85° 1, 80° 20, 75° 13, 70° 14, 65° 7, 60° 7, 55° 4, 50° 2; (b) the 34 hem-corner poses of run `20261204-180630-C-gripper-hem-pair` (the hem fold with both arms at once, decision 020: per start, the two corner poses clear each other with the jaws fully open, each at its arm's pitch from (a) but at another heading): 90° 25, 80° 7, 75° 1, 70° 1; (c) every pick pose the Phase D expert uses in its Tier-1 episodes on training seeds whose bin holds no pose of (a) or (b). **Bins:** 5° wide, centred on the study's grid (90°: 87.5–90°, 85°: 82.5–87.5°, and so on), one per bin that holds a pose. Each bin gets max(40, its pose count) grasps: its poses in a fixed order (arm, pick, start), repeated until there are 40, every pose at least once; over (a) and (b), 229 grasps at 90° and 40 in each of the eight bins from 50° to 85°, 549 in all. **Start:** the pose's own: the Tier-1 shirt (`training.garment.tier1`) at the pose's offset, yaw and size scale, flat (no wrinkles, no tuck) and settled on the table; for the hem step's picks, after the two side folds (scripted, as for the sim grasps' fold class). Each grasp's seed (training range, from `500` up, one per grasp in that order) draws the cloth's material from the training ranges and an approach error: the fingertip's point on the table moved uniformly within ±3 mm in x and y (R3 asks for ±5 mm of capture). **Target:** the bottom layer at the pick, the one a tilted stock jaw misses (robot-sim #58): of the vertices within 1 cm of the pick point in the table plane at the settled start, those within 0.5 mm of the lowest of them, and of those the one nearest the pick point. On the training garment that is the back panel under the pick (decision 027 copies the front panel's triangulation onto the back; seam keypoints are one vertex shared by both panels); the only single-layer cloth is the band between the necklines, where no Tier-1 pick lies. **Grasp:** the arm approaches at the pose's pitch and heading with the jaw fully open (48 mm, as every pose of (a) and (b) was solved; a pose of (c) with its own opening), puts the lower fingertip on the table, closes to the closing command and lifts 10 cm. **Capture:** the target vertex is held (within 1 cm of the jaw) after the lift and after a 2 s hold; layers caught with it do not count against it (the top-layer row is separate). Reported per bin and per arm: grasps, captures, Wilson interval, the target's height at the start, failure categories. | ≥ 95% capture in every bin: at least 38 of 40, and at least 218 of the 90° bin's 229 over (a) and (b) |
| Servo load | Every Tier-1 episode the scripted expert (Phase D) runs on the variant rig while it is tuned on training seeds, and every gate episode, checked at every step on the wrist (`wrist_flex`, `wrist_yaw_joint`, `wrist_roll`) and gripper actuators (`hardware.gripper.servo_load.ServoLoad`, set up by `sim_checks.servo_load_monitor`). A step fails when any of them (a) applies more than 60% of stall (STS3215 stall 2.942 N·m; the gripper's slide force times the 12.5 mm pitch radius), (b) sits at its force cap, \|force\| ≥ 0.999 × forcerange: the variant caps these actuators at 1.765 N·m = 0.59993 of stall, so a servo pinned at its cap reads under 60% and (a) alone could never fail, or (c) for the gripper, is past the grip flexure's stop, ctrl − q > 8.8 mm: the model's slide is the soft flexure without its stop, and past it the real servo pushes on to its cap. A saturated step during a fast move fails too: the executor's motions must stay within the servos' torque. Reported per joint: the largest torque and the largest unclipped demand, kp·(ctrl − q) − kv·q̇, as fractions of stall, and the failed steps. The row also carries C5's "wrist servos under 60% of stall in every simulated fold". | No failed step in any episode |
| Bench (hardware phase) | 20 real pinch grasps on the calibration shirt, after the gripper is printed and the bench list in `hardware/gripper/README.md` is measured. | ≥ 18 succeed; no jams or overload trips |

**How a grasp is simulated.** Spec 6's attachment model (`training.cloth.grasp`, decision 028's connect-equality grasp with gathering), with this jaw's grasp volume (`hardware.gripper.sim_checks.jaw_volume_f("new")`: from the fixed grip face across the 48 mm opening, ±12 mm across the fingers, from 10 mm behind the fingertip plane to 1 mm past it) in place of the stock jaw's. The arm's finger geoms collide with the cloth through the approach, so the wedge, the table and the pads decide where the cloth lies when the jaw closes; which vertices are caught is then decided by that geometry (inside the volume at the close), not by friction between the pads and the cloth. **Randomization.** Spec 6's miss and slip randomization is off during the gate. It stands in for the real grasp's unmeasured miss and slip rates and would cap capture at one minus the drawn miss rate (a 0.3 miss rate caps it at 70%), so with it on the gate would measure the randomization, not the jaw. The same 500 grasps are also run with Phase D's miss and slip randomization on and reported, not gated. The physical grip (pad friction, slip under load) is the bench row's test. These two choices were made in Connor's place (decision 031, question 5).

*Recorded conflict, not decided (7 Dec):* the full-arm executor's scene does not let the arms collide with the cloth (decision 045, option 1), so this protocol's finger–cloth collisions through the approach cannot run on it as written. Decision 045's addendum, point 6, lists the options: a scene variant for Gate C in which only the finger geoms collide with the cloth, or a recorded change to this protocol, which needs Connor. Neither is chosen; it is Gate C's item.

*Status (7 Dec), [decision 049](../decisions/049-gate-c-torque-limit-pad-friction.md):* scene option (a) (only the finger geoms collide with the cloth) chosen in Connor's place, not built; the gripper's torque limit for 10 N at the tips written, conditional on these grasps; no gated run: the printed pad's friction has no cited value, a question to Connor. The protocol note for the pads' friction, the scene and open point (i) is drafted there and is committed here before the first gated run.

Reported with each: Wilson intervals, the class mix, and the failure categories (missed, slipped, two layers, jammed, table contact by a non-finger geom). The cloth-free checks of decision 031 (C1–C6, C2's press, the pitch measurement, the geometric tilted pinch) are done; they do not replace any row here.

## Comparisons and ablations

All on `validation` unless noted. Each is a paired comparison against the shipped configuration. `validation` is for comparison and model selection only: nothing is trained or tuned on it.

| ID | Variant | Question |
| --- | --- | --- |
| P-cmp | Keypoint detector + planner vs direct pick-and-place | Which policy ships? Chosen on S2, as the spec requires; both are reported. |
| AB-rand | No domain randomization (training) | How much does randomization buy? |
| AB-dagger | No DAgger (expert rollouts only) | How much does DAgger buy? |
| AB-mask | Mask channel only | Does height matter? |
| AB-height | Height channel only | Does the mask matter? |
| AB-sensor | Each candidate gripper sensor vs the free servo baseline, check-and-retry in the executor | Is a sensor worth buying? (≥ 5 points, 95% interval above zero, ≤ $200, USB on Mac) |
| AB-stereo | Stereo-rendered depth vs fitted noise model | Does simulating the stereo pair matter? |
| AB-rgb | Adding RGB channels | Only adopted if it beats mask + height in sim **and** on real captures |
| Sim-real | R1/R2 against S1 failure categories per step | Where does the gap come from? (`docs/sim-to-real-gap.md`) |

### AB-sensor protocol ([decision 033](../decisions/033-gripper-sensor-candidates-and-protocol.md), Proposed)

Written on 4 Dec 2026, before any run, and amended the same day in review, still before any run (the grasp state's timing, the kNN tie-break, the training cloth's name). Decision 033 holds the full protocol and the reasons behind each choice.

- **Seeds.** The 500 `validation` seeds, every arm on every seed. Each seed fixes the start, the cloth, the grasp miss and slip draws and the sensor parameters for all arms. Each option's reading noise comes from its own stream, keyed by seed and option.
- **Runs.** Phase D's executor driven by the expert, after the expert's ≥ 90% check on `validation`. Native, full arms, on the training cloth (MuJoCo flex `emp256_m0.5_2k`, Connor's decision of 4 Dec 2026), with training randomization including the attachment grasp's miss and slip.
- **Grasp state.** For both grasp kinds, the layer profile is fixed when the attachment grasp chooses its caught set, before the close gathers it (`layers.snapshot_at_close`). The close check and the lift check read that profile while the grasp still holds, and an empty profile after a miss or a slip. The mesh after the gather or the lift is never read for a profile: on a flat sheet it reads a top-down pinch of one sheet as several sheets after the gather and as empty after the lift.
- **Arms.**
  - B0: the free STS3215 position + load check.
  - One arm per candidate priced within $200: VCNL4040, VL6180X, VL53L4CD, a magnetic pad, and a magnetic gap gauge. The AnySkin kit joins only if a fetched price exists by then.
  - N: no check, reported for information.
- **Check and retry.**
  - A kNN classifier (k = 25) on tared readings. It reports empty, one or several sheets, with a confidence. Distance ties go to the earlier calibration row.
  - At most 2 retries per grasp, 2 mm deeper or shallower.
  - A post-lift check: a confident "empty" makes the expert re-plan.
- **Tuning, all on training-range seeds.**
  - Calibration on 600 grasps per class and grasp kind, collected by the executor from training seeds in [330,200,000, 330,300,000), labelled from the grasp-state profile above.
  - Each sensor's feature set (alone, or fused with B0) and its threshold τ, from {0.5, …, 0.9}, chosen by 5-fold cross-validation.
- **Endpoint and statistics.** Tier-1 success.
  - Each arm's rate, with a Wilson 95% interval.
  - Each sensor arm minus B0, in points, with a 95% paired-bootstrap percentile interval: 10,000 resamples of seeds, RNG seed 0.
  - A Bonferroni-adjusted interval, for information only.
- **Rule.** A sensor arm passes when all of these hold:
  - its difference is ≥ 5.0 points and the interval's lower bound is > 0;
  - its total for both grippers is ≤ $200 at prices re-fetched in the 7 days before the reading;
  - it reads over USB on the Mac as a USB CDC serial device.

  Among passing arms the largest difference wins; within 1.0 point, the cheaper one wins. If no arm passes, no sensor is bought.
- **Groundwork run.** Run `20261204-103357-C-sensor-signal-models` (superseding `20261204-093537-C-sensor-signal-models`) measured per-grasp accuracy on synthetic grasps (training seeds) to characterize the signal models. It decides nothing.

## Benchmark media

`benchmark` seeds (5) × 2 camera angles are rendered at every training checkpoint and after every design change; stitched, they make the learning timelapse.
