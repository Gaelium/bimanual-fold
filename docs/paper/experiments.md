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

Written 4 Dec 2026, before any cloth run with the new jaws. Spec section 7's bars; the tilted-pinch check is Connor's 4 Dec amendment (SPEC Amendments). Model: `models/rig-cloth/rig.json` (both arms with the cloth gripper, the variant profiles' servos), the training cloth Gate B selects (Connor's 4 Dec answer: flex `emp256_m0.5_2k`), full arms. Seeds: training range only, `0`–`499` for the grasps and the expert's own training-range seeds for the episodes; no held-out set is used and nothing is tuned on these seeds once this protocol is frozen.

| Check | Protocol | Bar |
| --- | --- | --- |
| Sim grasps | 500 grasps, one per seed: a Tier-1 start (`training.garment.tier1`, the seed's draw), then one target drawn uniformly from three classes: edges (hem, sleeve hems, side seams), corners (hem corners, sleeve tips) and folds (the folded edge after a scripted side fold). The arm approaches at the pick's pitch (the Tier-1 pitches measured in run `20261204-*-C-gripper-sim-checks`, steepest feasible first), puts the lower fingertip on the table, closes to the closing command and lifts 10 cm. Capture: the targeted vertex is held (within 1 cm of the jaw) after the lift and after a 2 s hold. | ≥ 95% capture |
| Top layer only | The subset whose target lies over two layers (folds, and edges lying on the other panel) with the grasp aimed at the top layer: success when the lifted vertices include the targeted top-layer vertex and none of the layer under it. | ≥ 85% |
| Tilted pinch (added 4 Dec) | The subset of flat single-layer targets picked at a pitch below 90°: capture as above. Reported separately; part of the 500. | ≥ 95% capture (the sim-grasp bar) |
| Servo load | Every Tier-1 episode the scripted expert (Phase D) runs on the variant rig while it is tuned on training seeds, and every gate episode: the wrist (`wrist_flex`, `wrist_yaw_joint`, `wrist_roll`) and gripper actuator forces, as torques, every step. Also C5's "wrist servos under 60% of stall in every simulated fold". | ≤ 60% of stall (STS3215 stall 2.942 N·m), every step of every episode |
| Bench (hardware phase) | 20 real pinch grasps on the calibration shirt, after the gripper is printed and the bench list in `hardware/gripper/README.md` is measured. | ≥ 18 succeed; no jams or overload trips |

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

## Benchmark media

`benchmark` seeds (5) × 2 camera angles are rendered at every training checkpoint and after every design change; stitched, they make the learning timelapse.
