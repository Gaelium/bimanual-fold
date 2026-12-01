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
